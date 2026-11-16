#include "ForgeSettings.h"
#include "ForgeTraining.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "StageRegistry.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingStage.h"

#include <GigaLearnInfer/AgentRegistry.h>
#include <GigaLearnCPP/SegmentVersioning.h>

#include <algorithm>
#include <exception>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <utility>

using namespace std;
using namespace RocketForge;

namespace RocketForgeTraining {

	namespace {
		using RewardNamesByStage = map<string, optional<vector<string>>>;

		bool AgentExists(const string& name) {
			auto agents = AgentRegistry::GetAvailableAgents();
			return find(agents.begin(), agents.end(), name) != agents.end();
		}

		bool StageExists(const string& name) {
			auto stages = StageRegistry::GetAvailableStages();
			return find(stages.begin(), stages.end(), name) != stages.end();
		}

		string DisplayStageName(const string& stageName) {
			return stageName.empty() ? "<unnamed>" : stageName;
		}

		string EntryPrefix(const ForgeSettings& settings, size_t stageIndex) {
			const StageSettings& entry = settings.stages[stageIndex];
			const string stageName = DisplayStageName(entry.stageName);

			ostringstream prefix;
			if (entry.paramTestOrigin.has_value() && settings.paramTest.has_value() &&
				entry.paramTestOrigin->armIndex < settings.paramTest->arms.size()) {
				const ParamTestArm& arm = settings.paramTest->arms[entry.paramTestOrigin->armIndex];
				prefix << "Arm '" << arm.name << "', stage " << (entry.paramTestOrigin->chainIndex + 1) << " (" << stageName << "): ";
			} else {
				prefix << "Stage " << (stageIndex + 1) << " (" << stageName << "): ";
			}

			return prefix.str();
		}

		string ChainStagePrefix(const ParamTestSettings& paramTest, size_t chainIndex) {
			return "Chain stage " + to_string(chainIndex + 1) + " (" + DisplayStageName(paramTest.chain[chainIndex].stageName) + "): ";
		}

		/**
		 * The stage's reward names with no overrides applied, built once per stage name.
		 * Null when the stage cannot be built; each failing stage is reported once in errors.
		 */
		const vector<string>* StageRewardNames(
			const ForgeSettings& settings,
			const string& stageName,
			RewardNamesByStage& cache,
			vector<string>& errors) {
			const auto cached = cache.find(stageName);
			if (cached != cache.end())
				return cached->second ? &*cached->second : nullptr;

			optional<vector<string>>& names = cache[stageName];
			try {
				const StageSettings defaults;
				const unique_ptr<TrainingStage> stage = CreateTrainingStage(settings.agentName, stageName, settings.globals, defaults);
				if (stage) {
					names.emplace();
					for (const RewardTableEntry& reward : MakeTrainingSetupSnapshot(stage.get()).rewards)
						names->push_back(reward.name);
				}
			} catch (const exception& error) {
				errors.push_back("Stage " + stageName + ": cannot read its reward table to check reward overrides: " + error.what());
			}

			return names ? &*names : nullptr;
		}

		/** Empty when the override is valid. rewardNames is null when the stage's rewards cannot be read. */
		string DescribeOverrideError(const StageParameterOverride& override, const string& stageName, const vector<string>* rewardNames) {
			if (override.kind == StageParameterOverrideKind::Hyperparameter) {
				const string label = override.group + " / " + override.name;
				const HyperparameterOverrideSpec* spec = FindHyperparameterOverride(override.group, override.name);
				if (!spec)
					return "unknown hyperparameter override " + label + ".";

				const string valueError = DescribeOverrideValueError(*spec, override.value);
				return valueError.empty() ? string() : label + " " + valueError + ".";
			}

			const string label = "reward weight " + override.name;
			float weight = 0.f;
			if (!TryParseOverrideFloat(override.value, weight))
				return label + " requires a float value, got \"" + override.value + "\".";

			if (rewardNames && find(rewardNames->begin(), rewardNames->end(), override.name) == rewardNames->end())
				return label + " names a reward that stage " + stageName + " does not have.";

			return {};
		}

		/** Empty when the override is valid; reads the stage's reward names only when the stage can be built. */
		string OverrideError(
			const ForgeSettings& settings,
			const StageParameterOverride& override,
			const string& stageName,
			bool agentUsable,
			RewardNamesByStage& rewardNamesByStage,
			vector<string>& errors) {
			const bool readsRewards = agentUsable && StageExists(stageName) && override.kind == StageParameterOverrideKind::RewardWeight;
			const vector<string>* rewardNames = readsRewards ? StageRewardNames(settings, stageName, rewardNamesByStage, errors) : nullptr;
			return DescribeOverrideError(override, stageName, rewardNames);
		}

		/** The overrides an entry adds itself: an expanded param-test entry adds its arm's, since the chain's are checked per chain stage. */
		const vector<StageParameterOverride>& OwnOverrides(const ForgeSettings& settings, const StageSettings& entry) {
			const bool fromArm = entry.paramTestOrigin.has_value() && settings.paramTest.has_value() &&
				entry.paramTestOrigin->armIndex < settings.paramTest->arms.size();

			return fromArm ? settings.paramTest->arms[entry.paramTestOrigin->armIndex].parameterOverrides : entry.parameterOverrides;
		}

		void ValidateParamTestStructure(const ParamTestSettings& paramTest, vector<string>& errors) {
			if (paramTest.chain.empty())
				errors.push_back("paramTest needs at least one chain stage.");
			if (paramTest.arms.empty())
				errors.push_back("paramTest needs at least one arm.");

			const bool startsFromSegment = paramTest.start.mode == ParamTestStart::Mode::Segment;
			if (startsFromSegment && (paramTest.start.sourceStage.empty() || paramTest.start.sourceSegmentId.empty()))
				errors.push_back("paramTest start mode=segment requires sourceStage and sourceSegmentId.");

			uint64_t previousTarget = 0;
			for (size_t chainIndex = 0; chainIndex < paramTest.chain.size(); ++chainIndex) {
				const ParamTestChainStage& stage = paramTest.chain[chainIndex];
				const string prefix = ChainStagePrefix(paramTest, chainIndex);

				if (stage.stageName.empty())
					errors.push_back(prefix + "stageName must not be empty.");
				else if (!StageExists(stage.stageName))
					errors.push_back(prefix + "unknown stage.");

				if (stage.targetTotalTimesteps == 0) {
					errors.push_back(prefix + "targetTotalTimesteps must be > 0.");
				} else if (stage.targetTotalTimesteps <= previousTarget) {
					ostringstream message;
					message << prefix << "targetTotalTimesteps (" << stage.targetTotalTimesteps
							<< ") must be greater than the previous chain stage's target (" << previousTarget << ").";
					errors.push_back(message.str());
				}
				previousTarget = stage.targetTotalTimesteps;

				if (stage.warmStartIterations < 0)
					errors.push_back(prefix + "warmStartIterations must be >= 0.");
			}

			// Arms become branches, so two names that sanitize alike would train into one lineage.
			set<string> armNames;
			map<string, string> armByBranch;
			for (size_t armIndex = 0; armIndex < paramTest.arms.size(); ++armIndex) {
				const ParamTestArm& arm = paramTest.arms[armIndex];

				if (arm.name.empty()) {
					errors.push_back("Arm " + to_string(armIndex + 1) + ": name must not be empty.");
					continue;
				}

				if (!armNames.insert(arm.name).second) {
					errors.push_back("Arm '" + arm.name + "' is listed more than once.");
					continue;
				}

				const string branchName = ParamTestBranchName(arm);
				const auto [existing, inserted] = armByBranch.emplace(branchName, arm.name);
				if (!inserted)
					errors.push_back("Arms '" + existing->second + "' and '" + arm.name + "' both train on branch " + branchName + ".");

				// The benchmark setup labels the shared source segment "start".
				if (startsFromSegment && arm.name == "start")
					errors.push_back("Arm 'start': the name is reserved for the source segment when arms start from a segment.");
			}
		}

		void ValidateQueueEntryStructure(
			const ForgeSettings& settings,
			size_t stageIndex,
			const string& prefix,
			uint64_t previousTarget,
			vector<string>& errors) {
			const StageSettings& entry = settings.stages[stageIndex];
			const bool chainStart = IsChainStart(settings, stageIndex);

			if (entry.stageName.empty()) {
				errors.push_back(prefix + "stageName must not be empty.");
			} else if (!StageExists(entry.stageName)) {
				errors.push_back(prefix + "unknown stage.");
			}

			if (entry.targetTotalTimesteps == 0) {
				errors.push_back(prefix + "targetTotalTimesteps must be > 0.");
			} else if (!chainStart && entry.targetTotalTimesteps <= previousTarget) {
				ostringstream message;
				message << prefix << "targetTotalTimesteps (" << entry.targetTotalTimesteps
						<< ") must be greater than previous stage's target (" << previousTarget << ").";
				errors.push_back(message.str());
			}

			if (entry.warmStartIterations < 0)
				errors.push_back(prefix + "warmStartIterations must be >= 0.");

			if (chainStart) {
				switch (entry.bootstrap.mode) {
					case BootstrapConfig::Mode::New:
						break;
					case BootstrapConfig::Mode::ContinueLatest:
						if (stageIndex > 0)
							errors.push_back(prefix + "bootstrap.mode=continueLatest: only the first entry can continue the latest segment.");
						break;
					case BootstrapConfig::Mode::ContinueExisting:
						if (entry.bootstrap.selectedExistingVersionId.empty())
							errors.push_back(prefix + "bootstrap.mode=continueExisting requires selectedExistingVersionId.");
						break;
					case BootstrapConfig::Mode::LoadFromOtherStage:
						if (entry.bootstrap.sourceStage.empty() || entry.bootstrap.sourceVersionId.empty())
							errors.push_back(prefix + "bootstrap.mode=loadFromOtherStage requires sourceStage and sourceVersionId.");
						break;
				}
			}

			if ((entry.bootstrap.branchMode == BootstrapConfig::BranchMode::CreateNew ||
				 entry.bootstrap.branchMode == BootstrapConfig::BranchMode::ContinueSelected) &&
				entry.branchName.empty())
				errors.push_back(prefix + "selecting or creating a branch requires branchName.");
		}
	}

	vector<string> ValidateForgeSettings(const ForgeSettings& settings) {
		vector<string> errors;

		if (settings.schemaVersion < kForgeSettingsMinSchemaVersion || settings.schemaVersion > kForgeSettingsSchemaVersion) {
			ostringstream oss;
			oss << "schemaVersion " << settings.schemaVersion << " is not supported (expected " << kForgeSettingsMinSchemaVersion
				<< " to " << kForgeSettingsSchemaVersion << ")";
			errors.push_back(oss.str());
		}

		bool agentUsable = false;
		if (settings.agentName.empty()) {
			errors.push_back("agentName must not be empty.");
		} else if (!AgentExists(settings.agentName)) {
			errors.push_back("Unknown agent: " + settings.agentName);
		} else {
			unique_ptr<Agent> agent = AgentRegistry::Create(settings.agentName);
			if (agent && agent->inferenceOnly) {
				errors.push_back(
					"Agent " + settings.agentName
					+ " is inference-only and cannot be selected as the training learner.");
			} else {
				agentUsable = agent != nullptr;
			}
		}

		if (settings.buildName.empty())
			errors.push_back("buildName must not be empty.");

		// A param test's structure rules replace the queue's: its stages are generated, and may be empty when every arm is skipped.
		if (settings.paramTest.has_value()) {
			ValidateParamTestStructure(*settings.paramTest, errors);

			const bool holdsQueueEntries = any_of(settings.stages.begin(), settings.stages.end(),
				[](const StageSettings& entry) { return !entry.paramTestOrigin.has_value(); });
			if (holdsQueueEntries)
				errors.push_back("a preset holds either stages or paramTest, not both");
		} else if (settings.stages.empty()) {
			errors.push_back("At least one stage is required.");
			return errors;
		}

		RewardNamesByStage rewardNamesByStage;
		set<pair<size_t, string>> reportedArmErrors;
		uint64_t previousTarget = 0;

		if (settings.paramTest.has_value()) {
			const ParamTestSettings& paramTest = *settings.paramTest;
			for (size_t chainIndex = 0; chainIndex < paramTest.chain.size(); ++chainIndex) {
				const ParamTestChainStage& stage = paramTest.chain[chainIndex];
				for (const StageParameterOverride& override : stage.parameterOverrides) {
					const string error = OverrideError(settings, override, stage.stageName, agentUsable, rewardNamesByStage, errors);
					if (!error.empty())
						errors.push_back(ChainStagePrefix(paramTest, chainIndex) + error);
				}
			}
		}

		for (size_t i = 0; i < settings.stages.size(); ++i) {
			const StageSettings& entry = settings.stages[i];
			const string prefix = EntryPrefix(settings, i);

			if (!entry.paramTestOrigin.has_value()) {
				ValidateQueueEntryStructure(settings, i, prefix, previousTarget, errors);
				previousTarget = entry.targetTotalTimesteps;
			}

			for (const StageParameterOverride& override : OwnOverrides(settings, entry)) {
				const string error = OverrideError(settings, override, entry.stageName, agentUsable, rewardNamesByStage, errors);
				if (error.empty())
					continue;

				// An arm override reaches every stage of its arm; one report per arm is enough.
				if (entry.paramTestOrigin.has_value() && !reportedArmErrors.emplace(entry.paramTestOrigin->armIndex, error).second)
					continue;

				errors.push_back(prefix + error);
			}
		}

		return errors;
	}
}
