#include "ForgeSettings.h"
#include "ForgeTraining.h"
#include "ForgeTrainingInternal.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "StageRegistry.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingStage.h"

#include <ForgePython/WandbMetricSink.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <c10/util/ScopeExit.h>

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
		/** Whether the learner trains with add-ons, which can supply a stage's only rewards. */
		bool HasTrainingAddOns(const RocketForge::LearnerConfig& config) {
			return config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && !config.PPO().addOns.empty();
		}

		/** By stage name and the values of the overrides that decide which rewards the stage has. */
		using RewardNamesByStage = map<vector<string>, optional<vector<string>>>;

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

		// The stage's reward names with only stageOverrides' mode and team sizes applied, since those decide which rewards it has.
		// Each combination is built once.
		// They come from the configured rewards rather than a setup snapshot, because a snapshot validates head settings
		// and an arm can supply a head override that the defaults lack.
		// Null when the stage cannot be built; each failing stage is reported once in errors.
		const vector<string>* StageRewardNames(
			const ForgeSettings& settings,
			const string& stageName,
			const vector<StageParameterOverride>& stageOverrides,
			RewardNamesByStage& cache,
			vector<string>& errors
		) {
			StageSettings entry;
			vector<string> key = {stageName};

			for (const StageParameterOverride& override : stageOverrides) {
				const HyperparameterOverrideSpec* spec = override.kind == StageParameterOverrideKind::Hyperparameter
					? FindHyperparameterOverride(override.group, override.name)
					: nullptr;

				// An invalid value has an error of its own.
				if (!spec || spec->applyOrder != RocketForge::OverrideApplyOrder::ModeAndTeamSize ||
					!DescribeOverrideValueError(*spec, override.value).empty())
					continue;

				entry.parameterOverrides.push_back(override);
				key.insert(key.end(), {override.group, override.name, override.value});
			}

			const auto cached = cache.find(key);
			if (cached != cache.end())
				return cached->second ? &*cached->second : nullptr;

			optional<vector<string>>& names = cache[key];
			try {
				// Applying overrides, even none, validates the stage's head settings, which an arm may still have to complete.
				const StageSettings* const applied = entry.parameterOverrides.empty() ? nullptr : &entry;
				const auto stage = CreateQueueStage(settings.agentName, stageName, settings.globals, applied);
				if (stage) {
					vector<string> rewardNames;
					for (const auto& [name, weight] : stage->ListRewardWeights())
						rewardNames.push_back(name);

					names = std::move(rewardNames);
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
			const vector<StageParameterOverride>& stageOverrides,
			bool agentUsable,
			RewardNamesByStage& rewardNamesByStage,
			vector<string>& errors
		) {
			const bool readsRewards = agentUsable && StageExists(stageName) && override.kind == StageParameterOverrideKind::RewardWeight;
			const vector<string>* rewardNames =
				readsRewards ? StageRewardNames(settings, stageName, stageOverrides, rewardNamesByStage, errors) : nullptr;
			return DescribeOverrideError(override, stageName, rewardNames);
		}

		/** The overrides an entry adds itself: an expanded param-test entry adds its arm's, since the chain's are checked per chain stage. */
		const vector<StageParameterOverride>& OwnOverrides(const ForgeSettings& settings, const StageSettings& entry) {
			const bool fromArm = entry.paramTestOrigin.has_value() && settings.paramTest.has_value() &&
				entry.paramTestOrigin->armIndex < settings.paramTest->arms.size();

			return fromArm ? settings.paramTest->arms[entry.paramTestOrigin->armIndex].parameterOverrides : entry.parameterOverrides;
		}

		/** Execution overrides apply last, so an arm's own value for one of them would have no effect on what the arms compare. */
		void ValidateArmsAgainstExecutionOverrides(const ForgeSettings& settings, vector<string>& errors) {
			for (const ParamTestArm& arm : settings.paramTest->arms) {
				if (arm.skipped)
					continue;

				for (const StageParameterOverride& override : arm.parameterOverrides) {
					// An arm's own Games wins over the machine file's.
					if (settings.globals.fitGamesToStages && RocketForge::IsGamesOverride(override))
						continue;

					const vector<StageParameterOverride>& execution = settings.globals.executionOverrides;
					const bool replaced = any_of(execution.begin(), execution.end(), [&override](const StageParameterOverride& other) {
						return other.kind == override.kind && other.group == override.group && other.name == override.name;
					});

					if (replaced)
						errors.push_back(
							"Arm '" + arm.name + "': " + override.group + " / " + override.name +
							" would have no effect, because this machine's execution settings also set it. "
							"Remove it from the arm, or from the machine settings and --exec."
						);
				}
			}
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

				if (stage.warmStartIterations.value_or(0) < 0)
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

			if (entry.EffectiveTarget() == 0) {
				errors.push_back(prefix + "targetTotalTimesteps must be > 0.");
			} else if (!chainStart && entry.EffectiveTarget() <= previousTarget) {
				ostringstream message;
				message << prefix << "targetTotalTimesteps (" << entry.targetTotalTimesteps
						<< ") must be greater than previous stage's target (" << previousTarget << ").";
				errors.push_back(message.str());
			}

			if (entry.transfer) {
				const TransferSettings& transfer = *entry.transfer;
				if (transfer.teacherAgent.empty() || transfer.teacherCheckpoint.empty())
					errors.push_back(prefix + "transfer requires teacherAgent and teacherCheckpoint.");
				if (!(transfer.reverseKlFraction >= 0 && transfer.reverseKlFraction <= 1))
					errors.push_back(prefix + "reverseKlFraction must be in [0, 1].");
				if (const char* error = transfer.ValidationError())
					errors.push_back(prefix + error + ".");
				if (transfer.batchSize <= 0 || transfer.microBatchSize < 0)
					errors.push_back(prefix + "transfer requires a positive batch size and a nonnegative microbatch size.");
			}

			if (entry.warmStartIterations.value_or(0) < 0)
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
		return ValidateForgeSettings(settings, WandbMetricsAvailable());
	}

	vector<string> ValidateForgeSettings(const ForgeSettings& settings, bool metricsAvailable) {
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
			ValidateArmsAgainstExecutionOverrides(settings, errors);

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
					const string error = OverrideError(
						settings,
						override,
						stage.stageName,
						stage.parameterOverrides,
						agentUsable,
						rewardNamesByStage,
						errors
					);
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
				// Skipping open-ended transfer still carries the earlier segment's progress into the next stage.
				if (entry.targetTotalTimesteps || IsChainStart(settings, i))
					previousTarget = entry.targetTotalTimesteps;
			}

			for (const StageParameterOverride& override : OwnOverrides(settings, entry)) {
				const string error =
					OverrideError(settings, override, entry.stageName, entry.parameterOverrides, agentUsable, rewardNamesByStage, errors);
				if (error.empty())
					continue;

				// An arm override reaches every stage of its arm; one report per arm is enough.
				if (entry.paramTestOrigin.has_value() && !reportedArmErrors.emplace(entry.paramTestOrigin->armIndex, error).second)
					continue;

				errors.push_back(prefix + error);
			}
		}

		// Add-on compatibility depends on the stage's effective settings, including the saved agent setup and arm overrides.
		if (agentUsable && errors.empty()) {
			for (size_t i = 0; i < settings.stages.size(); ++i) {
				const StageSettings& entry = settings.stages[i];

				try {
					auto stage = CreateTrainingStage(settings.agentName, entry.stageName, settings.globals, entry);

					if (stage)
						RocketForge::RequireRegisteredParts(stage->learnerConfig);

					if (!stage)
						errors.push_back(EntryPrefix(settings, i) + "could not create the stage.");
					else if (const char* error = RocketForge::StageAlgorithmValidationError(stage->learnerConfig))
						errors.push_back(EntryPrefix(settings, i) + error);
					else if (!HasTrainingAddOns(stage->learnerConfig) && !stage->HasAnyReward())
						errors.push_back(EntryPrefix(settings, i) + "every reward has a weight of 0; give at least one a weight.");
					else if (stage->learnerConfig.sendMetrics && !metricsAvailable)
						errors.push_back(
							EntryPrefix(settings, i) +
							"metrics are on, but this build has no Python support (ROCKETFORGE_WITH_PYTHON=OFF); "
							"turn metrics off or use a build with Python."
						);
				} catch (const std::exception& error) {
					errors.push_back(EntryPrefix(settings, i) + error.what());
				}
			}
		}

		return errors;
	}
}
