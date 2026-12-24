#include <RocketSim/Engine.h>
#include "TrainingSetupSnapshot.h"
#include "HyperparameterOverrides.h"

#include "Storage/BuildStorage.h"
#include "StaticOpponents/StaticOpponentSelection.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingStage.h"

#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string_view>
#include <utility>

using namespace RocketForge;

namespace
{
	constexpr const char* TRANSFER_PARAMETER_GROUP = "Transfer Learning";
	constexpr const char* TRANSFER_RECIPE_PARAMETER = "Recipe";

	/** The microbatch in every transfer recipe's identity, whatever size it trains with. */
	constexpr int TRANSFER_IDENTITY_MICRO_BATCH = 2048;

	/** One line naming the file, then one for each error. */
	std::string DescribeLoadErrors(
		const char* heading,
		const std::filesystem::path& path,
		const std::vector<RocketForge::JsonError>& errors
	) {
		std::string text = heading + path.string() + ":";

		for (const RocketForge::JsonError& error : errors)
			text += "\n" + error.ToString();

		return text;
	}

	std::string FormatValue(const std::string& value)
	{
		return value;
	}

	std::string FormatValue(const char* value)
	{
		return value ? std::string(value) : std::string();
	}

	std::string FormatValue(bool value)
	{
		return value ? "true" : "false";
	}

	template<typename T>
	std::string FormatValue(T value)
	{
		std::ostringstream stream;
		stream << std::setprecision(6) << std::defaultfloat << value;
		return stream.str();
	}

	std::string FormatValue(const RocketForge::ScheduledFloat& value) {
		return FormatValue(value.Get());
	}

	// Checkpoint compatibility compares exact settings, so each representable value needs a distinct setup hash.
	template <typename T>
	std::string FormatExactNumber(T value)
	{
		char buffer[64];
		const auto [end, error] = std::to_chars(std::begin(buffer), std::end(buffer), value, std::chars_format::general);
		RG_ASSERT(error == std::errc{});
		return std::string(buffer, end);
	}

	std::string FormatTeamSizes(const std::vector<WeightedTeamSize>& teamSizes)
	{
		if (teamSizes.empty())
			return "(none)";

		std::ostringstream stream;
		for (size_t i = 0; i < teamSizes.size(); ++i)
		{
			if (i > 0)
				stream << ", ";
			stream << teamSizes[i].teamSizeA << "v" << teamSizes[i].teamSizeB << " x" << FormatValue(teamSizes[i].weight);
		}

		return stream.str();
	}

	void AddParameter(TrainingSetupSnapshot& snapshot, const std::string& group, const std::string& name, const std::string& value)
	{
		snapshot.hyperparameters.push_back({ group, name, value });
	}

	template<typename T>
	void AddParameter(TrainingSetupSnapshot& snapshot, const std::string& group, const std::string& name, T value)
	{
		AddParameter(snapshot, group, name, FormatValue(value));
	}

	std::string RewardCategoryToString(RLGC::RewardCategory category)
	{
		return category == RLGC::RewardCategory::EVENT ? "event" : "continuous";
	}

	void AddScheduledFloatParameters(
		TrainingSetupSnapshot& snapshot,
		const std::string& name,
		const RocketForge::ScheduledFloat& scheduled
	) {
		if (!scheduled.IsScheduled())
			return;

		// Omitted for the default sine shape, which keeps snapshots short.
		if (scheduled.shape != RocketForge::ScheduleShape::SINE)
			AddParameter(snapshot, "Schedules", name + " Shape", std::string(RocketForge::SCHEDULE_SHAPE_NAMES.NameOf(scheduled.shape)));

		AddParameter(snapshot, "Schedules", name + " Target", scheduled.target);
		AddParameter(snapshot, "Schedules", name + " Amplitude", scheduled.amplitude);
		AddParameter(snapshot, "Schedules", name + " Min", scheduled.MinValue());
		AddParameter(snapshot, "Schedules", name + " Max", scheduled.MaxValue());
		AddParameter(snapshot, "Schedules", name + " Period Timesteps", scheduled.period);
		if (scheduled.startTimestep != 0)
			AddParameter(snapshot, "Schedules", name + " Start Timestep", scheduled.startTimestep);
	}

	std::string DisplayValue(const std::string& value)
	{
		return value.empty() ? "(empty)" : value;
	}

	void AddSetupDiff(
		std::vector<TrainingSetupDiff>& diffs,
		const std::string& field,
		const std::string& savedValue,
		const std::string& currentValue)
	{
		if (savedValue == currentValue)
			return;

		diffs.push_back({ field, DisplayValue(savedValue), DisplayValue(currentValue) });
	}

	std::string FormatRange(const RLGC::RewardValueRange& range)
	{
		return "[" + FormatValue(range.minValue) + ", " + FormatValue(range.maxValue) + "]";
	}

	std::string FormatRewardSummary(const RewardTableEntry& reward)
	{
		return reward.name +
			" (weight " + FormatValue(reward.weight) +
			", range " + FormatRange(reward.range) +
			", effective max " + FormatValue(reward.effectiveMax) +
			", " + RewardCategoryToString(reward.category) + ")";
	}

	void AddRewardDiffs(
		std::vector<TrainingSetupDiff>& diffs,
		const std::vector<RewardTableEntry>& savedRewards,
		const std::vector<RewardTableEntry>& currentRewards)
	{
		AddSetupDiff(diffs, "Reward Count", FormatValue(savedRewards.size()), FormatValue(currentRewards.size()));

		const size_t sharedCount = std::min(savedRewards.size(), currentRewards.size());
		for (size_t i = 0; i < sharedCount; ++i) {
			const RewardTableEntry& saved = savedRewards[i];
			const RewardTableEntry& current = currentRewards[i];
			const std::string label = !saved.name.empty() && saved.name == current.name
				? "Reward / " + saved.name
				: "Reward " + FormatValue(i + 1);

			AddSetupDiff(diffs, label + " / Name", saved.name, current.name);
			AddSetupDiff(diffs, label + " / Weight", FormatValue(saved.weight), FormatValue(current.weight));
			AddSetupDiff(diffs, label + " / Range", FormatRange(saved.range), FormatRange(current.range));
			AddSetupDiff(diffs, label + " / Effective Max", FormatValue(saved.effectiveMax), FormatValue(current.effectiveMax));
			AddSetupDiff(diffs, label + " / Category", RewardCategoryToString(saved.category), RewardCategoryToString(current.category));
		}

		for (size_t i = sharedCount; i < savedRewards.size(); ++i)
			AddSetupDiff(diffs, "Reward " + FormatValue(i + 1), FormatRewardSummary(savedRewards[i]), "(missing)");

		for (size_t i = sharedCount; i < currentRewards.size(); ++i)
			AddSetupDiff(diffs, "Reward " + FormatValue(i + 1), "(missing)", FormatRewardSummary(currentRewards[i]));
	}

	using ParameterKey = std::pair<std::string, std::string>;

	// Hashed before they stopped counting as setup changes. They stay in the hash so existing segments keep theirs.
	constexpr std::array<std::pair<std::string_view, std::string_view>, 9> HASHED_WITHOUT_IDENTITY = {{
		{"Environment", "Games"},
		{"Training", "Micro Batch Size"},
		{"Training", "Reach Diagnostic Interval"},
		{"Metrics", "Skill Tracker Enabled"},
		{"Saving", "Timesteps / Save"},
		{"Saving", "Checkpoints To Keep"},
		{"Saving", "Warm Start Policy"},
		{"Saving", "Warm Start Iterations"},
		{"Saving", "Warm Start Policy LR Multiplier"},
	}};

	bool IsHashedWithoutIdentity(const TrainingSetupParameter& parameter) {
		return std::ranges::any_of(HASHED_WITHOUT_IDENTITY, [&](const auto& setting) {
			return setting.first == parameter.group && setting.second == parameter.name;
		});
	}

	bool TrainsAgainstStaticOpponents(const std::vector<TrainingSetupParameter>& parameters) {
		return std::ranges::any_of(parameters, [](const TrainingSetupParameter& parameter) {
			return parameter.group == "Saving" && parameter.name == "Train Against Static Opponents" && parameter.value == "true";
		});
	}

	std::map<ParameterKey, std::string> BuildIdentityParameterMap(const std::vector<TrainingSetupParameter>& parameters)
	{
		const bool usesStaticOpponents = TrainsAgainstStaticOpponents(parameters);

		std::map<ParameterKey, std::string> result;
		for (const TrainingSetupParameter& parameter : parameters) {
			if (!TrainingSetupParameterAffectsIdentity(parameter))
				continue;

			// The build's list is recorded even for a stage that never plays it.
			const bool listsStaticOpponents =
				parameter.group == "Saving" && (parameter.name == "Static Opponent Count" || parameter.name == "Static Opponent Sources");
			if (listsStaticOpponents && !usesStaticOpponents)
				continue;

			// Top-level snapshot fields report Agent, Stage, and Version ID.
			if (parameter.group == "Versioning")
				continue;

			result[{parameter.group, parameter.name}] = TrainingSetupIdentityValue(parameter);
		}

		return result;
	}

	void AddHyperparameterDiffs(
		std::vector<TrainingSetupDiff>& diffs,
		const std::vector<TrainingSetupParameter>& savedParameters,
		const std::vector<TrainingSetupParameter>& currentParameters)
	{
		const std::map<ParameterKey, std::string> saved = BuildIdentityParameterMap(savedParameters);
		const std::map<ParameterKey, std::string> current = BuildIdentityParameterMap(currentParameters);

		std::set<ParameterKey> keys;
		for (const auto& entry : saved)
			keys.insert(entry.first);
		for (const auto& entry : current)
			keys.insert(entry.first);

		for (const ParameterKey& key : keys) {
			const auto savedIt = saved.find(key);
			const auto currentIt = current.find(key);
			const std::string savedValue = savedIt != saved.end() ? savedIt->second : "(missing)";
			const std::string currentValue = currentIt != current.end() ? currentIt->second : "(missing)";
			AddSetupDiff(diffs, key.first + " / " + key.second, savedValue, currentValue);
		}
	}
}

RewardComparisonTable TrainingSetupSnapshot::BuildRewardTable() const
{
	return RewardComparisonTable::Build(rewards);
}

void RLGC::SerializeFields(RocketForge::JsonArchive& ar, RLGC::RewardValueRange& range) {
	ar.Field("min", range.minValue, 0.f);
	ar.Field("max", range.maxValue, 0.f);
}

const RocketForge::EnumNames<RLGC::RewardCategory> RocketForge::REWARD_CATEGORY_NAMES = {{
	{RLGC::RewardCategory::EVENT, "event"},
	{RLGC::RewardCategory::CONTINUOUS, "continuous"},
}};

void RocketForge::TrainingSetupParameter::Serialize(RocketForge::JsonArchive& ar) {
	ar.Field("group", group);
	ar.Field("name", name);
	ar.Field("value", value);
}

void RocketForge::TrainingSetupSnapshot::Serialize(RocketForge::JsonArchive& ar) {
	// schema_version is a save-only forward-compatibility marker; loading ignores it.
	if (ar.IsSaving())
		(*ar.Raw())["schema_version"] = 1;

	ar.Field("agent", agentName);
	ar.Field("stage", stageName);
	ar.Field("version_id", versionId);
	ar.Field("saved_at", savedAt);
	ar.Field("engine_version", engineVersion, 0);
	ar.Field("engine_revision", engineRevision);
	ar.Field("agent_setup", agentSetup);

	if (ar.IsLoading() && agentSetup)
		ResolveAgentSimulation(*agentSetup, engineVersion);

	ar.Field("rewards", rewards);
	ar.Field("hyperparameters", hyperparameters);

	if (ar.IsLoading() || !parameterOverrides.empty())
		ar.Field("parameter_overrides", parameterOverrides);

	if (ar.IsLoading() || !stageSetup.empty())
		ar.Field("stage_setup", stageSetup);
}

std::string RocketForge::TrainingSetupIdentityValue(const TrainingSetupParameter& parameter) {
	// Converted segments already include the FP32 entry. Keep their hashes when training uses scaled FP16.
	if (parameter.group == "Training" && parameter.name == "Training Precision" && parameter.value == "FP16")
		return "FP32";

	// A transfer's microbatch only splits its optimizer steps, so changing it must not start the transfer over.
	// Every recipe hashes as if it had the size that segments were first saved with, which keeps their hashes.
	if (parameter.group == TRANSFER_PARAMETER_GROUP && parameter.name == TRANSFER_RECIPE_PARAMETER) {
		const bool allowExceptions = false;
		nlohmann::json recipe = nlohmann::json::parse(parameter.value, nullptr, allowExceptions);

		if (recipe.is_object()) {
			recipe["microBatchSize"] = TRANSFER_IDENTITY_MICRO_BATCH;
			return recipe.dump();
		}
	}

	return parameter.value;
}

bool RocketForge::TrainingSetupParameterAffectsIdentity(const TrainingSetupParameter& parameter)
{
	if (IsExecutionSetting(parameter.group, parameter.name) || IsHashedWithoutIdentity(parameter))
		return false;

	if (parameter.group == "Versioning") {
		if (parameter.name == "Version ID" || parameter.name == "Saved At" || parameter.name == "Run Name")
			return false;
	}

	if (parameter.group == "Metrics" &&
		(parameter.name == "Send Metrics" ||
			parameter.name == "Project Name" ||
			parameter.name == "Group Name" ||
			parameter.name == "Run Name" ||
			parameter.name == "Add Rewards To Metrics")) {
		return false;
	}

	// Adaptive Fisher control needs the probe, so it isn't an execution setting, but it never changes a fixed-control update.
	if (parameter.group == "Training" && parameter.name == "Fisher Gradient Probe")
		return false;

	if (parameter.group == "Skill Test" || parameter.group == "Transfer Evaluation")
		return false;

	return true;
}

bool RocketForge::TrainingSetupParameterInSetupHash(const TrainingSetupParameter& parameter) {
	return IsHashedWithoutIdentity(parameter) || TrainingSetupParameterAffectsIdentity(parameter);
}

std::vector<TrainingSetupDiff> RocketForge::DiffStageSetups(const StageSetupRecord& saved, const StageSetupRecord& current) {
	const std::string missing = "(missing)";
	std::vector<TrainingSetupDiff> diffs;

	for (const auto& [group, savedSettings] : saved) {
		const auto found = current.find(group);
		if (found == current.end())
			continue;

		const std::map<std::string, std::string>& currentSettings = found->second;

		for (const auto& [name, value] : savedSettings) {
			const auto match = currentSettings.find(name);
			AddSetupDiff(diffs, group + " / " + name, value, match == currentSettings.end() ? missing : match->second);
		}

		for (const auto& [name, value] : currentSettings) {
			if (!savedSettings.contains(name))
				AddSetupDiff(diffs, group + " / " + name, missing, value);
		}
	}

	return diffs;
}

std::vector<TrainingSetupDiff> RocketForge::DiffTrainingSetupSnapshots(
	const TrainingSetupSnapshot& saved,
	const TrainingSetupSnapshot& current)
{
	std::vector<TrainingSetupDiff> diffs;
	AddSetupDiff(diffs, "Agent", saved.agentName, current.agentName);
	AddSetupDiff(diffs, "Training Stage", saved.stageName, current.stageName);

	if (saved.engineVersion != current.engineVersion)
		AddSetupDiff(diffs, "Simulator", std::to_string(saved.engineVersion), std::to_string(current.engineVersion));

	AddSetupDiff(diffs, "Version ID", saved.versionId, current.versionId);

	if (saved.agentSetup.has_value() != current.agentSetup.has_value()) {
		AddSetupDiff(
			diffs,
			"Agent Setup",
			saved.agentSetup.has_value() ? "present" : "(missing)",
			current.agentSetup.has_value() ? "present" : "(missing)");
	} else if (saved.agentSetup.has_value()) {
		for (const AgentSetupDiff& diff : DiffAgentSetupSnapshots(saved.agentSetup.value(), current.agentSetup.value()))
			AddSetupDiff(diffs, "Agent Setup / " + diff.field, diff.savedValue, diff.currentValue);
	}

	AddRewardDiffs(diffs, saved.rewards, current.rewards);
	AddHyperparameterDiffs(diffs, saved.hyperparameters, current.hyperparameters);

	const std::vector<TrainingSetupDiff> stageDiffs = DiffStageSetups(saved.stageSetup, current.stageSetup);
	diffs.insert(diffs.end(), stageDiffs.begin(), stageDiffs.end());

	return diffs;
}

std::vector<TrainingSetupDiff> RocketForge::DiffWarmStartSettings(
	const TrainingSetupSnapshot& saved,
	const TrainingSetupSnapshot& current
) {
	std::vector<TrainingSetupDiff> diffs;

	for (const TrainingSetupParameter& before : saved.hyperparameters) {
		if (before.group != "Saving" || !before.name.starts_with("Warm Start"))
			continue;

		for (const TrainingSetupParameter& now : current.hyperparameters) {
			if (now.group == before.group && now.name == before.name)
				AddSetupDiff(diffs, before.group + " / " + before.name, before.value, now.value);
		}
	}

	return diffs;
}

TrainingSetupSnapshot RocketForge::MakeTrainingSetupSnapshot(const TrainingStage* stage, const std::string& versionId)
{
	TrainingSetupSnapshot snapshot = {};
	if (!stage)
		return snapshot;

	snapshot.agentName = stage->agent ? stage->agent->agentName : std::string();
	snapshot.stageName = stage->GetStageName();
	snapshot.parameterOverrides = stage->GetParameterOverrides();
	snapshot.stageSetup = stage->RecordSetup();
	snapshot.versionId = !versionId.empty() ? versionId : stage->learnerConfig.runtime.versionId;
	snapshot.savedAt = RocketForgeTraining::BuildStorage::MakeTimestamp();
	snapshot.engineVersion = static_cast<int>(stage->learnerConfig.engine);
	snapshot.engineRevision = RocketSim::GetEngineInfo(stage->learnerConfig.engine).revision;
	if (stage->agent)
		snapshot.agentSetup = CaptureAgentSetupSnapshot(*stage->agent);

	std::vector<RLGC::WeightedReward> rewards = stage->GetConfiguredRewards();
	snapshot.rewards.reserve(rewards.size());
	for (const RLGC::WeightedReward& weightedReward : rewards)
	{
		RewardTableEntry entry = {};
		entry.name = weightedReward.reward->GetName();
		entry.weight = weightedReward.weight;
		entry.range = weightedReward.reward->GetValueRange();
		entry.category = weightedReward.reward->GetCategory();

		const float absMax = std::abs(entry.range.maxValue);
		const float absMin = std::abs(entry.range.minValue);
		const float peak = (absMax >= absMin) ? entry.range.maxValue : entry.range.minValue;
		entry.effectiveMax = peak * weightedReward.weight;

		snapshot.rewards.push_back(std::move(entry));
		delete weightedReward.reward;
	}

	const RocketForge::LearnerConfig& config = stage->learnerConfig;

	if (config.UsesReachability() && config.PPO().useReachability->gateEnabled) {
		const int maxSize = stage->agent ? stage->agent->maxTeamSize : 1;

		for (int size = 1; size <= maxSize; ++size) {
			for (const auto& slot : stage->GetConfiguredRewards(size)) {
				if (slot.reachGated)
					AddParameter(
						snapshot,
						"Reach Gated Rewards",
						"Max Team Size " + std::to_string(size) + "/" + slot.reward->GetName(),
						true
					);
				delete slot.reward;
			}
		}
	}

	if (stage->transfer) {
		const auto& evaluation = *stage->transfer;
		AddParameter(snapshot, "Transfer Evaluation", "Interval (steps)", evaluation.evaluationIntervalSteps);
		AddParameter(snapshot, "Transfer Evaluation", "Games per mode", evaluation.evaluationGamesPerMode);
		AddParameter(snapshot, "Transfer Evaluation", "Seconds per game", evaluation.evaluationSeconds);

		// Match settings can change on resume without changing the identity of the training recipe.
		auto training = *stage->transfer;
		static_cast<RocketForge::TransferEvaluationConfig&>(training) = {};
		nlohmann::json recipe;
		RocketForge::JsonSave(training, recipe);
		AddParameter(snapshot, TRANSFER_PARAMETER_GROUP, TRANSFER_RECIPE_PARAMETER, recipe.dump());
	}

	AddParameter(snapshot, "Versioning", "Agent", snapshot.agentName);
	AddParameter(snapshot, "Versioning", "Stage", snapshot.stageName);
	AddParameter(snapshot, "Versioning", "Version ID", snapshot.versionId);
	AddParameter(snapshot, "Versioning", "Saved At", snapshot.savedAt);
	AddParameter(snapshot, "Versioning", "Run Name", stage->GetRunName());

	AddParameter(snapshot, "Environment", "Games", config.numGames);
	AddParameter(snapshot, TIMING_PARAMETER_GROUP, TICK_SKIP_PARAMETER, config.tickSkip);
	AddParameter(snapshot, TIMING_PARAMETER_GROUP, ACTION_DELAY_PARAMETER, config.actionDelay);
	AddParameter(snapshot, "Environment", "Team Sizes", FormatTeamSizes(stage->GetWeightedTeamSizes()));

	AddParameter(snapshot, "Training", "Algorithm", std::string(RocketForge::LEARNER_ALGORITHM_NAMES.NameOf(config.Algorithm())));
	AddParameter(snapshot, "Training", "Timesteps / Iteration", stage->GetTimestepsPerIteration());
	AddParameter(snapshot, "Training", "Batch Size", config.rollout.batchSize);
	AddParameter(snapshot, "Training", "Micro Batch Size", config.rollout.microBatchSize == 0 ? config.rollout.batchSize : config.rollout.microBatchSize);
	if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPO)
		AddParameter(snapshot, "Training", "Epochs", config.PPO().epochs);
	AddParameter(snapshot, "Training", "Random Seed", config.randomSeed);
	AddParameter(snapshot, "Training", "Learning Rate", stage->GetLearningRate());
	AddParameter(snapshot, "Training", "Policy LR", config.training.policy.learningRate);
	AddParameter(snapshot, "Training", "Critic LR", config.training.critic.learningRate);
	AddParameter(snapshot, "Training", "Entropy Scale", config.policyUpdate.entropyScale);

	if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && config.PPO().useEntropyController) {
		const RocketForge::EntropyControllerConfig& control = *config.PPO().useEntropyController;
		AddParameter(snapshot, "Training", "Entropy Controller", std::string(RocketForge::ENTROPY_CONTROL_MODE_NAMES.NameOf(control.mode)));
		AddParameter(snapshot, "Training", "Entropy Window Timesteps", control.windowTimesteps);
		AddParameter(snapshot, "Training", "Entropy Arena Groups", control.arenaGroups);
		AddParameter(snapshot, "Training", "Entropy Target Ratio", control.targetRatio);
		AddParameter(snapshot, "Training", "Entropy Gain Per Million Steps", control.gainPerMillionSteps);
		AddParameter(snapshot, "Training", "Entropy Minimum Coefficient", control.minCoefficient);
		AddParameter(snapshot, "Training", "Entropy Maximum Coefficient", control.maxCoefficient);
		AddParameter(snapshot, "Training", "Entropy Upper Gate", control.maxEntropy);
		AddParameter(snapshot, "Training", "Entropy Lower Gate", control.minEntropy);
	}
	AddParameter(snapshot, "Training", "GAE Gamma", config.advantages.gamma);
	AddParameter(snapshot, "Training", "GAE Lambda", config.advantages.lambda);
	const RocketForge::PolicyObjective objective = config.policyUpdate.policyObjective.EffectivePPOMode();
	const bool cispoPositive =
		config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && objective == RocketForge::PolicyObjective::CispoPositive;
	AddParameter(snapshot, "Training", "Clip Range",
		config.Algorithm() == RocketForge::LearnerAlgorithm::PPO ? FormatExactNumber(config.policyUpdate.clipRange) : FormatValue(config.policyUpdate.clipRange));
	if (cispoPositive) {
		AddParameter(snapshot, "Training", "Policy Objective", RocketForge::POLICY_OBJECTIVE_NAMES.NameOf(objective));
		AddParameter(snapshot, "Training", "CISPO Lower Clip", FormatExactNumber(config.policyUpdate.policyObjective.lowerClip));
		AddParameter(snapshot, "Training", "CISPO Upper Clip", FormatExactNumber(config.policyUpdate.policyObjective.upperClip));
	}

	if (config.UsesReachability()) {
		const RocketForge::ReachabilityConfig& reach = *config.PPO().useReachability;
		const RocketForge::ModelActivationType reachActivation = reach.activationType.value_or(config.auxiliaryActivation);
		AddParameter(snapshot, "Training", "Reachability", true);
		AddParameter(snapshot, "Training", "Reach Reward Gate", reach.gateEnabled);
		AddParameter(snapshot, "Training", "Reach Car State", reach.carStateHead);
		AddParameter(snapshot, "Training", "Reach Activation", RocketForge::MODEL_ACTIVATION_NAMES.NameOf(reachActivation));

		AddParameter(snapshot, "Training", "Reach LR", FormatExactNumber(reach.learningRate));
		AddParameter(snapshot, "Training", "Reach Loss Weight", FormatExactNumber(reach.lossWeight));
		AddParameter(snapshot, "Training", "Reach Diagnostic Interval", reach.diagnosticInterval);

		// Uncoupled setups keep the identity they had before coupling existed.
		if (reach.encoderCoupling) {
			AddParameter(snapshot, "Training", "Reach Encoder Coupling", true);
			AddParameter(snapshot, "Training", "Reach Detached Steps", reach.encoderCoupling->detachedTimesteps);
			AddParameter(snapshot, "Training", "Reach Ramp Steps", reach.encoderCoupling->rampTimesteps);
			AddParameter(snapshot, "Training", "Reach Grad Share", FormatExactNumber(reach.encoderCoupling->gradShare));
		}
	}

	// A bot's own add-ons, by their registered names.
	// A stage without any adds no parameter, so its setup hash doesn't depend on this group.
	if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPO) {
		for (const RocketForge::TrainingAddOnConfig& addOn : config.PPO().addOns)
			AddParameter(snapshot, "Add-Ons", addOn.name, addOn.settings.dump());
	}

	if (config.UsesHlGauss()) {
		const RocketForge::HlGaussConfig& hl = *config.critic.useHlGauss;
		AddParameter(snapshot, "Training", "HL-Gauss", true);
		AddParameter(snapshot, "Training", "HL-Gauss Bins", hl.bins);
		AddParameter(snapshot, "Training", "HL-Gauss Support", FormatExactNumber(hl.support));
		AddParameter(snapshot, "Training", "HL-Gauss Sigma Ratio", FormatExactNumber(hl.sigmaRatio));
		AddParameter(snapshot, "Training", "HL-Gauss Warm Passes", hl.warmPasses);
		AddParameter(snapshot, "Training", "HL-Gauss Tolerance", FormatExactNumber(hl.tolerance));
		AddParameter(snapshot, "Training", "HL-Gauss LR", FormatExactNumber(hl.learningRate));
		AddParameter(snapshot, "Training", "HL-Gauss Fresh Start", hl.freshStart);
	}

	const std::optional<float>& targetLambda = config.advantages.criticTargetLambda;
	if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && targetLambda && *targetLambda != config.advantages.lambda)
		AddParameter(snapshot, "Training", "Critic Target Lambda", FormatExactNumber(*targetLambda));
	if (const RocketForge::GoalCriticConfig* goal = RocketForge::FindGoalCritic(config)) {
		AddParameter(snapshot, "Training", "Goal Critic", true);
		AddParameter(snapshot, "Training", "Goal Critic Beta", FormatExactNumber(goal->beta));
		AddParameter(snapshot, "Training", "Goal Critic LR", FormatExactNumber(goal->learningRate));
		AddParameter(snapshot, "Training", "Goal Gamma At Eight Ticks", FormatExactNumber(goal->gammaAtEightTicks));
	}

	// Recorded only when it changes the critic's layout, so a stage with the goal critic keeps its setup hash either way.
	if (RocketForge::UsesCriticTrunk(config) && !RocketForge::FindGoalCritic(config))
		AddParameter(snapshot, "Training", "Critic Trunk", true);

	if (const auto& goalReplay = config.rollout.useGoalReplay) {
		AddParameter(snapshot, "Training", "Goal Replay", true);
		AddParameter(snapshot, "Training", "Goal Replay Probability", FormatExactNumber(goalReplay->replayProbability));
		AddParameter(snapshot, "Training", "Goal Replay First Lead Seconds", FormatExactNumber(goalReplay->firstLeadSeconds));
		AddParameter(snapshot, "Training", "Goal Replay Bucket Seconds", FormatExactNumber(goalReplay->bucketSeconds));
		AddParameter(snapshot, "Training", "Goal Replay Buckets", goalReplay->bucketCount);
		AddParameter(snapshot, "Training", "Goal Replay States Per Bucket", goalReplay->statesPerBucket);
		AddParameter(snapshot, "Training", "Goal Replay Max Uses", goalReplay->maxUses);
		AddParameter(snapshot, "Training", "Goal Replay Max Age Timesteps", goalReplay->maxAgeTimesteps);
	}

	const int criticNetworks = RocketForge::ResolveCriticNetworkCount(config);
	if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && criticNetworks != 1)
		AddParameter(snapshot, "Training", "Critic Networks", criticNetworks);
	const std::optional<RocketForge::FisherPenaltyConfig>& fisher = config.policyUpdate.useFisherPenalty;

	if (fisher && fisher->coefficient > 0) {
		AddParameter(snapshot, "Training", "Fisher Coefficient", FormatExactNumber(fisher->coefficient));
		AddParameter(snapshot, "Training", "Fisher Rows Per Batch", fisher->rowsPerBatch);
		AddParameter(snapshot, "Training", "Fisher Rows Per Chunk", fisher->rowsPerChunk);
		AddParameter(snapshot, "Training", "Fisher Gradient Probe", fisher->gradientProbe);
		AddParameter(snapshot, "Training", "Fisher Estimator", std::string(RocketForge::FISHER_ESTIMATOR_NAMES.NameOf(fisher->estimator)));
		AddParameter(snapshot, "Training", "Fisher Control", std::string(RocketForge::FISHER_CONTROL_MODE_NAMES.NameOf(fisher->control)));
		if (fisher->Adaptive()) {
			AddParameter(snapshot, "Training", "Fisher Target Channel KL", FormatExactNumber(fisher->targetChannelKL));
			AddParameter(snapshot, "Training", "Fisher Max Grad Share", FormatExactNumber(fisher->maxGradShare));
			AddParameter(snapshot, "Training", "Fisher Min Grad Share", FormatExactNumber(fisher->minGradShare));
			AddParameter(snapshot, "Training", "Fisher Adapt Rate", FormatExactNumber(fisher->adaptRate));
			AddParameter(snapshot, "Training", "Fisher Smoothing Updates", fisher->smoothingUpdates);
			AddParameter(snapshot, "Training", "Fisher Minimum Coefficient", FormatExactNumber(fisher->minCoefficient));
			AddParameter(snapshot, "Training", "Fisher Maximum Coefficient", FormatExactNumber(fisher->maxCoefficient));
		}
	}

	if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && config.PPO().useSelfImitation) {
		const RocketForge::SelfImitationConfig& selfImitation = *config.PPO().useSelfImitation;
		AddParameter(snapshot, "Training", "Self Imitation", true);
		const auto activation = selfImitation.returnActivation.value_or(config.auxiliaryActivation);
		AddParameter(snapshot, "Training", "Self Imitation Return Activation", RocketForge::MODEL_ACTIVATION_NAMES.NameOf(activation));
		AddParameter(snapshot, "Training", "SIL Coefficient", selfImitation.coefficient);
		AddParameter(snapshot, "Training", "SIL Return Warmup Updates", selfImitation.returnWarmupUpdates);
		AddParameter(snapshot, "Training", "SIL Scoring Warmup Updates", selfImitation.scoringWarmupUpdates);
		AddParameter(snapshot, "Training", "SIL Admission Quantile", selfImitation.admissionQuantile);
		AddParameter(snapshot, "Training", "SIL Return Expectile", selfImitation.returnExpectile);
		AddParameter(snapshot, "Training", "SIL Scoring Expectile", selfImitation.scoringExpectile);
		AddParameter(snapshot, "Training", "SIL Return LR", selfImitation.returnLearningRate);
		AddParameter(snapshot, "Training", "SIL Max Return Rows", selfImitation.maxReturnRows);
		AddParameter(snapshot, "Training", "SIL Scoring Grad Clip Norm", selfImitation.scoringGradClipNorm);
	}
	AddParameter(snapshot, "Training", "Reward Clip Range", config.advantages.rewardClipRange);
	AddParameter(snapshot, "Training", "Policy Temperature", config.networks.inference.temperature);
	AddParameter(snapshot, "Training", "Min Action Probability", config.networks.inference.minActionProbability);
	AddParameter(snapshot, "Training", "Mask Entropy", config.policyUpdate.maskEntropy);

	// Recorded only when set, so stages that never use them keep their setup hash.
	if (config.policyUpdate.entropyScale1v1)
		AddParameter(snapshot, "Training", "1v1 Entropy Scale", *config.policyUpdate.entropyScale1v1);
	if (config.policyUpdate.entropyScale2v2)
		AddParameter(snapshot, "Training", "2v2 Entropy Scale", *config.policyUpdate.entropyScale2v2);
	if (config.policyUpdate.entropyScale3v3)
		AddParameter(snapshot, "Training", "3v3 Entropy Scale", *config.policyUpdate.entropyScale3v3);

	AddParameter(snapshot, "Training", "Deterministic", config.networks.inference.deterministic);
	AddScheduledFloatParameters(snapshot, "PPO/Entropy Scale", config.policyUpdate.entropyScale);
	AddScheduledFloatParameters(snapshot, "PPO/Policy LR", config.training.policy.learningRate);
	AddScheduledFloatParameters(snapshot, "PPO/Critic LR", config.training.critic.learningRate);

	// Recorded only when non-default, which keeps snapshots short.
	if (config.policyUpdate.normalizeAdvantages)
	{
		AddParameter(snapshot, "Training", "Normalize Advantages", config.policyUpdate.normalizeAdvantages);
		AddParameter(snapshot, "Training", "Advantage Norm Epsilon", config.policyUpdate.advantageNormEpsilon);
	}

	if (config.compute.useTF32Matmul)
		AddParameter(snapshot, "Training", "Use TF32 Matmul", config.compute.useTF32Matmul);

	AddParameter(snapshot, "Training", "Training CUDA Graphs", config.compute.useTrainingGraphs);
	AddParameter(snapshot, "Training", "Fit Micro Batch To Memory", config.compute.fitMicroBatchToMemory);
	AddParameter(
		snapshot,
		"Training",
		"Training Precision",
		std::string(RocketForge::TRAINING_PRECISION_NAMES.NameOf(config.compute.trainingPrecision))
	);

	if (config.training.optimizer.adamEpsilon != RocketForge::ModelOptimizerSettings{}.adamEpsilon)
		AddParameter(snapshot, "Training", "Adam Epsilon", config.training.optimizer.adamEpsilon);

	const auto addOptimizer = [&](const std::string& group, RocketForge::TrainableGroup::Kind kind) {
		if (const auto& custom = RocketForge::GroupConfig(config, kind).customOptimizer) {
			AddParameter(snapshot, "Training", group + " Custom Optimizer", custom->name);
			AddParameter(snapshot, "Training", group + " Custom Optimizer Settings", custom->settings.dump());
			return;
		}

		AddParameter(
			snapshot,
			"Training",
			group + " Optimizer",
			std::string(RocketForge::MODEL_OPTIM_TYPE_NAMES.NameOf(RocketForge::ResolveGroupOptimizer(config, kind)))
		);
	};
	addOptimizer("Policy", RocketForge::TrainableGroup::Kind::POLICY);
	addOptimizer("Critic", RocketForge::TrainableGroup::Kind::CRITIC);
	if (config.networks.sharedHead.IsValid())
		addOptimizer("Shared Head", RocketForge::TrainableGroup::Kind::SHARED_HEAD);

	const RocketForge::WienerConfig& wiener = config.training.optimizer.wiener;
	if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPO &&
		RocketForge::UsesWienerAdam(config, RocketForge::TrainableGroup::Kind::POLICY)) {
		AddParameter(snapshot, "Training", "Wiener Floor", FormatExactNumber(wiener.floor));
		AddParameter(snapshot, "Training", "Wiener Horizon", FormatExactNumber(wiener.horizon));
		AddParameter(snapshot, "Training", "Wiener Lag", wiener.lag);
		AddParameter(snapshot, "Training", "Wiener Warmup", wiener.warmup);
		AddParameter(snapshot, "Training", "Wiener Steps Per Measurement", wiener.EffectiveStepsPerMeasurement(config.PPO().epochs));
	}

	const RocketForge::MuonConfig& muon = config.training.optimizer.muon;
	const RocketForge::MuonConfig defaultMuon = {};

	if (muon.momentum != defaultMuon.momentum)
		AddParameter(snapshot, "Training", "Muon Momentum", muon.momentum);

	if (muon.nesterov != defaultMuon.nesterov)
		AddParameter(snapshot, "Training", "Muon Nesterov", muon.nesterov);

	if (muon.newtonSchulzSteps != defaultMuon.newtonSchulzSteps)
		AddParameter(snapshot, "Training", "Muon Newton-Schulz Steps", muon.newtonSchulzSteps);

	if (muon.weightDecay != defaultMuon.weightDecay)
		AddParameter(snapshot, "Training", "Muon Weight Decay", muon.weightDecay);

	const float defaultClipNorm = RocketForge::GroupTrainingConfig{}.gradClipNorm;
	if (config.training.policy.gradClipNorm != defaultClipNorm)
		AddParameter(snapshot, "Training", "Policy Grad Clip Norm", config.training.policy.gradClipNorm);
	if (config.training.critic.gradClipNorm != defaultClipNorm)
		AddParameter(snapshot, "Training", "Critic Grad Clip Norm", config.training.critic.gradClipNorm);
	if (config.training.sharedHead.gradClipNorm != defaultClipNorm)
		AddParameter(snapshot, "Training", "Shared Head Grad Clip Norm", config.training.sharedHead.gradClipNorm);

	// Only recorded when the decomposed critic is on, which keeps snapshots short.
	if (config.critic.decomposed.enabled)
	{
		AddParameter(
			snapshot,
			"Training",
			"Critic Head Loss Weighting",
			std::string(RocketForge::CRITIC_HEAD_LOSS_WEIGHTING_NAMES.NameOf(config.critic.decomposed.lossWeighting))
		);
		AddParameter(snapshot, "Training", "PopArt Beta", config.critic.decomposed.popArtBeta);
		AddParameter(snapshot, "Training", "PopArt Sigma Floor", config.critic.decomposed.popArtSigmaFloor);
	}

	if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPG)
	{
		AddParameter(snapshot, "PPG", "Policy Epochs", config.PPG().policyEpochs);
		AddParameter(snapshot, "PPG", "Critic Epochs", config.PPG().criticEpochs);
		AddParameter(snapshot, "PPG", "Aux Phase Interval", config.PPG().auxiliary.phaseInterval);
		AddParameter(snapshot, "PPG", "Aux Epochs", config.PPG().auxiliary.epochs);
		AddParameter(snapshot, "PPG", "Aux Batch Size", config.PPG().auxiliary.batchSize == 0 ? config.rollout.batchSize : config.PPG().auxiliary.batchSize);
		AddParameter(snapshot, "PPG", "Aux Policy LR", config.PPG().auxiliary.policyLR);
		AddParameter(snapshot, "PPG", "Aux Critic LR", config.PPG().auxiliary.criticLR);
		AddParameter(snapshot, "PPG", "Aux Value Loss Scale", config.PPG().auxiliary.valueLossScale);
		AddParameter(snapshot, "PPG", "Aux Policy Clone Loss Scale", config.PPG().auxiliary.policyCloneLossScale);
		AddParameter(snapshot, "PPG", "Aux True Critic Loss Scale", config.PPG().auxiliary.trueCriticLossScale);
		AddParameter(snapshot, "PPG", "Aux Grad Clip", config.PPG().auxiliary.gradClip);
	}

	AddParameter(snapshot, "Saving", "Timesteps / Save", config.tsPerSave);
	AddParameter(snapshot, "Saving", "Timesteps / Version", config.tsPerVersion);
	AddParameter(snapshot, "Saving", "Checkpoints To Keep", config.checkpointsToKeep);
	AddParameter(snapshot, "Saving", "Save Policy Versions", config.savePolicyVersions);
	AddParameter(snapshot, "Saving", "Max Recent Versions", config.maxRecentVersions);
	AddParameter(snapshot, "Saving", "Train Against Recent Versions", config.opponents.trainAgainstRecentVersions);
	AddParameter(snapshot, "Saving", "Train Against Recent Percent", config.opponents.trainAgainstRecentPercent);

	if (config.opponents.trainAgainstRecentVersions && config.opponents.recentSampling != RocketForge::RecentOpponentSampling::Uniform) {
		AddParameter(
			snapshot,
			"Saving",
			"Recent Opponent Sampling",
			RocketForge::RECENT_OPPONENT_SAMPLING_NAMES.NameOf(config.opponents.recentSampling)
		);
		AddParameter(snapshot, "Saving", "PFSP Kickoff Only", config.opponents.pfspKickoffOnly);
	}

	AddParameter(snapshot, "Saving", "Recent Opponent Cohort Size", config.opponents.recentOpponentCohortSize);
	AddParameter(snapshot, "Saving", "Recent Opponent Rotation Timesteps", config.opponents.recentOpponentRotationTimesteps);
	AddParameter(snapshot, "Saving", "Train Against Static Opponents", config.opponents.trainAgainstStaticOpponents);
	AddParameter(snapshot, "Saving", "Train Against Static Percent", config.opponents.trainAgainstStaticPercent);
	AddParameter(snapshot, "Saving", "Static Opponent Cohort Size", config.opponents.staticOpponentCohortSize);
	AddParameter(snapshot, "Saving", "Static Opponent Rotation Timesteps", config.opponents.staticOpponentRotationTimesteps);

	// Recorded only when non-default, which keeps snapshots short.
	if (config.opponents.staticOpponentsUseOwnBallPrediction)
		AddParameter(snapshot, "Saving", "Static Opponents Use Own Ball Prediction", config.opponents.staticOpponentsUseOwnBallPrediction);

	AddParameter(snapshot, "Saving", "Reset Run ID On Load", config.runtime.resetRunIdOnLoad);
	AddParameter(snapshot, "Saving", "Warm Start Policy", config.training.warmStart.enabled);
	AddParameter(snapshot, "Saving", "Warm Start Iterations", config.training.warmStart.iterations);
	AddParameter(snapshot, "Saving", "Warm Start Policy LR Multiplier", config.training.warmStart.policyLRMultiplier);

	const std::string staticBuildName = config.runtime.buildName.empty() ? RocketForge::DEFAULT_BUILD_NAME : config.runtime.buildName;
	const std::vector<RocketForgeTraining::StaticOpponentSelectionEntry> staticSelections =
		RocketForgeTraining::LoadStaticOpponentSelection(snapshot.agentName, staticBuildName);
	AddParameter(snapshot, "Saving", "Static Opponent Count", static_cast<int>(staticSelections.size()));

	if (!staticSelections.empty()) {
		std::ostringstream selectionSummary;
		for (size_t i = 0; i < staticSelections.size(); i++) {
			if (i > 0)
				selectionSummary << ", ";
			selectionSummary << staticSelections[i].displayName;
		}
		AddParameter(snapshot, "Saving", "Static Opponent Sources", selectionSummary.str());
	}

	AddParameter(snapshot, "Metrics", "Send Metrics", config.sendMetrics);
	AddParameter(snapshot, "Metrics", "Project Name", config.metricsProjectName);
	AddParameter(snapshot, "Metrics", "Group Name", config.metricsGroupName);
	AddParameter(snapshot, "Metrics", "Run Name", config.metricsRunName);
	AddParameter(snapshot, "Metrics", "Skill Tracker Enabled", config.skillTracker.enabled);
	AddParameter(snapshot, "Metrics", "Add Rewards To Metrics", config.addRewardsToMetrics);

	AddParameter(snapshot, "Skill Test", "Target Confidence", config.skillTracker.targetConfidence);
	AddParameter(snapshot, "Skill Test", "Reference Games", config.skillTracker.referenceGamesPerOpponent);
	AddParameter(snapshot, "Skill Test", "Reference Calibration Games", config.skillTracker.referenceCalibrationGames);

	AddParameter(snapshot, "Skill Test", "MMR Drift Per 100M", config.skillTracker.ratingDriftSigmaPer100MTimesteps);
	AddParameter(snapshot, "Skill Test", "Anchor Retire Win Prob", config.skillTracker.anchorRetireExpectedWinProb);

	AddParameter(snapshot, "Normalization", "Standardize Obs", config.obsStandardization.enabled);
	AddParameter(snapshot, "Normalization", "Standardize Returns", config.advantages.standardizeReturns);
	AddParameter(snapshot, "Normalization", "Min Obs STD", config.obsStandardization.minStd);
	AddParameter(snapshot, "Normalization", "Max Obs Mean Range", config.obsStandardization.maxMeanRange);
	AddParameter(snapshot, "Normalization", "Max Obs Samples", config.obsStandardization.maxSamples);
	AddParameter(snapshot, "Normalization", "Max Return Samples", config.advantages.maxReturnSamples);

	return snapshot;
}

std::vector<std::string> RocketForge::RestorePpoHeadDefaults(TrainingStage& stage, const TrainingSetupSnapshot& saved) {
	if (stage.learnerConfig.Algorithm() != LearnerAlgorithm::PPO)
		return {};

	// A head the snapshot doesn't list as on was off, because older snapshots omit disabled heads.
	const auto savedOn = [&](const char* name) {
		return std::ranges::any_of(saved.hyperparameters, [&](const auto& setting) {
			return setting.group == "Training" && setting.name == name && setting.value == "true";
		});
	};

	CriticConfig& critic = stage.learnerConfig.critic;
	auto& ppo = stage.learnerConfig.PPO();
	std::vector<std::string> dropped;

	const char* const hlGauss = "HL-Gauss";
	const char* const reachability = "Reachability";
	const char* const goalCritic = "Goal Critic";

	const auto dropUnlessSaved = [&](const char* name, auto& head) {
		if (savedOn(name) || !head)
			return;

		head.reset();
		dropped.push_back(name);
	};

	dropUnlessSaved(hlGauss, critic.useHlGauss);
	dropUnlessSaved(reachability, ppo.useReachability);
	dropUnlessSaved(goalCritic, ppo.useGoalCritic);

	stage.ApplyParameterOverrides();

	// An override can turn a dropped head back on.
	std::erase_if(dropped, [&](const std::string& name) {
		return (name == hlGauss && critic.useHlGauss) || (name == reachability && ppo.useReachability) ||
			(name == goalCritic && ppo.useGoalCritic);
	});

	return dropped;
}

std::optional<TrainingSetupSnapshot> RocketForge::LoadTrainingSetupSnapshot(const std::filesystem::path& path, std::string* error)
{
	using nlohmann::json;

	try
	{
		if (!std::filesystem::exists(path))
		{
			if (error)
				*error = "Training setup snapshot not found.";
			return std::nullopt;
		}

		std::ifstream in(path);
		if (!in.good())
		{
			if (error)
				*error = "Failed to open " + path.string();
			return std::nullopt;
		}

		json j = json::parse(in, nullptr, false);
		if (!j.is_object())
		{
			if (error)
				*error = "Invalid training setup snapshot.";
			return std::nullopt;
		}

		TrainingSetupSnapshot snapshot = {};
		const std::vector<RocketForge::JsonError> loadErrors = RocketForge::JsonLoad(j, snapshot);
		if (HasEngineFieldError(loadErrors) || HasArchitectureFieldError(loadErrors))
		{
			if (error)
				*error = DescribeLoadErrors(
					HasEngineFieldError(loadErrors) ? "Invalid simulator field in " : "Invalid architecture field in ",
					path,
					loadErrors
				);
			return std::nullopt;
		}

		// An agent setup without an obs builder or action parser is unusable, but JsonLoad only records a field-level error for it.
		// Drop just that optional rather than failing the whole load.
		if (snapshot.agentSetup.has_value() &&
			(snapshot.agentSetup->obsBuilderName.empty() || snapshot.agentSetup->actionParserName.empty()))
		{
			snapshot.agentSetup.reset();
		}

		const bool hasAgentSetupError = std::ranges::any_of(loadErrors, [](const RocketForge::JsonError& loadError) {
			return loadError.path.starts_with("agent_setup");
		});

		// Its default would stand in for the unreadable value, and the model would train or play with a setup it never had.
		if (snapshot.agentSetup && hasAgentSetupError) {
			if (error)
				*error = DescribeLoadErrors("Invalid agent setup field in ", path, loadErrors);
			return std::nullopt;
		}

		return snapshot;
	}
	catch (const std::exception& e)
	{
		if (error)
			*error = e.what();
		return std::nullopt;
	}
}

std::optional<TrainingSetupSnapshot> RocketForge::LoadExistingTrainingSetupSnapshot(const std::filesystem::path& path)
{
	if (!std::filesystem::exists(path))
		return std::nullopt;

	std::string error;
	std::optional<TrainingSetupSnapshot> snapshot = LoadTrainingSetupSnapshot(path, &error);
	if (!snapshot)
		throw std::runtime_error("Cannot read saved training setup " + path.string() + ": " + error);

	return snapshot;
}

AgentSetupSnapshot RocketForge::ResolveSavedAgentSetup(const std::optional<TrainingSetupSnapshot>& saved, AgentSetupSnapshot current)
{
	if (saved && saved->agentSetup)
		return *saved->agentSetup;

	// A model saved without an agent setup predates behaviour versions.
	current.behaviorVersion = RocketForge::FIRST_BEHAVIOR_VERSION;
	current.trainingEngineVersion = 0;
	current.ballPredictionEngineVersion = 0;
	ResolveAgentSimulation(current, saved ? saved->engineVersion : 0);
	return current;
}

AgentSetupSnapshot RocketForge::ResolvePlayingAgentSetup(const std::optional<TrainingSetupSnapshot>& saved, AgentSetupSnapshot current) {
	AgentSetupSnapshot setup = ResolveSavedAgentSetup(saved, std::move(current));

	if (saved) {
		for (const TrainingSetupParameter& parameter : saved->hyperparameters)
			ApplyTrainedTiming(setup, parameter.group, parameter.name, parameter.value);
	}

	return setup;
}

TrainingSetupSnapshot RocketForgeTraining::CaptureTrainingSetupSnapshot(const TrainingStage* stage)
{
	return RocketForge::MakeTrainingSetupSnapshot(stage);
}
