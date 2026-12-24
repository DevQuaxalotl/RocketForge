#pragma once

#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include "RewardComparison.h"
#include "StageSetupRecord.h"
#include "TrainingParameterOverride.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace RLGC
{
	/** Non-intrusive serialization for RLGC types; lives here (not in RLGym) so the game-env library stays JSON-free. */
	void SerializeFields(RocketForge::JsonArchive& ar, RewardValueRange& range);
}

namespace RocketForge
{
	class TrainingStage;

	/** Enum<->string table for RewardTableEntry::category, matching the on-disk "event"/"continuous" strings. */
	extern const RocketForge::EnumNames<RLGC::RewardCategory> REWARD_CATEGORY_NAMES;

	/** Single serialized training parameter shown in the setup viewer. */
	struct TrainingSetupParameter
	{
		std::string group;
		std::string name;
		std::string value;

		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** One saved-vs-current training setup change. */
	struct TrainingSetupDiff
	{
		std::string field;
		std::string savedValue;
		std::string currentValue;
	};

	/**
	 * Snapshot of the reward table and key hyperparameters for a saved version.
	 * It is stored next to version artifacts,
	 * so the GUI can explain what was trained without reconstructing the stage from code.
	 */
	struct TrainingSetupSnapshot
	{
		static constexpr const char* FILE_NAME = "training_setup.json";

		std::string agentName;
		std::string stageName;
		std::string versionId;
		std::string savedAt;

		/** Recorded training engine; zero preserves unknown legacy provenance. */
		int engineVersion = 0;
		std::string engineRevision;
		std::optional<AgentSetupSnapshot> agentSetup;
		std::vector<RewardTableEntry> rewards;
		std::vector<TrainingSetupParameter> hyperparameters;

		/**
		 * The queue entry's overrides, whose effect the fields above already include.
		 * They tell an edited queue entry from an edited stage, and are not part of the setup hash.
		 */
		std::vector<RocketForgeTraining::StageParameterOverride> parameterOverrides;

		/**
		 * What TrainingStage::RecordSetup reports; empty in segments saved before it existed.
		 * Not part of the setup hash, which must stay the same for those segments, so DiffStageSetups compares it.
		 */
		StageSetupRecord stageSetup;

		RewardComparisonTable BuildRewardTable() const;
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** Returns the value used by both segment hashing and setup comparison. */
	std::string TrainingSetupIdentityValue(const TrainingSetupParameter& parameter);

	/**
	 * Returns whether a serialized parameter contributes to setup identity.
	 * Execution settings never do, nor do settings that change only what a run saves and measures or how it warms up.
	 */
	bool TrainingSetupParameterAffectsIdentity(const TrainingSetupParameter& parameter);

	/**
	 * Returns whether a serialized parameter feeds the segment setup hash.
	 * That is every identity parameter, and a few that aren't, because existing segments were hashed with them.
	 */
	bool TrainingSetupParameterInSetupHash(const TrainingSetupParameter& parameter);

	/** The settings that changed, over the groups that both sides recorded. */
	std::vector<TrainingSetupDiff> DiffStageSetups(const StageSetupRecord& saved, const StageSetupRecord& current);

	/** Returns display-ready saved -> current training setup differences, DiffStageSetups' among them. */
	std::vector<TrainingSetupDiff> DiffTrainingSetupSnapshots(const TrainingSetupSnapshot& saved, const TrainingSetupSnapshot& current);

	/** The warm start settings that changed, which DiffTrainingSetupSnapshots leaves out. Skips those that saved doesn't record. */
	std::vector<TrainingSetupDiff> DiffWarmStartSettings(const TrainingSetupSnapshot& saved, const TrainingSetupSnapshot& current);

	/** Builds a setup snapshot from the current stage configuration. */
	TrainingSetupSnapshot MakeTrainingSetupSnapshot(const TrainingStage* stage, const std::string& versionId = {});

	/**
	 * Matches a PPO stage's HL-Gauss, reachability and goal-critic heads to a saved setup, then reapplies parameter overrides.
	 * Each head is dropped unless the setup had it on or an override turns it on.
	 * Returns the names of the heads the stage's code turned on that stay off.
	 */
	std::vector<std::string> RestorePpoHeadDefaults(TrainingStage& stage, const TrainingSetupSnapshot& saved);

	/** Reads a previously saved setup snapshot from disk. */
	std::optional<TrainingSetupSnapshot> LoadTrainingSetupSnapshot(const std::filesystem::path& path, std::string* error = nullptr);

	/** Returns nullopt only when `path` does not exist; throws when it exists but cannot be loaded. */
	std::optional<TrainingSetupSnapshot> LoadExistingTrainingSetupSnapshot(const std::filesystem::path& path);

	/**
	 * The agent setup a saved model runs with: the snapshot's recorded setup,
	 * or `current` at behaviour version 1 with its simulators resolved from the snapshot's engine (v2 when nothing is recorded).
	 */
	AgentSetupSnapshot ResolveSavedAgentSetup(const std::optional<TrainingSetupSnapshot>& saved, AgentSetupSnapshot current);

	/**
	 * The agent setup a saved model plays with: ResolveSavedAgentSetup at the tick skip and action delay it trained at.
	 * Continuing training uses ResolveSavedAgentSetup instead, since the stage applies its own timing overrides again.
	 */
	AgentSetupSnapshot ResolvePlayingAgentSetup(const std::optional<TrainingSetupSnapshot>& saved, AgentSetupSnapshot current);
}

namespace RocketForgeTraining {
	/** Captures the current reward table and training hyperparameters for inspection. */
	RocketForge::TrainingSetupSnapshot CaptureTrainingSetupSnapshot(const RocketForge::TrainingStage* stage);
}
