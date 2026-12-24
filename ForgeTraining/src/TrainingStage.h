#pragma once

#include "TrainingStageTypes.h"
#include "Settings/ForgeSettings.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/StageSetupRecord.h"
#include "TrainingSetup/TrainingParameterOverride.h"
#include "Rewards/RewardSpec.h"
#include "Rewards/RewardCache.h"

#include <DebugSettings.h>

#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>

#include <RocketForgeInference/Agents/Agent.h>

#include <RLGymCPP/EnvSet/EnvSet.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace RocketForge
{
	/**
	 * One phase of an Agent's training curriculum: what it is rewarded for, which situations episodes start from,
	 * when episodes end, and the learner's hyperparameters.
	 * A bot's stages run in order from its stage queue, and usually share one base stage that declares every reward and setter,
	 * with each subclass changing only weights and settings.
	 * See Documentation/Features/TrainingStages.md.
	 */
	class TrainingStage
	{
	public:
		TrainingStage(std::unique_ptr<Agent> agent);

		/**
		 * Constructs a stage and refreshes its learner config from the finished stage properties.
		 * Every stage should be created through this (REGISTER_STAGE does), so constructors don't need to call UpdateConfigs.
		 */
		template<typename StageT, typename... Args>
		static std::unique_ptr<StageT> Create(std::unique_ptr<Agent> agent, Args&&... args)
		{
			std::unique_ptr<StageT> stage = std::make_unique<StageT>(std::move(agent), std::forward<Args>(args)...);
			// Called through the base: a subclass that redeclares UpdateConfigs as protected or private makes it inaccessible through StageT.
			static_cast<TrainingStage&>(*stage).UpdateConfigs();
			return stage;
		}

		// Stage definition: a stage overrides these, and the protected ones below.

		/** Returns conditions for ending each episode during this stage. */
		virtual std::vector<std::unique_ptr<RLGC::TerminalCondition>> GetTerminalConditions() const;

		/**
		 * Returns all weighted rewards to be trained with during this stage.
		 * The caller owns the returned Reward pointers and is responsible for deleting them.
		 */
		virtual std::vector<RLGC::WeightedReward> GetRewards() const;

		/**
		 * Returns all weighted rewards to be trained with for a specific max team size.
		 * The caller owns the returned Reward pointers and is responsible for deleting them.
		 */
		virtual std::vector<RLGC::WeightedReward> GetRewards(int maxTeamSize) const;

		/** Override to provide a per-arena reward cache, accessible via GameState::userInfo. */
		virtual std::unique_ptr<RewardCacheBase> CreateRewardCache() const {
			return std::make_unique<RewardCacheBase>();
		}

		/**
		 * Returns team sizes for both teams, randomly selected based on weights.
		 * A selectionValue in 0-1 replaces the random value for team size selection.
		 */
		virtual std::pair<int, int> ChooseTeamSize(const float selectionValue = -1) const;

		// Settings a stage fills in its constructor.

		/**
		 * Learner settings for this stage.
		 * Some fields are overwritten from stage and agent properties, by the constructor and UpdateConfigs.
		 */
		RocketForge::LearnerConfig learnerConfig;

		std::optional<RocketForgeTraining::TransferSettings> transfer;
		std::unique_ptr<Agent> agent;

		// Used by the framework to build and run the stage.

		/** Function used to create the environment for each learning process. */
		virtual RLGC::EnvCreateResult CreateEnvironment(const int index, const RLGC::EnvCreateConfig& config);

		/**
		 * Frees the reward cache CreateEnvironment handed out as EnvCreateResult::userInfo.
		 * For envs that are discarded before the stage.
		 */
		void ReleaseRewardCache(const void* userInfo);

		/** Returns rewards with any configured reward-weight overrides applied. */
		std::vector<RLGC::WeightedReward> GetConfiguredRewards() const;

		/** Returns team-size-specific rewards with any configured reward-weight overrides applied. */
		std::vector<RLGC::WeightedReward> GetConfiguredRewards(int maxTeamSize) const;

		/** Whether any reward has a weight, after overrides, in any team size the stage trains. */
		bool HasAnyReward() const;

		/** Every reward that any team size up to the agent's largest uses, once each, with its weight for the first of those sizes. */
		std::vector<std::pair<std::string, float>> ListRewardWeights() const;

		/**
		 * Settings that shape training but aren't in the learner config: per-team-size reward weights, reward settings, state setters,
		 * end conditions and a few options, by group and name.
		 */
		StageSetupRecord RecordSetup() const;

		/** Returns state setter that defines initial game setup during this stage. */
		std::unique_ptr<RLGC::StateSetter> GetStateSetter(const bool filter = true) const;

		/** Returns state setter for a specific arena matchup, mixing every setter. */
		std::unique_ptr<RLGC::StateSetter> GetStateSetter(int blueSize, int orangeSize, const bool filter = true) const;

		/**
		 * Returns the state setter for an arena with a scenario role: every setter for FULL_MIX,
		 * else only the focus setters or only the others. A forced debug setter wins over the role.
		 */
		std::unique_ptr<RLGC::StateSetter> GetScenarioStateSetter(int blueSize, int orangeSize, ScenarioRole role) const;

		/** Returns a CombinedState of only this stage's normal-gameplay (Kickoff/Random) setters. */
		std::unique_ptr<RLGC::StateSetter> GetNormalGameplayStateSetter(int blueSize, int orangeSize) const;

		/**
		 * Splits each team-size matchup's arenas into focus and normal arenas by the focus setters' share of the setter weight,
		 * rounded to whole arenas (RLGC::RoundArenaCount) and spread evenly over the matchup's arena indices.
		 */
		FocusArenaPlan PlanFocusArenas(const RLGC::EnvCreateConfig& config) const;

		/**
		 * The matchup's adaptive rewards that can never adapt, because none of its state setters counts as normal gameplay.
		 * Empty for an uneven matchup, whose adaptive weights follow an even one's.
		 */
		std::vector<std::string> AdaptiveRewardsWithoutSamples(int teamSizeA, int teamSizeB) const;

		/** The scenario role of arena index in an env built with config; FULL_MIX unless config.splitFocusArenas. */
		ScenarioRole ScenarioRoleFor(int index, const RLGC::EnvCreateConfig& config, int teamSizeA, int teamSizeB) const;

		/** Returns active state setters available to the debug render force-setter dropdown. */
		std::vector<DebugStateSetterOption> GetDebugStateSetterOptions() const;

		/**
		 * Sets the active debug settings (non-owning); pass nullptr to disable.
		 * The pointed-to DebugSettings must outlive this stage.
		 */
		void SetDebugSettings(const ForgeDebug::DebugSettings* settings);

		/** Stores named overrides that should be applied after stage defaults are built. */
		void SetParameterOverrides(const std::vector<RocketForgeTraining::StageParameterOverride>& overrides);

		const std::vector<RocketForgeTraining::StageParameterOverride>& GetParameterOverrides() const { return _parameterOverrides; }

		/**
		 * Stores this machine's and launch's execution overrides and applies them over the current config.
		 * ApplyParameterOverrides() applies them again after the queue entry's overrides.
		 * One that doesn't apply to this stage, such as a setting of an add-on the stage has off, is skipped with a log line.
		 * fitGamesToStage: see GlobalSettings::fitGamesToStages.
		 * Throws OverrideTargetError for an override that isn't an execution setting or has an invalid value.
		 */
		void SetExecutionOverrides(
			const std::vector<RocketForgeTraining::StageParameterOverride>& overrides,
			const bool fitGamesToStage = false
		);

		/** Says why the stage trains fewer games than the machine's Games, for the log; empty when it doesn't. */
		std::string DescribeFittedGames() const;

		/** Reapplies hyperparameter and execution overrides after config refreshes such as ApplySegmentId(). */
		void ApplyParameterOverrides();

		/**
		 * Switches this stage's agent to (targetMode, targetMaxTeamSize),
		 * invokes Agent::ConfigureForMode and TrainingStage::ConfigureForMode,
		 * refreshes learnerConfig from the agent, and recalculates team-size weights.
		 */
		void ApplyModeProfile(RocketSim::GameMode targetMode, int targetMaxTeamSize);

		/**
		 * Marks whether this stage's agent was restored from a saved segment snapshot
		 * and should not be rewritten by Agent::ConfigureForMode.
		 */
		void SetPreserveRestoredAgentSetup(bool preserve) { _preserveRestoredAgentSetup = preserve; }

		/** Every hyperparameter a StageParameterOverride can replace, in one table shared by validation and application. */
		static const std::vector<HyperparameterOverrideSpec>& HyperparameterOverrides();

		/** Applies an already allocated segment label and refreshes derived config paths. */
		void ApplySegmentId(const std::string& segmentId, const std::string& notes = {});

		/** Returns the path to the most recent checkpoint folder. */
		virtual std::filesystem::path GetMostRecentCheckpoint() const;

		std::string GetStageName() const { return stageName; }
		std::string GetRunName() const { return runName; }
		int GetTimestepsPerIteration() const { return timestepsPerIteration; }

		const RocketForge::ScheduledFloat& GetLearningRate() const { return learningRate; }
		const std::vector<WeightedTeamSize>& GetWeightedTeamSizes() const { return weightedTeamSizes; }

		/** Creates the environment for each training thread. */
		RLGC::EnvCreateFn environmentCreateFunc;

		/** This stage's own metrics, called after each step once RocketForge's are in the report; unset adds none. */
		StepCallbackFn stepCallbackFunc;

		/** What the learner calls after each step: RocketForge's gameplay metrics, then stepCallbackFunc when it is set. */
		StepCallbackFn MakeStepCallback() const;

	protected:
		// Stage definition: a stage overrides these.

		/** Returns reward specs for this stage, allowing weights to vary by team size without duplicating reward lists. */
		virtual std::vector<RewardSpec> GetRewardSpecs() const;

		/** Returns array of state setters for this stage along with their weight. Used by GetStateSetter to make a CombinedState. */
		virtual std::vector<WeightedStateSetter> GetStateSetters() const;

		/**
		 * Copies stage and agent properties into learnerConfig:
		 * stageName, runName, timestepsPerIteration, learningRate, and the agent's game mode and engines.
		 * A batch size or a policy or critic learning rate that the stage's constructor set in learnerConfig is used instead.
		 * It also prepares weightedTeamSizes for team-size selection.
		 * Create() runs it once construction finishes; override it to derive further config from stage properties.
		 */
		virtual void UpdateConfigs();

		/**
		 * Builds the state setter for a matchup and scenario role; every arena, the debug render and reward analysis get theirs here.
		 * Override it to change how a stage's setters are combined; the role says which of GetStateSetters()' setters the arena may use.
		 */
		virtual std::unique_ptr<RLGC::StateSetter> BuildStateSetter(int blueSize, int orangeSize, bool filter, ScenarioRole role) const;

		/** Returns whether a state setter is allowed for the selected team sizes. */
		virtual bool ShouldUseStateSetter(const WeightedStateSetter& setter, int blueSize, int orangeSize) const;

		/**
		 * Opt-in hook called after ApplyModeProfile or mode/team-size overrides update the agent's mode or team sizes.
		 * Override to adjust rewards, state setters, or learner settings for the active mode/team-size profile.
		 * The default does nothing.
		 */
		virtual void ConfigureForMode(
			RocketSim::GameMode /*targetMode*/,
			int /*targetMaxTeamSize*/,
			const std::vector<WeightedTeamSize>& /*targetTeamSizes*/
		) {}

		// Properties a stage sets in its constructor.

		/** Name of the stage. Used for wandb group name and checkpoint saving. */
		std::string stageName = "unnamed-runs";

		/** Name of the run. Allows for differentiating versions of a stage. Used for wandb run name and checkpoint saving. */
		std::string runName = "rocketforge-run";

		/** Sets learnerConfig.rollout.timestepsPerIteration, and rollout.batchSize unless the stage sets that itself. */
		int timestepsPerIteration = 50'000;

		/**
		 * Sets learnerConfig.training.policy.learningRate and training.critic.learningRate, unless the stage sets them itself.
		 * A constant, or a schedule such as RocketForge::ScheduledFloat::Ramp.
		 */
		RocketForge::ScheduledFloat learningRate = 1.5e-4f;

		/** Team sizes along with the weight used to pick them. Normalized by each matchup's max team size. */
		std::vector<WeightedTeamSize> weightedTeamSizes = {{1, 1.f}};

		/** When true, kickoff state setters are removed from uneven team-size matchups. */
		bool disableKickoffsForUnfairMatchups = false;

		/** Cached value of tick skip agent uses for training. */
		int agentTickSkip = 8;

		// Helpers for stages.

		/** The configured rewards that have a weight. The caller owns them. */
		std::vector<RLGC::WeightedReward> GetFilteredRewards(int maxTeamSize = 1) const;

		/**
		 * Appends a child stage's new rewards to its parent's.
		 * Takes over both lists' rewards, and deletes the base rewards with a weight of 0, which the result leaves out.
		 * A new reward therefore can't wrap one of those.
		 */
		std::vector<RLGC::WeightedReward> CombineRewards(
			const std::vector<RLGC::WeightedReward>& baseRewards,
			const std::vector<RLGC::WeightedReward>& newRewards
		) const;

		/**
		 * Helper function for child stages to append new reward specs to parent reward specs.
		 * Removes specs with only zero weights, unless no spec has a weight.
		 */
		std::vector<RewardSpec> CombineRewardSpecs(
			const std::vector<RewardSpec>& baseRewards,
			const std::vector<RewardSpec>& newRewards
		) const;

		/** Helper function for child stages to append new state setters to parent setters. */
		std::vector<WeightedStateSetter> CombineStateSetters(
			const std::vector<WeightedStateSetter>& baseSetters,
			const std::vector<WeightedStateSetter>& newSetters
		) const;

		// Internal.

		/** Normalizes WeightedTeamSizes values to be used when picking a team size. */
		void CalculateTeamSizeWeights();

		/** Resolves reward specs into runtime WeightedReward instances for a specific max team size. */
		std::vector<RLGC::WeightedReward> ResolveRewardSpecs(const std::vector<RewardSpec>& rewardSpecs, int maxTeamSize) const;

		/**
		 * Applies any named reward-weight overrides to an already-created reward list.
		 * Returns the names that aren't in the list, which another team size's list may have.
		 */
		std::vector<std::string> ApplyRewardWeightOverrides(std::vector<RLGC::WeightedReward>& rewards) const;

	private:
		/** Total of all normalized team size weights added together. */
		float _totalTeamWeight = 0.f;

		/** Running total of the normalized team size weights, parallel to weightedTeamSizes. */
		std::vector<float> _cumulativeTeamWeights;

		/** The team sizes CreateEnvironment gives arena index; random only for a one-arena env. */
		std::pair<int, int> TeamSizesForArena(int index, const RLGC::EnvCreateConfig& config) const;

		/** The focus setters' share of the setter weight allowed for a matchup. */
		double FocusShare(int teamSizeA, int teamSizeB) const;

		/** Drops the cached focus plans, which a change to the setters or their weights makes stale. */
		void ForgetFocusArenaPlans();

		/** Protects _focusArenaPlans, which arena creation reads from several threads at once. */
		mutable std::mutex _focusArenaPlanMutex;

		/** Each multi-arena env's plan, by arena count and team-size override, built and logged once. */
		mutable std::map<std::pair<int, int>, FocusArenaPlan> _focusArenaPlans;

		/** Protects _rewardCaches, which arena creation fills from several threads at once. */
		mutable std::mutex _rewardCacheMutex;

		/** Owns every per-arena reward cache until ReleaseRewardCache or the stage's destruction. */
		mutable std::vector<std::unique_ptr<RewardCacheBase>> _rewardCaches;

		/** In learnerConfig after the base constructor: the stage hasn't set these, so UpdateConfigs fills them in. */
		static constexpr int64_t UNSET_BATCH_SIZE = 0;
		static constexpr float UNSET_LEARNING_RATE = std::numeric_limits<float>::quiet_NaN();

		/** The batch size and learning rates that the stage set in learnerConfig itself. */
		struct OwnConfig {
			std::optional<int64_t> batchSize;
			std::optional<RocketForge::ScheduledFloat> policyLearningRate;
			std::optional<RocketForge::ScheduledFloat> criticLearningRate;
		};

		/** Unset until ReadOwnConfig, which runs before anything but the stage's constructor writes these fields. */
		std::optional<OwnConfig> _ownConfig;

		/** On its first call, records what the stage set and fills in the rest; later calls do nothing. */
		void ReadOwnConfig();

		/** Resets the fields of OwnConfig to the stage's own values, or to timestepsPerIteration and learningRate. */
		void CopyOwnConfig();

		/** Param Testing overrides persisted on the queue entry and applied before launch. */
		std::vector<RocketForgeTraining::StageParameterOverride> _parameterOverrides;

		/** Machine and launch overrides of execution settings, applied after _parameterOverrides. */
		std::vector<RocketForgeTraining::StageParameterOverride> _executionOverrides;

		/** Whether _executionOverrides' Games gives way to the queue entry's and to what the stage can use. */
		bool _fitGamesToStage = false;

		/** The microBatchSize that _executionOverrides wrote; meaningful while rollout.stageMicroBatchSize is set. */
		int64_t _machineMicroBatchSize = 0;

		/** The stage's own numGames while a fitted one replaces it; the next two are meaningful only then. */
		std::optional<int> _stageGames;

		/** The machine's Games, and the value it was lowered to for this stage. */
		int _machineGames = 0;
		int _fittedGames = 0;

		/**
		 * Applies _executionOverrides, skipping with a log line any that this stage can't take.
		 * Execution settings never touch the PPO heads, so this needs no head validation of its own.
		 */
		void ApplyExecutionOverrides();

		/** Sets the machine's Games, lowered to what the stage can use; keeps a queue entry's own Games. */
		void ApplyFittedGames(const RocketForgeTraining::StageParameterOverride& override);

		/**
		 * Undoes the machine's microBatchSize and fitted games, so overrides applied next start from the stage's.
		 * Keeps values written since.
		 */
		void RestoreStageExecutionValues();

		/** The larger team of each matchup the stage trains, ascending; rewards are looked up by it. */
		std::set<int> TrainedMaxTeamSizes() const;

		/** Copies agent-owned network, timing, mode, and simulator settings into learnerConfig. */
		void SyncAgentToLearnerConfig();

		/** True when the agent was restored from a saved segment snapshot and Agent::ConfigureForMode must not alter it. */
		bool _preserveRestoredAgentSetup = false;

		struct AppliedModeProfile {
			RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;
			int maxTeamSize = 0;
			std::vector<WeightedTeamSize> teamSizes;
		};

		/** Last profile passed to ConfigureForMode hooks so repeated ApplyParameterOverrides calls stay idempotent. */
		std::optional<AppliedModeProfile> _appliedModeProfile;

		const ForgeDebug::DebugSettings* _debugSettings = nullptr;
	};
}
