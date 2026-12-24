#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketSim/Includes.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <RLGymCPP/Rewards/Reward.h>
#include <RLGymCPP/StateSetters/StateSetter.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace RocketForge {

	/** Start-state family to sample for policy match episodes. */
	enum class PolicyMatchStartType {
		Kickoff,
		RandomState
	};

	/** Saved car state within a reusable policy-match start snapshot. */
	struct PolicyMatchCarSnapshot {
		RocketSim::Team team = RocketSim::Team::BLUE;
		RocketSim::CarState state = {};
	};

	/** Saved arena state used to reset reusable slots without rebuilding arenas. */
	struct PolicyMatchSnapshot {
		RocketSim::BallState ball = {};
		std::vector<PolicyMatchCarSnapshot> cars;

		/** Dropshot games in a pair share the same immutable starting tiles. Other modes leave this empty. */
		std::shared_ptr<const RocketSim::DropshotTilesState> dropshotTiles;
	};

	/** Per-slot observation and action runtime for one compatible runtime group. */
	struct PolicyMatchRuntimeComponents {
		std::unique_ptr<RLGC::ObsBuilder> obsBuilder;
		std::unique_ptr<RLGC::ActionParser> actionParser;
	};

	/** One policy model plus the runtime objects required to produce actions for it. */
	struct PolicyMatchRuntime {
		const RocketForge::NetworkSet* models = nullptr;
		RocketSim::CarConfig carConfig = RocketSim::CAR_CONFIG_OCTANE;
		int obsSize = 0;
		int numActions = 0;
		bool usesActionMask = false;
		bool deterministic = true;

		/** Sample policy actions until the first car-ball contact in each episode. */
		bool stochasticKickoff = false;
		float kickoffTemperature = 0.70f;

		/** Optional run-local RNG, so evaluation does not consume the training RNG. */
		std::optional<at::Generator> actionGenerator;

		bool useCudaGraph = false;
		float policyTemperature = 1.0f;
		float minActionProbability = 0.0f;
		int tickSkip = 1;
		int actionDelay = 0;
		int runtimeGroup = 0;
		std::function<PolicyMatchRuntimeComponents()> makeRuntimeComponents;
	};

	/** Episode assigned to a reusable slot. userValues are opaque to the runner, which only passes them back in the callbacks. */
	struct PolicyMatchTask {
		int blueModel = -1;
		int orangeModel = -1;
		int blueArenaKey = -1;
		int orangeArenaKey = -1;
		int teamSize = 1;
		int resumeSteps = 0;
		PolicyMatchSnapshot snapshot = {};
		std::array<int, 4> userValues = { 0, 0, 0, 0 };
		uint64_t gameId = 0;
		uint64_t snapshotId = 0;
		int mirrorGameCount = 1;
	};

	/** Optional arena construction result for callers that attach GameState userInfo. */
	struct PolicyMatchArena {
		std::unique_ptr<RocketSim::Arena> arena;

		/** Becomes the arena's GameState::userInfo. Freeing it may call whoever created the arena, so they must outlive the match. */
		std::shared_ptr<void> userInfo;
		PolicyMatchRuntimeComponents runtimeComponents = {};
		int runtimeGroup = 0;

		/** Optional environment objects kept alive with the arena. */
		std::vector<std::unique_ptr<RLGC::Reward>> ownedRewards;
		std::vector<std::unique_ptr<RLGC::TerminalCondition>> ownedTerminalConditions;
		std::unique_ptr<RLGC::StateSetter> ownedStateSetter;
	};

	/** Per-step callback payload after physics and state updates complete. */
	struct PolicyMatchStep {
		const PolicyMatchTask& task;
		const RLGC::GameState& state;
		const RLGC::GameState& prevState;
		int steps = 0;
		float deltaSeconds = 0.0f;

		/** Slot-local storage index for parallel statistics. */
		int slotIndex = -1;
	};

	/** Episode completion callback payload. */
	struct PolicyMatchFinish {
		const PolicyMatchTask& task;
		const RLGC::GameState& state;
		int steps = 0;
		bool goalScored = false;
		RocketSim::Team scoringTeam = RocketSim::Team::BLUE;
		int winningModel = -1;
	};

	/** Timing buckets for the reusable slot runner. */
	struct PolicyMatchTiming {
		double physicsSeconds = 0.0;
		double obsMaskSeconds = 0.0;
		double gpuTransferSeconds = 0.0;
		double inferenceSeconds = 0.0;
		double actionParseSeconds = 0.0;
		double actionStepSeconds = 0.0;
		double finishSeconds = 0.0;
		double schedulerSeconds = 0.0;
		double slotAssignSeconds = 0.0;
		double slotArenaSetupSeconds = 0.0;
		double slotSideRuntimeSeconds = 0.0;
		double slotSnapshotSeconds = 0.0;
		double slotStateInitSeconds = 0.0;
		double slotBuilderResetSeconds = 0.0;
		double batchPrepSeconds = 0.0;
		int64_t cudaOomRecoveries = 0;
		bool cudaGraphsDisabledAfterOom = false;
		uint64_t cudaGraphEntries = 0;
		uint64_t cudaGraphCaptures = 0;
		uint64_t cudaGraphReplays = 0;
		uint64_t cudaGraphFallbacks = 0;
		uint64_t cudaGraphVariantLimitFallbacks = 0;
		uint64_t cudaGraphCaptureFailures = 0;
		int64_t slotArenaCreates = 0;
		int64_t slotArenaRebuilds = 0;
		int64_t slotArenaReuses = 0;
	};

	/** Lightweight live state for runner telemetry. */
	struct PolicyMatchRunnerStatus {
		int totalSlots = 0;
		int activeSlots = 0;
		int pendingTasks = 0;
		int64_t slotArenaCreates = 0;
		int64_t slotArenaRebuilds = 0;
		int64_t slotArenaReuses = 0;
		int64_t cudaOomRecoveries = 0;
		bool cudaGraphsDisabledAfterOom = false;
		uint64_t cudaGraphEntries = 0;
		uint64_t cudaGraphCaptures = 0;
		uint64_t cudaGraphReplays = 0;
		uint64_t cudaGraphFallbacks = 0;
		uint64_t cudaGraphVariantLimitFallbacks = 0;
		uint64_t cudaGraphCaptureFailures = 0;
		std::vector<std::pair<int, int>> activeSlotsByTeamSize;
	};

	/** Idle arena demand for an exact physical layout. */
	struct PolicyMatchArenaLayoutDemand {
		int teamSize = 1;
		int blueArenaKey = -1;
		int orangeArenaKey = -1;
		int idleSlots = 0;
	};

	/** Configuration and callbacks for running policy match episodes through reusable slots. */
	struct PolicyMatchRunnerParams {
		std::vector<PolicyMatchRuntime> runtimes;

		/** Required: the device inference runs on. The runners reject params without one. */
		std::optional<torch::Device> device;

		int numSlots = 1;

		/**
		 * RunPolicyMatchSlots steps every slot by these.
		 * The variable-timing runner uses each runtime's own tickSkip and actionDelay instead,
		 * and reads tickSkip here only to turn noGoalSteps into ticks.
		 */
		int tickSkip = 1;
		int actionDelay = 0;

		/**
		 * An episode without a goal ends after noGoalSteps steps.
		 * The variable-timing runner counts physics ticks instead: noGoalTicks when positive, otherwise noGoalSteps * tickSkip.
		 */
		int noGoalSteps = 1;
		int noGoalTicks = 0;

		std::function<PolicyMatchArena(const PolicyMatchTask& task)> makeArena;

		/** Appends tasks to pendingTasks; targetQueueSize is how many pending plus active tasks the runner wants, at most numSlots. */
		std::function<void(std::vector<PolicyMatchTask>& pendingTasks, int activeSlots, int targetQueueSize)> fillPendingTasks;

		/** Returns true once fillPendingTasks has no more tasks to add. It may turn false again when an unfinished episode ends. */
		std::function<bool()> isSchedulingComplete;
		std::function<bool()> isCancelled;
		std::function<void(const PolicyMatchStep& step)> onStep;

		/** Returning true stops the runner once the episodes finishing this step are reported, leaving other slots unfinished. */
		std::function<bool(const PolicyMatchFinish& finish)> onFinished;

		/**
		 * Returns true only after a physical arena layout has no remaining work.
		 * When provided, idle slots from terminal layouts may be rebuilt in batches.
		 */
		std::function<bool(int teamSize, int blueArenaKey, int orangeArenaKey)> isArenaLayoutComplete;
		std::function<void(const PolicyMatchRunnerStatus& status)> onStatus;

		/**
		 * Optionally schedules compatible work for idle, nonterminal layouts even
		 * when the normal global pending queue has reached its capacity target.
		 */
		std::function<void(
			std::vector<PolicyMatchTask>& pendingTasks,
			const std::vector<PolicyMatchArenaLayoutDemand>& demands)> fillPendingTasksForArenaLayouts;

		/** Each arena advances to its own decision boundary when enabled. */
		bool independentSlotTiming = false;

		/** Caps one variable-timing physics step; 0 leaves it uncapped. */
		int maxPhysicsStepTicks = 0;

		std::function<void(const PolicyMatchStep& step)> onStepParallel;

		/**
		 * RunPolicyMatchSlots infers all the runtimes in one CUDA graph per step when PolicyMatchGraph supports every one of them,
		 * which is much faster when many runtimes play a few cars each.
		 * It then starts every slot before the first step, since the graph is recorded again as the batches grow.
		 */
		bool useSharedCudaGraph = false;
	};

	/** What a runner returns: whether isCancelled stopped it, and where its time went. */
	struct PolicyMatchRunnerResult {
		bool cancelled = false;
		PolicyMatchTiming timing = {};
	};

	/** Builds the requested arena with teamSize cars per team. Throws if the engine lacks the required meshes. */
	std::unique_ptr<RocketSim::Arena> MakePolicyMatchArena(
		int teamSize,
		const RocketSim::CarConfig& blueCarConfig,
		const RocketSim::CarConfig& orangeCarConfig,
		RocketSim::EngineId engine,
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR
	);

	/** Captures the ball, cars and any Dropshot floor. Live car controls aren't part of it. */
	PolicyMatchSnapshot CapturePolicyMatchSnapshot(RocketSim::Arena* arena);

	/** Restores the starting state and clears controls. Rejects incompatible floors or team sizes. */
	void ApplyPolicyMatchSnapshot(RocketSim::Arena* arena, const PolicyMatchSnapshot& snapshot);

	/** Samples a start state from RocketSim's global random engine, which it advances. */
	PolicyMatchSnapshot SamplePolicyMatchStartState(
		PolicyMatchStartType startType,
		int teamSize,
		const RocketSim::CarConfig& carConfig,
		RocketSim::EngineId engine,
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR
	);

	/** Samples the start state that seed determines; RocketSim's global random engine is saved and restored around it. */
	PolicyMatchSnapshot SamplePolicyMatchStartState(
		PolicyMatchStartType startType,
		int teamSize,
		const RocketSim::CarConfig& carConfig,
		uint64_t seed,
		RocketSim::EngineId engine,
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR
	);

	/**
	 * Samples one start state per seed on the thread pool, since each sample builds and destroys an arena.
	 * Each is the state SamplePolicyMatchStartState gives that seed, whichever thread samples it.
	 */
	std::vector<PolicyMatchSnapshot> SamplePolicyMatchStartStates(
		PolicyMatchStartType startType,
		int teamSize,
		const RocketSim::CarConfig& carConfig,
		const std::vector<uint64_t>& seeds,
		RocketSim::EngineId engine,
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR
	);

	/**
	 * Runs episodes through the slots until scheduling completes or isCancelled returns true.
	 * Throws std::invalid_argument for invalid params.
	 */
	PolicyMatchRunnerResult RunPolicyMatchSlots(const PolicyMatchRunnerParams& params);

	/**
	 * Like RunPolicyMatchSlots, but each step advances to the next decision boundary, capped by maxPhysicsStepTicks.
	 * Slots share the smallest step unless independentSlotTiming is set.
	 */
	PolicyMatchRunnerResult RunPolicyMatchVariableTimingSlots(const PolicyMatchRunnerParams& params);
}
