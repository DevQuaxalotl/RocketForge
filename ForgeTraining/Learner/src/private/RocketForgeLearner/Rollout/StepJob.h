#pragma once

#include <RocketForgeLearner/Opponents/OpponentSlots.h>
#include "RolloutAddOns.h"

#include <atomic>
#include <deque>
#include <future>
#include <optional>

namespace RocketForge {
	struct BatchedWelfordStat;
}

namespace RocketForge {
	class GoalReplay;
	class StepDevice;
	struct GroupOpponentInputs;
	struct GroupStaticInputs;

	/** Collects a rollout's steps into the grid, staggering the two arena groups when it can and stepping them together otherwise. */
	class StepJob {
	public:
		/** Allocates the staging buffers on the learner's policy device; throws for a device rollouts can't run on. */
		StepJob(RocketForge::Learner& learner, OpponentSlots& opponents);

		/** Defined where the step device is a complete type. */
		~StepJob();

		/**
		 * Steps every arena StepsPerColumn times and returns one row per player per step.
		 * Episodes still running at the end are cut with a bootstrap obs and continue in the next call.
		 */
		CollectedRollout Collect(RocketForge::Report& report);

		const RolloutAddOns& AddOns() const { return _addOns; }

	private:
		struct PersistentPolicyInputBucket {
			torch::Tensor states;
			torch::Tensor actionMasks;
		};

		/** An ended arena's end-of-step state, which the step hooks see after its worker reset the arena early. */
		struct EndState {
			int arena;
			RLGC::GameState state, prevState;
			uint8_t terminal;
			RLGC::StateSetterType setterType;

			/** The ended episode's EnvState::trainedPlayers, for this arena's players. */
			std::vector<uint8_t> trainedPlayers;
		};

		void ResetEndedArenas();

		/** Resets the arenas of the group that ended with the previous rollout, before either group's physics starts. */
		void ResetEndedGroupArenas(const ArenaStepGroup& group);

		/** Discards rows of an episode a reset interrupted and resets the arena's opponents; true when the layout needs rebuilding. */
		bool FinishArenaReset(int arena);

		/** Starts the arena's next opponent assignment; true when the layout needs rebuilding. */
		bool ResetArenaOpponents(int arena);

		/** True when the arena's current episode has a focus car or a per-tick parser, which the inference layout records. */
		bool ShapesLayout(int arena) const;

		/** Marks the rows of an episode that a reset before step interrupted as not training. Safe on workers for different arenas. */
		void DiscardInterruptedEpisode(int arena, int64_t step);

		/** Adds a sample of the experience players' rows of observations to the observation stats. */
		void SampleObsStats(const float* observations);

		template <typename AppendFn>
		void ForEachPlayer(int firstPlayer, int endPlayer, bool parallel, AppendFn&& fn);

		struct StepPolicy {
			torch::Tensor states, masks, logProbs, entropies;
			torch::Tensor opponentActions;
			torch::Tensor cpuActions, cpuLogProbs, cpuEntropies;
		};

		struct StepTimings;

		/** Collects steps [firstStep, StepsPerColumn) one whole step at a time. */
		void CollectInLockstep(int64_t firstStep, RLGC::IList& actions, StepTimings& timing, RocketForge::Report& report);

		/**
		 * True when the two arena groups can run a step apart.
		 * That needs CUDA graphs and, with opponents, each group inferring its own; see _groupOpponents.
		 */
		bool StaggersGroups() const;

		/**
		 * Collects with each group's next inference overlapping the other group's physics, and returns the steps collected.
		 * It ends early only when a group's step graph can't be prepared, and CollectInLockstep collects the rest.
		 */
		int64_t CollectStaggered(RLGC::IList& actions, StepTimings& timing, RocketForge::Report& report);

		/**
		 * Steps the trail group in lockstep after the lead group was released for step without worker resets, then finishes the step.
		 * Returns the next step, whose resets cover both groups.
		 */
		int64_t FinishTrailInLockstep(
			int64_t step,
			const ArenaStepGroup& lead,
			const ArenaStepGroup& trail,
			const RLGC::EnvSet::PendingStep& leadStep,
			RLGC::IList& actions,
			StepTimings& timing,
			RocketForge::Report& report
		);

		/** What an arena's worker needs to finish its staggered step. */
		struct ArenaStepFinish {
			const RLGC::IList* actions;
			int64_t step, stepsTaken;

			/** False on the rollout's last step, whose ended arenas the next rollout resets. */
			bool resets;
			bool keepEndStates;
		};

		/**
		 * Runs on the arena's worker after its physics: records its goal, writes its rows and closes its ended reach segments.
		 * When finish.resets is set it also resets the arena if its episode ended, then checks and stages its next observations.
		 */
		void FinishArenaStep(int arena, const ArenaStepFinish& finish);

		/**
		 * After the group's workers finish, takes their reach seeds in player order.
		 * When workersReset is set, also resets the opponents of the arenas they reset and keeps their end states for the hooks.
		 * Returns true when the inference layout needs rebuilding, which waits until no worker reads it.
		 */
		bool CompleteGroupStep(const ArenaStepGroup& group, bool workersReset);

		/** Readies group index's whole-step graph; false when it can't run, before anything is queued. */
		bool PrepareGroupGraph(size_t index, const ArenaStepGroup& group, int64_t step);

		/**
		 * Writes which recent version controls each of the group's opponent rows into the group's pinned buffer, and returns its inputs.
		 * Null without group inference, when this group has no controlled opponent rows.
		 * The caller must have waited for the group's previous step, which reads the same buffer.
		 */
		GroupOpponentInputs* GroupOpponents(size_t index, const ArenaStepGroup& group);

		/**
		 * Writes which static version decides each of the group's opponent rows this step, and those rows' inputs,
		 * into the group's pinned buffers, once per group step, and returns its inputs.
		 * Null without group inference or a static version in this group.
		 * The caller must have waited for the group's previous step, which reads the same buffers.
		 */
		GroupStaticInputs* GroupStatic(size_t index, const ArenaStepGroup& group);

		/** Accounts for the group's staged static rows once their actions are committed, so the next step stages its own. */
		void CountGroupStatic(size_t index);

		/** Accounts for the most recently prepared opponent rows once their actions are committed. */
		void CountGroupOpponentRows(size_t index);

		/** Queues group index's prepared whole-step graph. */
		void ReplayGroup(size_t index, StepTimings& timing);

		/** Holds back the group's late static actions and keeps static opponents between decisions on their last action. */
		void ApplyStaticTiming(const ArenaStepGroup& group, IList& actions);

		/** Records reach goals for one arena's players before it steps; empty without reachability. */
		std::function<void(int)> GoalObserver();

		/** Records the group's goals and writes its rows for step. */
		void FinishGroupStep(const ArenaStepGroup& group, int64_t step, const RLGC::IList& actions);

		/**
		 * Records the arena's goal, and shows goal replay the finished step before any reset.
		 * Safe on workers for different arenas.
		 */
		void RecordArenaStep(int arena);

		/**
		 * Runs the work that needs every arena idle after a step:
		 * goal replay's commit, then the step callback and reward metric sampling, which read every arena's end-of-step state.
		 */
		void RunStepHooks(RocketForge::Report& report);

		/** Stops collection with an error naming the first non-finite observation of the players. */
		void CheckObservations(int firstPlayer, int endPlayer) const;

		/**
		 * Steps on CUDA with one graph replay per arena group, starting each group's physics as soon as its replay is queued.
		 * Each replay also infers the group's opponents; stages with static opponents need ordinary collection.
		 * The delay ticks run during inference, and each group applies its actions once they arrive.
		 * Returns false, before any arena moves, when the step needs ordinary collection.
		 */
		bool TryStepGroupsDuringInference(int64_t step, RLGC::IList& actions, StepTimings& timing);

		void AdvanceArenas(int64_t step, RLGC::IList& actions, RLGC::IList& earlyActions, RLGC::IList& applyTicks, StepTimings& timing);

		void StageObservations(int firstPlayer, int endPlayer);

		/**
		 * Records each player's reach goals on a pool worker and returns its completion, or nothing without reachability.
		 * Physics changes the states it reads, so callers wait for it before any arena steps.
		 */
		std::future<void> StartGoalRecording();

		StepPolicy PreparePolicy(int64_t step);
		torch::Tensor InferGroup(size_t index, const ArenaStepGroup& group, StepPolicy& policy);

		/** Applies the group's static timing to actions, earlyActions and applyTicks, then starts its physics with them. */
		void StartPhysics(
			const ArenaStepGroup& group,
			RLGC::IList& actions,
			RLGC::IList& earlyActions,
			RLGC::IList& applyTicks,
			const RLGC::EnvSet::StepInputs& inputs
		);

		void SampleRewardMetrics(RocketForge::Report& report) const;
		void AppendStep(const RLGC::IList& actions);
		void AppendRows(const RLGC::IList& actions, int firstPlayer, int endPlayer, bool parallel);

		/** Writes one player's row for step. Safe on workers for different players. */
		void AppendPlayerRow(int player, const RLGC::IList& actions, int64_t step, int64_t stepsTaken);

		/** Closes the reach segments of the players whose episode ended this step. */
		void FinishSegments(int firstPlayer, int endPlayer);

		/** Stores the player's current obs as the bootstrap of the trajectory's last row. */
		void AppendBootstrapObs(RolloutTrajectory& trajectory, int playerIdx) const;

		/** Ends every column whose episode goes on with a cut, and stages the columns' cut observations in player order. */
		void CutColumns();

		/** Writes the rollout's inference, row and env timing metrics. */
		void ReportCollection(const StepTimings& timing, int64_t staggeredSteps, RocketForge::Report& report);

		RocketForge::Learner& _learner;
		const LearnerConfig& _config;
		RLGC::EnvSet& _envSet;
		RocketForge::PPOLearner& _ppo;
		OpponentSlots& _opponents;
		RocketForge::BatchedWelfordStat* _obsStat;
		int _numPlayers, _obsSize, _numActions;
		std::vector<std::optional<RocketSim::Team>> _concedingTeams;

		/** Each player's cut observations and open reach segment, staged until the next cut. */
		std::vector<RolloutTrajectory> _trajectories;

		/** Each player's row in its column where its current episode began. */
		std::vector<size_t> _episodeStartRow;

		// NOTE: The staging tensors live for the whole run so exact CUDA graphs can capture their device addresses.
		torch::Tensor _hostStates, _hostActionMasks;
		std::unique_ptr<StepDevice> _device;
		std::map<int64_t, PersistentPolicyInputBucket> _learnerInputBuckets;

		/**
		 * On CUDA, each arena group infers its own recent and static opponents in its step, after its learners.
		 * Lockstep and staggered collection then draw the same random numbers in the same order.
		 * Static versions with too many actions to sample rule it out.
		 */
		bool _groupOpponents = false;

		/** Each group's opponent rows and packed staging buffers, made on first use; their addresses are captured. */
		struct GroupOpponentBuffers {
			torch::Tensor rows, hostPackedRowsStorage, packedRowsStorage, hostPackedPos, packedPos;

			/** The same rows on the host, and the recent slot that controls each this step. */
			std::vector<int64_t> hostRows, recentOwners;

			int64_t maxControlledRows = 0;
			int64_t controlledRows = 0;
			uint32_t lastRecentSlots = 0;
			int64_t lastRowsPerSlot = 0;
			std::unique_ptr<GroupOpponentInputs> inputs;

			/** Static owners, then every static version's rows, in version order. */
			torch::Tensor hostStaticOwners, staticOwners;
			std::vector<torch::Tensor> hostStaticObs, hostStaticMasks, staticObs, staticMasks;
			const void* staticVersions = nullptr;

			/**
			 * The static versions this group has played, which keep their graph slots until they leave the cohort.
			 * Arenas switching between them then never recapture the graph.
			 */
			uint32_t staticSlots = 0;

			int64_t staticControlledRows = 0;
			bool staticStaged = false;
			std::unique_ptr<GroupStaticInputs> statics;
		};

		/** The group's opponent rows, which recent and static opponents share. */
		GroupOpponentBuffers& OpponentBuffers(size_t index, const ArenaStepGroup& group);

		/** A deque, since each group's inputs refer to its buffers, which must stay put when a later group's are added. */
		std::deque<GroupOpponentBuffers> _groupOpponentBuffers;

		/** Set when a staggered step reset an arena whose opponent may have changed; the layout is rebuilt once no worker reads it. */
		bool _opponentsReassigned = false;

		RolloutGrid _grid;
		int64_t _stepsPerColumn = 0;
		uint64_t _actualRows = 0, _evaluatedRows = 0;

		// Arena workers count these during staggered steps.
		std::atomic<uint64_t> _unexpectedOwnershipChanges = 0;

		std::vector<uint8_t> _terminalsBeforeReset;
		std::vector<EndState> _endStates;

		// Written by each arena's worker during staggered steps and read on the main thread once its group finishes.
		std::vector<uint8_t> _stepTerminals;

		/** Whether each arena's current episode shapes the layout, so a reset that ends it rebuilds the layout too. */
		std::vector<uint8_t> _arenaShapesLayout;

		/**
		 * Each player's native-action tick for its group's current step, or -1, and the actions due inside the delay;
		 * see EnvSet::StepInputs. Each group writes only its own players' entries.
		 */
		IList _staticTicks, _earlyActions;

		std::vector<std::optional<EndState>> _arenaEndStates;
		std::vector<uint8_t> _seedPending;

		const bool _recordRowKeys;
		int64_t _stepsTaken = 0;
		RolloutAddOns _addOns;

		/** Null unless the stage turns goal replay on. */
		std::unique_ptr<GoalReplay> _goalReplay;
	};
}
