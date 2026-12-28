#pragma once

#include <RocketForgeLearner/Versions/PolicyVersionManager.h>
#include <RocketForgeLearner/Opponents/OpponentArenas.h>
#include <RocketForgeLearner/Opponents/RecentOpponentPfsp.h>
#include <RocketForgeLearner/Opponents/OpponentCohort.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>
#include <RLGymCPP/EnvSet/EnvSet.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace RocketForge {
	class Learner;
	class PPOLearner;
}

namespace RocketForge {
	struct LearnerConfig;

	/** A contiguous run of arenas whose physics starts as soon as its own actions are ready. */
	struct ArenaStepGroup {
		int firstArena, endArena;
		int firstPlayer, endPlayer;

		/** Offset in the full learner batch used by the CPU policy. */
		int64_t firstLearner;

		/** Global indices for mixed ownership. An undefined tensor means every player in this group uses the learner. */
		torch::Tensor learnerRows;
	};

	/** True on step 0 of a static policy's cadence, the only step that runs its inference. */
	inline bool ShouldInferStaticOpponentAction(int cadenceStep) {
		return cadenceStep == 0;
	}

	/** Advances and wraps one static policy's cadence relative to learner steps. */
	inline int AdvanceStaticOpponentCadence(int cadenceStep, int cadenceRatio) {
		const int safeCadenceRatio = std::max(cadenceRatio, 1);
		return cadenceStep + 1 >= safeCadenceRatio ? 0 : cadenceStep + 1;
	}

	/** Maps opponent policies onto player columns and preserves assignments across rollout cuts. */
	class OpponentSlots {
	public:
		OpponentSlots(RocketForge::Learner& learner, RocketForge::RecentOpponentPfsp* recentPfsp);

		/** Starts an iteration: refreshes the opponent pools, zeroes the metric counters, and rebuilds the inference layout. */
		void BeginIteration();

		/**
		 * Counts the arena's finished episode in the metrics and assigns its next opponent.
		 * The inference layout stays stale until RebuildInferenceLayout.
		 */
		void ResetArena(int arena);

		/**
		 * Regroups the players by the policy that infers them. Call after ResetArena.
		 * Fails when an active recent version was pruned or the ensemble slots overflow.
		 */
		void RebuildInferenceLayout();

		/** Hands the iteration's PFSP tallies to the PFSP state. Does nothing without PFSP. */
		void FinishPfspIteration(RocketForge::Report& report);

		/** Reports the iteration's opponent mix: steps per column and the recent and static opponents in play. */
		void ReportMetrics(RocketForge::Report& report, int stepsCollected) const;

		/** The recent versions that active episodes or the opponent stack still need, so the version manager must not prune them. */
		std::vector<RocketForge::PolicyVersionKey> ProtectedRecentVersions() const;

		int64_t StepsPerColumn() const { return _stepsPerColumn; }

		int ArenaForPlayer(int player) const { return _layout.playerArenaIndices[player]; }

		/** The learner's player rows on the device; undefined when every player is a learner, or when groups hold their own rows. */
		const torch::Tensor& LearnerRows() const { return _layout.deviceLearnerPlayerIndices; }

		const auto& Groups() const { return _groups; }

		/** True when recent or static opponents are configured; without them, every player is a learner and the groups never change. */
		bool UsesOpponentPolicies() const { return _recentPolicyEnsemble || _staticOpponentCohort; }

		/**
		 * True when each arena group can infer its own opponents.
		 * A group mask must cover every ensemble slot, including the draining version, and larger cohorts use whole-batch inference.
		 * Static versions need their own agent, at most 32 of them, and as many actions as the wide fused sampler takes.
		 */
		bool SupportsGroupOpponents() const;

		bool UsesStaticOpponents() const { return _staticOpponentCohort != nullptr; }

		/** The static versions group inference can play, in version order; empty without static opponents. */
		const std::vector<PolicyVersion>& StaticVersions() const;

		/** Each static version's pinned rows for WriteStaticRows, one row per OpponentArenaRows row. */
		struct StaticRowTargets {
			std::vector<float*> obs;
			std::vector<uint8_t*> masks;
		};

		/** What WriteStaticRows found in a group. */
		struct StaticRowCounts {
			/** One bit per version that plays any of the group's arenas, whether or not it decides this step. */
			uint32_t versions = 0;

			/** Rows static opponents play, whether or not their version decides a new action this step. */
			int64_t controlled = 0;
		};

		/**
		 * Writes, for each of OpponentArenaRows' rows, the static version that decides its action this step, or -1,
		 * and each deciding row's observations and action mask into its version's targets at the row's position.
		 * A static row between its version's native decisions gets -1, since ApplyStaticCadence keeps its held action.
		 * Call once per group step: it counts the rows whose decisions the cadence skips.
		 */
		StaticRowCounts WriteStaticRows(const ArenaStepGroup& group, int64_t* owners, const StaticRowTargets& targets);

		/**
		 * One bit per static version an arena can be playing: the cohort's selectable ones and the one still draining.
		 * Needs static opponents and group inference, whose versions fit the mask.
		 */
		uint32_t StaticVersionsInPlay() const;

		/** Counts a committed group step's static inference: one forward over rows rows for each version in versions. */
		void CountStaticInference(uint32_t versions, int64_t rows);

		/**
		 * Sets the ticks of the arenas' static opponents whose native action lands after the learner's this step,
		 * so their cars hold their previous action until then. Leaves the other players' entries alone.
		 * Call before ApplyStaticCadence advances the cadence.
		 */
		void ScheduleLateStaticActions(RLGC::IList& applyTicks, int firstArena, int endArena) const;

		RecentPolicyEnsemble* RecentEnsemble() const { return _recentPolicyEnsemble.get(); }

		/**
		 * The group-local rows of every player in the group's arenas that can face an opponent, in the order WriteRecentPacked fills.
		 * Those arenas are fixed when the opponent slots are created, so the rows never change.
		 */
		std::vector<int64_t> OpponentArenaRows(const ArenaStepGroup& group) const;

		/** Upper bound on the number of rows in group that recent opponents can control in a single step. */
		int64_t MaxRecentControlledRows(const ArenaStepGroup& group) const;

		/** Result of packing a group's active recent-opponent rows into a fixed-capacity [activeSlot, rowsPerSlot] table. */
		struct RecentPackedStep {
			uint32_t slots = 0;
			int64_t controlledRows = 0;
			int64_t rowsPerSlot = 0;
		};

		/**
		 * Packs each active slot's controlled rows into packedRows ([popcount(slots), rowsPerSlot], group-local indices).
		 * Writes each OpponentArenaRows entry's flat position in packedRows into packedPos, or -1 for a learner row.
		 * Unused tail entries in each slot's row slice are padded with the slot's first controlled row.
		 * Callers must size packedRows to at least slotCount * maxControlledRows and packedPos to OpponentArenaRows(group).size().
		 * Pass previousSlots and previousRowsPerSlot from this group's prior call (or 0) to keep capacity stable with hysteresis.
		 * Returns zeroed fields and leaves packedRows/packedPos untouched when no recent opponent controls any row in group.
		 */
		RecentPackedStep WriteRecentPacked(
			const ArenaStepGroup& group,
			int64_t maxControlledRows,
			uint32_t previousSlots,
			int64_t previousRowsPerSlot,
			int64_t* packedRows,
			int64_t* packedPos
		) const;

		/** Counts opponent rows and their padded forward work for a committed group step. */
		void CountRecentInferenceRows(uint64_t actual, uint64_t evaluated) {
			_counters.recentInferenceActualRows += actual;
			_counters.recentInferencePaddedRows += evaluated;
		}

		/**
		 * With group inference, each arena group infers its own recent opponents.
		 * The layout then skips the device index tensors that only whole-batch opponent inference reads, along with their uploads.
		 */
		void SetGroupInference(bool groupInference) { _groupInference = groupInference; }

		/**
		 * Runs callback, when set, just before an episode reset writes a version into the recent ensemble,
		 * which can allocate device memory and queue copies; pass an empty function to clear it.
		 */
		void SetBeforeEnsembleChange(std::function<void()> callback) { _beforeEnsembleChange = std::move(callback); }

		const auto* ParserOverrides() const { return _layout.hasIndependentOpponentRuntime ? &_layout.actionParsersByPlayer : nullptr; }

		const std::vector<int>& ExperiencePlayers() const { return _layout.experiencePlayers; }

		bool IsExperiencePlayer(int player) const { return _layout.experienceMask[player] != 0; }

		/** Counts this step's learner samples by opponent kind for the opponent-share and PFSP statistics. Call once per step. */
		void CountExperienceSamples();

		void Prepare(
			const torch::Tensor& states,
			const torch::Tensor& masks,
			torch::Tensor& actions,
			RLGC::IList& earlyActions,
			RLGC::IList& applyTicks
		);

		/**
		 * Overwrites static opponents' actions in [firstArena, endArena) so they hold their last action between native decisions.
		 * With group inference, a static opponent whose action lands inside the learner's delay takes it from actions
		 * when it decides, and on the step it applies, its tick and action go into applyTicks and earlyActions.
		 * Both lists must be non-null whenever such an opponent applies its action, and only its players' entries are written.
		 */
		void ApplyStaticCadence(
			RLGC::IList& actions,
			int firstArena,
			int endArena,
			RLGC::IList* earlyActions = nullptr,
			RLGC::IList* applyTicks = nullptr
		);

		/** True when the arena's static opponent applies an action inside the learner's delay this step. */
		bool AppliesEarlyThisStep(int arena) const;

		/** Returns the conceding team once per goal and reports the same event to opponent accounting. */
		std::optional<RocketSim::Team> RecordGoal(int arena);

		/** True while a recent or static version plays in the arena's current episode. */
		bool HasOpponent(int arena) const { return _assignments[arena].kind != ArenaOpponentKind::NONE; }

	private:
		enum class ArenaOpponentKind { NONE, RECENT, STATIC };

		struct ArenaOpponentAssignment {
			ArenaOpponentKind kind = ArenaOpponentKind::NONE;
			RocketSim::Team opponentTeam = RocketSim::Team::BLUE;
			RocketForge::PolicyVersionKey recentVersionKey = {};

			/** The ensemble slot holding recentVersionKey; it stays the version's slot while any arena plays it. */
			int recentSlot = -1;

			/** A recent opponent's matchup and its counters for this iteration; the counters are null without PFSP. */
			RocketForge::PfspTeamSizes teamSizes = {};
			RocketForge::PfspTally* pfspTally = nullptr;

			/** Whether this episode's goals count towards PFSP, and whether the arena's goal was already counted. */
			bool pfspGoalEligible = false;
			bool previousGoalScored = false;

			int staticVersionIndex = -1;
			int staticCadenceRatio = 1;
			int staticCadenceStep = 0;
			int staticActionApplyStep = 0;
			int staticActionApplyTick = 0;
			bool staticRequiresEarlyAction = false;
			bool staticAppliesLate = false;

			/** A static opponent's own obs builder and parser; null when it shares the learner's. */
			std::unique_ptr<RLGC::ObsBuilder> obsBuilder;
			std::unique_ptr<RLGC::ActionParser> actionParser;
		};

		/** The players that one static version controls this iteration. */
		struct OpponentInferenceGroup {
			RocketForge::PolicyVersion* version = nullptr;
			int staticVersionIndex = -1;
			std::vector<int> playerIndices;
			torch::Tensor devicePlayerIndices;
		};

		/** Which policy infers each player, rebuilt whenever an arena's opponent changes. */
		struct InferenceLayout {
			std::vector<int> learnerPlayerIndices;

			/** Only the focus car contributes experience in a focus scenario, even when its teammates use the learner policy. */
			std::vector<int> experiencePlayers;
			std::vector<uint8_t> experienceMask;

			std::vector<int> playerArenaIndices;
			torch::Tensor deviceLearnerPlayerIndices;
			std::vector<OpponentInferenceGroup> opponentGroups;

			/** Recent opponents' players by ensemble slot, padded to recentRowsPerSlot rows per slot for the batched ensemble. */
			std::vector<std::vector<int>> recentPlayerIndicesBySlot;
			torch::Tensor deviceRecentPaddedPlayerIndices;
			torch::Tensor deviceRecentValidFlatPositions;
			torch::Tensor deviceRecentPlayerIndices;
			int recentActiveSlotCount = 0;
			int recentRowsPerSlot = 0;
			int recentOpponentPlayerCount = 0;

			std::vector<RLGC::ActionParser*> actionParsersByPlayer;
			bool hasIndependentOpponentRuntime = false;
			bool hasEarlyStaticActionRuntime = false;
			bool hasLateStaticActionRuntime = false;
		};

		/** Static opponents' own obs and masks for one step, per inference group. */
		struct StaticOpponentInputs {
			std::vector<std::vector<float>> obs;
			std::vector<std::vector<uint8_t>> actionMasks;

			/** Players whose cadence asks for a new action this step. */
			std::vector<std::vector<int>> inferencePlayers;
		};

		struct StaticOpponentWinLoss {
			const RocketForge::PolicyVersion* version = nullptr;
			int wins = 0;
			int losses = 0;
		};

		/** Counts and times for this iteration's metrics, reset by BeginIteration. */
		struct IterationCounters {
			int recentStepsCollected = 0;
			int staticStepsCollected = 0;

			int recentEpisodesStarted = 0;
			int recentEpisodesCompleted = 0;
			int staticEpisodesStarted = 0;
			int staticEpisodesCompleted = 0;
			int normalEpisodesStarted = 0;

			int staticRuntimeReuses = 0;
			int staticRuntimeRebuilds = 0;

			std::vector<uint64_t> staticEpisodesStartedByVersion;
			std::vector<uint64_t> staticLearnerSamplesByVersion;
			std::vector<uint64_t> staticInferenceCallsByVersion;
			std::vector<uint64_t> staticInferenceRowsByVersion;
			std::vector<uint64_t> staticCadenceSkippedRowsByVersion;
			uint64_t staticInferenceCalls = 0;
			uint64_t staticInferenceRows = 0;
			uint64_t staticInferenceRequestedRows = 0;
			uint64_t staticCadenceSkippedRows = 0;
			double staticObservationBuildTime = 0;
			double earlyStaticInferenceTime = 0;

			uint64_t recentInferenceActualRows = 0;
			uint64_t recentInferencePaddedRows = 0;

			/** Goals for and against each static opponent, by its metric key and the arena's player count. */
			std::map<std::pair<std::string, int>, StaticOpponentWinLoss> staticOpponentWinLoss;
			int totalStaticDecidedGames = 0;
		};


		/** The team opposing the focus car, or a random team when the arena has no focus car. */
		RocketSim::Team ChooseOpponentTeam(int arenaIdx) const;

		/** Picks an opponent for the new episode according to the arena's role. */
		void AssignOpponentForEpisode(int arenaIdx);


		/** Draws a static version for the episode, keeping the previous episode's obs builder and parser when it draws the same one. */
		void StartStaticEpisode(int arenaIdx, RocketSim::Team opponentTeam, int opponentPlayers, ArenaOpponentAssignment& previous);

		/** Picks a recent version from the opponent stack. */
		void StartRecentEpisode(int arenaIdx, RocketSim::Team opponentTeam, int opponentPlayers);

		/**
		 * Returns the ensemble slot that holds key, copying the version into a slot no arena plays if it isn't loaded.
		 * A version never moves while an arena plays it, so a captured graph keeps reading the right weights.
		 * Fails when the version was pruned or every slot is in use.
		 */
		int EnsureRecentSlot(const RocketForge::PolicyVersionKey& key);

		/** Splits the arenas into two step groups, with each group's learner rows when whole-batch inference needs them. */
		void BuildGroups();

		/** Sets the expected trained columns and T from the opponent arenas whose opponents can play this iteration. */
		void UpdateStepsPerColumn();

		/** Builds each group's obs and masks for the players whose cadence asks for a new action this step. */
		StaticOpponentInputs BuildStaticOpponentInputs();

		/** Infers the early-action static groups and fills actions and ticks for the players whose action applies this step. */
		void InferEarlyStaticActions(const StaticOpponentInputs& inputs, RLGC::IList& actions, RLGC::IList& ticks);

		/** Writes the recent and non-early static opponents' actions into their rows of actions. */
		void Infer(const StaticOpponentInputs& inputs, const torch::Tensor& states, const torch::Tensor& masks, torch::Tensor& actions);
		void RecordStaticInference(int versionIndex, uint64_t rows);

		RocketForge::Learner& _learner;
		const LearnerConfig& _config;
		RLGC::EnvSet& _envSet;
		RocketForge::PPOLearner& _ppo;
		RocketForge::PolicyVersionManager* _versionMgr;
		RocketForge::PolicyVersionManager* _staticOpponentMgr;

		/** Workers record goals in parallel, and static results share a map. */
		std::mutex _staticResultMutex;

		int _numPlayers, _obsSize, _numActions;
		std::vector<ArenaStepGroup> _groups;
		std::vector<ArenaOpponentAssignment> _assignments;
		std::vector<int> _staticAppliedActionIndices;
		std::vector<int> _staticPendingActionIndices;
		RocketForge::OpponentSampleTracker _recentSampleTracker;
		RocketForge::OpponentSampleTracker _staticSampleTracker;
		RocketForge::RecentOpponentStack _recentOpponentStack;
		int _recentEnsembleSlotCount;
		std::unique_ptr<RocketForge::RecentPolicyEnsemble> _recentPolicyEnsemble;
		std::function<void()> _beforeEnsembleChange;
		std::vector<std::optional<RocketForge::PolicyVersionKey>> _recentEnsembleSlotKeys;
		std::unique_ptr<RocketForge::StaticOpponentCohort> _staticOpponentCohort;
		bool _recentPoolAvailable = false;
		bool _recentPoolWasAvailable = false;
		bool _opponentAssignmentsInitialized = false;
		bool _groupInference = false;

		/**
		 * Draws each episode's opponent team and kind.
		 * It is the slots' own, so other draws on the thread, and the order in which collection resets arenas, don't change the picks.
		 */
		mutable std::mt19937_64 _assignmentEngine;

		std::vector<RocketForge::ArenaFormat> _arenaFormats;
		RocketForge::OpponentShares _opponentShares;

		/** 1 for each normal arena fixed as an opponent arena. */
		std::vector<uint8_t> _opponentArenas;

		RocketForge::RecentOpponentPfsp* _recentPfsp;

		/** Each team-size pairing's arena count, playing either side; the common format mix PFSP weighs every version by. */
		std::map<RocketForge::PfspTeamSizes, int> _pfspFormats;
		std::map<RocketForge::PfspMatchup, RocketForge::PfspTally> _pfspTallies;
		RocketForge::PfspDistribution _pfspDrawShares;

		InferenceLayout _layout;
		IterationCounters _counters;
		RocketForge::RecentPolicyEnsembleStats _recentEnsembleStatsBefore;

		double _expectedTrainedColumns = 0;
		int64_t _stepsPerColumn = 0;
	};
}
