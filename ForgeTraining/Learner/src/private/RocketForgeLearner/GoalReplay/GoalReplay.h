#pragma once
#include "GoalReplayBank.h"

#include <RLGymCPP/EnvSet/EnvSet.h>

#include <memory>
#include <optional>
#include <random>

namespace RocketForge {
	struct Report;
	class GoalReplayState;

	/**
	 * Runs goal replay over a training EnvSet: saves states in source episodes, banks them when a goal follows,
	 * and lets resets continue banked states. See GoalReplayConfig for the scheme.
	 *
	 * Threads: ObserveStep and each arena's reset run on whichever thread steps that arena, one arena per thread at a time.
	 * Commit and Report need every arena idle.
	 */
	class GoalReplay {
	public:
		/**
		 * Puts a replaying state setter in front of the stage's setter of every arena that never names a focus car.
		 * seed makes the save times and banked-state choices repeatable; replay choices use each arena's own random engine.
		 */
		GoalReplay(RLGC::EnvSet& envSet, const GoalReplayConfig& config, int tickSkip, uint64_t seed);

		/** Gives the arenas their stage setters back. */
		~GoalReplay();

		GoalReplay(const GoalReplay&) = delete;
		GoalReplay& operator=(const GoalReplay&) = delete;

		/**
		 * After each finished step of the arena, before any reset: saves the state on schedule, or banks a goal's lead-up.
		 * concedingTeam is set once per goal, and hasOpponent when a recent or static version plays in the arena.
		 */
		void ObserveStep(int arena, std::optional<RocketSim::Team> concedingTeam, bool terminal, bool hasOpponent);

		/** Banks the states goals left pending and counts the replays started; timesteps is the learner's total so far. */
		void Commit(uint64_t timesteps);

		/** Adds the "Goal Replay/" metrics since the last report, and starts counting again. */
		void Report(RocketForge::Report& report);

		/**
		 * From the arena's replaying setter at each reset: restores a banked state and returns it,
		 * or returns null for the stage's setter to run instead.
		 */
		const RLGC::ArenaSnapshot* TryReplay(int arena, Arena& simArena);

		/** From the arena's replaying setter after the stage's setter ran: starts tracking the new episode. */
		void StartSetterEpisode(int arena, RLGC::StateSetterType type);

		const GoalReplayBank& Bank() const { return _bank; }

	private:
		struct Counters {
			uint64_t captures = 0, goalsBanked = 0, statesBanked = 0, duplicates = 0, fullBuckets = 0;
			uint64_t resets = 0, replays = 0, fallbacks = 0;
			uint64_t sameScorer = 0, otherScorer = 0, noGoal = 0;

			/** Adds other's counts to these. */
			void Add(const Counters& other);
		};

		struct PendingState {
			int bucket;
			GoalReplayBank::Entry entry;
		};

		/** One arena's episode tracking, written only by the thread stepping it. */
		struct ArenaRecord {
			bool replays = false;
			uint64_t layout = 0;
			bool balanced = false;
			std::default_random_engine random;

			bool source = false;
			int stepsUntilSave = 0;

			/** Saves of the current source episode, oldest overwritten first; saved counts the slots in use. */
			std::vector<RLGC::ArenaSnapshot> saves;
			int nextSave = 0, saved = 0;

			/** While a replayed episode runs: the team that scored after the state, until its own outcome is counted. */
			std::optional<RocketSim::Team> replayScoringTeam;

			std::vector<PendingState> pending;
			std::optional<uint64_t> usedEntry;
			Counters counters;
		};

		void StartEpisode(ArenaRecord& record, bool source);
		void FinishReplay(ArenaRecord& record, std::optional<RocketSim::Team> scoringTeam);
		void BankGoal(ArenaRecord& record, uint64_t goalTick, RocketSim::Team scoringTeam);

		RLGC::EnvSet& _envSet;
		GoalReplayConfig _config;
		GoalReplayBank _bank;
		int _saveIntervalSteps = 1;

		std::vector<ArenaRecord> _arenas;
		std::vector<std::unique_ptr<GoalReplayState>> _setters;
		std::vector<RLGC::StateSetter*> _stageSetters;
		Counters _counters;
		uint64_t _expired = 0;
	};

	/** Stands in for an arena's stage setter: restores a banked state when goal replay chooses one, else runs the stage's. */
	class GoalReplayState : public RLGC::StateSetter {
	public:
		/** Starts with the stage setter's type, focus car and limits, which describe the arena's current episode. */
		GoalReplayState(GoalReplay& replay, int arena, RLGC::StateSetter& stageSetter);

		/** Restores a banked state if goal replay chooses one, else runs the stage's setter and copies its focus car and limits. */
		void ResetArena(Arena* arena) override;

		bool UsesFocusCar() const override { return _stageSetter.UsesFocusCar(); }

		/** This setter after a replay, else the setter the stage's setter last ran. */
		const RLGC::StateSetter& LastResetSetter() const override;

		const RLGC::ArenaSnapshot* RestoredSnapshot() const override { return _restored; }

	private:
		GoalReplay& _replay;
		int _arena;
		RLGC::StateSetter& _stageSetter;
		const RLGC::ArenaSnapshot* _restored = nullptr;
	};
}
