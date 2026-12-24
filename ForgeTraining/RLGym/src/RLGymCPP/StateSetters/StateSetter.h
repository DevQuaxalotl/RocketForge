#pragma once
#include "../Gamestates/GameState.h"
#include "../SettingsText.h"

namespace RLGC {
	struct ArenaSnapshot;

	/**
	 * The kind of situation a state setter creates.
	 * GoalReplay continues a moment saved from an earlier normal-gameplay episode.
	 */
	enum class StateSetterType { Kickoff, Random, Scenario, GoalReplay };

	/** Returns whether an episode represents normal gameplay rather than a bespoke scenario. */
	inline bool IsNormalGameplayEpisode(StateSetterType type) {
		return type == StateSetterType::Kickoff || type == StateSetterType::Random || type == StateSetterType::GoalReplay;
	}

	class StateSetter {
	public:
		virtual ~StateSetter() = default;

		virtual void ResetArena(Arena* arena) = 0;

		/**
		 * Optional car ID whose trajectory should be collected for this scenario.
		 * A negative value keeps the normal behavior of collecting every learner-controlled car.
		 */
		int trainingFocusCarId = -1;

		/**
		 * Whether every reset names a focus car.
		 * The stage gives focus setters their own arenas, so the declaration must match each reset.
		 */
		virtual bool UsesFocusCar() const { return false; }

		/**
		 * The settings that change the situations this setter creates, as text for people (see SettingsText); empty when there are none.
		 * Training records it with each segment, so changing a setting, or the wording here, counts as a changed setup.
		 */
		virtual std::string DescribeSettings() const { return {}; }

		/** The setter that ran the last reset: itself, or for a mix of setters the child it chose. */
		virtual const StateSetter& LastResetSetter() const { return *this; }

		/**
		 * The snapshot the last reset restored the arena from, or null.
		 * EnvSet::ResetArena then restores the snapshot's step state, so the episode continues where the snapshot was taken.
		 * The snapshot may be gone after the reset returns, so only the reset itself reads it.
		 */
		virtual const ArenaSnapshot* RestoredSnapshot() const { return nullptr; }

		/**
		 * Optional cap, in seconds, on how long an episode started by this setter may run.
		 * Zero or less leaves the episode to the terminal conditions alone.
		 */
		float maxEpisodeSeconds = -1.f;

		bool EpisodeCapElapsed(const GameState& state) const {
			return maxEpisodeSeconds > 0.f && state.episodeTime >= maxEpisodeSeconds;
		}

		StateSetterType setterType = StateSetterType::Scenario;
		StateSetterType GetSetterType() const { return setterType; }

		/** Whether some reset of this setter can start a normal gameplay episode, known before it has reset anything. */
		virtual bool CanStartNormalGameplay() const { return IsNormalGameplayEpisode(setterType); }
	};
}