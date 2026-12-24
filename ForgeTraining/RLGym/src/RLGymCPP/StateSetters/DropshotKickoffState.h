#pragma once
#include "FuzzedKickoffState.h"

namespace RLGC {
	/**
	 * A Dropshot kickoff that keeps the floor the way a match would.
	 * After a goal, only the conceding team's floor is repaired, as in the game;
	 * now and then both are, standing in for the start of a new match.
	 * After an episode that ended without a goal, such as a timeout, both floors stay as they were, like an overtime kickoff.
	 * Cars and ball start from a fuzzed kickoff.
	 */
	class DropshotKickoffState : public StateSetter {
	public:
		/** About one goal in six, roughly the goals in one match. */
		constexpr static float DEFAULT_NEW_MATCH_CHANCE = 1.f / 6;

		/** `newMatchChance` is the chance, from 0 to 1, that a goal repairs both floors instead of only the conceding one. */
		explicit DropshotKickoffState(float newMatchChance = DEFAULT_NEW_MATCH_CHANCE);

		/** Fails with the reason in a mode other than Dropshot. */
		void ResetArena(Arena* arena) override;

		std::string DescribeSettings() const override { return SettingsText({{"new match chance", _newMatchChance}}); }

	private:
		float _newMatchChance;
		FuzzedKickoffState _kickoff;
	};
}
