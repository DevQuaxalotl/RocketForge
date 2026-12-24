#pragma once

#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>
#include <RocketForgeLearner/Metrics/Report.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace RocketForge {
	/** The seeded, side-swapped starting floors of Dropshot skill tests and model benchmarks. */
	class DropshotSkillFloors {
	public:
		static constexpr int CONDITIONS = 4;
		static constexpr int GAMES_PER_GROUP = 2 * CONDITIONS;

		/** Give each block of four kickoff seeds one floor of each severity in a reproducible order. */
		static void Prepare(std::vector<PolicyMatchSnapshot>& starts, const std::vector<uint64_t>& seeds);

		/**
		 * Gives one start the floor at indexInBlock, 0 to CONDITIONS - 1, of a block's shuffled order.
		 * blockSeed decides that order, so a block's four starts must share it; floorSeed decides where the damage is.
		 */
		static void PlaceFloor(PolicyMatchSnapshot& start, uint64_t blockSeed, int indexInBlock, uint64_t floorSeed);

		/** Holes on each half of a start's floor; 0 without a Dropshot floor. */
		static int BrokenTilesPerSide(const PolicyMatchSnapshot& start);

		/** Group completed games by their starting floor. Calibration games have no learner side. */
		static void Record(Report& report, const PolicyMatchFinish& finish, std::optional<RocketSim::Team> learnerTeam);
	};
}
