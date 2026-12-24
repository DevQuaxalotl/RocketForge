#include "ArenaLimit.h"

#include <algorithm>
#include <limits>

namespace RocketForge {

	namespace {
		/** Fewer steps than this in a row per arena weaken advantage estimates. */
		constexpr double MINIMUM_STEPS_PER_ARENA = 32;

		/**
		 * Past the end of an arena's stretch, GAE uses the critic's estimate in place of the rewards that follow.
		 * The stretch lasts this many lookaheads, so most of each step's advantage still comes from rewards it saw.
		 */
		constexpr double GAE_LOOKAHEADS_PER_ARENA = 3;
	}

	double AverageCarsPerArena(const std::vector<WeightedTeamSize>& teamSizes) {
		double weightedCars = 0, totalWeight = 0;

		for (const WeightedTeamSize& teamSize : teamSizes) {
			// A matchup's share of the arenas is its weight over its larger team, as TrainingStage picks them.
			const double arenaWeight = double(teamSize.weight) / std::max(teamSize.teamSizeA, teamSize.teamSizeB);
			weightedCars += arenaWeight * (teamSize.teamSizeA + teamSize.teamSizeB);
			totalWeight += arenaWeight;
		}

		const double oneVsOne = 2;
		return totalWeight > 0 ? weightedCars / totalWeight : oneVsOne;
	}

	double GaeLookaheadSteps(double gamma, double lambda) {
		const double decayPerStep = gamma * lambda;
		if (decayPerStep >= 1)
			return std::numeric_limits<double>::infinity();

		return 1 / (1 - decayPerStep);
	}

	double GaeLookaheadSteps(const AdvantageConfig& advantages) {
		const float lambda = std::max(advantages.lambda, advantages.criticTargetLambda.value_or(advantages.lambda));
		return GaeLookaheadSteps(advantages.gamma, lambda);
	}

	int HighestArenas(int arenas, double stepsPerArena, double gaeLookaheadSteps) {
		const double stepsEach = std::max(MINIMUM_STEPS_PER_ARENA, GAE_LOOKAHEADS_PER_ARENA * gaeLookaheadSteps);
		return (int)(arenas * stepsPerArena / stepsEach);
	}
}
