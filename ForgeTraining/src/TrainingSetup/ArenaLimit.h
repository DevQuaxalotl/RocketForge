#pragma once

#include "TrainingStageTypes.h"

#include <RocketForgeLearner/LearnerConfig.h>

#include <vector>

namespace RocketForge {

	/** The cars an arena holds on average, from the stage's team sizes and their weights. */
	double AverageCarsPerArena(const std::vector<WeightedTeamSize>& teamSizes);

	/** How many steps ahead GAE mostly looks, 1 / (1 - gamma * lambda); infinite when gamma * lambda reaches 1. */
	double GaeLookaheadSteps(double gamma, double lambda);

	/** GaeLookaheadSteps of the longer-sighted of the policy's advantages and the critic's targets. */
	double GaeLookaheadSteps(const AdvantageConfig& advantages);

	/**
	 * The most arenas that each still contribute a useful stretch of play, given what one arena count contributes.
	 * A stretch is three GAE lookaheads and at least 32 steps; a lookahead of 0 leaves only the 32.
	 */
	int HighestArenas(int arenas, double stepsPerArena, double gaeLookaheadSteps);
}
