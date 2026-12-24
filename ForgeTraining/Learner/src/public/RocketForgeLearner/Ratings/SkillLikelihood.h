#pragma once

#include "SkillTrackerConfig.h"

#include <cmath>
#include <map>
#include <utility>
#include <vector>

namespace RocketForge {
	/** Skill estimate for a specific playlist or evaluation mode. */
	struct SkillEstimate {
		float mu = 0;
		float sigma = 0;
	};

	/** Win probability including both rating uncertainties and per-game performance variability. */
	float GetExpectedWinProbability(const SkillEstimate& a, const SkillEstimate& b, const RocketForge::SkillTrackerConfig& config);

	/** Updates current skill against a fixed benchmark anchor. */
	void UpdateSkillEstimateAgainstFixedOpponent(
		SkillEstimate& current,
		const SkillEstimate& opponent,
		bool currentWon,
		const RocketForge::SkillTrackerConfig& config
	);

	/** Variance of the performance gap in one game, from each player's performance deviation beta. */
	inline double MatchPerformanceVariance(const RocketForge::SkillTrackerConfig& config) {
		return 2.0 * config.beta * config.beta;
	}

	struct RelativeSkillRatings {
		std::vector<double> means;
		std::vector<std::vector<double>> covariance;
	};

	/**
	 * Joint estimates on the skill tracker's MMR scale.
	 * Games fix only rating differences, so the means are centered on the roster mean,
	 * and the covariance is that of the centered ratings.
	 * Each ordered pair in wins gives the weight of wins by its first model over its second.
	 */
	RelativeSkillRatings FitRelativeSkillRatings(
		int modelCount,
		const std::map<std::pair<int, int>, double>& wins,
		const RocketForge::SkillTrackerConfig& config
	);
}
