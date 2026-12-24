#include "SkillEstimation.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace RocketForge;

SkillEstimate RocketForge::EstimateRatingGap(int wins, int losses, const SkillTrackerConfig& config) {
	SkillEstimate gap = {0.0f, config.initialSigma};
	const SkillEstimate exactOpponent = {0.0f, 0.0f};

	const int totalGames = wins + losses;
	const int minorityGames = std::min(wins, losses);
	const bool minorityWon = wins < losses;

	// Spread the rarer result evenly, centered in its slot, so a record and its mirror replay as mirrored sequences.
	std::vector<bool> outcomes(totalGames, !minorityWon);
	for (int minorityIndex = 0; minorityIndex < minorityGames; minorityIndex++) {
		const int position = (int)((int64_t)(2 * minorityIndex + 1) * totalGames / (2 * minorityGames));
		outcomes[position] = minorityWon;
	}

	for (int gameIndex = 0; gameIndex < totalGames; gameIndex++)
		UpdateSkillEstimateAgainstFixedOpponent(gap, exactOpponent, outcomes[gameIndex], config);

	return gap;
}

float RocketForge::ClampLopsidedThreshold(float threshold) {
	return std::clamp(threshold, 0.5f, MAX_LOPSIDED_THRESHOLD);
}

bool RocketForge::IsWinProbabilityLopsided(float winProbability, float threshold) {
	return std::max(winProbability, 1.0f - winProbability) >= ClampLopsidedThreshold(threshold);
}

float RocketForge::GetGapWinProbability(const SkillEstimate& gap, const SkillTrackerConfig& config) {
	return GetExpectedWinProbability(gap, SkillEstimate{0.0f, 0.0f}, config);
}

std::optional<CalibrationSample> RocketForge::MakeCalibrationSample(
	float benchmarkRating,
	const FixedSeriesRecord& subjectRecord,
	const SkillTrackerConfig& config
) {
	if (subjectRecord.wins + subjectRecord.losses == 0)
		return std::nullopt;

	return CalibrationSample{benchmarkRating, EstimateRatingGap(subjectRecord.wins, subjectRecord.losses, config)};
}

std::optional<SkillEstimate> RocketForge::EstimateFixedOpponentMMR(
	float opponentRating,
	const FixedSeriesRecord& record,
	const SkillTrackerConfig& config
) {
	if (record.wins + record.losses == 0)
		return std::nullopt;

	const SkillEstimate gap = EstimateRatingGap(record.wins, record.losses, config);

	return SkillEstimate{opponentRating + gap.mu, gap.sigma};
}

std::optional<float> RocketForge::CombineCalibrationSamples(
	const std::vector<CalibrationSample>& samples,
	const SkillTrackerConfig& config
) {
	double weightedRatingSum = 0.0;
	double totalWeight = 0.0;

	for (const CalibrationSample& sample : samples) {
		if (IsWinProbabilityLopsided(GetGapWinProbability(sample.gap, config), config.anchorRetireExpectedWinProb))
			continue;

		// A zero sigma would claim infinite certainty and take all of the weight.
		const double sigma = std::max({ sample.gap.sigma, config.minSigma, 1e-3f });
		const double weight = 1.0 / (sigma * sigma);
		weightedRatingSum += weight * (sample.benchmarkRating + sample.gap.mu);
		totalWeight += weight;
	}

	if (totalWeight <= 0.0)
		return std::nullopt;

	return (float)(weightedRatingSum / totalWeight);
}
