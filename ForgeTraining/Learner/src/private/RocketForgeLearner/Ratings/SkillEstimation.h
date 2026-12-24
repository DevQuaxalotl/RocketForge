#pragma once

#include <RocketForgeLearner/Ratings/SkillFixedSeries.h>
#include <RocketForgeLearner/Ratings/SkillLikelihood.h>

#include <optional>
#include <vector>

namespace RocketForge {

	/**
	 * Rating gap (current minus opponent) implied by a win/loss record alone, with the opponent treated as exact.
	 * Starts from a {0, initialSigma} prior and replays the games interleaved evenly, so the result depends only on the counts.
	 */
	RocketForge::SkillEstimate EstimateRatingGap(int wins, int losses, const SkillTrackerConfig& config);

	/** Upper bound for a lopsided threshold, so a threshold of 1 or more still flags a near-certain result. */
	inline constexpr float MAX_LOPSIDED_THRESHOLD = 0.999999f;

	/** threshold clamped to [0.5, MAX_LOPSIDED_THRESHOLD], the value IsWinProbabilityLopsided compares against. */
	float ClampLopsidedThreshold(float threshold);

	/** True when the likelier side's win probability is at least ClampLopsidedThreshold(threshold). */
	bool IsWinProbabilityLopsided(float winProbability, float threshold);

	/** Probability that a player with the given rating gap beats an exactly rated opponent. */
	float GetGapWinProbability(const RocketForge::SkillEstimate& gap, const SkillTrackerConfig& config);

	/** One calibration result: the benchmark's rating and the reference-minus-benchmark gap from their games. */
	struct CalibrationSample {
		float benchmarkRating = 0.0f;
		RocketForge::SkillEstimate gap;
	};

	/** Calibration sample from the reference's record (as subject) against a benchmark; empty when no game was scored. */
	std::optional<CalibrationSample> MakeCalibrationSample(
		float benchmarkRating,
		const FixedSeriesRecord& subjectRecord,
		const SkillTrackerConfig& config);

	/**
	 * MMR = opponentRating + the current policy's rating gap from its record against that opponent.
	 * Empty when no game was scored.
	 */
	std::optional<RocketForge::SkillEstimate> EstimateFixedOpponentMMR(
		float opponentRating,
		const FixedSeriesRecord& record,
		const SkillTrackerConfig& config
	);

	/**
	 * Inverse-variance mean of benchmarkRating + gap.mu over the samples that aren't lopsided by config.anchorRetireExpectedWinProb.
	 * nullopt when none qualify.
	 */
	std::optional<float> CombineCalibrationSamples(const std::vector<CalibrationSample>& samples, const SkillTrackerConfig& config);
}
