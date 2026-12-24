#pragma once

#include <RocketForgeInference/Core/Framework.h>
#include "MmrScale.h"

#include <optional>

namespace RocketForge {
	/** Settings for the periodic skill tests that rate the current policy against benchmarks and reference opponents. */
	struct SkillTrackerConfig {
		bool enabled = false;

		/** Most games a skill test plays at once. Unset follows the training arena count, kept within 128 and 500. */
		std::optional<int> maxArenas;

		/**
		 * Target confidence for each skill mode, from 0 to 1.
		 * A test stops at sigma = minSigma + (1 - targetConfidence) * (initialSigma - minSigma),
		 * so this sets the rating's final precision.
		 */
		float targetConfidence = 0.95f;

		/** Minimum scored games per mode before confidence can stop a skill test. */
		int minGames = 64;

		/** Maximum finished games per mode in one skill test. */
		int maxGames = 1000;

		/** Maximum in-game seconds to wait for a goal before discarding the episode as no-result. */
		float maxNoScoreGameSeconds = 150.0f;

		/** Cancel the skill test as inconclusive if no-score episodes dominate (after minGames no-score games). */
		float inconclusiveNoScoreRatio = 0.5f;

		/**
		 * Minimum and maximum timesteps between skill tests.
		 * The actual interval is interpolated from the number of completed games.
		 */
		uint64_t minTimeSteps = 20'000'000;
		uint64_t maxTimeSteps = 100'000'000;

		/** Finished-game interval between progress prints. */
		int progressPrintInterval = 500;

		/**
		 * Initial Bayesian skill estimate.
		 * The model benchmark always rates with the default initialSigma and beta,
		 * so changing either takes the skill tracker off the benchmark's scale.
		 */
		float initialMu = 0.0f;
		float initialSigma = static_cast<float>(300.0 * RocketForge::LEGACY_MMR_MULTIPLIER);

		/** TrueSkill-style update tuning. */
		float beta = static_cast<float>(150.0 * RocketForge::LEGACY_MMR_MULTIPLIER);
		float minSigma = static_cast<float>(15.0 * RocketForge::LEGACY_MMR_MULTIPLIER);

		/** Rating sigma growth (added in quadrature) per 100M timesteps elapsed between skill tests. */
		float ratingDriftSigmaPer100MTimesteps = static_cast<float>(50.0 * RocketForge::LEGACY_MMR_MULTIPLIER);

		/** Games against each fixed reference opponent, per mode (0 disables references and the anchor). */
		int referenceGamesPerOpponent = 64;

		/** Games per calibration benchmark when rating a reference opponent, per mode. */
		int referenceCalibrationGames = 64;

		/** Expected win probability against the anchor reference above which the anchor is retired. */
		float anchorRetireExpectedWinProb = 0.90f;

		/** Base seed for reference kickoffs. */
		uint64_t fixedMatchSeed = 1;

		/** Maximum persistent benchmark anchors to keep. */
		int maxSkillBenchmarks = 32;

		/** Benchmarks outside this one-sided expected win/loss probability are pruned and excluded from skill tests. */
		float benchmarkPruneMaxExpectedWinProb = 0.995f;

		/** Skill tests infer the policy deterministically; turn off to test the stochastic policy. */
		bool deterministic = true;
	};
}
