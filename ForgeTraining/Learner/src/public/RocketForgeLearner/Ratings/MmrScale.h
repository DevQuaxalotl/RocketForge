#pragma once

namespace RocketForge {
	/**
	 * Converts ratings from the original Gaussian units, where each player's performance deviation was 150, to the current scale.
	 * The factor 800 / (150 * sqrt(pi) * ln(10)) matches the Gaussian win curve's slope at an even matchup
	 * to logistic Elo with a 400-point divisor.
	 */
	inline constexpr double LEGACY_MMR_MULTIPLIER = 1.3067969220377824;

	inline constexpr int MMR_SCALE_VERSION = 2;
	inline constexpr const char* MMR_SCALE_KEY = "mmr_scale_version";
}
