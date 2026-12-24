#pragma once

#include <cstdint>

namespace RocketForge {
	/** The fit never lowers the microbatch below this many rows. */
	constexpr int64_t MIN_FITTED_MICRO_BATCH = 512;

	/** A fitted microbatch is a multiple of this many rows. */
	constexpr int64_t FITTED_MICRO_BATCH_STEP = 256;

	/**
	 * The microbatch rows that fit usableFraction of availableBytes at bytesPerRow,
	 * rounded down to FITTED_MICRO_BATCH_STEP and at least MIN_FITTED_MICRO_BATCH, but never more than current.
	 */
	int64_t FitMicroBatchRows(double availableBytes, double bytesPerRow, int64_t current, double usableFraction);

	/** The bytes one of rows needed at peakBytes, above the baseBytes still allocated once it finished; never below 1. */
	double MeasuredBytesPerRow(int64_t peakBytes, int64_t baseBytes, int64_t rows);
}
