#include "MicroBatchFit.h"

#include <algorithm>

int64_t RocketForge::FitMicroBatchRows(double availableBytes, double bytesPerRow, int64_t current, double usableFraction) {
	const int64_t fitting = int64_t(availableBytes * usableFraction / bytesPerRow);
	const int64_t stepped = fitting / FITTED_MICRO_BATCH_STEP * FITTED_MICRO_BATCH_STEP;
	return std::min(current, std::max(MIN_FITTED_MICRO_BATCH, stepped));
}

double RocketForge::MeasuredBytesPerRow(int64_t peakBytes, int64_t baseBytes, int64_t rows) {
	const double bytes = double(peakBytes - baseBytes) / double(std::max<int64_t>(rows, 1));
	return std::max(bytes, 1.0);
}
