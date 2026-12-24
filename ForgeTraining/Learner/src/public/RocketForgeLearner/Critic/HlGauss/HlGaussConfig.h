#pragma once
#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>

#include <cmath>
#include <cstdint>

namespace RocketForge {
	/** Settings of HL-Gauss, which trains a histogram head beside the scalar critic and reads values from it once live. */
	struct HlGaussConfig {
		int64_t bins = 101;
		float support = 8.f;
		float sigmaRatio = 0.75f;
		int64_t warmPasses = 50;
		float tolerance = 0.02f;

		/** Zero inherits the effective critic learning rate. */
		float learningRate = 0.f;

		/** Allows an immediate-live head when bootstrapping from scalar weights. */
		bool freshStart = false;

		bool IsValid() const {
			return HlGaussCheckpoint::IsValidHistogram(bins, support, sigmaRatio) && warmPasses >= 0 && tolerance >= 0 &&
				std::isfinite(tolerance) && learningRate >= 0 && std::isfinite(learningRate) && (!freshStart || warmPasses == 0);
		}
	};
}
