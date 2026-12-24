#pragma once
#include <RocketForgeInference/Core/FrameworkTorch.h>
#include "HlGaussCheckpoint.h"

#include <optional>

namespace RocketForge {
	/**
	 * Where a critic's value comes from: the mean of its critic networks, or its HL-Gauss histogram head.
	 * A histogram head still warming up trains beside the critics and gives no values until its handoff, so it reads as the mean.
	 */
	class CriticReadout {
	public:
		/** The mean of the critic networks. */
		CriticReadout() = default;

		/** The histogram head's expected value over bins equal-width bins from -support to support. */
		CriticReadout(int bins, float support, torch::Device device);

		/** The readout a saved HL-Gauss state gives: the histogram once it is live, and the critic mean while it warms up or when there is none. */
		static CriticReadout ForState(const std::optional<RocketForge::HlGaussCheckpoint>& state, torch::Device device);

		bool UsesHistogram() const { return _centers.defined(); }

		/** The histogram's bin centers; undefined for the critic mean. */
		const torch::Tensor& Centers() const { return _centers; }

	private:
		torch::Tensor _centers;
	};
}
