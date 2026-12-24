#pragma once

#include <RocketForgeLearner/Critic/HlGauss/HlGaussConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeInference/Networks/Model.h>

namespace RocketForge {
	/** Gaussian masses inside the finite support, normalized separately for each target. */
	torch::Tensor HlGaussTargetMass(const torch::Tensor& targets, const torch::Tensor& edges, const HlGaussConfig& config);

	/**
	 * Aggregates pre-update gate statistics once per row, and CE across all epochs.
	 * The sums stay on the device in storage that lasts across passes, so a CUDA graph can record Loss.
	 */
	class HlGaussPass {
		torch::Tensor _totals;

	public:
		/** Zeroes the sums before a pass, allocating them on first use; call it outside any recording. */
		void Begin(const torch::Device& device);

		/**
		 * This chunk's share of the batch's mean cross-entropy, over the rows `valid` marks out of `validCount`.
		 * A defined `gateBaseline` also adds those rows to the handoff comparison.
		 */
		torch::Tensor Loss(
			Model& head,
			const torch::Tensor& features,
			const torch::Tensor& targets,
			const torch::Tensor& valid,
			const torch::Tensor& validCount,
			const torch::Tensor& edges,
			const torch::Tensor& centers,
			const HlGaussConfig& config,
			const torch::Tensor& gateBaseline
		);

		/**
		 * Reports the accumulated statistics and counts the pass.
		 * Sets live once the histogram score matches the scalar score after warmPasses.
		 * Does nothing when no target rows were seen.
		 */
		void Finish(const HlGaussConfig& config, int64_t& passes, bool& live, Report& report) const;
	};
}
