#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>

namespace RocketForge {
	struct Report;

	class IModelOptimizer {
	public:
		virtual ~IModelOptimizer() = default;
		virtual void SetLearningRate(float learningRate) = 0;

		/** Called at the start of each pass over the rollout data with the pass index, which is 0 for the first pass. */
		virtual void BeginPass(int) {}

		/** True when the optimizer wants BetweenGraphs called with each batch's gradients before Step. */
		virtual bool NeedsGradientMeasurement() const { return false; }

		/**
		 * Reads the batch's gradients before Step, outside any captured graph.
		 * The argument, when defined, is the scale that gradient clipping applies to them.
		 */
		virtual void BetweenGraphs(const torch::Tensor&) {}

		/** True when Step may be recorded into a CUDA graph and replayed. */
		virtual bool IsCaptureSafe() const { return false; }

		/** Applies one update from the parameters' gradients, and leaves the gradients in place. */
		virtual void Step() = 0;

		/** Runs BetweenGraphs, then Step, for a batch that isn't replayed from a graph. */
		virtual void StepEagerly() {
			BetweenGraphs({});
			Step();
		}
		virtual void ReportMetrics(Report&) const {}
		virtual void Save(const std::filesystem::path& path) = 0;

		/** A failed load rebuilds this optimizer. The caller reapplies the configured learning rate after loading. */
		virtual bool Load(const std::filesystem::path& path, const torch::Device& device) = 0;
	};
}
