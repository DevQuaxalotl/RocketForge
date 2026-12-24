#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>

#include <stdexcept>
#include <vector>

namespace RocketForge {
	/** A weight that a no-grad pass under CUDA autocast may read from a copy in the autocast type. */
	struct ReducibleWeight {
		torch::Tensor source;

		/** Whether the copy holds the source's transpose. */
		bool transposed = false;
	};

	/**
	 * What a network's first module offers beyond its `forward`,
	 * which turns [rows, obsWidth] observation rows into [rows, outputWidth] features.
	 * An encoder is a torch::nn::Module that also derives from this; a bot registers its own with REGISTER_ENCODER.
	 * `forward` must give the same features on every device with LibTorch operators alone,
	 * since CPU inference and builds without CUDA kernels run it; a fused kernel is a faster path to the same values.
	 * A registered encoder's `forward` runs once on a single all-zero row when it is built, to check the width of the features.
	 */
	class Encoder {
	public:
		virtual ~Encoder() = default;

		/**
		 * Like `forward`, for a caller that differentiates the gradient it gets back:
		 * every operator on this path needs a second derivative, which a kernel's backward pass has to provide itself.
		 * Appends to `hidden` the activations the encoder offers for channel statistics, which may be none.
		 */
		virtual torch::Tensor ForwardWithActivations(torch::Tensor rows, std::vector<torch::Tensor>& hidden) = 0;

		/** The weights a reduced-precision pass reads from converted copies, in the order ForwardReduced takes them. */
		virtual std::vector<ReducibleWeight> ReducibleWeights() const { return {}; }

		/**
		 * Like `forward`, for a no-grad pass under CUDA autocast:
		 * `weights` holds this pass's copies of the weights ReducibleWeights named, already in the autocast type.
		 * Only an encoder that names such weights is asked for it; the others run `forward` under autocast.
		 */
		virtual torch::Tensor ForwardReduced(torch::Tensor rows, at::TensorList weights) {
			throw std::logic_error("An encoder that names reducible weights must implement ForwardReduced");
		}
	};
}
