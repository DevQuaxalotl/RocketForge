#pragma once

#include <torch/types.h>

namespace RocketForge {
	/**
	 * A layer norm over the last dimension, for passes that differentiate its gradient.
	 * It gives the result and the derivatives of `torch::layer_norm`,
	 * whose second backward pass runs as dozens of separate CUDA kernels. Here it is one, for FP32 inputs.
	 * Where that kernel runs, asking for a third derivative throws.
	 * `scale` and `shift` are both undefined for a norm without affine parameters.
	 */
	torch::Tensor NormalizeTwiceDifferentiable(
		const torch::Tensor& input,
		const torch::Tensor& scale = {},
		const torch::Tensor& shift = {},
		double epsilon = 1e-5
	);
}
