#pragma once

#include <torch/nn/modules/linear.h>
#include <torch/types.h>

namespace RocketForge {
	/**
	 * Whether inference can leave `layer`'s bias to the kernel that reads its projection of `input`.
	 * It needs CUDA model kernels, no autograd or autocast, and a 3-D input,
	 * which `torch::nn::Linear` runs as a matmul followed by a separate bias add.
	 */
	bool DefersProjectionBias(const torch::Tensor& input, const torch::nn::Linear& layer);

	/**
	 * Returns `layer(input)` with the same values, and the same gradients but for the rounding of the bias gradient, which is summed in FP32.
	 * `torch::nn::Linear` adds the bias of a projection with more than two dimensions in a separate in-place add.
	 * Under autocast that add mixes a half-precision projection with a full-precision bias, which LibTorch runs on a slow path;
	 * this runs the same add on CUDA with a vectorized kernel.
	 */
	torch::Tensor ProjectLinear(const torch::nn::Linear& layer, const torch::Tensor& input);

	/** The matmul `layer` runs for a 3-D `input`, before its bias add. */
	torch::Tensor ProjectWithoutBias(const torch::nn::Linear& layer, const torch::Tensor& input);

	/**
	 * Returns `residual + (projected + bias)` with the rounding of two separate adds.
	 * `projected` is a [batch, tokens, width] projection without its bias.
	 */
	torch::Tensor AddBiasAndResidual(const torch::Tensor& residual, const torch::Tensor& projected, const torch::Tensor& bias);
}
