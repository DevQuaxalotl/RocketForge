#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

/**
 * The backward passes of three layers' gradients, which a caller that differentiates a gradient needs, in FP32.
 *
 * A layer's gradient at a fixed output gradient is the gradient of one number, so its derivative is symmetric.
 * Multiplying a cotangent by it therefore equals moving the layer's inputs in the cotangent's direction
 * and taking the rate of change of the gradient. Each kernel computes that rate in one pass over the rows.
 * The gradient with respect to the output gradient is the rate of change of the layer's output.
 */
namespace RocketForge {
	/** The widest normalized row, whose per-channel sums live in shared memory. */
	constexpr int CURVATURE_MAX_NORM_WIDTH = 2048;

	/** The most tokens that a read can score in shared memory. */
	constexpr int CURVATURE_MAX_READ_TOKENS = 256;

	/** Queries whether the driver can load the kernels on the active device. */
	cudaError_t CurvatureKernelStatus();

	/** The backward pass of a layer norm's input gradient, over [rows, width] tensors. */
	struct NormCurvature {
		const float *input = nullptr, *outputGrad = nullptr;

		// The cotangent of the layer's input gradient.
		const float* cotangent = nullptr;

		// Null when the norm has no affine parameters.
		const float* scale = nullptr;

		// The gradients with respect to `input` and `outputGrad`.
		float *inputGrad = nullptr, *outputGradGrad = nullptr;

		// [NormCurvatureGroups(rows), width] sums, which add up to the gradient of the scale. Non-null exactly when `scale` is.
		float* scalePartials = nullptr;

		int64_t rows = 0;
		int width = 0;
		float epsilon = 0.f;
	};

	/** How many partial sums a norm with a scale writes. */
	int NormCurvatureGroups(int64_t rows);

	void LaunchNormCurvature(const NormCurvature& norm, cudaStream_t stream);

	/** The backward pass of SwiGLU's input gradient. The gate channels come first, then as many value channels. */
	struct GateCurvature {
		// [rows, 2 * width]
		const float *input = nullptr, *cotangent = nullptr;

		// [rows, width]
		const float* outputGrad = nullptr;

		// The gradients with respect to `input` and `outputGrad`.
		float *inputGrad = nullptr, *outputGradGrad = nullptr;

		int64_t rows = 0;
		int width = 0;
	};

	void LaunchGateCurvature(const GateCurvature& gate, cudaStream_t stream);

	/** The backward pass of a single-query attention's query, key and value gradients, laid out as in LaunchSingleQueryAttention. */
	struct ReadCurvature {
		const float *query = nullptr, *keyValue = nullptr, *outputGrad = nullptr;
		const bool* present = nullptr;
		int64_t presentStride = 0;

		// The cotangents of the query's and of the keys' and values' gradients. A null one counts as zero.
		const float *queryCotangent = nullptr, *keyValueCotangent = nullptr;

		// The gradients with respect to `query`, `keyValue` and `outputGrad`.
		float *queryGrad = nullptr, *keyValueGrad = nullptr, *outputGradGrad = nullptr;

		int64_t rows = 0;
		int heads = 0, headWidth = 0, tokens = 0;
	};

	void LaunchReadCurvature(const ReadCurvature& read, cudaStream_t stream);
}
