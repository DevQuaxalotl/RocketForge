#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstddef>
#include <cstdint>

namespace RocketForge {
	/**
	 * The kernels move this many 16-bit channels at a time, so both widths must be multiples of it.
	 * The matrices and `upBias` must be 16-byte aligned.
	 */
	constexpr int FEED_FORWARD_CHANNEL_MULTIPLE = 8;
	constexpr int FEED_FORWARD_MAX_WIDTH = 160;

	// A block takes as long for a few rows as for a full load, so fewer rows than this run faster as separate products.
	constexpr int64_t FEED_FORWARD_MIN_ROWS = 8192;

	/**
	 * `residual + down(SwiGLU(up(input)))`, computed without storing anything as wide as the hidden layer.
	 * The backward kernels compute the projections again, which takes less time than storing them and reading them back.
	 */
	struct FeedForward {
		// [rows, width] normalized rows.
		const void* input = nullptr;

		// The weights, from LaunchFeedForwardWeights.
		const void *forwardWeights = nullptr, *backwardWeights = nullptr;

		// FP32 biases of the [2 * hidden] gates and values and of the [width] result.
		const float *upBias = nullptr, *downBias = nullptr;

		// The [rows, width] gradient of the result, for the backward kernels.
		const void* outputGrad = nullptr;

		// Row `r` of the residual starts at `(r / tokens) * batchStride + (r % tokens) * tokenStride`.
		const void* residual = nullptr;
		int64_t tokens = 1, batchStride = 0, tokenStride = 0;

		int64_t rows = 0;
		int width = 0, hidden = 0;
	};

	/** Queries whether the driver can load the kernels on the active device. */
	cudaError_t FeedForwardKernelStatus();

	/** The size of each of the two copies of the weights, in 16-bit channels. */
	size_t FeedForwardWeightChannels(int width, int hidden, bool backward);

	/**
	 * Copies the FP32 or 16-bit [2 * hidden, width] `up` and [width, hidden] `down` weights in the order the kernels read them.
	 * A null target is skipped.
	 */
	void LaunchFeedForwardWeights(
		const void* up,
		const void* down,
		bool fullPrecision,
		int width,
		int hidden,
		void* forwardWeights,
		void* backwardWeights,
		cudaDataType type,
		cudaStream_t stream
	);

	/** Writes the layer's [rows, width] result. */
	void LaunchFeedForward(const FeedForward& layer, void* result, cudaDataType type, cudaStream_t stream);

	/** Writes the [rows, width] gradient of the normalized input. */
	void LaunchFeedForwardInputGrad(const FeedForward& layer, void* result, cudaDataType type, cudaStream_t stream);

	/** How many partial sums the weight gradients are split into. */
	int FeedForwardGroups(const FeedForward& layer);

	/**
	 * Writes [groups, 2 * hidden, width], [groups, hidden, width] and [groups, 2 * hidden] partial gradients
	 * of the up weight, the transposed down weight and the up bias.
	 */
	void LaunchFeedForwardWeightGrad(
		const FeedForward& layer,
		float* upPartials,
		float* downPartials,
		float* biasPartials,
		cudaDataType type,
		cudaStream_t stream
	);
}
