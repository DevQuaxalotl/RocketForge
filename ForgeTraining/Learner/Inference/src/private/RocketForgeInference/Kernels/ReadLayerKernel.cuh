#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstddef>
#include <cstdint>

namespace RocketForge {
	// The kernels read 32 channels at a time, and a head must be a whole number of those.
	constexpr int READ_LAYER_CHANNEL_MULTIPLE = 32, READ_LAYER_MAX_WIDTH = 256, READ_LAYER_MAX_HEAD_WIDTH = 64;

	// A thread keeps its share of a row's tokens in registers, which limits them to this many 32-channel pieces.
	constexpr int READ_LAYER_MAX_TOKENS = 4, READ_LAYER_MAX_TOKEN_CHUNKS = 16;

	// A block takes as long for a few rows as for a full load, so fewer rows than this run faster as separate products.
	constexpr int64_t READ_LAYER_MIN_ROWS = 8192;

	/**
	 * How many sums over the rows the backward pass writes:
	 * the gradients of the query, value and output biases, the scale and the shift.
	 */
	constexpr int READ_LAYER_PARTIALS = 5;

	/**
	 * `target + output(attention(query(norm(target)), keyValue(memory)))` with one query per row, computed in one pass over the rows.
	 * It scores and pools the tokens in memory space as `PooledRead` does, so no key or value is ever computed for a token.
	 * The 16-bit matrices must be 16-byte aligned.
	 */
	struct ReadLayer {
		// Rows of `width` contiguous channels, `targetStride` apart.
		const void* target = nullptr;
		int64_t targetStride = 0;

		// [rows, tokens, width], and the tokens each row may read, whose rows are `maskStride` apart.
		const void* memory = nullptr;
		const bool* present = nullptr;
		int64_t maskStride = 0;

		// FP32 affine parameters of the norm, or both null.
		const float *scale = nullptr, *shift = nullptr;
		float epsilon = 0.f;

		// From LaunchReadLayerWeights, for the pass that reads them.
		const void* weights = nullptr;

		// [width] FP32 biases.
		const float *queryBias = nullptr, *valueBias = nullptr, *outputBias = nullptr;

		// [rows, width] normalized targets, queries and values with their biases, and [heads, rows, tokens] attention weights.
		// The forward pass writes those that aren't null. The backward pass only reads the attention weights.
		void *normalized = nullptr, *query = nullptr, *value = nullptr;
		float* attention = nullptr;

		// [rows, width] gradient of the result. It is non-null in the backward pass.
		const void* outputGrad = nullptr;

		// What the backward pass writes besides the target's gradient:
		// [rows, width] gradients of the values and the queries, the [heads, rows, tokens] gradient of the scores,
		// and [groups, READ_LAYER_PARTIALS, width] partial sums.
		void *valueGrad = nullptr, *queryGrad = nullptr;
		float *scoreGrad = nullptr, *partials = nullptr;

		int64_t rows = 0;
		int tokens = 0, heads = 0, width = 0;
	};

	/** Queries whether the driver can load the kernels on the active device. */
	cudaError_t ReadLayerKernelStatus();

	/** The size of each pass's copy of the weights, in 16-bit channels. */
	size_t ReadLayerWeightChannels(int width);

	/**
	 * Copies the FP32 or 16-bit weights in the order that the forward or the backward pass reads them.
	 * `query` and `output` are [width, width], and `keyValue` is [2 * width, width].
	 */
	void LaunchReadLayerWeights(
		const void* query,
		const void* keyValue,
		const void* output,
		bool fullPrecision,
		bool backward,
		int width,
		int heads,
		void* result,
		cudaDataType type,
		cudaStream_t stream
	);

	/** How many partial sums the backward pass writes. */
	int ReadLayerGroups(int64_t rows);

	/** Writes the layer's [rows, width] result, or the gradient of its target when `outputGrad` is set. */
	void LaunchReadLayer(const ReadLayer& layer, void* result, cudaDataType type, cudaStream_t stream);
}
