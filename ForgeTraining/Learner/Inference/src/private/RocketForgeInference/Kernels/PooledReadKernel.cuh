#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	/** Pooled reads move this many 16-bit channels at a time, so the memory and head widths must be multiples of it. */
	constexpr int POOLED_READ_CHANNEL_MULTIPLE = 8;
	constexpr int POOLED_READ_MAX_HEAD_WIDTH = 64, POOLED_READ_MAX_MEMORY_WIDTH = 512, POOLED_READ_MAX_READS = 8;

	// A long read keeps its scores in shared memory, which limits its tokens.
	constexpr int POOLED_READ_MAX_TOKENS = 256;

	/**
	 * Single-query attention that never projects its memory.
	 * A head scores a token with `query . (K token)`, which is `(query K) . token`, and returns the sum of `weight * (V token)`,
	 * which is `V (sum of weight * token)`.
	 * So one projected query and one projected pool replace a key and a value for every token.
	 * The key bias shifts every score of a head equally, which the softmax ignores, so no kernel reads it and its gradient is zero.
	 * The 16-bit matrices must be 16-byte aligned.
	 */
	struct PooledRead {
		// [rows, width] queries, where width is heads * headWidth.
		// The forward pass adds their bias, and the backward kernels need it added.
		const void* query = nullptr;

		// Where the forward pass writes the queries with their bias unless it's null. It may be `query` itself.
		void* biasedQuery = nullptr;

		// [rows, tokenStride, memoryWidth], contiguous, of which the read reads each row's first `tokens`,
		// and the tokens each row may read, whose rows are `maskStride` apart.
		const void* memory = nullptr;
		const bool* present = nullptr;

		// [2 * width, memoryWidth] key weights, then value weights, and the same matrix transposed.
		const void* weight = nullptr;
		const void* transposedWeight = nullptr;

		// [width] biases, FP32 when `fullPrecisionBias` is set and otherwise of the queries' type.
		const void* queryBias = nullptr;
		const void* valueBias = nullptr;
		bool fullPrecisionBias = false;

		// [heads, rows, tokens] attention weights. Forward writes them when they aren't null, and the backward kernels read them.
		float* attention = nullptr;

		// [rows, width] gradient of the attention's output. Non-null in the backward kernels.
		const void* outputGrad = nullptr;

		// [heads, rows, tokens] score gradients, which the backward pass writes for the other two backward kernels.
		float* scoreGrad = nullptr;

		// [rows, width] output of the forward pass, or the query gradient from the backward pass.
		void* result = nullptr;

		// The backward pass writes [PooledReadBiasGroups(read), 2, width] sums of the query and value bias gradients.
		float* biasGradPartials = nullptr;

		int64_t rows = 0, maskStride = 0;
		int tokens = 0, tokenStride = 0, heads = 0, headWidth = 0, memoryWidth = 0;
	};

	/** Queries whether the driver can load the kernels on the active device. They need compute capability 8.0 or newer. */
	cudaError_t PooledReadKernelStatus();

	/** How many row groups the backward pass sums the bias gradients over. */
	int64_t PooledReadBiasGroups(const PooledRead& read);

	/** How many row groups the weight gradient is summed over. */
	int PooledReadWeightGroups(const PooledRead& read);

	/** Runs the forward pass, or the backward pass down to the query when `outputGrad` is set. Types are CUDA_R_16F and CUDA_R_16BF. */
	void LaunchPooledRead(const PooledRead& read, cudaDataType type, cudaStream_t stream);

	/** Writes [PooledReadWeightGroups(read), 2 * width, memoryWidth] sums of the weight gradient. */
	void LaunchPooledReadWeightGrad(const PooledRead& read, float* partials, cudaDataType type, cudaStream_t stream);

	/** Writes the [rows, tokens, memoryWidth] gradient of a memory that `count` reads share. */
	void LaunchPooledReadMemoryGrad(const PooledRead* reads, int count, void* result, cudaDataType type, cudaStream_t stream);
}
