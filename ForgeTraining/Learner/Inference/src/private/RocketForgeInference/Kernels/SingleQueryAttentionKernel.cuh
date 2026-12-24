#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	/** The largest head width the fused read handles; wider heads use LibTorch. */
	constexpr int SINGLE_QUERY_ATTENTION_MAX_HEAD_WIDTH = 256;

	/** Checks that the active device's driver can load the compiled kernel image. */
	cudaError_t SingleQueryAttentionKernelStatus();

	/**
	 * One query per row reads the row's packed keys and values, which store all heads' keys for a token before its values.
	 * A null output gradient runs the forward pass into `result`.
	 * When `logSumExp` is not null, the forward pass also saves each head's softmax normalizer for backward.
	 * A non-null output gradient writes the query gradient into `result` and the key and value gradients into `keyValueGrad`,
	 * reading the normalizers the forward pass saved.
	 * The forward pass adds non-null `queryBias` and `keyValueBias` to the projections it reads, rounded as a separate add would round them;
	 * the backward pass takes no biases.
	 */
	void LaunchSingleQueryAttention(
		const void* query,
		const void* keyValue,
		const void* queryBias,
		const void* keyValueBias,
		const bool* present,
		const void* outputGrad,
		float* logSumExp,
		void* result,
		void* keyValueGrad,
		int64_t batch,
		int heads,
		int headWidth,
		int64_t maskStride,
		int tokens,
		cudaDataType type,
		cudaStream_t stream
	);
}
