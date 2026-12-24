#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	/** Checks that the active device's driver can load the compiled kernel image. */
	cudaError_t BiasResidualKernelStatus();

	/**
	 * Writes `residual + (projected + bias)` for contiguous `projected` and `result` of `rows` x `width`,
	 * rounding the biased projection before the residual add as two separate adds would.
	 * The bias is FP32 when `fullPrecisionBias` is set, and otherwise has the projection's type.
	 * Row `r` of `residual` starts at `(r / tokens) * batchStride + (r % tokens) * tokenStride`, and its channels are contiguous.
	 */
	void LaunchBiasResidual(
		const void* projected,
		const void* bias,
		bool fullPrecisionBias,
		const void* residual,
		void* result,
		int64_t rows,
		int width,
		int64_t tokens,
		int64_t batchStride,
		int64_t tokenStride,
		cudaDataType type,
		cudaStream_t stream
	);
}
