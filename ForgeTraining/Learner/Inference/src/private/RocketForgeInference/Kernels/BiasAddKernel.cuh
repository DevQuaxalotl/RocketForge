#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	/** Checks that the active device's driver can load the compiled kernel image. */
	cudaError_t BiasAddKernelStatus();

	/**
	 * Adds `bias` to every row of the contiguous `rows` x `width` `values` in place.
	 * Each sum is computed in FP32 and then rounded to the values' type, as LibTorch's in-place add of a wider bias does.
	 * For half values that rounds twice, first to FP32 and then to half, and folding it into one rounding would change results.
	 * `bias` holds `width` elements of `biasType`, which is FP32 or the values' own type.
	 */
	void LaunchBiasAdd(
		void* values,
		const void* bias,
		int64_t rows,
		int width,
		cudaDataType valueType,
		cudaDataType biasType,
		cudaStream_t stream
	);

	/** How many groups LaunchBiasGrad splits the rows into. */
	int BiasGradGroups(int64_t rows);

	/** Writes [groups, width] FP32 sums of the contiguous [rows, width] `gradient`. Adding up the groups gives the bias gradient. */
	void LaunchBiasGrad(const void* gradient, int64_t rows, int width, float* partials, cudaDataType type, cudaStream_t stream);
}
