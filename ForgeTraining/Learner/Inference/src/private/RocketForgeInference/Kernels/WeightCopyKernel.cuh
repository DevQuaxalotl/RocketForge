#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>

namespace RocketForge {
	/** The kernel moves this many values at a time, so the sources must be aligned to that many FP32 values. */
	constexpr int WEIGHT_COPY_VALUES = 4;

	/**
	 * Copies a contiguous FP32 [rows, columns] matrix into a contiguous 16-bit one, which is [columns, rows] when `transpose` is set.
	 * Both sizes of a matrix to transpose must be multiples of WEIGHT_COPY_VALUES.
	 */
	struct WeightCopy {
		const float* source = nullptr;
		void* target = nullptr;
		int rows = 0, columns = 0;
		bool transpose = false;
	};

	/** The most copies that one launch takes. */
	constexpr int WEIGHT_COPY_MAX_COUNT = 64;

	/** Checks that the active device's driver can load the compiled kernel image. */
	cudaError_t WeightCopyKernelStatus();

	/** Runs `count` copies in one kernel. `type` is the targets' type, CUDA_R_16F or CUDA_R_16BF. */
	void LaunchWeightCopies(const WeightCopy* copies, int count, cudaDataType type, cudaStream_t stream);
}
