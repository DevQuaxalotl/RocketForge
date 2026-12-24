#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace ForgeTests {
	/** Checks that the active device's driver can load the compiled kernel image. */
	cudaError_t RowGateKernelStatus();

	/**
	 * Writes SwiGLU of the [rows, 2 * width] `projected` to the [rows, width] `gated`:
	 * each row holds its `width` gate channels first, then as many value channels.
	 * Both are contiguous and of `type`, which is CUDA_R_32F, CUDA_R_16F or CUDA_R_16BF.
	 */
	void LaunchRowGate(const void* projected, void* gated, int64_t rows, int width, cudaDataType type, cudaStream_t stream);

	/**
	 * The gate's backward pass: writes the [rows, 2 * width] gradient of `projected` from the [rows, width] gradient of the gated output.
	 * All three are contiguous and of `type`, as LaunchRowGate takes them.
	 */
	void LaunchRowGateBackward(
		const void* projected,
		const void* gatedGrad,
		void* projectedGrad,
		int64_t rows,
		int width,
		cudaDataType type,
		cudaStream_t stream
	);
}
