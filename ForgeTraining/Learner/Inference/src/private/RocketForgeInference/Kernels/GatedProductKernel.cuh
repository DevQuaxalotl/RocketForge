#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	constexpr int GATED_PRODUCT_TILE_ROWS = 128;

	/**
	 * The kernels move this many 16-bit channels at a time,
	 * so `width` and `depth` must be multiples of it and the matrices 16-byte aligned.
	 */
	constexpr int GATED_PRODUCT_CHANNEL_MULTIPLE = 8;

	/** A matrix product that is gated before it leaves the GPU's registers, which saves storing it and reading it back. */
	struct GatedProduct {
		// [rows, depth]: the projection's input, or the gated output's projected gradient.
		const void* input = nullptr;

		// Forward: [2 * width, depth], the up projection. Backward: [width, depth], the transposed down projection.
		const void* weight = nullptr;

		// The up projection's bias, FP32 when `fullPrecisionBias` is set and otherwise of the product's type.
		const void* bias = nullptr;
		bool fullPrecisionBias = false;

		// [rows, 2 * width] products before the bias. Forward writes a non-null one and backward reads it.
		void* projected = nullptr;

		// Forward: the [rows, width] gated output. Backward: the [rows, 2 * width] gradient of `projected`.
		void* result = nullptr;

		// Non-null requests the backward pass, which writes [GatedProductGroups(rows), 2 * width] sums of the bias gradient.
		float* biasGradPartials = nullptr;

		int64_t rows = 0;
		int width = 0, depth = 0;
	};

	/** Queries whether the driver can load the kernels on the active device. */
	cudaError_t GatedProductKernelStatus();

	constexpr int64_t GatedProductGroups(int64_t rows) {
		return (rows + GATED_PRODUCT_TILE_ROWS - 1) / GATED_PRODUCT_TILE_ROWS;
	}

	/** Runs on compute capability 8.0 or newer, for CUDA_R_16F and CUDA_R_16BF. */
	void LaunchGatedProduct(const GatedProduct& product, cudaDataType type, cudaStream_t stream);
}
