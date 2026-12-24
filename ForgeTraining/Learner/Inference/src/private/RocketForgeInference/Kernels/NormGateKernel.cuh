#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	/** The widest projection, gate and value channels together, that the kernels have enough registers for. */
	constexpr int NORM_GATE_MAX_WIDTH = 4096;

	/** The layer norm and SwiGLU gate that follow a dense layer's projection. */
	struct NormGate {
		// [rows, 2 * width] products before the bias, and the bias,
		// which is FP32 when `fullPrecisionBias` is set and otherwise of the products' type.
		const void* projected = nullptr;
		const void* bias = nullptr;
		bool fullPrecisionBias = false;

		// The norm's 2 * `width` scales and shifts, both null when it has no parameters.
		const float* scale = nullptr;
		const float* shift = nullptr;
		float epsilon = 0.f;

		// The gradient of the [rows, width] gated output. Non-null requests the backward pass.
		const void* outputGrad = nullptr;

		// Forward: the gated output. Backward: the gradient of `projected`.
		void* result = nullptr;

		// Backward writes [NormGateGroups(rows), 3, 2 * width] sums of the scale, shift and bias gradients.
		float* partials = nullptr;

		int64_t rows = 0;
		int width = 0;
	};

	/** Queries whether the driver can load the kernels on the active device. */
	cudaError_t NormGateKernelStatus();

	/** How many row groups the backward pass sums parameter gradients over. */
	int NormGateGroups(int64_t rows);

	void LaunchNormGate(const NormGate& layer, cudaDataType type, cudaStream_t stream);
}
