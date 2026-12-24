#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>

namespace RocketForge {
	/** Queries whether the driver can load the gate kernel on the active device. */
	cudaError_t SwiGLUKernelStatus();

	/** How many row groups the backward pass sums bias gradients over. */
	int SwiGLUGroups(int rows);

	/**
	 * A non-null gradient requests the two packed input gradients.
	 * Both passes add a non-null `bias` of 2 * `width` channels to the input first, rounded as a separate bias add would round it.
	 * The bias is FP32 when `fullPrecisionBias` is set, and otherwise has the input's type.
	 * The backward pass writes [groups, 2 * width] sums of the input gradients to a non-null `biasGradPartials`;
	 * adding up the groups gives the bias gradient.
	 */
	void LaunchSwiGLU(
		const void* input,
		const void* bias,
		bool fullPrecisionBias,
		const void* gradient,
		void* result,
		float* biasGradPartials,
		int rows,
		int width,
		cudaDataType type,
		cudaStream_t stream
	);
}
