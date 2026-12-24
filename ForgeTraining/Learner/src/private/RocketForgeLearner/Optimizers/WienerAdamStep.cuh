#pragma once

#include "WienerStepKind.h"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace RocketForge {
	/** The most tensors one fused Wiener step launch takes, which keeps its arguments under the 4 KB kernel limit. */
	constexpr int WIENER_STEP_BATCH = 32;

	/** One parameter's pointers and bookkeeping for the directions kernel. */
	struct WienerDirectionTensor {
		float* parameter;
		const float* firstMoment;
		const float* secondMoment;

		/** A vector's coordinate gains, for VECTOR_WITH_GAIN. */
		const float* gain;

		/** Receives a MATRIX_TO_FILTER direction, which the blend applies once it is filtered. */
		float* direction;

		int64_t count;

		/** The parameter's entry in the bias-correction arrays. */
		int32_t slot;

		WienerStepKind kind;
	};

	/** Up to WIENER_STEP_BATCH parameters for one directions launch, passed by value as the kernel's argument. */
	struct WienerDirectionBatch {
		WienerDirectionTensor tensors[WIENER_STEP_BATCH];
		int32_t size;

		/** The most elements in any tensor of the batch, which sizes the grid. */
		int64_t largest;
	};

	/** One filtered matrix's pointers for the blend kernel. */
	struct WienerBlendTensor {
		float* parameter;
		const float* direction;
		const float* filteredA;
		const float* filteredB;

		/** Applies the unfiltered direction while the flag is false. Null blends unconditionally. */
		const bool* ready;

		int64_t count;
	};

	/** Up to WIENER_STEP_BATCH filtered matrices for one blend launch, passed by value as the kernel's argument. */
	struct WienerBlendBatch {
		WienerBlendTensor tensors[WIENER_STEP_BATCH];
		int32_t size;

		/** The most elements in any tensor of the batch, which sizes the grid. */
		int64_t largest;
	};

	/** Queries whether the driver can load the fused Wiener step kernels on the active device. */
	cudaError_t WienerStepKernelStatus();

	/**
	 * Computes each tensor's bias-corrected Adam direction and applies every update that needs no filter.
	 * The corrections are FP64 per slot and the rate is an FP64 scalar, read on the device so graph replays see new values.
	 * The coordinate gains of a VECTOR_WITH_GAIN tensor scale its direction by floor + filteredShare * gain,
	 * where filteredShare is 1 - floor rounded to FP32 on the host, as LibTorch rounds it.
	 */
	void LaunchWienerDirections(
		const WienerDirectionBatch& batch,
		const double* firstCorrections,
		const double* secondCorrections,
		const double* rate,
		float epsilon,
		float floor,
		float filteredShare,
		cudaStream_t stream
	);

	/**
	 * Blends each matrix's direction with the mean of its two filtered directions,
	 * as floor * direction + filteredShare * filtered, and applies the update.
	 */
	void LaunchWienerBlend(const WienerBlendBatch& batch, const double* rate, float floor, float filteredShare, cudaStream_t stream);
}
