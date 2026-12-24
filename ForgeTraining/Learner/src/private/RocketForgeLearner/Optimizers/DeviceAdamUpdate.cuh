#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace RocketForge {
	/** Queries whether the driver can load the optimizer kernel on the active device. */
	cudaError_t DeviceAdamKernelStatus();

	/** Queries whether the driver can load the bias-correction kernel on the active device. */
	cudaError_t DeviceAdamBiasCorrectionStatus();

	/** Counts a step for every slot, then writes each slot's FP32 step size and inverse root on the current stream. */
	void LaunchDeviceAdamBiasCorrections(
		int64_t* counts,
		int64_t slots,
		const double* rate,
		double beta1,
		double beta2,
		float* stepSizes,
		float* inverseRoots,
		cudaStream_t stream
	);

	/** Reads this parameter's two bias corrections on the current stream, including during graph replay. */
	void LaunchDeviceAdamUpdate(
		float* parameter,
		const float* first,
		const float* second,
		int64_t count,
		const float* stepSize,
		const float* inverseRoot,
		float epsilon,
		cudaStream_t stream
	);
}
