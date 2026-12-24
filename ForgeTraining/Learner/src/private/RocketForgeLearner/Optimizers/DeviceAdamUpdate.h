#pragma once

#include <ATen/core/Tensor.h>

namespace RocketForge {
	/**
	 * Counts a step for every slot and returns their FP32 step sizes and inverse bias-correction roots in one kernel,
	 * with the values the LibTorch path computes.
	 * Returns false, having changed nothing, when the caller should use the LibTorch path.
	 */
	bool TryDeviceAdamBiasCorrections(
		at::Tensor& counts,
		const at::Tensor& rate,
		double beta1,
		double beta2,
		at::Tensor& stepSizes,
		at::Tensor& inverseRoots
	);

	/**
	 * Applies the FP32 denominator and parameter update on a supported CUDA device.
	 * Returns false when the caller should use the LibTorch path.
	 */
	bool TryDeviceAdamUpdate(
		at::TensorList parameters,
		at::TensorList first,
		at::TensorList second,
		const at::Tensor& stepSizes,
		const at::Tensor& inverseRoots,
		double epsilon
	);
}
