#pragma once

#include "WienerStepKind.h"
#include <ATen/core/Tensor.h>
#include <vector>

namespace RocketForge {
	/** One parameter's share of a fused Wiener step. */
	struct WienerStepParameter {
		at::Tensor parameter, firstMoment, secondMoment;

		/** The coordinate gains of a VECTOR_WITH_GAIN parameter. */
		at::Tensor gain;

		/** Receives a MATRIX_TO_FILTER parameter's direction. */
		at::Tensor direction;

		/**
		 * A MATRIX_TO_FILTER parameter's boolean scalar that keeps the unfiltered direction while false.
		 * Undefined blends unconditionally.
		 */
		at::Tensor ready;

		/** The parameter's entry in the bias-correction tensors. */
		int64_t slot = 0;

		WienerStepKind kind = WienerStepKind::VECTOR;
	};

	/** A filtered matrix's share of the fused Wiener blend. */
	struct WienerBlendParameter {
		at::Tensor parameter, direction, filteredA, filteredB;

		/** The ready flag of the parameter's WienerStepParameter. */
		at::Tensor ready;
	};

	/**
	 * Whether the fused kernels can run this step: FP32 contiguous tensors on one CUDA device,
	 * FP64 bias corrections with one entry per slot, an FP64 scalar rate, and boolean scalar ready flags.
	 * It checks everything both launches read before the filter outputs exist, so a step that starts also finishes.
	 */
	bool CanRunWienerStep(
		const std::vector<WienerStepParameter>& parameters,
		const at::Tensor& firstCorrections,
		const at::Tensor& secondCorrections,
		const at::Tensor& rate
	);

	/**
	 * Applies every update that needs no filter and writes each MATRIX_TO_FILTER direction,
	 * with the values and rounding of WienerAdam's LibTorch path.
	 * Callers check CanRunWienerStep first.
	 */
	void RunWienerDirections(
		const std::vector<WienerStepParameter>& parameters,
		const at::Tensor& firstCorrections,
		const at::Tensor& secondCorrections,
		const at::Tensor& rate,
		double epsilon,
		double floor
	);

	/** Blends each filtered matrix's direction and applies its update, after RunWienerDirections wrote the directions. */
	void RunWienerBlend(const std::vector<WienerBlendParameter>& parameters, const at::Tensor& rate, double floor);
}
