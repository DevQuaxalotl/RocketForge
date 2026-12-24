#include "WienerAdamStep.h"

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include "WienerAdamStep.cuh"
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <algorithm>
#endif

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
namespace {
	bool FitsKernel(const at::Tensor& tensor, const at::Device& device) {
		return tensor.device() == device && tensor.scalar_type() == at::kFloat && tensor.is_contiguous();
	}

	// LibTorch rounds a double scalar to the tensor's FP32 before using it in an operation, and so do the kernels.
	float Rounded(double value) {
		return static_cast<float>(value);
	}
}
#endif

bool RocketForge::CanRunWienerStep(
	const std::vector<WienerStepParameter>& parameters,
	const at::Tensor& firstCorrections,
	const at::Tensor& secondCorrections,
	const at::Tensor& rate
) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	if (!rate.defined() || !rate.device().is_cuda())
		return false;

	const at::Device device = rate.device();

	auto fitsCorrections = [&](const at::Tensor& corrections) {
		return corrections.device() == device && corrections.scalar_type() == at::kDouble && corrections.dim() == 1 &&
			corrections.is_contiguous();
	};

	if (rate.scalar_type() != at::kDouble || rate.numel() != 1 || !fitsCorrections(firstCorrections) || !fitsCorrections(secondCorrections))
		return false;

	for (const WienerStepParameter& step : parameters) {
		const int64_t count = step.parameter.numel();
		const bool sameShape = step.firstMoment.numel() == count && step.secondMoment.numel() == count;
		const bool fits =
			FitsKernel(step.parameter, device) && FitsKernel(step.firstMoment, device) && FitsKernel(step.secondMoment, device);
		const bool inSlots = step.slot >= 0 && step.slot < firstCorrections.numel() && step.slot < secondCorrections.numel();
		if (!sameShape || !fits || !inSlots)
			return false;

		if (step.kind == WienerStepKind::VECTOR_WITH_GAIN && !(FitsKernel(step.gain, device) && step.gain.numel() == count))
			return false;
		if (step.kind == WienerStepKind::MATRIX_TO_FILTER && !(FitsKernel(step.direction, device) && step.direction.numel() == count))
			return false;

		const bool readyFits =
			!step.ready.defined() || (step.ready.device() == device && step.ready.scalar_type() == at::kBool && step.ready.numel() == 1);
		if (!readyFits)
			return false;
	}

	return CudaModelKernelAvailable<WienerStepKernelStatus>(device, "Wiener Adam step");
#else
	return false;
#endif
}

void RocketForge::RunWienerDirections(
	const std::vector<WienerStepParameter>& parameters,
	const at::Tensor& firstCorrections,
	const at::Tensor& secondCorrections,
	const at::Tensor& rate,
	double epsilon,
	double floor
) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	c10::cuda::CUDAGuard guard(rate.device());
	const c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream(rate.device().index());

	for (size_t start = 0; start < parameters.size(); start += WIENER_STEP_BATCH) {
		WienerDirectionBatch batch{};
		const size_t end = std::min(start + WIENER_STEP_BATCH, parameters.size());

		for (size_t i = start; i < end; ++i) {
			const WienerStepParameter& step = parameters[i];
			const bool gain = step.kind == WienerStepKind::VECTOR_WITH_GAIN;
			const bool filtered = step.kind == WienerStepKind::MATRIX_TO_FILTER;

			batch.tensors[batch.size++] = {
				.parameter = step.parameter.data_ptr<float>(),
				.firstMoment = step.firstMoment.const_data_ptr<float>(),
				.secondMoment = step.secondMoment.const_data_ptr<float>(),
				.gain = gain ? step.gain.const_data_ptr<float>() : nullptr,
				.direction = filtered ? step.direction.data_ptr<float>() : nullptr,
				.count = step.parameter.numel(),
				.slot = static_cast<int32_t>(step.slot),
				.kind = step.kind,
			};
			batch.largest = std::max(batch.largest, step.parameter.numel());
		}

		LaunchWienerDirections(
			batch,
			firstCorrections.const_data_ptr<double>(),
			secondCorrections.const_data_ptr<double>(),
			rate.const_data_ptr<double>(),
			Rounded(epsilon),
			Rounded(floor),
			Rounded(1 - floor),
			stream
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
	}

	for (const WienerStepParameter& step : parameters) {
		if (step.kind == WienerStepKind::MATRIX_TO_FILTER)
			torch::autograd::increment_version(step.direction);
		else
			torch::autograd::increment_version(step.parameter);
	}
#else
	TORCH_CHECK(false, "The fused Wiener step needs a CUDA build with the model kernels");
#endif
}

void RocketForge::RunWienerBlend(const std::vector<WienerBlendParameter>& parameters, const at::Tensor& rate, double floor) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	c10::cuda::CUDAGuard guard(rate.device());
	const c10::cuda::CUDAStream stream = c10::cuda::getCurrentCUDAStream(rate.device().index());

	for (size_t start = 0; start < parameters.size(); start += WIENER_STEP_BATCH) {
		WienerBlendBatch batch{};
		const size_t end = std::min(start + WIENER_STEP_BATCH, parameters.size());

		for (size_t i = start; i < end; ++i) {
			const WienerBlendParameter& blend = parameters[i];
			const int64_t count = blend.parameter.numel();

			// The filters keep their input's type and device, so this only fails if that ever changes.
			for (const at::Tensor* input : {&blend.direction, &blend.filteredA, &blend.filteredB})
				TORCH_CHECK(FitsKernel(*input, rate.device()) && input->numel() == count, "Wiener blend inputs must match their parameter");

			batch.tensors[batch.size++] = {
				.parameter = blend.parameter.data_ptr<float>(),
				.direction = blend.direction.const_data_ptr<float>(),
				.filteredA = blend.filteredA.const_data_ptr<float>(),
				.filteredB = blend.filteredB.const_data_ptr<float>(),
				.ready = blend.ready.defined() ? blend.ready.const_data_ptr<bool>() : nullptr,
				.count = count,
			};
			batch.largest = std::max(batch.largest, count);
		}

		LaunchWienerBlend(batch, rate.const_data_ptr<double>(), Rounded(floor), Rounded(1 - floor), stream);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
	}

	for (const WienerBlendParameter& blend : parameters)
		torch::autograd::increment_version(blend.parameter);
#else
	TORCH_CHECK(false, "The fused Wiener step needs a CUDA build with the model kernels");
#endif
}
