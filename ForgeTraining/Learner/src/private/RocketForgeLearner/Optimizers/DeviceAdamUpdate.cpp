#include "DeviceAdamUpdate.h"

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include "DeviceAdamUpdate.cuh"
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#endif

bool RocketForge::TryDeviceAdamBiasCorrections(
	at::Tensor& counts,
	const at::Tensor& rate,
	double beta1,
	double beta2,
	at::Tensor& stepSizes,
	at::Tensor& inverseRoots
) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	const auto device = counts.device();
	const bool supported = device.is_cuda() && rate.device() == device && counts.scalar_type() == at::kLong && counts.is_contiguous() &&
		rate.scalar_type() == at::kDouble && rate.numel() == 1;

	if (!supported || !CudaModelKernelAvailable<DeviceAdamBiasCorrectionStatus>(device, "Adam bias correction"))
		return false;

	c10::cuda::CUDAGuard guard(device);
	const auto stream = c10::cuda::getCurrentCUDAStream(device.index());
	const auto options = counts.options().dtype(at::kFloat);
	stepSizes = at::empty(counts.sizes(), options);
	inverseRoots = at::empty(counts.sizes(), options);

	LaunchDeviceAdamBiasCorrections(
		counts.data_ptr<int64_t>(),
		counts.numel(),
		rate.const_data_ptr<double>(),
		beta1,
		beta2,
		stepSizes.data_ptr<float>(),
		inverseRoots.data_ptr<float>(),
		stream
	);
	C10_CUDA_KERNEL_LAUNCH_CHECK();
	torch::autograd::increment_version(counts);
	return true;
#else
	return false;
#endif
}

bool RocketForge::TryDeviceAdamUpdate(
	at::TensorList parameters,
	at::TensorList first,
	at::TensorList second,
	const at::Tensor& stepSizes,
	const at::Tensor& inverseRoots,
	double epsilon
) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	const auto device = stepSizes.device();
	if (!device.is_cuda() || !CudaModelKernelAvailable<DeviceAdamKernelStatus>(device, "Adam update"))
		return false;

	c10::cuda::CUDAGuard guard(device);
	const auto stream = c10::cuda::getCurrentCUDAStream(device.index());
	const float* rates = stepSizes.const_data_ptr<float>();
	const float* roots = inverseRoots.const_data_ptr<float>();

	for (size_t i = 0; i < parameters.size(); ++i) {
		LaunchDeviceAdamUpdate(
			parameters[i].data_ptr<float>(),
			first[i].const_data_ptr<float>(),
			second[i].const_data_ptr<float>(),
			parameters[i].numel(),
			rates + i,
			roots + i,
			static_cast<float>(epsilon),
			stream
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		torch::autograd::increment_version(parameters[i]);
	}

	return true;
#else
	return false;
#endif
}
