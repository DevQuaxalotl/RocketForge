#include <RocketForgeInference/Networks/Layers/ProjectionBias.h>

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include <RocketForgeInference/Kernels/BiasAddKernel.cuh>
#include <RocketForgeInference/Kernels/BiasResidualKernel.cuh>
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDADataType.h>
#include <torch/autograd.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <climits>
#endif

using torch::Tensor;

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
namespace {
	bool SupportsBiasType(at::ScalarType type) {
		return type == at::kFloat || type == at::kHalf || type == at::kBFloat16;
	}

	bool FitsBiasAdd(const Tensor& values, const Tensor& bias) {
		const at::ScalarType type = values.scalar_type();
		return values.is_cuda() && values.is_contiguous() && values.dim() > 0 && values.numel() > 0 && SupportsBiasType(type) &&
			bias.dim() == 1 && bias.is_contiguous() && bias.device() == values.device() && bias.size(0) == values.size(-1) &&
			values.size(-1) <= INT_MAX && (bias.scalar_type() == type || bias.scalar_type() == at::kFloat);
	}

	void RunBiasAdd(Tensor& values, const Tensor& bias) {
		c10::cuda::CUDAGuard guard(values.device());
		const int64_t width = values.size(-1);
		RocketForge::LaunchBiasAdd(
			values.data_ptr(),
			bias.data_ptr(),
			values.numel() / width,
			static_cast<int>(width),
			at::cuda::ScalarTypeToCudaDataType(values.scalar_type()),
			at::cuda::ScalarTypeToCudaDataType(bias.scalar_type()),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();

		// Inference tensors have no version counter to bump.
		if (!values.is_inference())
			torch::autograd::increment_version(values);
	}

	/** Sums a contiguous gradient's rows in FP32. */
	Tensor SumBiasGrad(const Tensor& gradient) {
		c10::cuda::CUDAGuard guard(gradient.device());
		const int64_t width = gradient.size(-1), rows = gradient.numel() / width;
		const Tensor partials = torch::empty({RocketForge::BiasGradGroups(rows), width}, gradient.options().dtype(at::kFloat));
		RocketForge::LaunchBiasGrad(
			gradient.data_ptr(),
			rows,
			static_cast<int>(width),
			partials.data_ptr<float>(),
			at::cuda::ScalarTypeToCudaDataType(gradient.scalar_type()),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		return partials.sum(0);
	}

	// The in-place `output += bias` of `torch::nn::Linear`, with the gradients autograd gives that add.
	struct BiasAddFunction : torch::autograd::Function<BiasAddFunction> {
		static Tensor forward(torch::autograd::AutogradContext* context, Tensor values, const Tensor& bias) {
			context->mark_dirty({values});
			context->saved_data["bias_sizes"] = bias.sizes().vec();
			context->saved_data["bias_type"] = static_cast<int64_t>(bias.scalar_type());
			RunBiasAdd(values, bias);
			return values;
		}

		static torch::autograd::tensor_list backward(torch::autograd::AutogradContext* context, torch::autograd::tensor_list gradients) {
			const Tensor& gradient = gradients[0];
			Tensor biasGradient;

			// Autograd sums an add's gradient to the bias shape and then converts it to the bias type.
			// A gradient that is itself differentiated needs LibTorch's sum.
			if (context->needs_input_grad(1)) {
				const std::vector<int64_t> sizes = context->saved_data["bias_sizes"].toIntVector();
				const at::ScalarType type = static_cast<at::ScalarType>(context->saved_data["bias_type"].toInt());
				const bool fused = !torch::GradMode::is_enabled() && gradient.is_contiguous();
				biasGradient = (fused ? SumBiasGrad(gradient) : gradient.sum_to_size(sizes)).to(type);
			}

			return {gradient, biasGradient};
		}
	};
}
#endif

Tensor RocketForge::ProjectLinear(const torch::nn::Linear& layer, const Tensor& input) {
	const Tensor& bias = layer->bias;
	if (input.dim() == 2 && bias.defined())
		return torch::addmm(bias, input, layer->weight.t());

	Tensor output = input.matmul(layer->weight.t());
	if (!bias.defined())
		return output;

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)

	if (FitsBiasAdd(output, bias) && CudaModelKernelAvailable<BiasAddKernelStatus>(output.device(), "projection bias add")) {
		const bool tracked = torch::GradMode::is_enabled() && (output.requires_grad() || bias.requires_grad());

		if (tracked)
			return BiasAddFunction::apply(output, bias);

		RunBiasAdd(output, bias);
		return output;
	}
#endif

	output += bias;
	return output;
}

bool RocketForge::DefersProjectionBias(const Tensor& input, const torch::nn::Linear& layer) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	const auto type = input.scalar_type();
	return input.is_cuda() && input.dim() == 3 && !torch::GradMode::is_enabled() && !at::autocast::is_autocast_enabled(at::kCUDA) &&
		SupportsBiasType(type) && layer->bias.defined() && layer->bias.scalar_type() == type && layer->weight.scalar_type() == type;
#else
	return false;
#endif
}

Tensor RocketForge::ProjectWithoutBias(const torch::nn::Linear& layer, const Tensor& input) {
	return input.matmul(layer->weight.t());
}

Tensor RocketForge::AddBiasAndResidual(const Tensor& residual, const Tensor& projected, const Tensor& bias) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	const bool supported = projected.is_cuda() && !torch::GradMode::is_enabled() && SupportsBiasType(projected.scalar_type()) &&
		projected.dim() == 3 && projected.is_contiguous() && residual.sizes() == projected.sizes() &&
		residual.scalar_type() == projected.scalar_type() && residual.device() == projected.device() && residual.stride(2) == 1 &&
		bias.dim() == 1 && bias.is_contiguous() && bias.size(0) == projected.size(2) && bias.scalar_type() == projected.scalar_type() &&
		bias.device() == projected.device() && projected.size(2) <= INT_MAX && projected.numel() > 0;

	if (supported && CudaModelKernelAvailable<BiasResidualKernelStatus>(projected.device(), "bias and residual add")) {
		c10::cuda::CUDAGuard guard(projected.device());
		Tensor result = torch::empty_like(projected);
		constexpr bool FULL_PRECISION_BIAS = false;
		LaunchBiasResidual(
			projected.data_ptr(),
			bias.data_ptr(),
			FULL_PRECISION_BIAS,
			residual.data_ptr(),
			result.data_ptr(),
			projected.size(0) * projected.size(1),
			static_cast<int>(projected.size(2)),
			projected.size(1),
			residual.stride(0),
			residual.stride(1),
			at::cuda::ScalarTypeToCudaDataType(projected.scalar_type()),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		return result;
	}
#endif

	return residual + (projected + bias);
}
