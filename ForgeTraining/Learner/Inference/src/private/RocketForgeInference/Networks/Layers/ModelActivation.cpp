#include <RocketForgeInference/Networks/Layers/ModelActivation.h>
#include <RocketForgeInference/Core/Framework.h>
#include <mutex>

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <RocketForgeInference/Kernels/CurvatureKernels.cuh>
#include <RocketForgeInference/Kernels/SwiGLUKernel.cuh>
#include <ATen/cuda/CUDADataType.h>
#include <torch/autograd.h>
#include <climits>

using torch::Tensor;

namespace {
	Tensor RunGate(const Tensor& input, const Tensor& gradient = {}, const Tensor& bias = {}) {
		c10::cuda::CUDAGuard guard(input.device());
		const int width = static_cast<int>(input.size(-1) / 2);
		const int rows = static_cast<int>(input.numel() / input.size(-1));
		auto shape = input.sizes().vec();
		if (!gradient.defined())
			shape.back() = width;
		auto result = torch::empty(shape, input.options());
		constexpr bool FULL_PRECISION_BIAS = false;
		float* const biasGradPartials = nullptr;
		RocketForge::LaunchSwiGLU(
			input.data_ptr(),
			bias.defined() ? bias.data_ptr() : nullptr,
			FULL_PRECISION_BIAS,
			gradient.defined() ? gradient.data_ptr() : nullptr,
			result.data_ptr(),
			biasGradPartials,
			rows,
			width,
			at::cuda::ScalarTypeToCudaDataType(input.scalar_type()),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		return result;
	}

	/** The gate's FP32 input gradient, as a function of the input and the output's gradient. */
	class SwiGLUInputGradient : public torch::autograd::Function<SwiGLUInputGradient> {
	public:
		static Tensor forward(torch::autograd::AutogradContext* ctx, const Tensor& input, const Tensor& outputGrad) {
			ctx->save_for_backward({input, outputGrad});
			ctx->set_materialize_grads(false);
			return RunGate(input, outputGrad);
		}

		static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
			TORCH_CHECK(!torch::GradMode::is_enabled(), "The fused SwiGLU gate has no third derivative");
			if (!gradients[0].defined())
				return {Tensor(), Tensor()};

			const torch::autograd::variable_list saved = ctx->get_saved_variables();
			const Tensor &input = saved[0], &outputGrad = saved[1];
			const Tensor cotangent = gradients[0].contiguous();
			const c10::cuda::CUDAGuard guard(input.device());
			const Tensor inputGrad = torch::empty_like(input), outputGradGrad = torch::empty_like(outputGrad);

			RocketForge::GateCurvature gate;
			gate.input = input.data_ptr<float>();
			gate.cotangent = cotangent.data_ptr<float>();
			gate.outputGrad = outputGrad.data_ptr<float>();
			gate.inputGrad = inputGrad.data_ptr<float>();
			gate.outputGradGrad = outputGradGrad.data_ptr<float>();
			gate.width = static_cast<int>(outputGrad.size(-1));
			gate.rows = outputGrad.numel() / gate.width;
			RocketForge::LaunchGateCurvature(gate, c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();

			return {inputGrad, outputGradGrad};
		}
	};

	class FusedSwiGLU : public torch::autograd::Function<FusedSwiGLU> {
	public:
		static Tensor forward(torch::autograd::AutogradContext* ctx, Tensor input) {
			ctx->save_for_backward({input});
			return RunGate(input);
		}

		static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
			auto input = ctx->get_saved_variables().front();
			if (!torch::GradMode::is_enabled())
				return {RunGate(input, gradients[0].contiguous())};
			if (input.scalar_type() == at::kFloat &&
				RocketForge::CudaModelKernelAvailable<RocketForge::CurvatureKernelStatus>(input.device(), "second derivatives"))
				return {SwiGLUInputGradient::apply(input, gradients[0].contiguous())};
			const auto halves = input.chunk(2, -1);

			// Build the SiLU derivative from differentiable operations for curvature probes.
			auto gate = halves[0].to(at::kFloat);
			auto sigmoid = gate.sigmoid();
			auto upstream = (gradients[0] * halves[1]).to(at::kFloat);
			auto gateGrad = (upstream * sigmoid * (1 + gate * (1 - sigmoid))).to(input.scalar_type());
			auto activation = (gate * sigmoid).to(input.scalar_type());
			return {torch::cat({gateGrad, gradients[0] * activation}, -1)};
		}
	};
}
#endif

torch::Tensor RocketForge::ApplySwiGLU(const torch::Tensor& projected, const torch::Tensor& bias) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	const bool biasFits = !bias.defined() ||
		(projected.dim() > 0 && bias.dim() == 1 && bias.size(0) == projected.size(-1) && bias.is_contiguous() &&
		 bias.scalar_type() == projected.scalar_type() && bias.device() == projected.device());
	const bool needsAutograd = torch::GradMode::is_enabled() && (projected.requires_grad() || (bias.defined() && bias.requires_grad()));

	// The backward pass reads the projection it saved, which would be missing the bias.
	if (projected.is_cuda() && projected.is_contiguous() && projected.dim() > 0 && projected.numel() > 0 &&
		projected.numel() <= INT_MAX - 128 && projected.size(-1) % 2 == 0 &&
		(projected.scalar_type() == at::kFloat || projected.scalar_type() == at::kBFloat16 || projected.scalar_type() == at::kHalf) &&
		biasFits && !(needsAutograd && bias.defined()) && CudaModelKernelAvailable<SwiGLUKernelStatus>(projected.device(), "SwiGLU gate")) {
		if (needsAutograd)
			return FusedSwiGLU::apply(projected);
		return RunGate(projected, {}, bias);
	}
#elif defined(RG_CUDA_SUPPORT)
	static std::once_flag notice;
	if (projected.is_cuda())
		std::call_once(notice, [] { RG_LOG("Fused CUDA model kernels were not built; models use LibTorch operators"); });
#endif
	const auto halves = (bias.defined() ? projected + bias : projected).chunk(2, -1);
	return torch::silu(halves[0]) * halves[1];
}
