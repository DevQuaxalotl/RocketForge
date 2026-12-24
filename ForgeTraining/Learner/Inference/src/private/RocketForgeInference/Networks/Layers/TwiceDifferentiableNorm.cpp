#include <RocketForgeInference/Networks/Layers/TwiceDifferentiableNorm.h>
#include <torch/nn/functional/normalization.h>

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <RocketForgeInference/Kernels/CurvatureKernels.cuh>
#include <ATen/ops/native_layer_norm.h>
#include <ATen/ops/native_layer_norm_backward.h>
#include <torch/autograd.h>
#endif

using torch::Tensor;

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
namespace {
	using torch::autograd::AutogradContext;
	using torch::autograd::variable_list;

	// A custom autograd function takes a tensor that may be undefined only as an optional.
	using OptionalTensor = std::optional<Tensor>;

	OptionalTensor Optional(const Tensor& tensor) {
		return tensor.defined() ? OptionalTensor(tensor) : std::nullopt;
	}

	/** The gradient of a norm's input, as a function of the input, the scale and the output's gradient. */
	class NormInputGradient : public torch::autograd::Function<NormInputGradient> {
	public:
		static Tensor forward(
			AutogradContext* context,
			const Tensor& input,
			const OptionalTensor& scale,
			const Tensor& outputGrad,
			const Tensor& mean,
			const Tensor& inverseDeviation,
			double epsilon
		) {
			context->save_for_backward({input, scale.value_or(Tensor()), outputGrad});
			context->saved_data["epsilon"] = epsilon;
			context->set_materialize_grads(false);

			const std::array<bool, 3> onlyInput = {true, false, false};
			return std::get<0>(at::native_layer_norm_backward(
				outputGrad,
				input,
				{input.size(-1)},
				mean,
				inverseDeviation,
				scale,
				/*bias=*/std::nullopt,
				onlyInput
			));
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			TORCH_CHECK(!torch::GradMode::is_enabled(), "The fused layer norm has no third derivative");
			variable_list result(6);
			if (!gradients[0].defined())
				return result;

			const variable_list saved = context->get_saved_variables();
			const Tensor &input = saved[0], &scale = saved[1], &outputGrad = saved[2];
			const Tensor cotangent = gradients[0].contiguous();
			const c10::cuda::CUDAGuard guard(input.device());
			const Tensor inputGrad = torch::empty_like(input), outputGradGrad = torch::empty_like(input);

			RocketForge::NormCurvature norm;
			norm.input = input.data_ptr<float>();
			norm.outputGrad = outputGrad.data_ptr<float>();
			norm.cotangent = cotangent.data_ptr<float>();
			norm.inputGrad = inputGrad.data_ptr<float>();
			norm.outputGradGrad = outputGradGrad.data_ptr<float>();
			norm.width = static_cast<int>(input.size(-1));
			norm.rows = input.numel() / norm.width;
			norm.epsilon = static_cast<float>(context->saved_data["epsilon"].toDouble());

			Tensor scalePartials;

			if (scale.defined()) {
				scalePartials = torch::empty({RocketForge::NormCurvatureGroups(norm.rows), norm.width}, input.options());
				norm.scale = scale.data_ptr<float>();
				norm.scalePartials = scalePartials.data_ptr<float>();
			}

			RocketForge::LaunchNormCurvature(norm, c10::cuda::getCurrentCUDAStream());
			C10_CUDA_KERNEL_LAUNCH_CHECK();

			result[0] = inputGrad;
			if (scale.defined())
				result[1] = scalePartials.sum(0);
			result[2] = outputGradGrad;

			return result;
		}
	};

	class NormFunction : public torch::autograd::Function<NormFunction> {
	public:
		static Tensor forward(
			AutogradContext* context,
			const Tensor& input,
			const OptionalTensor& scale,
			const OptionalTensor& shift,
			double epsilon
		) {
			auto [output, mean, inverseDeviation] = at::native_layer_norm(input, {input.size(-1)}, scale, shift, epsilon);
			context->save_for_backward({input, scale.value_or(Tensor()), shift.value_or(Tensor()), mean, inverseDeviation});
			context->saved_data["epsilon"] = epsilon;
			context->set_materialize_grads(false);
			return output;
		}

		static variable_list backward(AutogradContext* context, variable_list gradients) {
			variable_list result(4);
			if (!gradients[0].defined())
				return result;

			const variable_list saved = context->get_saved_variables();
			const Tensor &input = saved[0], &scale = saved[1], &shift = saved[2], &mean = saved[3], &inverseDeviation = saved[4];
			const Tensor outputGrad = gradients[0].contiguous();
			const double epsilon = context->saved_data["epsilon"].toDouble();
			const bool needsScale = scale.defined() && context->needs_input_grad(1);
			const bool needsShift = shift.defined() && context->needs_input_grad(2);

			if (!torch::GradMode::is_enabled()) {
				const std::array<bool, 3> needed = {context->needs_input_grad(0), needsScale, needsShift};
				std::tie(result[0], result[1], result[2]) =
					at::native_layer_norm_backward(outputGrad, input, {input.size(-1)}, mean, inverseDeviation, scale, shift, needed);
				return result;
			}

			if (context->needs_input_grad(0))
				result[0] = NormInputGradient::apply(input, Optional(scale), outputGrad, mean, inverseDeviation, epsilon);

			// The scale's and shift's gradients come from operators, so a caller can differentiate them too.
			if (needsScale) {
				const Tensor normalized = torch::layer_norm(input, {input.size(-1)}, {}, {}, epsilon);
				result[1] = (outputGrad * normalized).sum_to_size(scale.sizes());
			}

			if (needsShift)
				result[2] = outputGrad.sum_to_size(shift.sizes());

			return result;
		}
	};

	bool FitsNorm(const Tensor& input, const Tensor& scale, const Tensor& shift) {
		const auto fits = [&](const Tensor& parameter) {
			return !parameter.defined() ||
				(parameter.dim() == 1 && parameter.size(0) == input.size(-1) && parameter.is_contiguous() &&
				 parameter.scalar_type() == at::kFloat && parameter.device() == input.device());
		};

		return input.is_cuda() && input.scalar_type() == at::kFloat && input.dim() >= 2 && input.numel() > 0 &&
			input.size(-1) <= RocketForge::CURVATURE_MAX_NORM_WIDTH && scale.defined() == shift.defined() && fits(scale) && fits(shift);
	}
}
#endif

Tensor RocketForge::NormalizeTwiceDifferentiable(const Tensor& input, const Tensor& scale, const Tensor& shift, double epsilon) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	if (torch::GradMode::is_enabled() && FitsNorm(input, scale, shift) &&
		CudaModelKernelAvailable<CurvatureKernelStatus>(input.device(), "second derivatives"))
		return NormFunction::apply(input.contiguous(), Optional(scale), Optional(shift), epsilon);
#endif

	return torch::layer_norm(input, {input.size(-1)}, scale, shift, epsilon);
}
