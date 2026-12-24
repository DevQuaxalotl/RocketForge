#include "GatedRowEncoder.h"

#include <RocketForgeInference/Networks/Layers/LinearInitialization.h>

#include <c10/core/impl/LocalDispatchKeySet.h>
#include <torch/autograd.h>
#include <atomic>
#include <optional>

// RocketForgeInference defines both for everything that links it, when the build has the model kernels.
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include "RowGateKernel.cuh"
#include <RocketForgeInference/Kernels/CudaModelKernelSupport.h>
#include <climits>
#endif

using namespace ForgeTests;
using RocketForge::EncoderShape;
using torch::Tensor;

// The name is written out, as a bot writes it: a source package finds an encoder's file by this text.
REGISTER_ENCODER("TestGatedRowEncoder", GatedRowEncoder)

namespace {
	std::atomic<int> g_kernelGates = 0, g_kernelBackwards = 0;

	int PositiveSetting(const nlohmann::json& settings, const char* key) {
		if (!settings.contains(key) || !settings[key].is_number_integer() || settings[key].get<int>() <= 0)
			throw std::invalid_argument(std::string(GatedRowEncoderImpl::NAME) + " needs a positive integer \"" + key + "\"");

		return settings[key].get<int>();
	}

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
	// The kernels' name for a tensor type, or nothing for a type they aren't compiled for.
	std::optional<cudaDataType> KernelType(at::ScalarType type) {
		switch (type) {
		case at::kFloat:
			return CUDA_R_32F;
		case at::kHalf:
			return CUDA_R_16F;
		case at::kBFloat16:
			return CUDA_R_16BF;
		default:
			return std::nullopt;
		}
	}

	bool KernelFits(const Tensor& projected) {
		return projected.is_cuda() && KernelType(projected.scalar_type()) && projected.dim() == 2 && projected.is_contiguous() &&
			projected.numel() > 0 && projected.size(1) <= INT_MAX &&
			RocketForge::CudaModelKernelAvailable<RowGateKernelStatus>(projected.device(), "test row gate");
	}

	Tensor RunGate(const Tensor& projected) {
		c10::cuda::CUDAGuard guard(projected.device());
		const int64_t width = projected.size(1) / 2;
		Tensor gated = torch::empty({projected.size(0), width}, projected.options());
		LaunchRowGate(
			projected.data_ptr(),
			gated.data_ptr(),
			projected.size(0),
			static_cast<int>(width),
			*KernelType(projected.scalar_type()),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		++g_kernelGates;
		return gated;
	}

	Tensor RunGateBackward(const Tensor& projected, const Tensor& gatedGrad) {
		c10::cuda::CUDAGuard guard(projected.device());
		Tensor projectedGrad = torch::empty_like(projected);
		LaunchRowGateBackward(
			projected.data_ptr(),
			gatedGrad.data_ptr(),
			projectedGrad.data_ptr(),
			projected.size(0),
			static_cast<int>(projected.size(1) / 2),
			*KernelType(projected.scalar_type()),
			c10::cuda::getCurrentCUDAStream()
		);
		C10_CUDA_KERNEL_LAUNCH_CHECK();
		++g_kernelBackwards;
		return projectedGrad;
	}

	// The gate as one autograd step, so the update runs the forward kernel and its backward kernel.
	struct GateFunction : torch::autograd::Function<GateFunction> {
		static Tensor forward(torch::autograd::AutogradContext* context, const Tensor& projected) {
			context->save_for_backward({projected});
			return RunGate(projected);
		}

		static torch::autograd::variable_list backward(
			torch::autograd::AutogradContext* context,
			torch::autograd::variable_list gradients
		) {
			const Tensor projected = context->get_saved_variables()[0];
			const Tensor gatedGrad = gradients[0].to(projected.scalar_type());

			// A gradient that will itself be differentiated, as the Fisher penalty's is, needs operators that have a derivative.
			if (torch::GradMode::is_enabled()) {
				const std::vector<Tensor> halves = projected.chunk(2, -1);
				const Tensor sigmoid = torch::sigmoid(halves[0]);
				const Tensor gateGrad = gatedGrad * halves[1] * sigmoid * (1 + halves[0] * (1 - sigmoid));
				return {torch::cat({gateGrad, gatedGrad * torch::silu(halves[0])}, -1)};
			}

			return {RunGateBackward(projected, gatedGrad.contiguous())};
		}
	};
#endif

	// SwiGLU of a projection that holds its gate channels first, then as many value channels.
	Tensor Gate(const Tensor& projected) {
#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)

		// Collection and play record no gradient, so they skip the autograd step and its saved input.
		if (KernelFits(projected))
			return projected.requires_grad() ? GateFunction::apply(projected) : RunGate(projected);
#endif

		const std::vector<Tensor> halves = projected.chunk(2, -1);
		return torch::silu(halves[0]) * halves[1];
	}
}

EncoderShape ForgeTests::GatedRowEncoderImpl::Describe(const nlohmann::json& settings) {
	return {.outputWidth = PositiveSetting(settings, "width"), .normalizedPrefix = PositiveSetting(settings, "prefix")};
}

ForgeTests::GatedRowEncoderImpl::GatedRowEncoderImpl(const RocketForge::EncoderBuild& build) {
	const int width = Describe(build.settings).outputWidth;
	_projection = register_module("projection", RocketForge::MakeLinear(build.obsWidth, 2 * width, build.generator));
}

Tensor ForgeTests::GatedRowEncoderImpl::forward(Tensor rows) {
	return Gate(_projection(rows));
}

Tensor ForgeTests::GatedRowEncoderImpl::ForwardWithActivations(Tensor rows, std::vector<Tensor>& hidden) {
	Tensor features = Gate(_projection(rows));
	hidden.push_back(features);
	return features;
}

std::vector<RocketForge::ReducibleWeight> ForgeTests::GatedRowEncoderImpl::ReducibleWeights() const {
	return {{_projection->weight}, {_projection->bias}};
}

Tensor ForgeTests::GatedRowEncoderImpl::ForwardReduced(Tensor rows, at::TensorList weights) {
	// The copies are already in the autocast type, so autocast has nothing left to convert.
	c10::impl::ExcludeDispatchKeyGuard noAutocast(c10::autocast_dispatch_keyset);
	return Gate(torch::linear(rows.to(weights[0].scalar_type()), weights[0], weights[1]));
}

int ForgeTests::GatedRowEncoderImpl::KernelGateCount() {
	return g_kernelGates;
}

int ForgeTests::GatedRowEncoderImpl::KernelBackwardCount() {
	return g_kernelBackwards;
}
