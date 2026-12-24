#pragma once

#include <RocketForgeInference/Networks/Encoders/EncoderRegistry.h>

#include <torch/nn/module.h>
#include <torch/nn/modules/linear.h>

namespace ForgeTests {
	/**
	 * A complete custom encoder, written as a bot would write its own:
	 * one gated projection of each observation row, with every optional hook,
	 * and CUDA kernels of its own for the gate and the gate's backward pass.
	 * Settings: "width", the feature width, and "prefix", how many leading observation features are standardized.
	 */
	class GatedRowEncoderImpl : public torch::nn::Module, public RocketForge::Encoder {
	public:
		/** The name it registers under. */
		static constexpr const char* NAME = "TestGatedRowEncoder";

		static RocketForge::EncoderShape Describe(const nlohmann::json& settings);
		explicit GatedRowEncoderImpl(const RocketForge::EncoderBuild& build);

		torch::Tensor forward(torch::Tensor rows);
		torch::Tensor ForwardWithActivations(torch::Tensor rows, std::vector<torch::Tensor>& hidden) override;
		std::vector<RocketForge::ReducibleWeight> ReducibleWeights() const override;
		torch::Tensor ForwardReduced(torch::Tensor rows, at::TensorList weights) override;

		/** How many gates the kernel has run in this process, by which a test tells the kernel path from the LibTorch one. */
		static int KernelGateCount();

		/** How many of the gate's backward passes the backward kernel has run in this process. */
		static int KernelBackwardCount();

	private:
		torch::nn::Linear _projection{nullptr};
	};

	TORCH_MODULE(GatedRowEncoder);
}
