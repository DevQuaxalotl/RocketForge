#pragma once

#include <RocketForgeInference/Networks/Model.h>

#include <torch/script.h>

namespace RocketForge {
	/** Input layout expected by a packaged TorchScript policy. */
	enum class ScriptedPolicyInput
	{
		Flat,
		PackedAttention
	};

	/**
	 * Inference-only policy backed by a public TorchScript artifact.
	 * PackedAttention splits [q, flattened kv, mask] before invoking the module.
	 */
	class ScriptedPolicyModel final : public Model {
	public:
		ScriptedPolicyModel(
			std::string artifactName,
			int obsSize,
			int numActions,
			torch::Device device,
			ScriptedPolicyInput inputLayout,
			int attentionEntities = 0);

		torch::Tensor Forward(torch::Tensor input) override;

		/** The TorchScript module has no trunk split, so only headDepth 1 is accepted and the head passes the full output through. */
		torch::Tensor ForwardTrunk(torch::Tensor input, int headDepth = 1) override;
		torch::Tensor ForwardHead(torch::Tensor trunk, int headDepth = 1) override;
		int TrunkWidth(int headDepth = 1) const override;
		std::vector<torch::Tensor> HeadParameters(int headDepth = 1) const override;

		/** Empty until the artifact is loaded. */
		std::vector<RocketForge::ModelParameter> Parameters() const override;
		void Save(std::filesystem::path folder) override;
		void Load(std::filesystem::path folder, bool allowNotExist) override;
		torch::Tensor CopyParams() const override;

		/** The clone holds a copy of the loaded module, and is unloaded when this model is. */
		std::unique_ptr<Model> MakeClone() const override;

	private:
		std::string artifactName;
		ScriptedPolicyInput inputLayout;
		int attentionEntities;
		torch::jit::script::Module module;
		bool loaded = false;
	};
}
