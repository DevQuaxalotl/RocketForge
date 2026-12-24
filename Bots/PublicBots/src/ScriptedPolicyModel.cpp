#include "ScriptedPolicyModel.h"

#include <stdexcept>

namespace
{
	RocketForge::ModelConfig MakeScriptedConfig(int obsSize, int numActions) {
		RocketForge::PartialModelConfig partial = {};
		partial.layerSizes = { 1 };
		RocketForge::ModelConfig config(partial);
		config.numInputs = obsSize;
		config.numOutputs = numActions;
		return config;
	}
}

RocketForge::ScriptedPolicyModel::ScriptedPolicyModel(
	std::string artifactName,
	int obsSize,
	int numActions,
	torch::Device device,
	ScriptedPolicyInput inputLayout,
	int attentionEntities
) :
		Model(),
		artifactName(std::move(artifactName)),
		inputLayout(inputLayout),
		attentionEntities(attentionEntities) {
	modelName = RocketForge::POLICY_MODEL_NAME;
	this->device = device;
	config = MakeScriptedConfig(obsSize, numActions);

	if (inputLayout == ScriptedPolicyInput::PackedAttention) {
		const int expectedObsSize = 32 + attentionEntities * 24 + attentionEntities;
		if (attentionEntities <= 0 || obsSize != expectedObsSize)
			throw std::invalid_argument("ScriptedPolicyModel: invalid packed-attention dimensions");
	}
}

torch::Tensor RocketForge::ScriptedPolicyModel::Forward(torch::Tensor input) {
	if (!loaded)
		throw std::runtime_error("ScriptedPolicyModel: policy has not been loaded");
	if (input.dim() != 2 || input.size(1) != config.numInputs)
		throw std::runtime_error("ScriptedPolicyModel: policy input shape does not match the registered observation size");

	const int64_t batchSize = input.size(0);
	torch::Tensor logits;
	if (inputLayout == ScriptedPolicyInput::Flat) {
		logits = module.forward({ input }).toTensor();
	} else {
		torch::Tensor q = input.slice(1, 0, 32).reshape({ batchSize, 1, 32 });
		const int64_t kvEnd = 32 + (int64_t)attentionEntities * 24;
		torch::Tensor kv = input.slice(1, 32, kvEnd).reshape({ batchSize, attentionEntities, 24 });
		torch::Tensor mask = input.slice(1, kvEnd).reshape({ batchSize, attentionEntities });
		logits = module.forward({
			c10::ivalue::Tuple::create({
				std::move(q),
				std::move(kv),
				std::move(mask)
			})
		}).toTensor();
	}

	if (logits.dim() != 2
		|| logits.size(0) != batchSize
		|| logits.size(1) != config.numOutputs) {
		throw std::runtime_error(
			"ScriptedPolicyModel: policy output shape does not match the registered action count");
	}
	return logits;
}

std::vector<RocketForge::ModelParameter> RocketForge::ScriptedPolicyModel::Parameters() const {
	std::vector<RocketForge::ModelParameter> result;
	if (loaded)
		for (const auto& parameter : module.parameters())
			result.push_back({parameter, RocketForge::ParameterRole::Hidden});
	return result;
}

torch::Tensor RocketForge::ScriptedPolicyModel::ForwardTrunk(torch::Tensor input, int headDepth) {
	TrunkWidth(headDepth);
	return Forward(std::move(input));
}

int RocketForge::ScriptedPolicyModel::TrunkWidth(int headDepth) const {
	TORCH_CHECK(headDepth == 1, "Scripted model ", modelName, " only exposes its complete policy forward");
	return config.numOutputs;
}

torch::Tensor RocketForge::ScriptedPolicyModel::ForwardHead(torch::Tensor trunk, int headDepth) {
	TrunkWidth(headDepth);
	return trunk;
}

std::vector<torch::Tensor> RocketForge::ScriptedPolicyModel::HeadParameters(int headDepth) const {
	TrunkWidth(headDepth);
	return {};
}

void RocketForge::ScriptedPolicyModel::Save(std::filesystem::path) {
	throw std::runtime_error("ScriptedPolicyModel: inference-only policies cannot be saved as trainable models");
}

void RocketForge::ScriptedPolicyModel::Load(std::filesystem::path folder, bool allowNotExist) {
	const std::filesystem::path path = folder / artifactName;
	if (!std::filesystem::exists(path)) {
		if (allowNotExist)
			return;
		throw std::runtime_error("ScriptedPolicyModel: artifact not found: " + path.string());
	}

	module = torch::jit::load(path.string(), device);
	module.eval();
	loaded = true;
}

std::unique_ptr<RocketForge::Model> RocketForge::ScriptedPolicyModel::MakeClone() const {
	auto copy =
		std::make_unique<ScriptedPolicyModel>(artifactName, config.numInputs, config.numOutputs, device, inputLayout, attentionEntities);

	if (loaded) {
		copy->module = module.clone();
		copy->loaded = true;
	}

	return copy;
}

torch::Tensor RocketForge::ScriptedPolicyModel::CopyParams() const {
	throw std::runtime_error("ScriptedPolicyModel: inference-only policies do not expose trainable parameters");
}
