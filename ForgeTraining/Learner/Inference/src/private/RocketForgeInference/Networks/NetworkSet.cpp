#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/Networks/ModelNames.h>

#include <nlohmann/json.hpp>

#include <fstream>

using namespace RocketForge;
using torch::Tensor;

namespace {
	/** Whether the checkpoint in folder saved statistics for standardizing observations. */
	bool SavedObservationStats(const std::filesystem::path& folder) {
		std::ifstream file(folder / RUNNING_STATS_FILE_NAME);
		if (!file.good())
			return false;

		const nlohmann::json stats = nlohmann::json::parse(file, nullptr, false);
		return stats.is_object() && stats.contains("obs_stat") && !stats.at("obs_stat").is_null();
	}
}

bool RocketForge::ResolvePerSlotOpponentInference(const NetworkSetConfig& config) {
	const bool needsEncoder = config.PolicyUsesEntityObservations();
	if (needsEncoder && config.inference.perSlotOpponentInference == false)
		throw std::invalid_argument("perSlotOpponentInference must be enabled for a policy with an encoder");
	return config.inference.perSlotOpponentInference.value_or(needsEncoder);
}

NetworkSet::NetworkSet(const NetworkSetConfig& config, NetworkShape shape, torch::Device device, std::unique_ptr<Model>* goalHead) :
		_inference(config.inference) {
	ResolvePerSlotOpponentInference(config);

	TORCH_CHECK(
		shape.criticNetworks >= 0 && (shape.criticNetworks || (!goalHead && !shape.histogramBins && !shape.valueTrunk)),
		"Value heads require a critic network"
	);

	ModelConfig actor = config.BuildModelConfig(config.policy);
	ModelConfig value = config.BuildModelConfig(config.critic);

	if (actor.HasEncoder() && value.HasEncoder() && shape.criticNetworks) {
		const auto groups = [](const ModelConfig& model) {
			return model.encoder ? model.encoder->input.groups : std::vector<Entity::TokenGroup>{};
		};
		if (groups(actor) != groups(value))
			throw std::invalid_argument("Policy and critic must agree on the packed observation layout");

		// Both read rows standardized once, with one set of statistics.
		if (actor.EncoderNormalizedPrefix() != value.EncoderNormalizedPrefix())
			throw std::invalid_argument("Policy and critic encoders must standardize the same observation prefix");
	}

	actor.standardizedInputs = value.standardizedInputs = config.StandardizedWidth(shape.obsSize);
	actor.numInputs = value.numInputs = shape.obsSize;
	actor.numOutputs = shape.numActions;
	value.numOutputs = shape.criticOutputs;
	if (config.sharedHead.IsValid()) {
		if (actor.HasEncoder() || (shape.criticNetworks && value.HasEncoder()))
			throw std::invalid_argument(
				"With shared layers, configure the encoder on the shared head only. The policy and critic receive its output."
			);

		ModelConfig shared = config.BuildModelConfig(config.sharedHead);
		shared.standardizedInputs = actor.standardizedInputs;
		shared.numInputs = shape.obsSize;
		shared.numOutputs = 0;
		RG_ASSERT(!shared.addOutputLayer);

		_sharedHead = std::make_unique<Model>(SHARED_HEAD_MODEL_NAME, shared, device);
		actor.numInputs = value.numInputs = shared.FeatureWidth();
		actor.readsObservation = value.readsObservation = false;
	}

	_policy = std::make_unique<Model>(POLICY_MODEL_NAME, actor, device);

	if (shape.valueTrunk) {
		if (const auto trunk = ModelManager::SplitValueTrunk(value))
			_valueTrunk = std::make_unique<Model>(VALUE_TRUNK_MODEL_NAME, *trunk, device);
	}

	// Initialize the learner-owned goal head before the numbered critics to preserve seeded weight initialization.
	std::unique_ptr<Model> goalModel;

	if (goalHead) {
		ModelConfig goal = value;

		if (!_valueTrunk) {
			goal.numInputs = shape.obsSize;
			goal.readsObservation = true;
		}

		goal.numOutputs = 1;
		goalModel = std::make_unique<Model>(GOAL_CRITIC_MODEL_NAME, goal, device);
	}

	for (int index = 0; index < shape.criticNetworks; ++index)
		_critics.push_back(std::make_unique<Model>(CriticNetworkName(index), value, device));
	if (shape.histogramBins)
		_histogram = ModelManager::MakeHistogramHead(value, shape.histogramBins, device);
	if (goalHead)
		*goalHead = std::move(goalModel);
}

NetworkSet::NetworkSet(std::unique_ptr<Model> sharedHead, std::unique_ptr<Model> policy) :
		_sharedHead(std::move(sharedHead)),
		_policy(std::move(policy)) {
	TORCH_CHECK(_policy, "A network set requires a policy");
}

Model& NetworkSet::Policy() const {
	TORCH_CHECK(_policy, "Network set has no policy");
	return *_policy;
}

Model* NetworkSet::Critic(int index) const {
	return index >= 0 && index < CriticNetworkCount() ? _critics[index].get() : nullptr;
}

std::vector<Model*> NetworkSet::Critics() const {
	std::vector<Model*> critics;
	for (const auto& critic : _critics)
		critics.push_back(critic.get());
	return critics;
}

std::vector<Model*> NetworkSet::Models() const {
	std::vector<Model*> models;

	for (Model* model : {_sharedHead.get(), _policy.get(), _valueTrunk.get()})
		if (model)
			models.push_back(model);

	for (const auto& critic : _critics)
		models.push_back(critic.get());
	if (_histogram)
		models.push_back(_histogram.get());

	return models;
}

Model* NetworkSet::Find(std::string_view name) const {
	for (Model* model : {_policy.get(), _sharedHead.get(), _valueTrunk.get(), _histogram.get()})
		if (model && model->modelName == name)
			return model;
	for (const auto& critic : _critics)
		if (critic->modelName == name)
			return critic.get();
	return nullptr;
}

NetworkSet NetworkSet::ClonePolicy() const {
	if (!_policy)
		return {};

	// Preserve the initialization order used to clone version checkpoints from the learner's random stream.
	auto policy = Policy().MakeClone();
	NetworkSet clone(_sharedHead ? _sharedHead->MakeClone() : nullptr, std::move(policy));
	clone._inference = _inference;

	for (Model* model : clone.Models()) {
		model->eval();
		for (auto& parameter : model->Parameters())
			parameter.tensor.requires_grad_(false);
	}

	return clone;
}

Tensor NetworkSet::SharedFeatures(Tensor obs) const {
	return _sharedHead ? _sharedHead->Forward(std::move(obs)) : obs;
}

Tensor NetworkSet::ValueFeatures(Tensor features) const {
	return _valueTrunk ? _valueTrunk->Forward(std::move(features)) : features;
}

Tensor NetworkSet::PolicyTrunk(Tensor features, int headDepth) const {
	return Policy().ForwardTrunk(std::move(features), headDepth);
}

Tensor NetworkSet::PolicyHead(Tensor trunk, int headDepth) const {
	return Policy().ForwardHead(std::move(trunk), headDepth);
}

std::vector<Tensor> NetworkSet::PolicyHeadParameters(int headDepth) const {
	return Policy().HeadParameters(headDepth);
}

Tensor NetworkSet::PolicyProbs(Tensor features, const Tensor& masks) const {
	return PolicyProbsFromLogits(Policy().Forward(std::move(features)), masks, _inference.temperature, _inference.minActionProbability);
}

PolicyActivations NetworkSet::PolicyWithActivations(Tensor obs) const {
	PolicyActivations result;
	if (_sharedHead)
		obs = _sharedHead->ForwardWithActivations(std::move(obs), result.hidden);
	result.logits = Policy().ForwardWithActivations(std::move(obs), result.hidden);
	return result;
}

void NetworkSet::SetInputAffine(const Tensor& affine) {
	for (Model* model : Models())
		if (model->config.readsObservation)
			model->SetInputAffine(affine);
}

void NetworkSet::Save(const std::filesystem::path& folder) const {
	for (Model* model : Models())
		model->Save(folder);

	if (_policy && !_sharedHead)
		std::filesystem::remove(folder / "SHARED_HEAD.lt");
}

void NetworkSet::ValidateCheckpoint(const std::filesystem::path& folder) const {
	if (_policy && std::filesystem::exists(folder / POLICY_FILE_NAME) &&
		bool(_sharedHead) != std::filesystem::exists(folder / "SHARED_HEAD.lt"))
		throw std::runtime_error("Checkpoint architecture mismatch: shared head configuration disagrees with " + folder.string());
}

void NetworkSet::Load(const std::filesystem::path& folder, bool includeCritic, bool allowNotExist) {
	ValidateCheckpoint(folder);
	for (Model* model : Models())
		if (includeCritic || model == _policy.get() || model == _sharedHead.get())
			model->Load(folder, allowNotExist);

	if (!_policy)
		return;

	// Dense networks saved before they standardized their own inputs hold no transform.
	const Model& reader = _sharedHead ? *_sharedHead : *_policy;

	if (reader.config.readsObservation && !reader.GetInputAffine().defined() && SavedObservationStats(folder)) {
		RG_LOG("Warning: " << folder << " trained on standardized observations, but its policy was saved without their scaling.");
		RG_LOG("\tOutside training it plays on raw observations. Training its segment again saves the scaling with the next checkpoint.");
	}
}

Tensor NetworkSet::CriticOutput(int index, Tensor valueFeatures) const {
	TORCH_CHECK(Critic(index), "Invalid critic index ", index);
	return _critics[index]->Forward(std::move(valueFeatures));
}

Tensor NetworkSet::CriticHeadsFromFeatures(Tensor valueFeatures, Tensor* disagreementSum, const CriticReadout& readout) const {
	TORCH_CHECK(!readout.UsesHistogram() || _histogram, "Live histogram requires a histogram head");
	torch::Tensor histogram;

	if (readout.UsesHistogram()) {
		histogram = ModelManager::HistogramReadout(_histogram->Forward(valueFeatures), readout.Centers());

		if (!disagreementSum || _critics.size() == 1) {
			if (disagreementSum)
				*disagreementSum = torch::Tensor();
			return histogram;
		}
	}

	// Outputs are combined in FP32: under autocast they arrive in half, where the disagreement sum over a batch can overflow.
	torch::Tensor first = CriticOutput(0, valueFeatures).to(torch::kFloat);

	if (_critics.size() == 1) {
		if (disagreementSum)
			*disagreementSum = torch::Tensor();
		return first;
	}

	std::vector<Tensor> values;

	if (disagreementSum) {
		values.reserve(_critics.size());
		values.push_back(first);
	}

	torch::Tensor total = first;

	for (size_t index = 1; index < _critics.size(); index++) {
		Tensor value = _critics[index]->Forward(valueFeatures).to(torch::kFloat);
		total = total + value;
		if (disagreementSum)
			values.push_back(std::move(value));
	}

	const torch::Tensor mean = total * (1.f / _critics.size());

	// (2/N) * sum_k |v_k - mean| per cell, so two networks report |v_1 - v_2| as the twin-critic metric always has.
	if (disagreementSum) {
		torch::Tensor spread = (values[0] - mean).abs();
		for (size_t index = 1; index < values.size(); index++)
			spread = spread + (values[index] - mean).abs();
		*disagreementSum = spread.sum() * (2.f / _critics.size());
	}

	return histogram.defined() ? histogram : mean;
}
