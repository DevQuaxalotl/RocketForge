#include "PhasedUpdate.h"

#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>

using namespace RocketForge;
using ForgeTests::PhasedUpdate;
using torch::Tensor;

namespace {
	Tensor ValidMean(const Tensor& terms, const TrainingRows& rows) {
		return (terms * rows.valid).sum() / rows.validCount;
	}
}

std::vector<TunableSetting> PhasedUpdate::Settings() {
	return {{.name = "interval", .defaultValue = 2, .minimum = 1}};
}

PhasedUpdate::PhasedUpdate(const TrainingAddOnBuild& build) :
		_valueHead(build.addHead("value", {.inputs = build.featureWidth, .outputs = 1, .layerSizes = {8}})),
		_interval(build.settings.at("interval")) {
}

void PhasedUpdate::Update(TrainingUpdate& update) {
	const auto policyLoss = [](const TrainingRows& rows) { return -ValidMean(rows.logProbs * rows.advantages, rows); };

	for (const UpdateBatch& batch : update.Shuffle())
		update.Step(batch, {.name = "policy", .criticLoss = true}, policyLoss);

	_kept.push_back(update.Rollout());
	if (_kept.size() < _interval)
		return;

	// Every rollout is held to the policy that this phase starts from, so all of them are read before the first step.
	for (UpdateRows& rows : _kept)
		rows.columns["oldProbs"] = update.PolicyProbs(rows.obs, rows.actionMasks);

	const auto distillationLoss = [this](const TrainingRows& rows) {
		const Tensor& oldProbs = rows.columns.at("oldProbs");
		const Tensor drift = (oldProbs * ((oldProbs + 1e-8f).log() - (rows.probs + 1e-8f).log())).sum(-1);
		const Tensor error = _valueHead.Forward(rows.features).flatten().to(torch::kFloat32) - rows.returns;

		return ValidMean(error.square() + drift, rows);
	};

	for (const UpdateRows& rows : _kept)
		update.Step(update.MakeBatch(rows), {.name = "distill"}, distillationLoss);

	_kept.clear();
}

REGISTER_TRAINING_ADDON("TestPhasedUpdate", ForgeTests::PhasedUpdate)
