#include "CuriosityReward.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>

using namespace RocketForge;
using ForgeTests::CuriosityReward;
using torch::Tensor;

namespace {
	constexpr int OUTPUTS = 8, HIDDEN = 16;
	constexpr float MEAN_DECAY = 0.99f, SMALLEST_MEAN = 1e-8f;

	Model& AddHead(const TrainingAddOnBuild& build, const char* name, float learningRate) {
		return build.addHead(
			name,
			{.inputs = build.obsWidth, .outputs = OUTPUTS, .layerSizes = {HIDDEN}, .learningRate = learningRate, .readsObservations = true}
		);
	}
}

std::vector<TunableSetting> CuriosityReward::Settings() {
	return {{.name = "weight", .defaultValue = 0.01f, .minimum = 0}, {.name = "learningRate", .defaultValue = 1e-4f, .minimum = 0}};
}

CuriosityReward::CuriosityReward(const TrainingAddOnBuild& build) :
		_weight(build.settings.at("weight")),
		_predictor(AddHead(build, PREDICTOR_NAME, build.settings.at("learningRate"))),
		_target(AddHead(build, TARGET_NAME, 0)),
		_meanError(torch::zeros({})) {
	build.addState("mean_error", _meanError);
}

Tensor CuriosityReward::Errors(const Tensor& obs) {
	Tensor target;
	{
		torch::NoGradGuard noGrad;
		target = _target.Forward(obs).to(torch::kFloat32);
	}

	return (_predictor.Forward(obs).to(torch::kFloat32) - target).square().mean(1);
}

Tensor CuriosityReward::RolloutValues(const RolloutValueRows& rows) {
	return Errors(rows.obs);
}

Tensor CuriosityReward::RolloutRewards(const RolloutRewardRows& rows) {
	const Tensor mean = rows.values.mean();
	const bool first = _meanError.item<float>() == 0;
	_meanError.copy_(first ? mean : _meanError * MEAN_DECAY + mean * (1 - MEAN_DECAY));

	return rows.values / _meanError.clamp_min(SMALLEST_MEAN) * _weight;
}

Tensor CuriosityReward::Loss(const TrainingRows& rows) {
	return (Errors(rows.obs) * rows.valid).sum() / rows.validCount;
}

REGISTER_TRAINING_ADDON("TestCuriosityReward", ForgeTests::CuriosityReward)
