#include "OwnValueCritic.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/Advantages/GAE.h>

using namespace RocketForge;
using ForgeTests::OwnValueCritic;
using torch::Tensor;

namespace {
	constexpr int DEFAULT_HIDDEN = 64;
	constexpr float DEFAULT_LEARNING_RATE = 3e-4f;

	Model& AddHead(const TrainingAddOnBuild& build) {
		TrainingHeadConfig head;
		head.inputs = build.featureWidth;
		head.outputs = 1;
		head.layerSizes = build.settings.value("layers", std::vector<int>{DEFAULT_HIDDEN});
		head.learningRate = build.settings.value("learningRate", DEFAULT_LEARNING_RATE);

		return build.addHead(OwnValueCritic::HEAD_NAME, head);
	}
}

OwnValueCritic::OwnValueCritic(const TrainingAddOnBuild& build) :
		_gamma(build.gaeGamma),
		_lambda(build.gaeLambda),
		_rewardClipRange(build.rewardClipRange),
		_head(AddHead(build)) {
}

// Without a critic there is no trunk, so the value features are the features the policy reads.
Tensor OwnValueCritic::RolloutValues(const RolloutValueRows& rows) {
	return _head.Forward(rows.valueFeatures).flatten();
}

void OwnValueCritic::PrepareRollout(RolloutRows& rows) {
	Tensor advantages, targets, returns;
	float clippedShare;
	GAE::Compute(
		rows.rewards,
		rows.terminals,
		rows.values,
		rows.truncValues,
		advantages,
		targets,
		returns,
		clippedShare,
		_gamma,
		_lambda,
		rows.returnScale,
		_rewardClipRange
	);
	rows.advantages = advantages;
	rows.columns[TARGET_COLUMN] = targets;
}

Tensor OwnValueCritic::Loss(const TrainingRows& rows) {
	const Tensor predicted = _head.Forward(rows.features).flatten().to(torch::kFloat32);
	const Tensor error = (predicted - rows.columns.at(TARGET_COLUMN)).square() * rows.valid;

	return error.sum() / rows.validCount;
}

REGISTER_TRAINING_ADDON("TestOwnValueCritic", ForgeTests::OwnValueCritic)
