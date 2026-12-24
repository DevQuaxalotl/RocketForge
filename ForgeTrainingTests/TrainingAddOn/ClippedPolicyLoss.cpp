#include "ClippedPolicyLoss.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>

using namespace RocketForge;
using ForgeTests::ClippedPolicyLoss;
using torch::Tensor;

std::vector<TunableSetting> ClippedPolicyLoss::Settings() {
	return {{.name = "clipRange", .defaultValue = 0.2f, .minimum = 0}};
}

ClippedPolicyLoss::ClippedPolicyLoss(const TrainingAddOnBuild& build) : _clipRange(build.settings.at("clipRange")) {
}

Tensor ClippedPolicyLoss::PolicyLoss(const TrainingRows& rows) {
	const Tensor ratio = (rows.logProbs - rows.rolloutLogProbs).exp();
	const Tensor clipped = ratio.clamp(1 - _clipRange, 1 + _clipRange);

	return -torch::min(ratio * rows.advantages, clipped * rows.advantages);
}

REGISTER_TRAINING_ADDON("TestClippedPolicyLoss", ForgeTests::ClippedPolicyLoss)
