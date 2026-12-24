#include "OwnPpoUpdate.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>

using namespace RocketForge;
using ForgeTests::OwnPpoUpdate;
using torch::Tensor;

std::vector<TunableSetting> OwnPpoUpdate::Settings() {
	return {{.name = "epochs", .defaultValue = 2, .minimum = 1}, {.name = "clipRange", .defaultValue = 0.2f, .minimum = 0}};
}

OwnPpoUpdate::OwnPpoUpdate(const TrainingAddOnBuild& build) :
		_epochs(build.settings.at("epochs")),
		_clipRange(build.settings.at("clipRange")) {
}

void OwnPpoUpdate::Update(TrainingUpdate& update) {
	const UpdateStep step{.criticLoss = true};

	const auto policyLoss = [this](const TrainingRows& rows) {
		const Tensor ratio = (rows.logProbs - rows.rolloutLogProbs).exp();
		const Tensor clipped = ratio.clamp(1 - _clipRange, 1 + _clipRange);
		const Tensor terms = -torch::min(ratio * rows.advantages, clipped * rows.advantages);
		const Tensor bonus = rows.entropies * rows.entropyScale;

		return (terms * rows.valid).sum() / rows.validCount - (bonus * rows.valid).sum() / rows.validCount;
	};

	for (int epoch = 0; epoch < _epochs; ++epoch)
		for (const UpdateBatch& batch : update.Shuffle())
			update.Step(batch, step, policyLoss);
}

REGISTER_TRAINING_ADDON("TestOwnPpoUpdate", ForgeTests::OwnPpoUpdate)
