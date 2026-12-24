#include "ReturnProbe.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>

#include <algorithm>
#include <stdexcept>
#include <string>

using namespace RocketForge;
using torch::Tensor;

namespace {
	// Settings are saved with the setup, so a misspelled one is refused instead of silently training with the default.
	void RequireKnownSettings(const nlohmann::json& settings) {
		const std::vector<TunableSetting> known = ForgeTests::ReturnProbe::Settings();

		for (const auto& [key, value] : settings.items()) {
			const auto sameName = [&](const TunableSetting& setting) { return setting.name == key; };
			if (std::none_of(known.begin(), known.end(), sameName))
				throw std::invalid_argument(std::string(ForgeTests::ReturnProbe::NAME) + " has no setting \"" + key + "\"");
		}
	}

	Model& AddHead(const TrainingAddOnBuild& build) {
		RequireKnownSettings(build.settings);

		TrainingHeadConfig head;
		head.inputs = build.featureWidth;
		head.outputs = 1;
		head.layerSizes = {build.settings.at("hidden").get<int>()};
		head.learningRate = build.settings.at("learningRate");
		return build.addHead(ForgeTests::ReturnProbe::HEAD_NAME, head);
	}
}

std::vector<TunableSetting> ForgeTests::ReturnProbe::Settings() {
	return {
		{.name = "coefficient", .defaultValue = 0.5f, .minimum = 0},
		{.name = "hidden", .defaultValue = 16, .minimum = 1},
		{.name = "learningRate", .defaultValue = 1e-3f, .minimum = 0},
		{.name = "capture", .defaultValue = true}
	};
}

ForgeTests::ReturnProbe::ReturnProbe(const TrainingAddOnBuild& build) :
		_coefficient(build.settings.at("coefficient")),
		_capture(build.settings.at("capture")),
		_head(AddHead(build)),
		_errorTotal(torch::zeros({}, torch::TensorOptions().device(build.device))),
		_rowTotal(torch::zeros({}, torch::TensorOptions().device(build.device))) {
}

Tensor ForgeTests::ReturnProbe::Loss(const TrainingRows& rows) {
	// The head runs in the training precision; the arithmetic after it is FP32, where a square can't overflow a 16-bit float.
	const Tensor predicted = _head.Forward(rows.features).flatten().to(torch::kFloat);
	const Tensor error = (predicted - rows.returns.flatten().to(torch::kFloat)).square() * rows.valid.flatten();

	_errorTotal.add_(error.detach().sum());
	_rowTotal.add_(rows.valid.sum());

	return error.sum() / rows.validCount * _coefficient;
}

void ForgeTests::ReturnProbe::FinishUpdate(Report& report) {
	report[LOSS_METRIC] = (_errorTotal / _rowTotal.clamp_min(1)).item<double>();
	_errorTotal.zero_();
	_rowTotal.zero_();
}

// The registered name is saved with every setup that uses the add-on, so it is written out here instead of read from NAME.
REGISTER_TRAINING_ADDON("TestReturnProbe", ForgeTests::ReturnProbe)
