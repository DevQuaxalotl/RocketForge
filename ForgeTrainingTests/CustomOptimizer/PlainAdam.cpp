#include "PlainAdam.h"

#include <RocketForgeLearner/Metrics/Report.h>

using namespace RocketForge;
using ForgeTests::PlainAdam;
using torch::Tensor;

namespace {
	constexpr double FIRST_DECAY = 0.9, SECOND_DECAY = 0.999;
	constexpr float DEFAULT_EPSILON = 1e-5f;
}

std::vector<TunableSetting> PlainAdam::Settings() {
	return {{.name = "epsilon", .defaultValue = DEFAULT_EPSILON, .minimum = 0}};
}

PlainAdam::PlainAdam(const CustomOptimizerBuild& build) :
		_network(build.network),
		_epsilon(build.settings.at("epsilon")),
		_capture(build.settings.value("capture", true)),
		_rate(build.learningRate),
		_steps(torch::zeros_like(build.learningRate)) {
	build.addState("steps", _steps);

	for (size_t i = 0; i < build.parameters.size(); ++i) {
		const Tensor& weights = build.parameters[i].tensor;
		const Slot& slot = _slots.emplace_back(Slot{weights, torch::zeros_like(weights), torch::zeros_like(weights)});
		build.addState("first" + std::to_string(i), slot.first);
		build.addState("second" + std::to_string(i), slot.second);
	}
}

void PlainAdam::Step() {
	_steps.add_(1);
	const Tensor stepSize = _rate / (1 - torch::pow(FIRST_DECAY, _steps));
	const Tensor secondCorrection = (1 - torch::pow(SECOND_DECAY, _steps)).sqrt();

	for (Slot& slot : _slots) {
		const Tensor& gradient = slot.weights.grad();
		if (!gradient.defined())
			continue;

		slot.first.mul_(FIRST_DECAY).add_(gradient, 1 - FIRST_DECAY);
		slot.second.mul_(SECOND_DECAY).addcmul_(gradient, gradient, 1 - SECOND_DECAY);
		slot.weights.sub_(slot.first / (slot.second.sqrt() / secondCorrection + _epsilon) * stepSize);
	}
}

void PlainAdam::ReportMetrics(Report& report) const {
	report[STEPS_METRIC + _network] = _steps.item<double>();
	report[PASSES_METRIC + _network] = _passes;
}

REGISTER_OPTIMIZER("TestPlainAdam", ForgeTests::PlainAdam)
