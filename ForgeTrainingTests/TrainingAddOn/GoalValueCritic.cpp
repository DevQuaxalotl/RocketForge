#include "GoalValueCritic.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalAdvantages.h>

#include <cmath>
#include <set>
#include <stdexcept>
#include <string>

using namespace RocketForge;
using ForgeTests::GoalValueCritic;
using torch::Tensor;

namespace {
	constexpr float DEFAULT_GOAL_VALUE = 1.f;
	constexpr float DEFAULT_BETA = 0.25f;
	constexpr float DEFAULT_GAMMA_AT_EIGHT_TICKS = 0.9994f;
	constexpr float DEFAULT_LEARNING_RATE = 4.5e-5f;
	constexpr int DEFAULT_HIDDEN = 64;
	constexpr double GAMMA_TICKS = 8;

	// What RocketForge's own goal critic reports under, which this add-on's copies of those metrics replace with its own prefix.
	const std::string STOCK_METRIC_PREFIX = "Goal Critic/";

	std::invalid_argument BadSetting(const std::string& problem) {
		return std::invalid_argument(std::string(GoalValueCritic::NAME) + " " + problem);
	}

	// Settings are saved with the setup, so a misspelled one is refused instead of silently training with the default.
	void RequireKnownSettings(const nlohmann::json& settings) {
		static const std::set<std::string> known = {"goalValue", "beta", "gammaAtEightTicks", "layers", "learningRate"};

		for (const auto& [key, value] : settings.items())
			if (!known.contains(key))
				throw BadSetting("has no setting \"" + key + "\"");
	}

	// Both teams must use the same magnitude so their rewards sum to zero.
	// A bot can use the game state here to set the goal's value.
	float GoalValue(const RLGC::GameState&, float goalValue) {
		return goalValue;
	}

	float Gamma(const TrainingAddOnBuild& build) {
		const float perEightTicks = build.settings.value("gammaAtEightTicks", DEFAULT_GAMMA_AT_EIGHT_TICKS);
		if (!(perEightTicks > 0 && perEightTicks <= 1))
			throw BadSetting("needs a gammaAtEightTicks above 0 and at most 1");

		return static_cast<float>(std::pow(static_cast<double>(perEightTicks), build.tickSkip / GAMMA_TICKS));
	}

	// The first setting the constructor reads, so it checks the settings' names before any of them is used.
	float Beta(const TrainingAddOnBuild& build) {
		RequireKnownSettings(build.settings);
		const float beta = build.settings.value("beta", DEFAULT_BETA);
		if (!(beta >= 0) || !std::isfinite(beta))
			throw BadSetting("needs a beta of zero or more");

		return beta;
	}

	Model& AddHead(const TrainingAddOnBuild& build) {
		TrainingHeadConfig head;
		head.inputs = build.valueFeatureWidth;
		head.outputs = 1;
		head.layerSizes = build.settings.value("layers", std::vector<int>{DEFAULT_HIDDEN});
		head.learningRate = build.settings.value("learningRate", DEFAULT_LEARNING_RATE);

		return build.addHead(GoalValueCritic::HEAD_NAME, head);
	}
}

GoalValueCritic::GoalValueCritic(const TrainingAddOnBuild& build) :
		_beta(Beta(build)),
		_gamma(Gamma(build)),
		_lambda(build.gaeLambda),
		_head(AddHead(build)),
		_errorTotal(torch::zeros({}, torch::TensorOptions().device(build.device))),
		_rowTotal(torch::zeros({}, torch::TensorOptions().device(build.device))) {
	const float goalValue = build.settings.value("goalValue", DEFAULT_GOAL_VALUE);
	const auto readGoal =
		[goalValue](const RLGC::Player& player, const RLGC::GameState& state, std::optional<RocketSim::Team> concedingTeam) {
			if (!concedingTeam)
				return 0.f;

			const float value = GoalValue(state, goalValue);

			return player.team == *concedingTeam ? -value : value;
		};
	build.addLabel(LABEL_NAME, readGoal);
}

Tensor GoalValueCritic::RolloutValues(const RolloutValueRows& rows) {
	return _head.Forward(rows.valueFeatures).flatten();
}

void GoalValueCritic::PrepareRollout(RolloutRows& rows) {
	const std::vector<GoalCriticRow> goalRows = GoalCriticRows(rows.labels.at(LABEL_NAME), rows.arenaSteps, rows.orange);
	Report metrics;
	rows.columns[TARGET_COLUMN] =
		PrepareGoalCritic(goalRows, rows.terminals, rows.values, rows.truncValues, _gamma, _lambda, _beta, rows.advantages, metrics);

	for (const auto& [name, value] : metrics.data)
		if (name.starts_with(STOCK_METRIC_PREFIX))
			rows.report[METRIC_PREFIX + name.substr(STOCK_METRIC_PREFIX.size())] = value;
}

Tensor GoalValueCritic::Loss(const TrainingRows& rows) {
	// The head runs in the training precision; the arithmetic after it is FP32, where a square can't overflow a 16-bit float.
	const Tensor predicted = _head.Forward(rows.valueFeatures).flatten().to(torch::kFloat32);
	const Tensor error = (predicted - rows.columns.at(TARGET_COLUMN)).square() * rows.valid.flatten();

	_errorTotal.add_(error.detach().sum());
	_rowTotal.add_(rows.valid.sum());

	return error.sum() / rows.validCount;
}

void GoalValueCritic::FinishUpdate(Report& report) {
	report[std::string(METRIC_PREFIX) + "Loss"] = (_errorTotal / _rowTotal.clamp_min(1)).item<double>();
	_errorTotal.zero_();
	_rowTotal.zero_();
}

// The registered name is saved with every setup that uses the add-on, so it is written out here instead of read from NAME.
REGISTER_TRAINING_ADDON("TestGoalValueCritic", ForgeTests::GoalValueCritic)
