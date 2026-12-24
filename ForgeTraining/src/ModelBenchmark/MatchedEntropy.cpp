#include "MatchedEntropy.h"

#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace RocketForgeTraining;
using namespace RocketForgeTraining::ModelBenchmarkInternal;

namespace {
	// Far enough apart that any trained policy's target lies inside: entropy is near zero at the low end and near maximal at the high end.
	constexpr float MIN_TEMPERATURE = 0.01f;
	constexpr float MAX_TEMPERATURE = 10.0f;

	// Each step halves the log-temperature interval, so 40 steps resolve the temperature far below any measurable effect on play.
	constexpr int BISECTION_STEPS = 40;

	// Calibration reads probabilities as the games sample them, with no probability floor.
	constexpr float NO_PROBABILITY_FLOOR = 0.0f;

	struct CalibrationRows {
		torch::Tensor obs;
		torch::Tensor actionMasks;
	};

	// One row per car per state: what the model sees on the first decision of a game that starts there.
	CalibrationRows BuildCalibrationRows(const LoadedModel& model, const StartLibrary& library, RocketSim::EngineId engine) {
		std::unique_ptr<RocketSim::Arena> arena =
			RocketForge::MakePolicyMatchArena(library.teamSize, model.carConfig, model.carConfig, engine);
		std::unique_ptr<RLGC::ObsBuilder> obsBuilder(model.agent->MakeConfiguredObsBuilder());
		std::unique_ptr<RLGC::ActionParser> actionParser(model.agent->MakeActionParser());

		std::vector<float> obs;
		std::vector<uint8_t> masks;
		RLGC::FList obsScratch;
		int rows = 0;

		for (const RocketForge::PolicyMatchSnapshot& snapshot : library.states) {
			RocketForge::ApplyPolicyMatchSnapshot(arena.get(), snapshot);
			const RLGC::GameState state(arena.get());
			obsBuilder->Reset(state);

			for (const RLGC::Player& player : state.players) {
				obsBuilder->BuildObsInto(player, state, obsScratch);
				if ((int)obsScratch.size() != model.obsSize)
					throw std::runtime_error("ModelBenchmark: " + model.name + "'s observation builder gave an unexpected size.");

				obs.insert(obs.end(), obsScratch.begin(), obsScratch.end());

				const std::vector<uint8_t> mask = actionParser->LegalActions(player, state);
				if ((int)mask.size() != model.numActions)
					throw std::runtime_error("ModelBenchmark: " + model.name + "'s action parser gave an unexpected mask size.");

				masks.insert(masks.end(), mask.begin(), mask.end());
				rows++;
			}
		}

		CalibrationRows result;
		result.obs = torch::from_blob(obs.data(), {rows, model.obsSize}, torch::kFloat).clone();
		result.actionMasks = torch::from_blob(masks.data(), {rows, model.numActions}, torch::kUInt8).clone();
		return result;
	}
}

float ModelBenchmarkInternal::MeanEntropyShare(const torch::Tensor& probs, const torch::Tensor& actionMasks) {
	const torch::Tensor validCounts = actionMasks.to(torch::kFloat).sum(-1);
	const torch::Tensor hasChoice = validCounts > 1;
	if (!hasChoice.any().item<bool>())
		return 0.0f;

	// xlogy gives 0 for zero probabilities, so masked actions add nothing.
	const torch::Tensor entropy = -torch::xlogy(probs, probs).sum(-1);
	const torch::Tensor shares = entropy.index({hasChoice}) / validCounts.index({hasChoice}).log();
	return shares.mean().item<float>();
}

float ModelBenchmarkInternal::SolveMatchedTemperature(const std::function<float(float)>& entropyAt, float target) {
	float lowLog = std::log(MIN_TEMPERATURE);
	float highLog = std::log(MAX_TEMPERATURE);

	if (entropyAt(MIN_TEMPERATURE) >= target)
		return MIN_TEMPERATURE;

	if (entropyAt(MAX_TEMPERATURE) <= target)
		return MAX_TEMPERATURE;

	for (int step = 0; step < BISECTION_STEPS; step++) {
		const float midLog = 0.5f * (lowLog + highLog);
		if (entropyAt(std::exp(midLog)) < target)
			lowLog = midLog;
		else
			highLog = midLog;
	}

	return std::exp(0.5f * (lowLog + highLog));
}

MatchedTemperature ModelBenchmarkInternal::CalibrateMatchedTemperature(
	const LoadedModel& model,
	const StartLibrary& library,
	RocketSim::EngineId engine,
	const torch::Device& device,
	float target
) {
	RG_NO_GRAD;

	if (!model.modelSet)
		throw std::runtime_error("ModelBenchmark: " + model.name + "'s networks must load before its temperature is matched.");

	const CalibrationRows rows = BuildCalibrationRows(model, library, engine);
	const torch::Tensor obs = rows.obs.to(device);
	const torch::Tensor actionMasks = rows.actionMasks.to(device);

	auto entropyAt = [&](float temperature) {
		const torch::Tensor probs =
			RocketForge::ModelManager::InferPolicyProbsFromModels(*model.modelSet, obs, actionMasks, temperature, NO_PROBABILITY_FLOOR);
		return MeanEntropyShare(probs, actionMasks);
	};

	MatchedTemperature result;
	result.naturalEntropy = entropyAt(1.0f);
	result.temperature = SolveMatchedTemperature(entropyAt, target);
	result.matchedEntropy = entropyAt(result.temperature);
	return result;
}
