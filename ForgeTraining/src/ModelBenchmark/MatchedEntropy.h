#pragma once

#include "ModelBenchmarkInternal.h"
#include "StartLibrary.h"

#include <RocketForgeInference/Core/FrameworkTorch.h>

#include <functional>

namespace RocketForgeTraining::ModelBenchmarkInternal {
	/** The temperature a model samples at to play with a target entropy, and the entropies it gives. */
	struct MatchedTemperature {
		float temperature = 1.0f;

		/** Mean entropy share at temperature 1, the policy as trained. */
		float naturalEntropy = 0.0f;

		/** Mean entropy share at the chosen temperature. */
		float matchedEntropy = 0.0f;
	};

	/**
	 * The mean over rows of each row's entropy as a share of the most its valid actions allow, log(valid actions).
	 * Rows with one valid action have no choice to make and are left out; returns 0 when every row is like that.
	 */
	float MeanEntropyShare(const torch::Tensor& probs, const torch::Tensor& actionMasks);

	/**
	 * The temperature at which entropyAt(temperature) equals target, found by bisection on log temperature.
	 * entropyAt must rise with temperature, as a softmax's entropy does.
	 * A target out of reach returns the nearer end of the search range.
	 */
	float SolveMatchedTemperature(const std::function<float(float)>& entropyAt, float target);

	/**
	 * Finds the temperature at which the model's mean entropy share over the library's states equals target.
	 * Each state is seen once from every car, as the first decision of a game started from it.
	 * The model's networks must be loaded.
	 */
	MatchedTemperature CalibrateMatchedTemperature(
		const LoadedModel& model,
		const StartLibrary& library,
		RocketSim::EngineId engine,
		const torch::Device& device,
		float target
	);
}
