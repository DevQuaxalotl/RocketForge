#pragma once

#include <RocketForgeLearner/LearnerConfig.h>

#include <nlohmann/json.hpp>
#include <torch/types.h>

#include <vector>

namespace RocketForge {
	/**
	 * The transform a network applies to its input so that each of the first width observation values has mean 0 and deviation 1:
	 * a {2, width} FP32 tensor holding what to add after scaling, then the scale.
	 * settings limits how far a mean is shifted and how much a small deviation is scaled up.
	 */
	torch::Tensor MakeInputAffine(
		const std::vector<double>& means,
		const std::vector<double>& deviations,
		int width,
		const ObsStandardizerConfig& settings
	);

	/** The same transform from a checkpoint's saved "obs_stat", over its whole width; undefined when those statistics can't be read. */
	torch::Tensor InputAffineFromSavedStats(const nlohmann::json& obsStat, const ObsStandardizerConfig& settings);
}
