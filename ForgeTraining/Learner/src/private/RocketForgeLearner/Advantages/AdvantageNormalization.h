#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>

namespace RocketForge {
	/**
	 * Returns (advantages - mean) / (populationStd + epsilon), with the mean and std taken over the rows whose valid is 1;
	 * an undefined valid counts every row.
	 * Fewer than 2 such rows have no meaningful spread, so the input itself is returned without normalizing.
	 * Rows whose valid is 0 come out finite but meaningless; they carry no weight in the loss.
	 */
	torch::Tensor NormalizeAdvantages(const torch::Tensor& advantages, float epsilon, const torch::Tensor& valid = {});
}
