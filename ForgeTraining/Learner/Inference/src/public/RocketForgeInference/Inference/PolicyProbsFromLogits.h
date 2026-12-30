#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>

#include <algorithm>

namespace RocketForge {
	/** Keeps the log finite for actions the policy gives zero probability. */
	constexpr float ENTROPY_PROBABILITY_EPSILON = 1e-11f;

	/**
	 * Sampling and PPO share the same masked distribution, including its valid-action probability floor.
	 * Actions are on the last dimension; the result keeps the shape of logits.
	 */
	inline torch::Tensor PolicyProbsFromLogits(
		torch::Tensor logits,
		torch::Tensor actionMasks,
		float temperature,
		float minActionProbability
	) {
		constexpr float ACTION_ZERO_PROB = 1e-11f;
		constexpr float ACTION_DISABLED_LOGIT = -1e10f;

		// A diverged policy's NaN or infinite logits still give a usable distribution.
		constexpr double NAN_LOGIT = 0.0;
		constexpr double POSITIVE_INFINITE_LOGIT = 50.0;
		constexpr double NEGATIVE_INFINITE_LOGIT = -50.0;

		actionMasks = actionMasks.to(torch::kBool);

		logits = logits / temperature;
		logits = torch::nan_to_num(logits, NAN_LOGIT, POSITIVE_INFINITE_LOGIT, NEGATIVE_INFINITE_LOGIT);
		torch::Tensor validActionMask = actionMasks.to(logits.scalar_type());

		torch::Tensor result = torch::softmax(logits + ACTION_DISABLED_LOGIT * actionMasks.logical_not(), -1);
		result = result * validActionMask;
		result = result / (result.sum(-1, true) + ACTION_ZERO_PROB);

		if (minActionProbability > 0) {
			torch::Tensor validActionCounts = validActionMask.sum(-1, true);
			const float maxPossibleFloor = 1.f / logits.size(-1);
			const float actionFloor = std::min(minActionProbability, maxPossibleFloor);

			torch::Tensor learnedMass = 1 - actionFloor * validActionCounts;
			result = result * learnedMass + validActionMask * actionFloor;
		}

		return result;
	}

	/**
	 * The log of each probability, log(p + ENTROPY_PROBABILITY_EPSILON).
	 * NOTE: Collection and training must both use it. A plain log on one side turns a near-zero probability into a huge PPO ratio.
	 */
	inline torch::Tensor PolicyLogProbs(const torch::Tensor& probs) {
		return (probs + ENTROPY_PROBABILITY_EPSILON).log();
	}

	/** Each row's entropy in nats, -sum(p PolicyLogProbs(p)) over the last dimension, as training measures it. */
	inline torch::Tensor PolicyEntropy(const torch::Tensor& probs) {
		return -(PolicyLogProbs(probs) * probs).sum(-1);
	}
}
