#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeLearner/Training/PolicyObjectiveConfig.h>

namespace RocketForge {
	/** Entropy is normalized by the log of at least this many actions, since one action's log is zero. */
	constexpr int64_t MIN_ENTROPY_NORMALIZING_ACTIONS = 2;

	/**
	 * Each row's entropy in nats divided by the most its action count allows:
	 * the log of its valid actions when maskEntropy is set, else the log of every action.
	 */
	inline torch::Tensor NormalizedEntropy(const torch::Tensor& entropy, const torch::Tensor& actionMasks, bool maskEntropy) {
		// NOTE: A forced action has zero entropy and no entropy gradient.
		if (maskEntropy)
			return entropy / actionMasks.to(torch::kFloat32).sum(-1).clamp_min(MIN_ENTROPY_NORMALIZING_ACTIONS).log();

		return entropy / logf(std::max<int64_t>(MIN_ENTROPY_NORMALIZING_ACTIONS, actionMasks.size(-1)));
	}

	struct PolicyActionEvaluation {
		torch::Tensor logProbs;

		/** Each row's entropy, normalized by the most its action count allows. */
		torch::Tensor entropy;
	};

	inline PolicyActionEvaluation EvaluatePolicyActions(
		const torch::Tensor& probs, const torch::Tensor& actions, const torch::Tensor& actionMasks, bool maskEntropy) {
		const torch::Tensor allLogProbs = (probs + ENTROPY_PROBABILITY_EPSILON).log();
		const torch::Tensor entropy = NormalizedEntropy(-(allLogProbs * probs).sum(-1), actionMasks, maskEntropy);

		return {allLogProbs.gather(-1, actions.reshape({-1, 1})).flatten(), entropy.flatten()};
	}

	/**
	 * The mean of rowTerms over the rows whose valid is 1.
	 * validCount is the whole batch's count, so a microbatch's slice of rowTerms and valid gives that microbatch's share of the batch mean.
	 */
	inline torch::Tensor ValidMean(const torch::Tensor& rowTerms, const torch::Tensor& valid, const torch::Tensor& validCount) {
		return (rowTerms.flatten() * valid).sum() / validCount;
	}

	/** Each row's policy loss term; the loss is their mean over the rows that train. */
	inline torch::Tensor PolicyLossTerms(
		const torch::Tensor& logProbs,
		const torch::Tensor& ratio,
		const torch::Tensor& advantages,
		const PolicyObjectiveConfig& objective,
		float ppoClipRange) {
		const torch::Tensor advantage = advantages.reshape_as(ratio);

		if (objective.EffectivePPOMode() == PolicyObjective::ClippedPPO) {
			const torch::Tensor clipped = ratio.clamp(1 - ppoClipRange, 1 + ppoClipRange);
			return -torch::min(ratio * advantage, clipped * advantage);
		}

		// NOTE: Differentiating the importance weight would add a second policy gradient for the same action.
		const torch::Tensor weight = ratio.detach().clamp(1 - objective.lowerClip, 1 + objective.upperClip);
		const torch::Tensor positiveTerm = weight * logProbs.reshape_as(ratio);

		// NOTE: For nonpositive advantages the PPO minimum selects the larger ratio, so only the lower bound can bind.
		const torch::Tensor negativeTerm = ratio.clamp_min(1 - ppoClipRange);
		return -(advantage * torch::where(advantage > 0, positiveTerm, negativeTerm));
	}

	inline torch::Tensor MeanPolicyLoss(
		const torch::Tensor& logProbs,
		const torch::Tensor& ratio,
		const torch::Tensor& advantages,
		const PolicyObjectiveConfig& objective,
		float ppoClipRange) {
		return PolicyLossTerms(logProbs, ratio, advantages, objective, ppoClipRange).mean();
	}
}
