#pragma once

#include "EntropyGradientEstimate.h"
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

namespace RocketForge {
	struct PolicyUpdateState;

	struct EntropyGradientSample {
		/** One row per arena group with policy-gradient sums, entropy-gradient sums and a sample count. Undefined for a rejected sample. */
		torch::Tensor groupSums;
		int64_t rows = 0;

		/** Mean entropy as training normalizes it, which follows Mask Entropy. */
		double meanEntropy = 0;

		/** Mean entropy as a share of each row's maximum, the log of its valid action count, whatever Mask Entropy is. */
		double shareOfMaxEntropy = 0;

		/** Mean entropy divided by the log of the parser's full action count, the scale unmasked training uses. */
		double allActionsEntropy = 0;
	};

	/**
	 * Measures both gradients on the same policy head before the optimizer consumes these batches.
	 * Each batch supplies its source row indices and the advantages PPO will actually use.
	 * With recordings, each chunk is padded to a size bucket and replayed, matching the eager result within float rounding.
	 * A nonzero players measures only the rows of arenas in that mode (see EntropyModePlayers), from rollout.playerCounts.
	 */
	EntropyGradientSample MeasureEntropyGradients(
		const ExperienceTensors& rollout,
		const std::vector<ExperienceTensors>& batches,
		RocketForge::NetworkSet& models,
		const RocketForge::LearnerConfig& config,
		int arenaGroups,
		RocketForge::PolicyUpdateState* recordings = nullptr,
		int players = 0
	);

	EntropyGradientEstimate EstimatePooledEntropyGradients(const torch::Tensor& groupSums);
}
