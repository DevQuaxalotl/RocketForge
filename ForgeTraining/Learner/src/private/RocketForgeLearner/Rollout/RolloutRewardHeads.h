#pragma once

#include <RocketForgeLearner/Training/ExperienceBuffer.h>

namespace RLGC {
	struct EnvSet;
}

namespace RocketForge {
	/** CPU tables in valid rollout row order. All three are absent for a scalar critic. */
	struct RolloutRewardHeads {
		torch::Tensor weights, presence;
	};

	/**
	 * Builds the tables for each row's arena from the reward weights as they are now, including any adaptive change since collection.
	 * Returns empty tables when env has no reward-head layout.
	 */
	RolloutRewardHeads ReadRolloutRewardHeads(const RLGC::EnvSet& env, const torch::Tensor& rowArenas);
}
