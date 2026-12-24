#pragma once

#include <cmath>
#include <cstdint>

namespace RocketForge {

	/** PPG's auxiliary phase, which distils the critic's value into the policy network. */
	struct PPGAuxiliaryConfig {
		/** Policy phases accumulated before one auxiliary phase. */
		int phaseInterval = 32;

		/** Epochs over the accumulated auxiliary buffer. */
		int epochs = 6;

		/** Loss scale for fitting aux_critic values from policy-network features. */
		float valueLossScale = 1.0f;

		/** Loss scale for keeping auxiliary training close to the pre-auxiliary policy distribution. */
		float policyCloneLossScale = 1.0f;

		/** Loss scale for continuing true critic value training during the auxiliary phase. */
		float trueCriticLossScale = 1.0f;

		/** Maximum gradient norm of the auxiliary-phase policy, aux_critic and critic updates. */
		float gradClip = 0.5f;

		/** Optimizer batch size over the auxiliary buffer; zero uses the rollout's batch size. */
		int64_t batchSize = 0;

		/** Policy and aux_critic learning rate in the auxiliary phase; zero uses the policy group's rate. */
		float policyLR = 0;

		/** Critic learning rate in the auxiliary phase; zero uses the critic group's rate. */
		float criticLR = 0;
	};

	/**
	 * Phasic Policy Gradient's own settings; held by LearnerConfig, reached through LearnerConfig::PPG().
	 * The auxiliary phase fits the policy's value head while keeping its action distribution close to the pre-phase actor.
	 */
	struct PPGConfig {
		/** Clipped policy epochs per rollout. */
		int policyEpochs = 1;

		/** Critic value epochs per rollout. */
		int criticEpochs = 1;

		PPGAuxiliaryConfig auxiliary;

		const char* ValidationError() const {
			if (policyEpochs <= 0)
				return "PPGLearner: policyEpochs must be greater than zero";
			if (criticEpochs <= 0)
				return "PPGLearner: criticEpochs must be greater than zero";
			if (auxiliary.phaseInterval <= 0)
				return "PPGLearner: auxiliary phaseInterval (Aux Phase Interval) must be greater than zero";
			if (auxiliary.epochs < 0)
				return "PPGLearner: auxEpochs cannot be negative";
			if (auxiliary.batchSize < 0)
				return "PPGLearner: auxBatchSize cannot be negative";
			if (!std::isfinite(auxiliary.gradClip) || auxiliary.gradClip <= 0)
				return "PPGLearner: auxGradClip must be finite and greater than zero";
			const auto finiteNonnegative = [](float value) { return std::isfinite(value) && value >= 0; };
			if (!finiteNonnegative(auxiliary.valueLossScale) || !finiteNonnegative(auxiliary.policyCloneLossScale) ||
				!finiteNonnegative(auxiliary.trueCriticLossScale))
				return "PPGLearner: auxiliary loss scales must be finite and nonnegative";
			if (!finiteNonnegative(auxiliary.policyLR) || !finiteNonnegative(auxiliary.criticLR))
				return "PPGLearner: auxiliary learning rates must be finite and nonnegative";
			return nullptr;
		}
	};
}
