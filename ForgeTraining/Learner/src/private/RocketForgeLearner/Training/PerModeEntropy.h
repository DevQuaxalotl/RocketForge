#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>

namespace RocketForge {
	struct RolloutTensors;

	/** Each row's policy entropy, on two scales. */
	struct RowEntropy {
		/** As training normalizes it, which follows Mask Entropy. */
		torch::Tensor training;

		/** As a share of each row's maximum, the log of its valid action count: the scale the entropy controller's gates compare. */
		torch::Tensor gate;
	};

	/**
	 * The player count of the mode whose entropy coefficient an arena of this many players trains with.
	 * An uneven matchup uses its larger team's mode, so 1v2 trains as 2v2 and 2v3 as 3v3.
	 * Arenas are told apart only by player count, so 1v3 trains as 2v2.
	 */
	int EntropyModePlayers(int players);

	/** EntropyModePlayers for every row's player count, as int64 on playerCounts' device. */
	torch::Tensor EntropyModePlayerCounts(const torch::Tensor& playerCounts);

	/**
	 * Each row's entropy coefficient from its arena's mode (see EntropyModePlayers), as float on the CPU:
	 * its mode's own coefficient where config sets one, and entropyScale's current value otherwise.
	 * Undefined when no team size has its own coefficient, so those updates run exactly as before.
	 */
	torch::Tensor TeamEntropyCoefficients(const torch::Tensor& playerCounts, const PolicyUpdateConfig& config);

	/**
	 * Reports the coefficient each mode in the rollout trains with, as Policy/Entropy Coefficient <mode>.
	 * The entropy controller reports the coefficients it sets in its own section, so call this only when it is off.
	 */
	void ReportEntropyCoefficients(const torch::Tensor& playerCounts, const PolicyUpdateConfig& config, Report& report);

	/** Each row's entropy on both scales, from its entropy in nats (see PolicyEntropy) and its action mask, on entropy's device. */
	RowEntropy RowEntropies(const torch::Tensor& entropy, const torch::Tensor& masks, bool maskEntropy);

	/**
	 * Reports each mode's mean policy entropy over its training rows as Policy/Entropy <mode> and Policy/Gate Entropy <mode>.
	 * It reads the entropies collection recorded with the policy that chose each action, before the update changes it.
	 * A rollout with a single player count reports nothing, because the pooled metrics already describe it.
	 * Neither does a rollout without recorded entropies.
	 */
	void ReportPerModeEntropy(const RolloutTensors& tensors, bool maskEntropy, Report& report);
}
