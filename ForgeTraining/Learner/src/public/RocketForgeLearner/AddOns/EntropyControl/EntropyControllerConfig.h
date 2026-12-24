#pragma once

#include <RocketForgeLearner/Training/ScheduledValue.h>

namespace RocketForge {
	enum class EntropyControlMode { Shadow, Adaptive };

	inline const EnumNames<EntropyControlMode> ENTROPY_CONTROL_MODE_NAMES = {{
		{EntropyControlMode::Shadow, "shadow"},
		{EntropyControlMode::Adaptive, "adaptive"},
	}};

	/** Significance-gated control of the normalized PPO entropy coefficient. */
	struct EntropyControllerConfig {
		/** Each leave-one-out estimate needs four remaining arena groups. */
		static constexpr int MIN_ARENA_GROUPS = 5;

		/** Decisions need this many per-update estimates in the window, so that their spread gives a standard error. */
		static constexpr int MIN_WINDOW_UPDATES = 4;

		EntropyControlMode mode = EntropyControlMode::Adaptive;
		int arenaGroups = 8;

		/**
		 * Training timesteps whose per-update estimates are averaged for each decision.
		 * Each update's estimate is noisy at small batch sizes, so the window has to span many updates.
		 * AlgorithmValidationError requires at least MIN_WINDOW_UPDATES iterations' timesteps.
		 */
		int64_t windowTimesteps = 200'000'000;
		double targetRatio = 5;

		/** Change in the log coefficient per million timesteps for each unit of log error from the target ratio. */
		double gainPerMillionSteps = 0.003;
		double minCoefficient = 0.003;
		double maxCoefficient = 0.3;

		/**
		 * Blocks increases while the probe's entropy is above this share of each state's maximum, the log of its valid action count.
		 * The gates use that scale whatever Mask Entropy is, so a value means the same with any action parser, mask and mix of states.
		 * The 5:1 target was calibrated with unmasked entropy held below 0.70 of the log of all 90 DefaultAction actions;
		 * on DefaultAction's masks a trained policy's share-of-maximum entropy is 1.21 to 1.24 times its all-actions entropy,
		 * falling as entropy rises, so that limit is about 0.84 here; Gate To All Actions reports the factor.
		 */
		double maxEntropy = 0.84;

		/** Zero disables the optional lower gate on coefficient decreases; it uses the same scale as maxEntropy. */
		double minEntropy = 0;

		const char* ValidationError(const ScheduledFloat& scale) const {
			if (scale.IsScheduled())
				return "Entropy control requires a constant initial Entropy Scale";
			if (arenaGroups < MIN_ARENA_GROUPS)
				return "Entropy control requires at least five arena groups";
			if (windowTimesteps <= 0)
				return "Entropy Window Timesteps must be positive";

			// The stage stores the starting coefficient as a float, including at either double-precision bound.
			if (!(std::isfinite(scale.Get()) && std::isfinite(maxCoefficient) && minCoefficient > 0 && minCoefficient <= maxCoefficient &&
				  scale.Get() >= static_cast<float>(minCoefficient) && scale.Get() <= static_cast<float>(maxCoefficient)))
				return "Entropy Scale must be within the positive controller bounds";
			if (!(std::isfinite(targetRatio) && targetRatio > 0 && std::isfinite(gainPerMillionSteps) && gainPerMillionSteps > 0))
				return "Entropy control requires a finite positive target ratio and gain";
			if (!(minEntropy >= 0 && minEntropy <= maxEntropy && maxEntropy <= 1))
				return "Invalid entropy gates";
			return nullptr;
		}

		void Serialize(JsonArchive& ar) {
			ar.EnumField("mode", mode, ENTROPY_CONTROL_MODE_NAMES);
			ar.Field("arena_groups", arenaGroups);
			ar.Field("window_timesteps", windowTimesteps);
			ar.Field("target_ratio", targetRatio);
			ar.Field("gain_per_million_steps", gainPerMillionSteps);
			ar.Field("min_coefficient", minCoefficient);
			ar.Field("max_coefficient", maxCoefficient);
			ar.Field("max_entropy", maxEntropy);
			ar.Field("min_entropy", minEntropy);
		}
	};
}
