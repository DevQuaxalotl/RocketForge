#pragma once

#include <RocketForgeInference/Networks/ModelConfig.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace RocketForge {
	/**
	 * Trains the action encoders on the policy's and the critic's own middle hidden layers,
	 * so the reachability loss shapes both networks instead of reading the raw observation.
	 * Uncoupled, the reachability gradient on a trunk is often a hundred times the rest of its gradient,
	 * so each batch scales it to a fixed share of the rest instead of adding it whole.
	 * A fresh head is uninformative, so that share starts only after a detached warmup and then ramps in.
	 */
	struct ReachEncoderCoupling {
		/** Timesteps the action encoders train on detached features before any gradient reaches the networks. */
		uint64_t detachedTimesteps = 100'000'000;

		/** Timesteps over which the share then rises linearly to gradShare; zero applies it fully at once. */
		uint64_t rampTimesteps = 200'000'000;

		/** Reachability's trunk gradient norm as a fraction of the rest of that trunk's gradient norm, once fully ramped in. */
		float gradShare = 0.03f;

		bool IsValid() const { return std::isfinite(gradShare) && gradShare > 0; }

		/** How far the share has ramped in, from zero to one, after this many timesteps of reachability training. */
		double Scale(uint64_t trainedTimesteps) const {
			if (trainedTimesteps < detachedTimesteps)
				return 0;

			if (rampTimesteps == 0)
				return 1;

			return std::min(1.0, static_cast<double>(trainedTimesteps - detachedTimesteps) / static_cast<double>(rampTimesteps));
		}
	};

	/** Trains hindsight goal encoders alongside PPO. */
	struct ReachabilityConfig {
		bool gateEnabled = false;
		bool carStateHead = false;
		/** Unset uses LearnerConfig::auxiliaryActivation. */
		std::optional<ModelActivationType> activationType;
		float learningRate = 3e-4f;
		float lossWeight = 0.5f;

		/** Iterations between fixed-goal measurements. Zero disables shadow measurements. */
		int diagnosticInterval = 16;

		/**
		 * Trains the policy's and the critic's own hidden layers, so an agent needs no shared head for reachability to shape them.
		 * Unset, the heads read the raw observation, or the shared head's output when there is one, and train only that shared head.
		 */
		std::optional<ReachEncoderCoupling> encoderCoupling;

		bool IsValid() const {
			return std::isfinite(lossWeight) && lossWeight > 0 && std::isfinite(learningRate) && learningRate > 0 &&
				diagnosticInterval >= 0 && (!encoderCoupling || encoderCoupling->IsValid());
		}
	};
}
