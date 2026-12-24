#pragma once

#include "ModelConfig.h"
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>

namespace RocketForge {

	/** How the policy turns its logits into an action, in training, opponents, benchmarks and RLBot alike. */
	struct NetworkInferenceSettings {
		/** Temperature of the policy's softmax distribution. */
		float temperature = 1;

		/**
		 * Minimum probability for each currently valid action during sampling and training; 0, the default, turns it off.
		 * Masked actions still get zero probability.
		 */
		float minActionProbability = 0;

		/**
		 * Always picks the most likely action.
		 * Usually plays better but cannot learn; a PPO learn iteration throws in this mode.
		 */
		bool deterministic = false;

		/** Runs the policy in FP16 when it picks actions on CUDA; the action probabilities are still computed in FP32. */
		bool fp16 = false;

		/** Unset chooses the slot loop when the policy path has an entity encoder. */
		std::optional<bool> perSlotOpponentInference;
	};

	/** What a network set needs to build and run its networks. Set from the Agent's network settings. */
	struct NetworkSetConfig {
		RocketForge::PartialModelConfig policy, critic, sharedHead;
		NetworkInferenceSettings inference;

		/** LayerNorm after each hidden layer of every network in the set; set from Agent::addLayerNorm. */
		bool addLayerNorm = true;

		/** Arena mode whose boost-pad layout stock EntityObs pad tokens read; set from Agent::gameMode. */
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;

		/** One of this set's networks, with the set-wide settings applied. */
		ModelConfig BuildModelConfig(const PartialModelConfig& network) const {
			ModelConfig model(network);
			model.addLayerNorm = addLayerNorm;
			model.gameMode = gameMode;
			return model;
		}

		bool PolicyUsesEntityObservations() const { return policy.HasEncoder() || (sharedHead.IsValid() && sharedHead.HasEncoder()); }

		int EntityPrefixWidth() const {
			for (const auto* config : {&sharedHead, &policy, &critic})
				if (config->HasEncoder())
					return config->EncoderNormalizedPrefix();
			return EntityObsLayout::CARS_BEGIN;
		}

		bool UsesEntityObservations() const { return PolicyUsesEntityObservations() || critic.HasEncoder(); }

		/** How many leading observation features standardization covers: an encoder's prefix, or the whole row without one. */
		int StandardizedWidth(int obsSize) const { return UsesEntityObservations() ? EntityPrefixWidth() : obsSize; }
	};

	/**
	 * Whether opponent policies run one slot at a time: the setting when it is set, else on for an attention policy.
	 * Throws if the setting is off for an attention policy.
	 */
	bool ResolvePerSlotOpponentInference(const NetworkSetConfig& config);
}
