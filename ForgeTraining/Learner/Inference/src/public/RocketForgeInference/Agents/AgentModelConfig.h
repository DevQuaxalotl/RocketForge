#pragma once

#include "Agent.h"

namespace RocketForge {
	/**
	 * Fills a network's inherited activation from its agent, for training and inference alike.
	 * Agent::addLayerNorm applies to the whole network set, through NetworkSetConfig::addLayerNorm.
	 */
	inline PartialModelConfig ResolveModelConfig(const Agent& agent, PartialModelConfig config) {
		if (!config.activationType)
			config.activationType = agent.modelActivationType;
		return config;
	}
}
