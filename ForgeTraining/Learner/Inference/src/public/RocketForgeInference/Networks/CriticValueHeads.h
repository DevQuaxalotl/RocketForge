#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>

namespace RocketForge {
	/**
	 * What the critic's outputs value.
	 * It sets the critic's output layout and checkpoint format, so one build keeps the same choice in every stage.
	 */
	enum class CriticValueHeads {
		/** One value for the combined reward. */
		Combined,

		/**
		 * One value head per reward, combined with the current reward weights.
		 * Experimental and not a proven technique, so compare against a combined critic before relying on it.
		 */
		PerReward
	};

	/** The names are saved in agent setups. */
	inline const EnumNames<CriticValueHeads> CRITIC_VALUE_HEADS_NAMES = {{
		{CriticValueHeads::Combined, "Combined"},
		{CriticValueHeads::PerReward, "PerReward"},
	}};
}
