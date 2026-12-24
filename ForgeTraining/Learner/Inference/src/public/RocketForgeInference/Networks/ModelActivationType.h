#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>

namespace RocketForge {
	/** Existing numeric values are stored in agent setups and weight layouts. */
	enum class ModelActivationType { RELU, LEAKY_RELU, SIGMOID, TANH, SWIGLU };

	inline const EnumNames<ModelActivationType> MODEL_ACTIVATION_NAMES = {{
		{ModelActivationType::RELU, "RELU"},
		{ModelActivationType::LEAKY_RELU, "LEAKY_RELU"},
		{ModelActivationType::SIGMOID, "SIGMOID"},
		{ModelActivationType::TANH, "TANH"},
		{ModelActivationType::SWIGLU, "SWIGLU"},
	}};
}
