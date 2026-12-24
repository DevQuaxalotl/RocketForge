#pragma once

#include <RocketForgeInference/Networks/ModelConfig.h>
#include <torch/types.h>

namespace RocketForge {
	/**
	 * One linear projection stores the gate channels first, then equally many value channels on the final axis.
	 * A defined `bias` is added to a projection that left it out, rounded as a separate bias add would round it.
	 */
	torch::Tensor ApplySwiGLU(const torch::Tensor& projected, const torch::Tensor& bias = {});

	inline torch::Tensor ApplyModelActivation(const torch::Tensor& projected, ModelActivationType type) {
		switch (type) {
		case ModelActivationType::RELU:
			return torch::relu(projected);
		case ModelActivationType::LEAKY_RELU:
			return torch::leaky_relu(projected);
		case ModelActivationType::SIGMOID:
			return torch::sigmoid(projected);
		case ModelActivationType::TANH:
			return torch::tanh(projected);
		case ModelActivationType::SWIGLU:
			return ApplySwiGLU(projected);
		}

		TORCH_CHECK(false, "Unknown model activation: ", static_cast<int>(type));
	}
}
