#pragma once

#include <GigaLearnInfer/Framework.h>
#include <GigaLearnInfer/JsonArchive.h>

namespace GGL {
	enum class ModelOptimType {
		/** Adam: per-parameter steps scaled by running averages of the gradient and its square. */
		ADAM,

		/** Adam with decoupled weight decay, at libtorch's default of 1e-2. */
		ADAMW,

		/** Per-parameter steps that shrink as squared gradients accumulate over the whole run. */
		ADAGRAD,

		/** Per-parameter steps scaled by a running average of the squared gradient. */
		RMSPROP,

		/** SGD on the gradient normalized across all of the model's parameters, so each step's length equals the learning rate. */
		MAGSGD,

		/** Muon on the hidden weight matrices, AdamW on every other parameter. */
		MUON
	};

	inline const EnumNames<ModelOptimType> MODEL_OPTIM_TYPE_NAMES = { {
		{ ModelOptimType::ADAM, "ADAM" },
		{ ModelOptimType::ADAMW, "ADAMW" },
		{ ModelOptimType::ADAGRAD, "ADAGRAD" },
		{ ModelOptimType::RMSPROP, "RMSPROP" },
		{ ModelOptimType::MAGSGD, "MAGSGD" },
		{ ModelOptimType::MUON, "MUON" },
	} };

	enum class ModelActivationType {
		RELU,
		LEAKY_RELU,
		SIGMOID,
		TANH
	};

	// Doesn't include inputs or outputs
	struct PartialModelConfig {
		std::vector<int> layerSizes = {};
		ModelActivationType activationType = ModelActivationType::RELU;
		ModelOptimType optimType = ModelOptimType::ADAM;
		bool addLayerNorm = true;
		bool addOutputLayer = true;

		bool IsValid() const {
			return !layerSizes.empty();
		}
	};

	struct ModelConfig : PartialModelConfig {
		int numInputs = -1;
		int numOutputs = -1;

		bool IsValid() const {
			return numInputs > 0 &&
				((addOutputLayer && numOutputs > 0) || (!addOutputLayer && PartialModelConfig::IsValid()));
		}

		ModelConfig(const PartialModelConfig& partialConfig) : PartialModelConfig(partialConfig) {}
	};
}