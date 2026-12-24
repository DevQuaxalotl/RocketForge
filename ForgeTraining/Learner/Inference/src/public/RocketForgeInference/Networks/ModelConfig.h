#pragma once

#include <RocketForgeInference/Core/Framework.h>
#include <RocketForgeInference/Networks/Encoders/CustomEncoderConfig.h>
#include <RocketForgeInference/Networks/Encoders/EncoderPlan.h>

#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketSim/GameMode.h>

#include <optional>

namespace RocketForge {
	/** A network's layers, activation and encoder, without its input and output sizes. */
	struct PartialModelConfig {
		std::vector<int> layerSizes = {};

		/** Empty inherits the agent default, or SwiGLU for standalone models. */
		std::optional<ModelActivationType> activationType;
		bool addOutputLayer = true;

		std::optional<Entity::EncoderPlan> encoder;

		/** A bot's own registered encoder, in place of an encoder plan; a network has at most one of the two. */
		std::optional<CustomEncoderConfig> customEncoder;

		bool denseNormAffine = true;

		int FeatureWidth() const {
			if (!layerSizes.empty())
				return layerSizes.back();
			if (HasEncoder())
				return EncoderOutputWidth();
			throw std::invalid_argument("No hidden layer or encoder provides a feature width");
		}

		bool HasEncoder() const { return encoder.has_value() || customEncoder.has_value(); }

		/**
		 * The width of the features the network's encoder returns.
		 * Throws std::bad_optional_access without an encoder, and std::invalid_argument for a custom encoder this program can't build.
		 */
		int EncoderOutputWidth() const { return encoder ? encoder->OutputWidth() : customEncoder.value().Shape().outputWidth; }

		/** How many leading observation features the network's encoder has standardized. Throws as EncoderOutputWidth does. */
		int EncoderNormalizedPrefix() const {
			return encoder ? encoder->NormalizedPrefix() : customEncoder.value().Shape().normalizedPrefix;
		}

		/** Text that differs between any two encoders that can't share weights or observations; empty without an encoder. */
		std::string EncoderIdentity() const {
			if (encoder)
				return encoder->Identity();
			return customEncoder ? "custom:" + customEncoder->Identity() : std::string();
		}

		ModelActivationType Activation() const { return activationType.value_or(ModelActivationType::SWIGLU); }

		bool IsValid() const { return !layerSizes.empty() || HasEncoder(); }
	};

	struct ModelConfig : PartialModelConfig {
		int numInputs = -1;
		int numOutputs = -1;

		/** LayerNorm after each hidden layer; a network set sets it for all of its networks from NetworkSetConfig. */
		bool addLayerNorm = true;

		/** Arena mode whose boost-pad layout stock EntityObs pad tokens read; set from NetworkSetConfig::gameMode. */
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;

		/** The first dense projection behind a shared network consumes features. */
		bool readsObservation = true;

		/**
		 * How many leading inputs the observation standardization covers without an encoder:
		 * a network set sets the whole row for dense observations, or an entity encoder's prefix for its dense peers.
		 */
		int standardizedInputs = RocketForge::EntityObsLayout::CARS_BEGIN;

		int StandardizedWidth() const { return HasEncoder() ? EncoderNormalizedPrefix() : standardizedInputs; }

		bool IsValid() const {
			return numInputs > 0 &&
				((addOutputLayer && numOutputs > 0) || (!addOutputLayer && PartialModelConfig::IsValid()));
		}

		/** Explicit, so a network set's config goes through NetworkSetConfig::BuildModelConfig and keeps its layer norm. */
		explicit ModelConfig(const PartialModelConfig& partialConfig) : PartialModelConfig(partialConfig) {
			activationType = partialConfig.Activation();
		}
	};
}
