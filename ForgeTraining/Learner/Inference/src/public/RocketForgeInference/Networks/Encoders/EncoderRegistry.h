#pragma once

#include "CustomEncoderConfig.h"
#include "Encoder.h"
#include <RocketForgeInference/Core/NamedRegistry.h>

#include <torch/nn/modules/container/any.h>

#include <functional>
#include <optional>

namespace RocketForge {
	/** What a registered encoder's constructor receives. The references are valid only during that call, so copy what the encoder keeps. */
	struct EncoderBuild {
		/** The width of the observation rows the encoder will read. */
		int obsWidth;

		/** The encoder's own settings, as the agent set them or a saved setup restored them. */
		const nlohmann::json& settings;

		/** Draws the initial weights when set, in place of the global generator. */
		const std::optional<at::Generator>& generator;
	};

	struct EncoderFactory {
		/**
		 * Returns the shape these settings build; throws std::invalid_argument for settings the encoder can't build.
		 * A nlohmann::json exception from reading them is reported as one too.
		 */
		std::function<EncoderShape(const nlohmann::json& settings)> describe;

		/** Builds the module, which must derive from RocketForge::Encoder. */
		std::function<torch::nn::AnyModule(const EncoderBuild& build)> build;
	};

	/** The encoders saved agent setups name, by the name each passed to REGISTER_ENCODER. */
	class EncoderRegistry : public NamedRegistry<EncoderRegistry, EncoderFactory> {
	public:
		static constexpr const char* KIND = "encoder";

		/**
		 * The shape of the encoder registered under name, for these settings.
		 * Throws std::invalid_argument when no encoder has that name, listing the ones this program holds, or when it rejects the settings.
		 */
		static EncoderShape Describe(const std::string& name, const nlohmann::json& settings);

		/**
		 * Builds the encoder registered under name.
		 * Throws std::invalid_argument as Describe does, and when the module doesn't derive from RocketForge::Encoder.
		 */
		static torch::nn::AnyModule Build(const std::string& name, const EncoderBuild& build);
	};

	/**
	 * The factory of a module holder declared with TORCH_MODULE,
	 * whose implementation has a static `EncoderShape Describe(const nlohmann::json& settings)`
	 * and a constructor that takes a `const EncoderBuild&`.
	 */
	template <typename Holder>
	EncoderFactory MakeEncoderFactory() {
		return {
			[](const nlohmann::json& settings) { return Holder::Impl::Describe(settings); },
			[](const EncoderBuild& build) { return torch::nn::AnyModule(Holder(build)); },
		};
	}
}

/**
 * Registers an encoder by the setup name saved with trained models; HOLDER is its TORCH_MODULE holder (see MakeEncoderFactory).
 * A bot registers its encoder in its own agent sources, so the encoder builds into the trainer and into the RLBot runner alike.
 */
#define REGISTER_ENCODER(NAME, HOLDER)                                                                                                     \
	ROCKETFORGE_REGISTER_NAMED(RocketForge::EncoderRegistry, NAME, RocketForge::MakeEncoderFactory<HOLDER>())
