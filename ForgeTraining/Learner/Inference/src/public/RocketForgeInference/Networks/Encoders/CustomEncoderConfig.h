#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>

#include <string>

namespace RocketForge {
	/** What an encoder gives the network built on it, known from its settings before any module exists. */
	struct EncoderShape {
		/** The width of the feature row the encoder returns for each observation row. */
		int outputWidth = 0;

		/**
		 * How many leading observation features are standardized with running statistics before the encoder reads them.
		 * At least one and at most the observation width; the stock entity encoder standardizes the controlled car and the ball.
		 */
		int normalizedPrefix = 0;
	};

	/** A network's choice of an encoder registered with REGISTER_ENCODER, in place of an encoder plan. */
	struct CustomEncoderConfig {
		/** Persisted: saved setups name the encoder by it, and it feeds setup hashes and checkpoint compatibility. */
		std::string name;

		/**
		 * An object of settings that only the encoder reads.
		 * Persisted with the name, so changing them on an existing build means starting a new build, like any other network change.
		 */
		nlohmann::json settings = nlohmann::json::object();

		bool operator==(const CustomEncoderConfig&) const = default;
		void Serialize(JsonArchive& ar);

		/**
		 * The shape these settings build.
		 * Throws std::invalid_argument when this program holds no encoder registered under the name, or the encoder rejects the settings.
		 */
		EncoderShape Shape() const;

		/** The saved JSON of the choice, which feeds setup comparisons and compatibility checks. */
		std::string Identity() const;
	};
}
