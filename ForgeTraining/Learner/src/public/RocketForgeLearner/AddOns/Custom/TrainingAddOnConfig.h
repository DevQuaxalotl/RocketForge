#pragma once

#include <nlohmann/json.hpp>

#include <string>

namespace RocketForge {
	/** A PPO stage's choice of an add-on registered with REGISTER_TRAINING_ADDON. */
	struct TrainingAddOnConfig {
		/** Persisted: the saved setup names the add-on by it, and it feeds the segment's setup hash. */
		std::string name;

		/** An object of settings that only the add-on reads. Persisted with the name, so changing them starts a new segment. */
		nlohmann::json settings = nlohmann::json::object();
	};
}
