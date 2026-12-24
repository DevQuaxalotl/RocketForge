#pragma once

#include <nlohmann/json.hpp>

#include <string>

namespace RocketForge {
	/** A stage's or an add-on's choice of an optimizer registered with REGISTER_OPTIMIZER. */
	struct CustomOptimizerConfig {
		/** Persisted in the files that hold the optimizer's state, and in the saved setup when a stage's network group makes the choice. */
		std::string name;

		/**
		 * An object of settings that only the optimizer reads.
		 * The saved setup records them for a network group, so changing them there starts a new segment.
		 * It doesn't see what an add-on chooses for its own networks; an add-on that varies them lists a setting of its own.
		 */
		nlohmann::json settings = nlohmann::json::object();
	};
}
