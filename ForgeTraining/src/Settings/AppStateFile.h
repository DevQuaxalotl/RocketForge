#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>

namespace RocketForgeTraining {

	/** The app state file's top-level object; an empty object when the file is missing, unreadable or not an object. */
	nlohmann::json LoadAppStateJson(const std::filesystem::path& appStatePath);

	/**
	 * Writes the whole object, creating the parent folder; failures are ignored, since the app state is only a convenience.
	 * Other features own the file's other keys, so a writer loads the object, changes only its own key and saves it all.
	 */
	void SaveAppStateJson(const std::filesystem::path& appStatePath, const nlohmann::json& state);
}
