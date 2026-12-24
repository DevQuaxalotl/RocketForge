#pragma once

#include "ForgeSettings.h"

#include <filesystem>
#include <string>
#include <vector>

namespace RocketForgeTraining {

	/** The preset stored in the agent's own forge_settings.json; every other preset is a file in its presets folder. */
	inline const std::string MAIN_PRESET_NAME = "main";

	/** Letters, digits, space, '_', '-', '.'; not empty, not "." or "..", no path separator, no ".json" suffix. */
	bool IsValidPresetName(const std::string& name);

	/** <agent folder>/presets. */
	std::filesystem::path GetPresetsFolder(const std::string& agentName);

	/**
	 * "main" -> the agent's forge_settings.json; otherwise <presets folder>/<name>.json.
	 * Throws std::invalid_argument for an invalid name, so no caller can reach a file outside the presets folder.
	 */
	std::filesystem::path GetPresetSettingsPath(const std::string& agentName, const std::string& presetName);

	/** "main" first, then every *.json stem in the presets folder with a valid name, sorted. */
	std::vector<std::string> ListPresetNames(const std::string& agentName);

	/**
	 * The agent's selected preset from the app state file at appStatePath, or "main".
	 * A selected preset whose file no longer exists reads as "main".
	 */
	std::string LoadSelectedPreset(const std::string& agentName, const std::filesystem::path& appStatePath);

	/** LoadSelectedPreset over the repo's forge_app_state.json. */
	std::string LoadSelectedPreset(const std::string& agentName);

	/** GUI only: the CLI never writes the app state. Keeps every other key in the file. */
	void SaveSelectedPreset(const std::string& agentName, const std::string& presetName, const std::filesystem::path& appStatePath);

	/** SaveSelectedPreset over the repo's forge_app_state.json. */
	void SaveSelectedPreset(const std::string& agentName, const std::string& presetName);

	/** Clears a preset's recorded progress, whichever kind it is. */
	void ClearPresetProgress(ForgeSettings& settings);

	/**
	 * Writes content as given; the caller clears progress if it wants a fresh preset.
	 * Refuses an invalid name, "main", or an existing name. Returns false and sets error on failure.
	 */
	bool CreatePreset(const std::string& agentName, const std::string& presetName, const ForgeSettings& content, std::string* error);

	/**
	 * Copies sourcePreset (which may be "main") under newPreset with its progress cleared.
	 * Refuses an invalid, "main", or existing newPreset. Returns false and sets error on failure.
	 */
	bool DuplicatePreset(const std::string& agentName, const std::string& sourcePreset, const std::string& newPreset, std::string* error);

	/**
	 * Moves oldName's file to newName.
	 * Refuses "main" as oldName, a preset that a run is using, and an invalid, "main", or existing newName.
	 * Returns false and sets error on failure.
	 */
	bool RenamePreset(const std::string& agentName, const std::string& oldName, const std::string& newName, std::string* error);

	/** Removes presetName's file. Refuses "main" and a preset that a run is using. Returns false and sets error on failure. */
	bool DeletePreset(const std::string& agentName, const std::string& presetName, std::string* error);
}
