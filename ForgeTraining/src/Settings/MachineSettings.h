#pragma once

#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingParameterOverride.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace RocketForge {
	class JsonArchive;
}

namespace RocketForgeTraining {

	/**
	 * Settings that belong to one machine rather than to a preset, kept in forge_machine_settings.json.
	 * Only execution settings go here: they fit training to a machine's speed or memory, and never decide which segment a run continues.
	 */
	struct MachineSettings {
		/** Applied over every stage's own settings and its queue entry's overrides. */
		std::vector<StageParameterOverride> executionOverrides;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** The repository root's forge_machine_settings.json. */
	std::filesystem::path GetMachineSettingsPath();

	struct MachineSettingsLoadResult {
		bool ok = true;
		MachineSettings value;

		/** One line per problem, each naming the file or the item. */
		std::vector<std::string> errors;
	};

	/**
	 * A missing file loads as empty settings.
	 * Malformed JSON, an item that isn't an execution setting, or a bad value fails the load.
	 */
	MachineSettingsLoadResult LoadMachineSettings(const std::filesystem::path& path);

	/** The file's process settings, or unset when it doesn't load. */
	std::optional<RocketForge::ProcessSettings> ReadMachineProcessSettings(const std::filesystem::path& path);

	/** Writes the whole file atomically; false with error set when the write fails. */
	bool SaveMachineSettings(const std::filesystem::path& path, const MachineSettings& settings, std::string* error);
}
