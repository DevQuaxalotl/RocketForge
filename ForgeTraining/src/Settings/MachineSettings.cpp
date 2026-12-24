#include "MachineSettings.h"

#include "TrainingSetup/HyperparameterOverrides.h"

#include <RocketForgeInference/Core/JsonArchive.h>

namespace fs = std::filesystem;

void RocketForgeTraining::MachineSettings::Serialize(RocketForge::JsonArchive& ar) {
	ar.Field("executionOverrides", executionOverrides);
}

fs::path RocketForgeTraining::GetMachineSettingsPath() {
	return fs::path(PROJECT_ROOT) / "forge_machine_settings.json";
}

RocketForgeTraining::MachineSettingsLoadResult RocketForgeTraining::LoadMachineSettings(const fs::path& path) {
	MachineSettingsLoadResult result;
	if (!fs::exists(path))
		return result;

	std::vector<RocketForge::JsonError> jsonErrors;
	const bool parsed = RocketForge::JsonLoadFromFile(path, result.value, jsonErrors);
	for (const RocketForge::JsonError& error : jsonErrors)
		result.errors.push_back(path.string() + ": " + error.ToString());

	if (!parsed) {
		result.ok = false;
		return result;
	}

	for (const StageParameterOverride& override : result.value.executionOverrides) {
		const std::string error = RocketForge::DescribeExecutionOverrideError(override);
		if (!error.empty())
			result.errors.push_back(path.string() + ": " + error);
	}

	result.ok = result.errors.empty();
	return result;
}

std::optional<RocketForge::ProcessSettings> RocketForgeTraining::ReadMachineProcessSettings(const fs::path& path) {
	const MachineSettingsLoadResult loaded = LoadMachineSettings(path);
	if (!loaded.ok)
		return std::nullopt;

	return RocketForge::ReadProcessSettings(loaded.value.executionOverrides);
}

bool RocketForgeTraining::SaveMachineSettings(const fs::path& path, const MachineSettings& settings, std::string* error) {
	return RocketForge::JsonSaveToFile(settings, path, error);
}
