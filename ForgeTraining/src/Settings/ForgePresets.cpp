#include "ForgePresets.h"

#include "AppStateFile.h"
#include "ForgeSettings.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "StageQueue/StageQueueRunner.h"
#include "Storage/SettingsFileLock.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <algorithm>
#include <cctype>
#include <memory>
#include <stdexcept>
#include <system_error>

using namespace std;
using nlohmann::json;

namespace fs = std::filesystem;

namespace {

	const char* const PRESETS_FOLDER_NAME = "presets";
	const char* const PRESET_EXTENSION = ".json";
	const char* const SELECTED_PRESETS_KEY = "selectedPresets";

	bool IsPresetNameCharacter(char c)
	{
		return std::isalnum(static_cast<unsigned char>(c)) || c == ' ' || c == '_' || c == '-' || c == '.';
	}

	bool EndsWithJsonExtension(const string& name)
	{
		const string extension = PRESET_EXTENSION;
		if (name.size() < extension.size())
			return false;

		return std::equal(extension.rbegin(), extension.rend(), name.rbegin(), [](char a, char b) {
			return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
		});
	}

}

bool RocketForgeTraining::IsValidPresetName(const string& name)
{
	if (name.empty() || name == "." || name == "..")
		return false;

	return std::all_of(name.begin(), name.end(), IsPresetNameCharacter) && !EndsWithJsonExtension(name);
}

fs::path RocketForgeTraining::GetPresetsFolder(const string& agentName)
{
	return GetDefaultForgeSettingsPath(agentName).parent_path() / PRESETS_FOLDER_NAME;
}

fs::path RocketForgeTraining::GetPresetSettingsPath(const string& agentName, const string& presetName)
{
	if (!IsValidPresetName(presetName))
		throw invalid_argument("invalid preset name '" + presetName + "'");

	if (presetName == MAIN_PRESET_NAME)
		return GetDefaultForgeSettingsPath(agentName);

	return GetPresetsFolder(agentName) / (presetName + PRESET_EXTENSION);
}

vector<string> RocketForgeTraining::ListPresetNames(const string& agentName)
{
	vector<string> names;

	error_code ignored;
	for (const fs::directory_entry& entry : fs::directory_iterator(GetPresetsFolder(agentName), ignored)) {
		const fs::path& path = entry.path();
		if (!entry.is_regular_file(ignored) || path.extension() != PRESET_EXTENSION)
			continue;

		// Windows throws converting a stem the narrow code page can't hold; no valid preset name needs one.
		string name;
		try {
			name = path.stem().string();
		} catch (const system_error&) {
			continue;
		}

		// "main" always means forge_settings.json, so a presets/main.json can't be reached and isn't listed.
		if (IsValidPresetName(name) && name != MAIN_PRESET_NAME)
			names.push_back(name);
	}

	std::sort(names.begin(), names.end());
	names.insert(names.begin(), MAIN_PRESET_NAME);

	return names;
}

string RocketForgeTraining::LoadSelectedPreset(const string& agentName, const fs::path& appStatePath)
{
	const json state = LoadAppStateJson(appStatePath);

	const auto selections = state.find(SELECTED_PRESETS_KEY);
	if (selections == state.end() || !selections->is_object())
		return MAIN_PRESET_NAME;

	const auto selection = selections->find(agentName);
	if (selection == selections->end() || !selection->is_string())
		return MAIN_PRESET_NAME;

	const string presetName = selection->get<string>();
	if (!IsValidPresetName(presetName) || !fs::exists(GetPresetSettingsPath(agentName, presetName)))
		return MAIN_PRESET_NAME;

	return presetName;
}

string RocketForgeTraining::LoadSelectedPreset(const string& agentName)
{
	return LoadSelectedPreset(agentName, GetAppStatePath());
}

void RocketForgeTraining::SaveSelectedPreset(const string& agentName, const string& presetName, const fs::path& appStatePath)
{
	json state = LoadAppStateJson(appStatePath);

	json& selections = state[SELECTED_PRESETS_KEY];
	if (!selections.is_object())
		selections = json::object();

	selections[agentName] = presetName;
	SaveAppStateJson(appStatePath, state);
}

void RocketForgeTraining::SaveSelectedPreset(const string& agentName, const string& presetName)
{
	SaveSelectedPreset(agentName, presetName, GetAppStatePath());
}

void RocketForgeTraining::ClearPresetProgress(ForgeSettings& settings)
{
	if (settings.paramTest.has_value())
		ResetParamTestProgress(settings);
	else
		ResetQueueProgress(settings);
}

namespace {

	bool Fail(string* error, const string& message)
	{
		if (error != nullptr)
			*error = message;

		return false;
	}

	/** Checks a name that is about to be created: valid, not "main", and no file by that name yet. */
	bool CheckNewPresetName(const string& agentName, const string& name, string* error)
	{
		if (!RocketForgeTraining::IsValidPresetName(name))
			return Fail(error, "invalid preset name '" + name + "'");

		if (name == RocketForgeTraining::MAIN_PRESET_NAME)
			return Fail(error, "'main' is reserved for the agent's own settings file");

		if (fs::exists(RocketForgeTraining::GetPresetSettingsPath(agentName, name)))
			return Fail(error, "preset '" + name + "' already exists");

		return true;
	}

	/** Checks a preset that is about to be renamed or deleted: valid, not "main", and its file exists. */
	bool CheckExistingPresetName(const string& agentName, const string& name, string* error)
	{
		if (!RocketForgeTraining::IsValidPresetName(name))
			return Fail(error, "invalid preset name '" + name + "'");

		if (name == RocketForgeTraining::MAIN_PRESET_NAME)
			return Fail(error, "'main' cannot be renamed or deleted");

		if (!fs::exists(RocketForgeTraining::GetPresetSettingsPath(agentName, name)))
			return Fail(error, "preset '" + name + "' does not exist");

		return true;
	}

	// Holds an existing preset's file while it is renamed or deleted. Null, with error set, when a run is using it.
	unique_ptr<RocketForgeTraining::SettingsFileLock> LockPreset(const string& agentName, const string& name, string* error) {
		try {
			return make_unique<RocketForgeTraining::SettingsFileLock>(RocketForgeTraining::GetPresetSettingsPath(agentName, name));
		} catch (const runtime_error& lockError) {
			Fail(error, lockError.what());
			return nullptr;
		}
	}
}

bool RocketForgeTraining::CreatePreset(const string& agentName, const string& presetName, const ForgeSettings& content, string* error)
{
	if (!CheckNewPresetName(agentName, presetName, error))
		return false;

	string saveError;
	if (!RocketForge::JsonSaveToFile(content, GetPresetSettingsPath(agentName, presetName), &saveError))
		return Fail(error, "could not write preset '" + presetName + "': " + saveError);

	return true;
}

bool RocketForgeTraining::DuplicatePreset(const string& agentName, const string& sourcePreset, const string& newPreset, string* error)
{
	if (!IsValidPresetName(sourcePreset))
		return Fail(error, "invalid preset name '" + sourcePreset + "'");

	if (!CheckNewPresetName(agentName, newPreset, error))
		return false;

	const ForgeSettingsLoadResult loaded = LoadForgeSettings(GetPresetSettingsPath(agentName, sourcePreset));

	if (!loaded.ok) {
		const string reason = loaded.errors.empty() ? "unknown error" : loaded.errors.front().ToString();
		return Fail(error, "could not load preset '" + sourcePreset + "': " + reason);
	}

	ForgeSettings copy = loaded.value;
	ClearPresetProgress(copy);

	return CreatePreset(agentName, newPreset, copy, error);
}

bool RocketForgeTraining::RenamePreset(const string& agentName, const string& oldName, const string& newName, string* error)
{
	if (!CheckExistingPresetName(agentName, oldName, error) || !CheckNewPresetName(agentName, newName, error))
		return false;

	const unique_ptr<SettingsFileLock> lock = LockPreset(agentName, oldName, error);
	if (!lock)
		return false;

	error_code renameError;
	fs::rename(GetPresetSettingsPath(agentName, oldName), GetPresetSettingsPath(agentName, newName), renameError);
	if (renameError)
		return Fail(error, "could not rename preset '" + oldName + "': " + renameError.message());

	return true;
}

bool RocketForgeTraining::DeletePreset(const string& agentName, const string& presetName, string* error)
{
	if (!CheckExistingPresetName(agentName, presetName, error))
		return false;

	const unique_ptr<SettingsFileLock> lock = LockPreset(agentName, presetName, error);
	if (!lock)
		return false;

	error_code removeError;
	fs::remove(GetPresetSettingsPath(agentName, presetName), removeError);
	if (removeError)
		return Fail(error, "could not delete preset '" + presetName + "': " + removeError.message());

	return true;
}
