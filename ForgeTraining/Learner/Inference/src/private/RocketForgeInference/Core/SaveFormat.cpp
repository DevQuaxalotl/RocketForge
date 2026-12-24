#include <RocketForgeInference/Core/SaveFormat.h>

#include <nlohmann/json.hpp>

#include <fstream>

namespace fs = std::filesystem;

namespace {
	constexpr const char* RELEASE_KEY = "save_format";
	constexpr const char* DEV_REVISION_KEY = "dev_revision";

	// The marker's only key in builds that counted format 2's dev revisions as formats of their own.
	constexpr const char* OLD_VERSION_KEY = "save_format_version";
	constexpr int OLD_VERSION_RELEASE = 2;

	// Before its marker exists, an agent's Models folder is known by its name or its build registry.
	constexpr const char* MODELS_FOLDER_NAME = "Models";
	constexpr const char* BUILD_REGISTRY_FILE_NAME = "builds.json";

	fs::path StartingFolder(const fs::path& path) {
		std::error_code error;
		const fs::path absolute = fs::absolute(path, error);
		const fs::path start = error ? path : absolute;

		// A new agent's Models folder may not exist yet; its parent holds the agent's source files, which aren't saves.
		return fs::is_directory(start, error) || start.filename() == MODELS_FOLDER_NAME ? start : start.parent_path();
	}

	std::optional<int> ReadInteger(const nlohmann::json& marker, const char* key) {
		const auto value = marker.find(key);
		if (value == marker.end() || !value->is_number_integer())
			return std::nullopt;

		return value->get<int>();
	}

	void CheckVersion(const fs::path& root, const RocketForge::SaveFormatVersion& version) {
		if (version > RocketForge::SAVE_FORMAT_VERSION)
			throw std::runtime_error(
				"The saves in " + root.string() + " use save format " + version.ToString() +
				", written by a newer build (this build reads " + RocketForge::SAVE_FORMAT_VERSION.ToString() + ")"
			);

		if (version < RocketForge::SAVE_FORMAT_VERSION)
			throw RocketForge::OldSaveFormatError(
				"The saves in " + root.string() + " use an older save format. Convert them with: " + RocketForge::UpgradeSavesCommand(root)
			);
	}
}

std::string RocketForge::SaveFormatVersion::ToString() const {
	const std::string releaseText = std::to_string(release);
	return devRevision == 0 ? releaseText : releaseText + "-dev." + std::to_string(devRevision);
}

std::optional<RocketForge::SaveFormatVersion> RocketForge::ReadSaveFormatVersion(const fs::path& folder) {
	std::ifstream file(folder / SAVE_FORMAT_FILE_NAME);
	if (!file.good())
		return std::nullopt;

	const nlohmann::json marker = nlohmann::json::parse(file, nullptr, false);
	if (!marker.is_object())
		return std::nullopt;

	if (const std::optional<int> release = ReadInteger(marker, RELEASE_KEY))
		return SaveFormatVersion{.release = *release, .devRevision = ReadInteger(marker, DEV_REVISION_KEY).value_or(0)};

	if (const std::optional<int> oldVersion = ReadInteger(marker, OLD_VERSION_KEY))
		return SaveFormatVersion{.release = OLD_VERSION_RELEASE, .devRevision = *oldVersion};

	return std::nullopt;
}

void RocketForge::WriteSaveFormatMarker(const fs::path& folder) {
	fs::create_directories(folder);

	nlohmann::ordered_json marker = {{RELEASE_KEY, SAVE_FORMAT_VERSION.release}};
	if (SAVE_FORMAT_VERSION.devRevision != 0)
		marker[DEV_REVISION_KEY] = SAVE_FORMAT_VERSION.devRevision;

	const fs::path path = folder / SAVE_FORMAT_FILE_NAME;
	const int indent = 2;
	std::ofstream file(path);
	file << marker.dump(indent) << "\n";
	file.close();
	if (file.fail())
		throw std::runtime_error("Cannot write the save format marker " + path.string());
}

fs::path RocketForge::SaveFormatRoot(const fs::path& path) {
	const fs::path start = StartingFolder(path);

	std::error_code error;

	for (fs::path folder = start; !folder.empty(); folder = folder.parent_path()) {
		if (fs::is_regular_file(folder / SAVE_FORMAT_FILE_NAME, error))
			return folder;
		if (folder == folder.parent_path())
			break;
	}

	for (fs::path folder = start; !folder.empty(); folder = folder.parent_path()) {
		if (folder.filename() == MODELS_FOLDER_NAME || fs::is_regular_file(folder / BUILD_REGISTRY_FILE_NAME, error))
			return folder;
		if (folder == folder.parent_path())
			break;
	}

	return start;
}

RocketForge::SaveFormatVersion RocketForge::SaveFormatOf(const fs::path& path) {
	return ReadSaveFormatVersion(SaveFormatRoot(path)).value_or(FIRST_RELEASE_SAVE_FORMAT);
}

bool RocketForge::HoldsSaves(const fs::path& folder) {
	std::error_code error;

	for (fs::recursive_directory_iterator entry(folder, error), end; !error && entry != end; entry.increment(error)) {
		if (entry->path().filename().string().starts_with('.')) {
			if (entry->is_directory(error))
				entry.disable_recursion_pending();
			continue;
		}

		if (entry->is_regular_file(error))
			return true;
	}

	return false;
}

void RocketForge::RequireCurrentSaveFormat(const fs::path& path) {
	if (path.empty())
		return;

	const fs::path root = SaveFormatRoot(path);
	if (const std::optional<SaveFormatVersion> version = ReadSaveFormatVersion(root))
		CheckVersion(root, *version);
	else if (HoldsSaves(root))
		CheckVersion(root, FIRST_RELEASE_SAVE_FORMAT);
}

void RocketForge::EnsureSaveFormatMarker(const fs::path& root) {
	if (const std::optional<SaveFormatVersion> version = ReadSaveFormatVersion(root)) {
		CheckVersion(root, *version);
		return;
	}

	if (HoldsSaves(root))
		CheckVersion(root, FIRST_RELEASE_SAVE_FORMAT);
	WriteSaveFormatMarker(root);
}

std::string RocketForge::UpgradeSavesCommand(const fs::path& root) {
	return "ForgeConsoleTrainer upgrade-saves \"" + root.string() + "\"";
}
