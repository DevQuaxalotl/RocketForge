#include "SaveConversion.h"

#include "Storage/BuildStorage.h"
#include "Storage/StagedPath.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <algorithm>
#include <fstream>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	// Hidden, so no migration and no reader of the saves takes it for one of them.
	constexpr const char* PROGRESS_FILE_NAME = ".save_conversion.json";
	constexpr const char* PROGRESS_VERSION_KEY = "from_version";
	constexpr const char* PROGRESS_BACKUPS_KEY = "backup_folders";
	constexpr int PROGRESS_INDENT = 2;

	std::string ToUtf8(const fs::path& path) {
		const std::u8string text = path.generic_u8string();
		return std::string(text.begin(), text.end());
	}

	fs::path FromUtf8(const std::string& text) {
		return fs::path(std::u8string(text.begin(), text.end()));
	}

	bool Hidden(const fs::path& path) {
		return path.filename().string().starts_with('.');
	}

	template <typename Visit>
	void ForEachFile(const fs::path& root, Visit visit) {
		std::vector<fs::path> found;

		for (fs::recursive_directory_iterator entry(root), end; entry != end; ++entry) {
			if (Hidden(entry->path())) {
				if (entry->is_directory())
					entry.disable_recursion_pending();
				continue;
			}

			if (entry->is_regular_file())
				found.push_back(entry->path());
		}

		// Sorted, so a conversion's report and its renames come out the same on every machine.
		std::sort(found.begin(), found.end());
		for (const fs::path& path : found)
			visit(path);
	}

	/**
	 * Moves path to destination, merging into a destination folder that earlier steps started by backing up files inside path.
	 * A file already in the destination is the original, so it is kept and the converted copy is dropped.
	 */
	void MoveMerging(const fs::path& path, const fs::path& destination) {
		if (!fs::exists(destination)) {
			fs::create_directories(destination.parent_path());
			RocketForge::RenameSave(path, destination);
			return;
		}

		if (fs::is_directory(path) && fs::is_directory(destination)) {
			std::vector<fs::path> children;
			for (const fs::directory_entry& child : fs::directory_iterator(path))
				children.push_back(child.path());

			for (const fs::path& child : children)
				MoveMerging(child, destination / child.filename());
		}

		fs::remove_all(path);
	}

	/** Replaces path through a temporary file, so a conversion that stops here leaves either the old contents or the new. */
	void ReplaceWithJson(const fs::path& path, const json& value, int indent) {
		const fs::path temp = path.string() + ".converting";
		{
			std::ofstream file(temp, std::ios::binary | std::ios::trunc);
			file << value.dump(indent);
			file.close();
			if (file.fail())
				throw std::runtime_error("Cannot write " + temp.string());
		}

		RocketForge::RenameSave(temp, path);
	}
}

void RocketForge::RenameSave(const fs::path& from, const fs::path& to) {
	if (const std::error_code error = RocketForgeTraining::RenameWithRetry(from, to))
		throw std::runtime_error("Cannot rename " + from.string() + " to " + to.string() + ": " + error.message());
}

RocketForge::SaveConversion::SaveConversion(fs::path root, fs::path backupFolder) {
	_report.root = std::move(root);
	_report.backupFolder = std::move(backupFolder);
}

void RocketForge::SaveConversion::BeginOrResume(const SaveFormatVersion& fromVersion) {
	json saved;

	if (std::ifstream file(ProgressPath()); file.good())
		saved = json::parse(file, nullptr, false);

	// A file left by a conversion that did finish names an older format than the folder's marker.
	if (saved.is_object() && saved.value(PROGRESS_VERSION_KEY, std::string()) == fromVersion.ToString())
		_progress = saved;
	else
		_progress = {{PROGRESS_VERSION_KEY, fromVersion.ToString()}};

	json backups = _progress.value(PROGRESS_BACKUPS_KEY, json::array());

	for (const json& name : backups) {
		const fs::path folder = Root().parent_path() / FromUtf8(name.get<std::string>());
		if (fs::exists(folder))
			_report.earlierBackupFolders.push_back(folder);
	}

	backups.push_back(ToUtf8(_report.backupFolder.filename()));
	Record(PROGRESS_BACKUPS_KEY, backups);
}

std::optional<json> RocketForge::SaveConversion::Recorded(const std::string& key) const {
	const auto found = _progress.find(key);
	return found == _progress.end() ? std::nullopt : std::optional<json>(*found);
}

void RocketForge::SaveConversion::Record(const std::string& key, const json& value) {
	_progress[key] = value;

	// Copied files are copied again after a failure, so their conversion never resumes.
	if (!_report.backupFolder.empty())
		ReplaceWithJson(ProgressPath(), _progress, PROGRESS_INDENT);
}

void RocketForge::SaveConversion::Finish() {
	// The folder is converted either way, and the next conversion ignores a file that names an older format.
	std::error_code ignored;
	fs::remove(ProgressPath(), ignored);
}

std::vector<fs::path> RocketForge::SaveConversion::FilesNamed(const std::string& fileName) const {
	std::vector<fs::path> files;
	ForEachFile(Root(), [&](const fs::path& path) {
		if (path.filename() == fileName)
			files.push_back(path);
	});
	return files;
}

std::vector<fs::path> RocketForge::SaveConversion::FilesWithExtension(const std::string& extension) const {
	std::vector<fs::path> files;
	ForEachFile(Root(), [&](const fs::path& path) {
		if (path.extension() == extension)
			files.push_back(path);
	});
	return files;
}

std::vector<fs::path> RocketForge::SaveConversion::FoldersHolding(const std::string& fileName) const {
	std::vector<fs::path> folders;
	for (const fs::path& file : FilesNamed(fileName))
		folders.push_back(file.parent_path());
	return folders;
}

std::optional<json> RocketForge::SaveConversion::ReadJson(const fs::path& path) const {
	std::ifstream file(path);
	if (!file.good())
		return std::nullopt;

	json value = json::parse(file, nullptr, false);
	if (value.is_discarded())
		throw std::runtime_error("Cannot convert " + Relative(path) + ": it isn't valid JSON");
	return value;
}

void RocketForge::SaveConversion::WriteJson(const fs::path& path, const json& value) {
	BackUp(path);
	ReplaceWithJson(path, value, RocketForge::DetectJsonIndent(path));
	RecordChange(path);
}

void RocketForge::SaveConversion::BackUp(const fs::path& path) {
	if (std::find(_backedUp.begin(), _backedUp.end(), path) != _backedUp.end())
		return;

	if (!_report.backupFolder.empty() && fs::exists(path)) {
		const fs::path destination = BackupPath(path);
		fs::create_directories(destination.parent_path());
		fs::copy(path, destination, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
	}

	_backedUp.push_back(path);
}

void RocketForge::SaveConversion::RecordChange(const fs::path& path) {
	const std::string relative = Relative(path);
	if (std::find(_report.changedFiles.begin(), _report.changedFiles.end(), relative) == _report.changedFiles.end())
		_report.changedFiles.push_back(relative);
}

void RocketForge::SaveConversion::MoveAside(const fs::path& path, const std::string& reason) {
	if (_report.backupFolder.empty()) {
		fs::remove_all(path);
	} else {
		MoveMerging(path, BackupPath(path));
	}

	_backedUp.push_back(path);
	_report.movedAside.push_back(Relative(path) + ": " + reason);
}

void RocketForge::SaveConversion::Rename(const fs::path& from, const fs::path& to) {
	if (fs::exists(to))
		throw std::runtime_error("Cannot rename " + Relative(from) + " to " + Relative(to) + ": the new name is taken");

	fs::create_directories(to.parent_path());
	RenameSave(from, to);
	_report.changedFiles.push_back(Relative(from) + " -> " + Relative(to));
}

std::string RocketForge::SaveConversion::Relative(const fs::path& path) const {
	return path.lexically_relative(Root()).generic_string();
}

std::string RocketForge::SaveConversion::RecordKey(const fs::path& path) const {
	return ToUtf8(path.lexically_relative(Root()));
}

fs::path RocketForge::SaveConversion::PathFromRecordKey(const std::string& key) const {
	return Root() / FromUtf8(key);
}

fs::path RocketForge::SaveConversion::EnclosingBuild(const fs::path& path) const {
	for (fs::path folder = path.parent_path();; folder = folder.parent_path()) {
		if (fs::is_regular_file(folder / RocketForgeTraining::BuildStorage::BUILD_FILE_NAME))
			return folder;
		if (folder == Root() || folder == folder.parent_path())
			return {};
	}
}

fs::path RocketForge::SaveConversion::ProgressPath() const {
	return Root() / PROGRESS_FILE_NAME;
}

fs::path RocketForge::SaveConversion::BackupPath(const fs::path& path) const {
	return _report.backupFolder / path.lexically_relative(Root());
}
