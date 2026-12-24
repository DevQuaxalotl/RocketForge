#pragma once

#include "SaveConverter.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace RocketForge {
	/**
	 * Renames a file or folder, retrying while another program, such as a virus scanner, briefly holds it.
	 * Throws std::runtime_error when it still can't.
	 */
	void RenameSave(const std::filesystem::path& from, const std::filesystem::path& to);

	/**
	 * The files one conversion works on, and its backup.
	 * Each migration finds its files here and writes them back through here, so every change is backed up first.
	 * A conversion of copied files has no backup folder: their source keeps the originals.
	 * One that stops partway leaves a progress file, so the next run can finish it.
	 */
	class SaveConversion {
	public:
		/** Converts under root; an empty backupFolder converts without a backup. */
		SaveConversion(std::filesystem::path root, std::filesystem::path backupFolder);

		const std::filesystem::path& Root() const { return _report.root; }

		/**
		 * Starts the progress file for saves in fromVersion, or picks up the one an unfinished conversion of them left.
		 * This run still backs up into its own folder, since training can have changed the saves in between.
		 */
		void BeginOrResume(const SaveFormatVersion& fromVersion);

		/** What this conversion, or the unfinished run it resumes, recorded under key; empty when neither did. */
		std::optional<nlohmann::json> Recorded(const std::string& key) const;

		/** Records what a rerun couldn't work out from files this one has changed; call it before changing them. */
		void Record(const std::string& key, const nlohmann::json& value);

		/** Removes the progress file once root is marked as converted. */
		void Finish();

		/** Every file under the root with this name, skipping hidden folders such as the catalog cache. */
		std::vector<std::filesystem::path> FilesNamed(const std::string& fileName) const;

		/** Every file under the root with this extension, such as ".json", skipping hidden folders. */
		std::vector<std::filesystem::path> FilesWithExtension(const std::string& extension) const;

		/** Every folder under the root, root included, holding a file with this name. */
		std::vector<std::filesystem::path> FoldersHolding(const std::string& fileName) const;

		/** The file's JSON, or empty when it is missing; throws when it exists but isn't valid JSON. */
		std::optional<nlohmann::json> ReadJson(const std::filesystem::path& path) const;

		/** Backs the file up, then replaces it through a temporary file at the indent it already uses. */
		void WriteJson(const std::filesystem::path& path, const nlohmann::json& value);

		/** Copies the file into the backup before a migration rewrites it; a second call for the same file does nothing. */
		void BackUp(const std::filesystem::path& path);

		/** Records a file a migration wrote by other means, after BackUp. */
		void RecordChange(const std::filesystem::path& path);

		/** Moves a file or folder into the backup, or deletes it when there is none, and records why the converted saves lose it. */
		void MoveAside(const std::filesystem::path& path, const std::string& reason);

		/**
		 * Renames a file or folder within the root, making the new name's parent folders.
		 * The report records the old name, and the contents need no backup.
		 */
		void Rename(const std::filesystem::path& from, const std::filesystem::path& to);

		/** path relative to the root, for messages. */
		std::string Relative(const std::filesystem::path& path) const;

		/** path relative to the root in UTF-8, which JSON needs, for what Record keeps. */
		std::string RecordKey(const std::filesystem::path& path) const;

		/** The path RecordKey made key from. */
		std::filesystem::path PathFromRecordKey(const std::string& key) const;

		/** The nearest folder above path, up to the root, that holds a build; empty when none does. */
		std::filesystem::path EnclosingBuild(const std::filesystem::path& path) const;

		SaveConversionReport& Report() { return _report; }

	private:
		std::filesystem::path BackupPath(const std::filesystem::path& path) const;

		std::filesystem::path ProgressPath() const;

		SaveConversionReport _report;

		/** The progress file's contents. */
		nlohmann::json _progress = nlohmann::json::object();

		std::vector<std::filesystem::path> _backedUp;
	};

	/** One step towards the current save format, named for what it changes. */
	struct SaveMigration {
		/** The newest format that needs the step; every older one needs it too. */
		SaveFormatVersion fromVersion;
		const char* name;

		/** Converts every file of its kind under the conversion's root, throwing on one it can't read. */
		void (*run)(SaveConversion& conversion);
	};

	/** Every migration, in the order they run. */
	const std::vector<SaveMigration>& SaveMigrations();
}
