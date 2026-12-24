#pragma once

#include <RocketForgeInference/Core/SaveFormat.h>

#include <filesystem>
#include <string>
#include <vector>

namespace RocketForge {
	/** What one conversion did, in the order it happened. */
	struct SaveConversionReport {
		std::filesystem::path root;

		/** Holds the original of every file the conversion changed, moved or removed, at its path under root. */
		std::filesystem::path backupFolder;

		/** The backups of the unfinished conversions this one completed, oldest first; they hold what those changed. */
		std::vector<std::filesystem::path> earlierBackupFolders;

		SaveFormatVersion fromVersion;
		SaveFormatVersion toVersion;
		std::vector<std::string> changedFiles;

		/** Saves the conversion couldn't keep, each with its reason; their files are in the backup folder. */
		std::vector<std::string> movedAside;

		bool AlreadyCurrent() const { return fromVersion == toVersion; }
	};

	/**
	 * Converts every save under root to SAVE_FORMAT_VERSION and marks root with it.
	 * root is an agent's Models folder, or a model folder outside one (an RLBot folder or a copied checkpoint).
	 * Each changed file is copied first into a backup folder beside root, which the report names.
	 * Throws std::invalid_argument when root sits inside another save root, such as a build inside a Models folder.
	 * Throws std::runtime_error when root is missing, when a newer build wrote it, or when a file can't be read or written;
	 * the backup then holds the originals of the files changed so far, and the next call finishes the conversion.
	 */
	SaveConversionReport ConvertSaves(const std::filesystem::path& root);

	/**
	 * Converts saves copied into folder from a source in format fromVersion.
	 * It converts in place and without a backup, since the source keeps the originals.
	 * The folder takes the format of the root it was copied into, so it gets no marker of its own.
	 */
	void ConvertCopiedSaves(const std::filesystem::path& folder, const SaveFormatVersion& fromVersion);
}
