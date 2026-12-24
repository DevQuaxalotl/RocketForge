#pragma once

#include <filesystem>
#include <string>
#include <system_error>

namespace RocketForgeTraining {
	/** Returns a sibling of destination that no other concurrent writer, in this or another process, is given. */
	std::filesystem::path MakeStagingPath(const std::filesystem::path& destination);

	/** Recognizes Windows locks that can briefly prevent a file or directory rename. */
	bool IsFileInUseError(const std::error_code& error);

	/**
	 * Renames a file or directory, replacing destination.
	 * On Windows it retries sharing conflicts, which can block the caller for about two seconds.
	 */
	std::error_code RenameWithRetry(const std::filesystem::path& source, const std::filesystem::path& destination);

	/**
	 * Writes text through a staging file and RenameWithRetry, so a reader or a crash never finds a partial file.
	 * Creates the parent folder, and throws when it can't. Returns the OS error when the write or the rename fails.
	 */
	std::error_code ReplaceFileContents(const std::filesystem::path& path, const std::string& text);
}
