#pragma once

#include "ExclusiveLockFile.h"

#include <filesystem>

namespace RocketForgeTraining {
	/**
	 * Holds a preset's settings file for one writer.
	 * A run saves its whole settings file each time it records progress,
	 * so it holds this lock throughout, and every other writer takes it for the length of its save.
	 */
	class SettingsFileLock {
	public:
		/** Throws std::runtime_error when a run or another writer holds the file. */
		explicit SettingsFileLock(const std::filesystem::path& settingsPath);

	private:
		ExclusiveLockFile _file;
	};
}
