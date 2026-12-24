#include "SettingsFileLock.h"

#include <stdexcept>

namespace {
	std::filesystem::path LockPath(const std::filesystem::path& settingsPath) {
		const std::filesystem::path fullPath = std::filesystem::absolute(settingsPath);
		return fullPath.parent_path() / ("." + fullPath.filename().string() + ".lock");
	}
}

namespace RocketForgeTraining {
	// Deleted on release, because presets sit in the bot's source folder.
	SettingsFileLock::SettingsFileLock(const std::filesystem::path& settingsPath) :
			_file(LockPath(settingsPath), ExclusiveLockFile::OnRelease::Delete) {
		if (!_file.Held())
			throw std::runtime_error(
				"The preset file " + settingsPath.string() +
				" is in use by a training run, or its lock file can't be written. "
				"To train another build at the same time, duplicate the preset."
			);
	}
}
