#pragma once

#include "ExclusiveLockFile.h"

#include <filesystem>
#include <memory>
#include <vector>

namespace RocketForgeTraining {
	/** Process-owned writer lock shared by GUI, console, and scripted queue launches. */
	class TrainingBuildLock {
	public:
		/** Throws std::runtime_error when another trainer holds the build. */
		explicit TrainingBuildLock(const std::filesystem::path& buildDirectory);

	private:
		ExclusiveLockFile _file;
	};

	/**
	 * Takes the writer lock of every build in a Models folder, so no trainer writes there while the caller holds them.
	 * Throws std::runtime_error naming the first build another trainer holds, and then holds none.
	 */
	std::vector<std::unique_ptr<TrainingBuildLock>> LockAllBuilds(const std::filesystem::path& modelsFolder);
}
