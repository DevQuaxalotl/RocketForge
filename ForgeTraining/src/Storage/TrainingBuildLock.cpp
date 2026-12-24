#include "TrainingBuildLock.h"

#include "BuildStorage.h"

#include <stdexcept>
#include <string>

namespace RocketForgeTraining {
	TrainingBuildLock::TrainingBuildLock(const std::filesystem::path& buildDirectory) :
			_file(buildDirectory / ".training-writer.lock", ExclusiveLockFile::OnRelease::Keep) {
		if (!_file.Held())
			throw std::runtime_error(
				"This build is already in use by another trainer, or its writer lock is inaccessible: " + buildDirectory.string()
			);
	}

	std::vector<std::unique_ptr<TrainingBuildLock>> LockAllBuilds(const std::filesystem::path& modelsFolder) {
		std::vector<std::unique_ptr<TrainingBuildLock>> locks;

		for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(modelsFolder)) {
			if (!entry.is_directory() || !std::filesystem::is_regular_file(entry.path() / BuildStorage::BUILD_FILE_NAME))
				continue;

			try {
				locks.push_back(std::make_unique<TrainingBuildLock>(entry.path()));
			} catch (const std::runtime_error& error) {
				throw std::runtime_error(
					"build " + entry.path().filename().string() + " is in use by a running trainer (" + error.what() + ")"
				);
			}
		}

		return locks;
	}
}
