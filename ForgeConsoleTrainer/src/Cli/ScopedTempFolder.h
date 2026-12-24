#pragma once

#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>

namespace RocketForge::Cli {
	/** A folder of files written for one run of a command, removed with everything in it when the object goes away. */
	struct ScopedTempFolder {
		/** Empty until Create. */
		std::filesystem::path folder;

		ScopedTempFolder() = default;
		ScopedTempFolder(const ScopedTempFolder&) = delete;
		ScopedTempFolder& operator=(const ScopedTempFolder&) = delete;

		~ScopedTempFolder() {
			std::error_code ignored;
			if (!folder.empty())
				std::filesystem::remove_all(folder, ignored);
		}

		/** Makes `rocketforge-<purpose>-<random digits>` in the system's temporary folder; call it once. */
		void Create(const std::string& purpose) {
			std::random_device random;
			char digits[17];
			std::snprintf(digits, sizeof(digits), "%08x%08x", random(), random());

			folder = std::filesystem::temp_directory_path() / ("rocketforge-" + purpose + "-" + digits);
			std::filesystem::create_directories(folder);
		}
	};
}
