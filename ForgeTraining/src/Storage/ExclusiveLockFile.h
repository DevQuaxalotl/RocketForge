#pragma once

#include <cstdint>
#include <filesystem>

namespace RocketForgeTraining {
	/** A lock file that one owner at a time can hold, across processes. The system releases it when the owner's process ends. */
	class ExclusiveLockFile {
	public:
		/** What happens to the file once its owner lets go of it. */
		enum class OnRelease { Keep, Delete };

		/** Creates the file, and its folder, when missing. Doesn't wait for another owner: check Held() for the result. */
		ExclusiveLockFile(const std::filesystem::path& path, OnRelease onRelease);

		/** Lets go of the file, and deletes it when asked to. */
		~ExclusiveLockFile();

		ExclusiveLockFile(const ExclusiveLockFile&) = delete;
		ExclusiveLockFile& operator=(const ExclusiveLockFile&) = delete;

		/** False when another owner holds the file, or it can't be opened. */
		bool Held() const { return _handle != NO_HANDLE; }

	private:
		static constexpr intptr_t NO_HANDLE = -1;

		std::filesystem::path _path;
		OnRelease _onRelease;
		intptr_t _handle = NO_HANDLE;
	};
}
