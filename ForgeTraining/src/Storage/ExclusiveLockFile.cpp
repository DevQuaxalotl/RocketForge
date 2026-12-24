#include "ExclusiveLockFile.h"

#ifdef _WIN32
#include <windows.h>

#include <chrono>
#include <thread>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace RocketForgeTraining {
	ExclusiveLockFile::ExclusiveLockFile(const std::filesystem::path& path, OnRelease onRelease) : _onRelease(onRelease) {
		std::filesystem::create_directories(path.parent_path());
		_path = std::filesystem::canonical(path.parent_path()) / path.filename();

#ifdef _WIN32
		const DWORD noSharing = 0;
		const DWORD flags = FILE_ATTRIBUTE_NORMAL | (onRelease == OnRelease::Delete ? FILE_FLAG_DELETE_ON_CLOSE : 0);
		const DWORD access = GENERIC_READ | GENERIC_WRITE;

		// A virus scanner or the search indexer can hold a new file for a moment, which looks the same as another owner.
		constexpr int attempts = 5;
		constexpr auto retryDelay = std::chrono::milliseconds(20);

		for (int attempt = 0; attempt < attempts; ++attempt) {
			if (attempt > 0)
				std::this_thread::sleep_for(retryDelay);

			const HANDLE file = CreateFileW(_path.c_str(), access, noSharing, nullptr, OPEN_ALWAYS, flags, nullptr);

			if (file != INVALID_HANDLE_VALUE) {
				_handle = reinterpret_cast<intptr_t>(file);
				break;
			}
		}
#else
		const mode_t ownerOnly = 0600;
		const int file = ::open(_path.c_str(), O_CREAT | O_RDWR, ownerOnly);
		if (file < 0)
			return;

		// The last owner may have deleted the file between the open and the lock, and a deleted file locks nobody out.
		struct stat opened = {};
		struct stat named = {};
		const bool locked = ::flock(file, LOCK_EX | LOCK_NB) == 0 && ::fstat(file, &opened) == 0 && ::stat(_path.c_str(), &named) == 0 &&
			opened.st_ino == named.st_ino;

		if (locked)
			_handle = file;
		else
			::close(file);
#endif
	}

	ExclusiveLockFile::~ExclusiveLockFile() {
		if (!Held())
			return;

#ifdef _WIN32
		CloseHandle(reinterpret_cast<HANDLE>(_handle));
#else
		if (_onRelease == OnRelease::Delete)
			::unlink(_path.c_str());

		::close(int(_handle));
#endif
	}
}
