#include "StagedPath.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <fstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

fs::path RocketForgeTraining::MakeStagingPath(const fs::path& destination) {
	static std::atomic_uint64_t sequence = 1;
#ifdef _WIN32
	const uint64_t processId = GetCurrentProcessId();
#else
	const uint64_t processId = static_cast<uint64_t>(getpid());
#endif
	fs::path staged = destination;
	staged += ".tmp." + std::to_string(processId) + "." + std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
	return staged;
}

bool RocketForgeTraining::IsFileInUseError(const std::error_code& error) {
#ifdef _WIN32
	return error.category() == std::system_category() &&
		(error.value() == ERROR_ACCESS_DENIED || error.value() == ERROR_SHARING_VIOLATION || error.value() == ERROR_LOCK_VIOLATION);
#else
	return false;
#endif
}

std::error_code RocketForgeTraining::RenameWithRetry(const fs::path& source, const fs::path& destination) {
#ifdef _WIN32
	// Readers and file scanners can briefly hold a handle without FILE_SHARE_DELETE.
	constexpr int MAX_ATTEMPTS = 40;
	constexpr DWORD RETRY_DELAY_MS = 50;

	for (int attempt = 1;; ++attempt) {
		if (MoveFileExW(source.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
			return {};

		const std::error_code error(static_cast<int>(GetLastError()), std::system_category());
		if (!IsFileInUseError(error) || attempt == MAX_ATTEMPTS)
			return error;

		Sleep(RETRY_DELAY_MS);
	}
#else
	std::error_code error;
	fs::rename(source, destination, error);
	return error;
#endif
}

std::error_code RocketForgeTraining::ReplaceFileContents(const fs::path& path, const std::string& text) {
	fs::create_directories(path.parent_path());

	const fs::path stagingPath = MakeStagingPath(path);
	std::error_code cleanupError;

	{
		errno = 0;
		std::ofstream out(stagingPath, std::ios::binary | std::ios::trunc);
		if (!out.good())
			return std::error_code(errno ? errno : EIO, std::generic_category());

		out << text;
		out.close();

		if (out.fail()) {
			const std::error_code writeError(errno ? errno : EIO, std::generic_category());
			fs::remove(stagingPath, cleanupError);
			return writeError;
		}
	}

	const std::error_code error = RenameWithRetry(stagingPath, path);
	if (error)
		fs::remove(stagingPath, cleanupError);

	return error;
}
