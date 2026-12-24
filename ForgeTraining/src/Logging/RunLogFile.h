#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>

namespace RocketForge {
	/** How many logs of one app a new run leaves in the log folder; older ones are deleted. */
	inline constexpr size_t KEEP_LOG_COUNT = 10;

	/**
	 * One run's log file, written so that a crash can't lose finished output.
	 * Every write is flushed to the OS before it returns.
	 */
	class RunLogFile {
	public:
		/** Opens file for appending, creating its folder. Throws std::runtime_error if it can't be opened. */
		explicit RunLogFile(const std::filesystem::path& file);

		RunLogFile(const RunLogFile&) = delete;
		RunLogFile& operator=(const RunLogFile&) = delete;

		/** Appends text and flushes. Safe to call from any thread. */
		void Write(std::string_view text);

		/**
		 * For a crash handler: appends text even when another thread holds the file,
		 * because that thread may be the one that crashed, and waiting for it would hang the process.
		 * Never throws.
		 */
		void WriteWithoutWaiting(std::string_view text) noexcept;

		const std::filesystem::path& Path() const { return _path; }

	private:
		std::filesystem::path _path;
		std::ofstream _stream;
		std::mutex _mutex;
	};

	/** Returns folder/forge-<app>-<yyyymmdd-HHMMSS in local time>-<processId>.log. The process id keeps same-second starts apart. */
	std::filesystem::path MakeRunLogPath(
		const std::filesystem::path& folder,
		const std::string& app,
		std::chrono::system_clock::time_point now,
		int processId
	);

	/**
	 * Deletes all but the newest `keep` logs of `app` in folder, ordered by name (the time sorts lexically).
	 * Leaves `current`, other apps' logs, and any file that isn't a run log. Errors are ignored: pruning is housekeeping.
	 */
	void PruneRunLogs(const std::filesystem::path& folder, const std::string& app, size_t keep, const std::filesystem::path& current);
}
