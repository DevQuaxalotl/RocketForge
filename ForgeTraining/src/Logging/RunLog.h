#pragma once

#include "Logging/RunLogFile.h"
#include "Logging/TeeStreamBuf.h"

#include <filesystem>
#include <memory>
#include <string>

namespace RocketForge {
	/** The folder run logs go in: Logs under the project root. */
	std::filesystem::path RunLogFolder();

	struct RunLogOptions {
		/** Names the log and decides which logs it replaces: "gui" or "console". */
		std::string app;

		std::filesystem::path folder = RunLogFolder();
		size_t keep = KEEP_LOG_COUNT;
	};

	/**
	 * Copies everything the process writes to cout and cerr into one log file for the run, flushed line by line,
	 * and writes crashes into it. See Documentation/Debugging.md.
	 * Streams are restored when it is destroyed, so destroy it before replacing the buffer it wrapped.
	 */
	class RunLog {
	public:
		/**
		 * Starts the log, tee-ing whatever buffers cout and cerr hold now.
		 * Returns null, without touching the streams, when ROCKETFORGE_DISABLE_RUN_LOG is set to a non-empty value
		 * or the file can't be opened; the second case prints one warning to cerr.
		 */
		static std::unique_ptr<RunLog> Start(const RunLogOptions& options);

		/** Stops the crash handler writing, then gives cout and cerr back the buffers they had. */
		~RunLog();

		RunLog(const RunLog&) = delete;
		RunLog& operator=(const RunLog&) = delete;

		/** The file the streams are copied into, for other output that should land in the same log. */
		RunLogFile& File() { return _file; }


		const std::filesystem::path& Path() const { return _file.Path(); }

	private:
		explicit RunLog(const std::filesystem::path& path);

		RunLogFile _file;
		std::streambuf* _originalOut;
		std::streambuf* _originalErr;
		TeeStreamBuf _outTee;
		TeeStreamBuf _errTee;
	};
}
