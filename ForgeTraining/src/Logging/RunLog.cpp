#include "Logging/RunLog.h"

#include "Logging/CrashHandler.h"

#include <ForgePython/PythonOutputLog.h>

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
	bool IsDisabledByEnvironment() {
		const char* value = std::getenv("ROCKETFORGE_DISABLE_RUN_LOG");

		return value != nullptr && *value != '\0';
	}

	int CurrentProcessId() {
#ifdef _WIN32
		return _getpid();
#else
		return getpid();
#endif
	}
}

std::filesystem::path RocketForge::RunLogFolder() {
	return std::filesystem::path(PROJECT_ROOT) / "Logs";
}

RocketForge::RunLog::RunLog(const std::filesystem::path& path) :
		_file(path),
		_originalOut(std::cout.rdbuf()),
		_originalErr(std::cerr.rdbuf()),
		_outTee(_originalOut, _file),
		_errTee(_originalErr, _file) {
}

std::unique_ptr<RocketForge::RunLog> RocketForge::RunLog::Start(const RunLogOptions& options) {
	if (IsDisabledByEnvironment())
		return nullptr;

	const auto now = std::chrono::system_clock::now();
	const std::filesystem::path path = MakeRunLogPath(options.folder, options.app, now, CurrentProcessId());

	std::unique_ptr<RunLog> log;

	try {
		log.reset(new RunLog(path));
	} catch (const std::exception& error) {
		std::cerr << "Warning: no run log this time. " << error.what() << "\n";

		return nullptr;
	}

	const std::time_t time = std::chrono::system_clock::to_time_t(now);
	std::tm local{};
#ifdef _WIN32
	localtime_s(&local, &time);
#else
	localtime_r(&time, &local);
#endif

	std::ostringstream header;
	header << "==== RocketForge " << options.app << " started " << std::put_time(&local, "%Y-%m-%d %H:%M:%S") << " ====\n";
	log->_file.Write(header.str());

	PruneRunLogs(options.folder, options.app, options.keep, path);

	std::cout.rdbuf(&log->_outTee);
	std::cerr.rdbuf(&log->_errTee);
	InstallCrashHandler(log->_file);
	SetPythonOutputLog([file = &log->_file](std::string_view text) { file->Write(text); });

	return log;
}

RocketForge::RunLog::~RunLog() {
	SetPythonOutputLog({});
	UninstallCrashHandler();

	// Only undo a tee that is still ours; a stream someone re-pointed since is theirs to restore.
	if (std::cout.rdbuf() == &_outTee)
		std::cout.rdbuf(_originalOut);

	if (std::cerr.rdbuf() == &_errTee)
		std::cerr.rdbuf(_originalErr);
}
