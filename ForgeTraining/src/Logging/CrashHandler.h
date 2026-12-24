#pragma once

#include "Logging/RunLogFile.h"

namespace RocketForge {
	/**
	 * Makes a crash write what happened to log, then lets the process end as it would have.
	 * Covers std::terminate, the C signals SIGSEGV, SIGABRT, SIGFPE and SIGILL, and on Windows an unhandled exception,
	 * which also gets a best-effort stack trace.
	 * The handlers stay installed for the life of the process; they do nothing after UninstallCrashHandler.
	 */
	void InstallCrashHandler(RunLogFile& log);

	/** Stops the handlers writing, for when the log they write to is about to be destroyed. */
	void UninstallCrashHandler();
}
