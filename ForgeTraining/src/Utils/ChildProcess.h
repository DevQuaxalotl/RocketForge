#pragma once

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace RocketForge {

	struct ChildProcessOptions {
		std::filesystem::path executable;
		std::vector<std::string> arguments;
		std::filesystem::path workingDirectory;

		/** Added to this process's environment, replacing variables of the same name. */
		std::vector<std::pair<std::string, std::string>> environment;

		std::optional<std::chrono::milliseconds> timeLimit;

		/** Polled while the process runs; returning true ends it. */
		std::function<bool()> stopRequested;
	};

	enum class ChildProcessEnd { Exited, TimedOut, Stopped };

	struct ChildProcessResult {
		ChildProcessEnd end = ChildProcessEnd::Exited;

		/** Meaningful only when the process exited. On Linux, a process that a signal ended has 128 plus the signal's number. */
		int exitCode = 0;

		/** stdout and stderr, in the order they were written. */
		std::string output;
	};

	/**
	 * Runs a process without a console window or input, and waits for it.
	 * The process and anything it started end with it, the time limit or a stop request.
	 * It also ends with this process, however this process ends; on Linux, what it started can then outlive it.
	 * Throws std::runtime_error when it can't be started.
	 */
	ChildProcessResult RunChildProcess(const ChildProcessOptions& options);

	/** Throws std::runtime_error when the platform can't say. */
	std::filesystem::path CurrentExecutablePath();
}
