#pragma once

#include <optional>

namespace RocketForgeTests {

	/** First argument that makes the test program act as a child process for the ChildProcess tests. */
	constexpr const char* CHILD_PROCESS_MODE_FLAG = "--child-process-mode";

	/** Runs the requested child mode and returns its exit code, or nothing when the program wasn't started as a child. */
	std::optional<int> RunChildProcessMode(int argc, char** argv);
}
