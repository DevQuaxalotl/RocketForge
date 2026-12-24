#include "ChildProcessModes.h"
#include "TestSupport.h"

#include <Utils/ChildProcess.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

using RocketForge::ChildProcessEnd;
using RocketForge::ChildProcessOptions;
using RocketForge::ChildProcessResult;

namespace {
	constexpr size_t FLOOD_BYTES = 4 * 1024 * 1024;

	/** How long the modes that only end when they're killed would otherwise run. */
	constexpr auto SILENT_RUN = 60s;

	/** Far above what ending a process takes, and far below SILENT_RUN. */
	constexpr auto PROMPT_END = 10s;

	ChildProcessResult RunMode(std::vector<std::string> modeAndArguments, ChildProcessOptions options = {}) {
		options.executable = RocketForge::CurrentExecutablePath();
		options.workingDirectory = std::filesystem::current_path();
		options.arguments = std::move(modeAndArguments);
		options.arguments.insert(options.arguments.begin(), RocketForgeTests::CHILD_PROCESS_MODE_FLAG);

		return RocketForge::RunChildProcess(options);
	}

	std::vector<std::string> OutputLines(const std::string& output) {
		std::vector<std::string> lines;
		std::istringstream stream(output);
		for (std::string line; std::getline(stream, line);) {
			if (!line.empty() && line.back() == '\r')
				line.pop_back();

			lines.push_back(line);
		}

		return lines;
	}

	// Grows the file until something ends this process, so a test can see whether it still runs.
	int WriteHeartbeats(const char* path) {
		const auto deadline = std::chrono::steady_clock::now() + SILENT_RUN;
		while (std::chrono::steady_clock::now() < deadline) {
			std::ofstream(path, std::ios::app) << '.';
			std::this_thread::sleep_for(20ms);
		}

		return 0;
	}

	uintmax_t FileSize(const std::filesystem::path& path) {
		std::error_code error;
		const uintmax_t size = std::filesystem::file_size(path, error);
		return error ? 0 : size;
	}
}

std::optional<int> RocketForgeTests::RunChildProcessMode(int argc, char** argv) {
	if (argc < 3 || std::string(argv[1]) != CHILD_PROCESS_MODE_FLAG)
		return std::nullopt;

	const std::string mode = argv[2];
	const std::vector<std::string> arguments(argv + 3, argv + argc);

	if (mode == "echo") {
		for (const std::string& argument : arguments)
			std::printf("%s\n", argument.c_str());

		return 0;
	}

	if (mode == "exit")
		return std::stoi(arguments.at(0));

	if (mode == "flood") {
		const std::string flood(FLOOD_BYTES, 'x');
		std::fwrite(flood.data(), 1, flood.size(), stdout);
		return 0;
	}

	if (mode == "env") {
		const char* value = std::getenv(arguments.at(0).c_str());
		std::printf("%s\n", value ? value : "");
		return 0;
	}

	if (mode == "sleep") {
		std::this_thread::sleep_for(SILENT_RUN);
		return 0;
	}

	if (mode == "heartbeat")
		return WriteHeartbeats(arguments.at(0).c_str());

	if (mode == "nested-heartbeat")
		return RunMode({"heartbeat", arguments.at(0)}).exitCode;

	std::fprintf(stderr, "unknown child process mode: %s\n", mode.c_str());
	return 2;
}

TEST(ChildProcess, PassesArgumentsUnchanged) {
	const std::vector<std::string> arguments = {
		"two words",
		"a\"quote",
		"trailing\\",
		"C:\\a b\\",
		"",
		"Environment/Games=512;Training/X=1",
	};
	std::vector<std::string> modeAndArguments = {"echo"};
	modeAndArguments.insert(modeAndArguments.end(), arguments.begin(), arguments.end());

	EXPECT_EQ(OutputLines(RunMode(modeAndArguments).output), arguments);
}

TEST(ChildProcess, ReturnsTheExitCodeAndAllOutput) {
	const ChildProcessResult failed = RunMode({"exit", "7"});
	EXPECT_EQ(failed.end, ChildProcessEnd::Exited);
	EXPECT_EQ(failed.exitCode, 7);

	// More than a pipe holds, so the process can only finish while its output is being read.
	const ChildProcessResult flooded = RunMode({"flood"});
	EXPECT_EQ(flooded.exitCode, 0);
	EXPECT_EQ(flooded.output.size(), FLOOD_BYTES);
}

TEST(ChildProcess, TimeLimitEndsASilentProcess) {
	const auto start = std::chrono::steady_clock::now();
	const ChildProcessResult result = RunMode({"sleep"}, {.timeLimit = 500ms});

	EXPECT_EQ(result.end, ChildProcessEnd::TimedOut);
	EXPECT_LT(std::chrono::steady_clock::now() - start, PROMPT_END);
}

TEST(ChildProcess, AStopRequestEndsASilentProcess) {
	int polls = 0;
	const auto stopOnTheThirdPoll = [&polls] { return ++polls >= 3; };

	const auto start = std::chrono::steady_clock::now();
	const ChildProcessResult result = RunMode({"sleep"}, {.stopRequested = stopOnTheThirdPoll});

	EXPECT_EQ(result.end, ChildProcessEnd::Stopped);
	EXPECT_EQ(polls, 3);
	EXPECT_LT(std::chrono::steady_clock::now() - start, PROMPT_END);
}

TEST(ChildProcess, AKilledProcessTakesItsOwnChildWithIt) {
	const std::filesystem::path heartbeats = RocketForgeTests::TestTempDir() / "heartbeats";
	const auto grandchildRuns = [&heartbeats] { return FileSize(heartbeats) > 0; };

	const ChildProcessResult result =
		RunMode({"nested-heartbeat", heartbeats.string()}, {.timeLimit = SILENT_RUN, .stopRequested = grandchildRuns});
	ASSERT_EQ(result.end, ChildProcessEnd::Stopped) << result.output;

	std::this_thread::sleep_for(300ms);
	const uintmax_t sizeAfterTheKill = FileSize(heartbeats);
	std::this_thread::sleep_for(500ms);
	EXPECT_EQ(FileSize(heartbeats), sizeAfterTheKill);
}

TEST(ChildProcess, AddsEnvironmentVariables) {
	const ChildProcessResult added =
		RunMode({"env", "FORGE_CHILD_PROCESS_TEST"}, {.environment = {{"FORGE_CHILD_PROCESS_TEST", "a value"}}});
	EXPECT_EQ(OutputLines(added.output), std::vector<std::string>{"a value"});

	const ChildProcessResult replaced = RunMode({"env", "PATH"}, {.environment = {{"PATH", "replaced"}}});
	EXPECT_EQ(OutputLines(replaced.output), std::vector<std::string>{"replaced"});

	// Without additions the child sees this process's environment.
	EXPECT_EQ(OutputLines(RunMode({"env", "PATH"}).output), std::vector<std::string>{std::getenv("PATH")});
}

TEST(ChildProcess, ThrowsWhenTheExecutableIsMissing) {
	ChildProcessOptions options;
	options.executable = RocketForgeTests::TestTempDir() / "missing-program";
	options.workingDirectory = std::filesystem::current_path();

	try {
		RocketForge::RunChildProcess(options);
		FAIL() << "a missing executable should throw";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find("missing-program"), std::string::npos) << error.what();
	}
}
