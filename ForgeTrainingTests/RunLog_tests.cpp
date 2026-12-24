#include <gtest/gtest.h>

#include "TestSupport.h"

#include "Logging/RunLog.h"
#include "Logging/RunLogFile.h"
#include "Logging/TeeStreamBuf.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>

using namespace RocketForge;

namespace {

	std::string ReadAll(const std::filesystem::path& file) {
		std::ifstream in(file, std::ios::binary);
		std::ostringstream text;
		text << in.rdbuf();

		return text.str();
	}

	void Touch(const std::filesystem::path& file) {
		std::ofstream(file) << "x";
	}

}

TEST(RunLogFile, WritesAreOnDiskBeforeTheFileIsClosed) {
	const auto file = RocketForgeTests::TestTempDir("flush") / "run.log";
	RunLogFile log(file);

	log.Write("a\n");

	EXPECT_EQ(ReadAll(file), "a\n");
}

TEST(RunLogFile, UnwritableFolderThrows) {
	const auto blocker = RocketForgeTests::TestTempDir("blocked") / "file";
	Touch(blocker);

	EXPECT_THROW(RunLogFile(blocker / "run.log"), std::runtime_error);
}

TEST(TeeStreamBuf, ForwardsToDownstreamAndLog) {
	const auto file = RocketForgeTests::TestTempDir("tee") / "run.log";
	RunLogFile log(file);
	std::stringbuf downstream;
	TeeStreamBuf tee(&downstream, log);
	std::ostream out(&tee);

	out << "line\ntail" << std::flush;

	EXPECT_EQ(downstream.str(), "line\ntail");
	EXPECT_EQ(ReadAll(file), "line\ntail");
}

TEST(TeeStreamBuf, FlushesLogOnEveryNewline) {
	const auto file = RocketForgeTests::TestTempDir("teeNewline") / "run.log";
	RunLogFile log(file);
	std::stringbuf downstream;
	TeeStreamBuf tee(&downstream, log);
	std::ostream out(&tee);

	out << "x\n";

	EXPECT_EQ(ReadAll(file), "x\n");
}

TEST(TeeStreamBuf, KeepsLoggingAfterDownstreamFails) {
	const auto file = RocketForgeTests::TestTempDir("teeClosed") / "run.log";
	RunLogFile log(file);

	// Refuses every write, as a closed terminal does.
	std::stringbuf downstream(std::ios::in);
	TeeStreamBuf tee(&downstream, log);
	std::ostream out(&tee);

	out << "saving" << std::endl;
	out << "saved" << std::endl;

	EXPECT_TRUE(out.good());
	EXPECT_EQ(ReadAll(file), "saving\nsaved\n");
}

TEST(MakeRunLogPath, IncludesAppTimeAndPid) {
	struct Case {
		std::string app;
		int processId;
	};

	const auto now = std::chrono::system_clock::now();
	std::set<std::string> names;

	for (const Case& testCase : {Case{"gui", 7}, Case{"console", 7}, Case{"console", 8}}) {
		SCOPED_TRACE(testCase.app + " " + std::to_string(testCase.processId));

		const std::string name = MakeRunLogPath("Logs", testCase.app, now, testCase.processId).filename().string();

		EXPECT_TRUE(name.starts_with("forge-" + testCase.app + "-")) << name;
		EXPECT_TRUE(name.ends_with("-" + std::to_string(testCase.processId) + ".log")) << name;
		EXPECT_EQ(
			name.size(),
			std::string("forge-" + testCase.app + "-yyyymmdd-HHMMSS-" + std::to_string(testCase.processId) + ".log").size()
		);
		names.insert(name);
	}

	EXPECT_EQ(names.size(), 3u);
}

TEST(PruneRunLogs, KeepsNewestAndNeverTouchesOthers) {
	const auto folder = RocketForgeTests::TestTempDir("prune");

	for (int index = 0; index < 12; index++)
		Touch(folder / ("forge-console-20260101-0000" + std::string(index < 10 ? "0" : "") + std::to_string(index) + "-1.log"));

	for (int index = 0; index < 3; index++)
		Touch(folder / ("forge-gui-20260101-00000" + std::to_string(index) + "-1.log"));

	Touch(folder / "notes.txt");

	PruneRunLogs(folder, "console", 10, folder / "forge-console-20260101-000011-1.log");

	size_t console = 0;
	size_t gui = 0;

	for (const auto& entry : std::filesystem::directory_iterator(folder)) {
		const std::string name = entry.path().filename().string();
		console += name.starts_with("forge-console-");
		gui += name.starts_with("forge-gui-");
	}

	EXPECT_EQ(console, 10u);
	EXPECT_EQ(gui, 3u);
	EXPECT_TRUE(std::filesystem::exists(folder / "notes.txt"));
	EXPECT_TRUE(std::filesystem::exists(folder / "forge-console-20260101-000011-1.log"));
	EXPECT_FALSE(std::filesystem::exists(folder / "forge-console-20260101-000000-1.log"));
}

namespace {

	/** Sets an environment variable until destroyed. */
	class ScopedEnvironment {
	public:
		/** Keeps a value that is already set, so a death-test child that re-runs the test keeps the one its parent passed down. */
		ScopedEnvironment(const char* name, const std::string& value) : _name(name) {
			if (std::getenv(name) != nullptr)
				return;

#ifdef _WIN32
			_putenv_s(name, value.c_str());
#else
			setenv(name, value.c_str(), 1);
#endif
		}

		~ScopedEnvironment() {
#ifdef _WIN32
			_putenv_s(_name, "");
#else
			unsetenv(_name);
#endif
		}

	private:
		const char* _name;
	};

	size_t CountLogs(const std::filesystem::path& folder) {
		size_t count = 0;

		if (std::filesystem::exists(folder)) {
			for (const auto& entry : std::filesystem::directory_iterator(folder))
				count += entry.path().extension() == ".log";
		}

		return count;
	}

	std::string ReadOnlyLog(const std::filesystem::path& folder) {
		for (const auto& entry : std::filesystem::directory_iterator(folder))
			return ReadAll(entry.path());

		return {};
	}

}

TEST(RunLog, RestoresStreamsOnDestruction) {
	std::streambuf* out = std::cout.rdbuf();
	std::streambuf* err = std::cerr.rdbuf();

	{
		auto log = RunLog::Start({.app = "test", .folder = RocketForgeTests::TestTempDir("restore")});

		ASSERT_NE(log, nullptr);
		EXPECT_NE(std::cout.rdbuf(), out);
	}

	EXPECT_EQ(std::cout.rdbuf(), out);
	EXPECT_EQ(std::cerr.rdbuf(), err);
}

TEST(RunLog, TeesBothStreamsIntoOneFile) {
	const auto folder = RocketForgeTests::TestTempDir("both");
	std::ostringstream captured;
	std::streambuf* out = std::cout.rdbuf(captured.rdbuf());

	{
		auto log = RunLog::Start({.app = "test", .folder = folder});

		ASSERT_NE(log, nullptr);
		std::cout << "to cout\n";
		std::cerr << "to cerr\n";
	}

	std::cout.rdbuf(out);
	const std::string text = ReadOnlyLog(folder);

	EXPECT_EQ(captured.str(), "to cout\n");
	EXPECT_TRUE(text.starts_with("==== RocketForge test started ")) << text;
	EXPECT_LT(text.find("to cout\n"), text.find("to cerr\n"));
	EXPECT_NE(text.find("to cerr\n"), std::string::npos);
}

TEST(RunLog, DisabledByEnvironmentVariable) {
	const auto folder = RocketForgeTests::TestTempDir("disabled");
	ScopedEnvironment disable("ROCKETFORGE_DISABLE_RUN_LOG", "1");

	auto log = RunLog::Start({.app = "test", .folder = folder});

	EXPECT_EQ(log, nullptr);
	EXPECT_EQ(CountLogs(folder), 0u);
}

TEST(RunLog, ContinuesWhenFolderIsUnwritable) {
	const auto blocker = RocketForgeTests::TestTempDir("unwritable") / "file";
	Touch(blocker);
	std::ostringstream warnings;
	std::streambuf* err = std::cerr.rdbuf(warnings.rdbuf());

	auto log = RunLog::Start({.app = "test", .folder = blocker / "Logs"});

	std::cerr.rdbuf(err);

	EXPECT_EQ(log, nullptr);
	EXPECT_NE(warnings.str().find("Warning: no run log"), std::string::npos);
}

TEST(RunLogCrash, LastLinesSurviveAnAbort) {
	const auto folder = RocketForgeTests::TestTempDir("crash");
	ScopedEnvironment logFolder("ROCKETFORGE_TEST_LOG_DIR", folder.string());

	// The child runs this test again with its own temp root, so it takes the folder from the environment.
	EXPECT_DEATH(
		{
			auto log = RunLog::Start({.app = "test", .folder = std::getenv("ROCKETFORGE_TEST_LOG_DIR")});
			std::cout << "last words\n";
			std::abort();
		},
		""
	);

	const std::string text = ReadOnlyLog(folder);

	EXPECT_NE(text.find("last words\n"), std::string::npos) << text;
	EXPECT_NE(text.find("=== Signal"), std::string::npos) << text;
}
