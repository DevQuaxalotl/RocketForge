#include <gtest/gtest.h>

#include "ChildProcessModes.h"
#include "Cli/CliErrors.h"
#include "Commands/Commands.h"
#include "Commands/TuneMachineCommand.h"
#include "MachineTuning/TuningTrial.h"
#include "Settings/MachineSettings.h"
#include "TestSupport.h"

#include <algorithm>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <sstream>

using namespace RocketForge::Cli;
using namespace RocketForge::MachineTuning;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {
	const std::string THREADS = "Collection Threads";
	const std::string SPIN = "Idle Spin Microseconds";

	CliArgs ParseArgs(const std::vector<std::string>& arguments) {
		const std::vector<CliCommand> commands = MachineTuningCommands();
		return CliArgs::Parse(arguments, commands.front().options);
	}

	StageParameterOverride Setting(const std::string& group, const std::string& name, const std::string& value) {
		return {.group = group, .name = name, .value = value};
	}

	StageSettings Entry(const std::string& stageName) {
		StageSettings entry;
		entry.stageName = stageName;
		return entry;
	}

	/** A queue of stages and a plan that skips the entries at the given positions. */
	struct Queue {
		ForgeSettings settings;
		std::vector<QueuePlanEntry> plan;

		Queue(const std::vector<StageSettings>& stages, const std::set<size_t>& skipped) {
			settings.stages = stages;
			for (size_t i = 0; i < stages.size(); i++)
				plan.push_back({
					.stageIndex = i,
					.stageName = stages[i].stageName,
					.kind = skipped.contains(i) ? ActionKind::Skip : ActionKind::Continue,
				});
		}
	};

	void ExpectUsageError(const std::function<void()>& call, const std::string& expectedText) {
		try {
			call();
			ADD_FAILURE() << "expected a usage error that mentions " << expectedText;
		} catch (const CliUsageError& error) {
			EXPECT_NE(std::string(error.what()).find(expectedText), std::string::npos) << error.what();
		}
	}

	std::string ReadFile(const fs::path& path) {
		std::ifstream in(path, std::ios::binary);
		return {std::istreambuf_iterator<char>(in), {}};
	}

	/** A settings file's entries by name, in file order. */
	std::vector<std::pair<std::string, std::string>> SettingsIn(const fs::path& path) {
		std::vector<std::pair<std::string, std::string>> values;
		for (const StageParameterOverride& override : LoadMachineSettings(path).value.executionOverrides)
			values.emplace_back(override.name, override.value);

		return values;
	}

	/** A run that tunes two settings, and whose fake machine is 10% faster with 22 threads and again with 50 µs of idle spin. */
	struct Fixture {
		fs::path folder = RocketForgeTests::TestTempDir();
		TuningRun run;
		std::ostringstream out;

		/** Replaces the fake machine's outcome of a trial, counted from 0. */
		std::function<void(int index, TrialOutcome&)> change;
		int trials = 0;

		explicit Fixture(const Overrides& fileSettings = {Setting("Training", "Training CUDA Graphs", "false")}) {
			run.settingsPath = folder / "forge_machine_settings.json";
			run.logPath = folder / "Logs" / "tuning.json";
			run.target = "example-agent / example-basic-score";
			run.inputs.tuned = {TunableSetting::CollectionThreads, TunableSetting::IdleSpinMicroseconds};
			run.inputs.arenas = 256;
			run.inputs.batchSize = 200'000;
			run.inputs.microBatchSize = 50'000;
			run.inputs.cpu.allCores = {.automaticThreads = 24, .physicalCores = 16};
			run.inputs.machineSettings = fileSettings;

			std::string error;
			if (!fileSettings.empty())
				EXPECT_TRUE(SaveMachineSettings(run.settingsPath, {fileSettings}, &error)) << error;
		}

		fs::path BackupPath() const { return folder / "forge_machine_settings.json.bak"; }

		int Run() {
			return RunTuning(
				run,
				[this](const Trial& trial) {
					TrialOutcome outcome;
					outcome.seconds = 60;
					outcome.result.overallSps = 200'000;
					for (const StageParameterOverride& override : trial.settings) {
						if ((override.name == THREADS && override.value == "22") || (override.name == SPIN && override.value == "50"))
							outcome.result.overallSps *= 1.1;
					}

					if (change)
						change(trials, outcome);

					trials++;
					return outcome;
				},
				out
			);
		}

		bool Printed(const std::string& text) const { return out.str().find(text) != std::string::npos; }
	};
}

TEST(ChooseTuningEntry, PicksTheEntryThatTrainsNext) {
	StageSettings transfer = Entry("b");
	transfer.transfer.emplace();

	ForgeSettings paramTest = Queue({Entry("a"), Entry("b")}, {}).settings;
	paramTest.paramTest.emplace();

	const Queue firstDone({Entry("a"), Entry("b"), Entry("c")}, {0});
	const Queue allDone({Entry("a"), Entry("b"), Entry("c")}, {0, 1, 2});
	const Queue transferNext({Entry("a"), transfer}, {0});
	const Queue listedTwice({Entry("a"), Entry("a")}, {0});

	EXPECT_EQ(ChooseTuningEntry(firstDone.settings, firstDone.plan, std::nullopt), 1);
	EXPECT_EQ(ChooseTuningEntry(allDone.settings, allDone.plan, std::nullopt), 2);
	EXPECT_EQ(ChooseTuningEntry(allDone.settings, allDone.plan, "b"), 1);
	EXPECT_EQ(ChooseTuningEntry(firstDone.settings, firstDone.plan, "not-queued"), std::nullopt);

	// The second entry's overrides are the ones that will train.
	EXPECT_EQ(ChooseTuningEntry(listedTwice.settings, listedTwice.plan, "a"), 1);

	const std::vector<QueuePlanEntry>& paramTestPlan = firstDone.plan;
	ExpectUsageError([&] { ChooseTuningEntry(paramTest, paramTestPlan, std::nullopt); }, "--stage");
	EXPECT_EQ(ChooseTuningEntry(paramTest, paramTestPlan, "b"), 1);

	ExpectUsageError([&] { ChooseTuningEntry(transferNext.settings, transferNext.plan, std::nullopt); }, "--stage");
	EXPECT_EQ(ChooseTuningEntry(transferNext.settings, transferNext.plan, "b"), 1);

	ExpectUsageError([] { ChooseTuningEntry({}, {}, std::nullopt); }, "--stage");
}

TEST(ResolveTunedSettings, FileSettingsAreFixedUnlessRetuned) {
	using enum TunableSetting;

	const Overrides file = {
		Setting("Environment", "Games", "512"),
		Setting("Environment", "Performance Cores Only", "true"),
		Setting("Training", "Training CUDA Graphs", "false"),
	};

	const struct {
		std::vector<std::string> arguments;
		std::set<TunableSetting> expected;
	} cases[] = {
		{{}, {CollectionThreads, IdleSpinMicroseconds, MicroBatchSize}},
		{{"--retune", "Environment/Games"}, {CollectionThreads, IdleSpinMicroseconds, Games, MicroBatchSize}},
		{{"--retune", "all"}, {PerformanceCoresOnly, CollectionThreads, IdleSpinMicroseconds, Games, MicroBatchSize}},
		{{"--skip", "Training/Micro Batch Size; Environment/Collection Threads"}, {IdleSpinMicroseconds}},
		{{"--retune", "all", "--skip", "Environment/Games"}, {PerformanceCoresOnly, CollectionThreads, IdleSpinMicroseconds, MicroBatchSize}
		},
	};

	for (const auto& testCase : cases) {
		SCOPED_TRACE(testCase.arguments.empty() ? "no options" : testCase.arguments.back());
		EXPECT_EQ(ResolveTunedSettings(ParseArgs(testCase.arguments), file), testCase.expected);
	}
}

TEST(ResolveTunedSettings, RejectsSettingsItCannotTune) {
	const struct {
		std::vector<std::string> arguments;
		std::string expectedText;
	} cases[] = {
		{{"--skip", "Environment/Games", "--retune", "Environment/Games"}, "Environment/Games"},
		{{"--skip", "Environment/Gamse"}, "Environment/Gamse"},
		{{"--retune", "Training/Training CUDA Graphs"}, "Training/Training CUDA Graphs"},
		{{"--skip", "all"}, "all"},
		{{"--skip", ";"}, "--skip"},
	};

	for (const auto& testCase : cases) {
		SCOPED_TRACE(testCase.expectedText);
		ExpectUsageError([&] { ResolveTunedSettings(ParseArgs(testCase.arguments), {}); }, testCase.expectedText);
	}
}

TEST(TrialArguments, PassesTheWholeWorkload) {
	TuningTarget target = {.agentName = "example-agent", .buildName = "V1", .stageName = "example-basic-score"};
	target.stageOverrides = {Setting("Training", "Batch Size", "100000"), Setting("Training", "Epochs", "2")};
	target.checkpointPath = "segments/v1.00/checkpoints";

	Trial trial;
	trial.settings = {Setting("Environment", "Games", "512"), Setting("Environment", THREADS, "14")};
	trial.warmupIterations = 7;
	trial.measuredIterations = 12;

	const std::vector<std::string> start = {
		"training-benchmark",
		"--agent",
		"example-agent",
		"--stage",
		"example-basic-score",
		"--stage-workload",
	};
	const auto startWith = [&start](const std::vector<std::string>& rest) {
		std::vector<std::string> arguments = start;
		arguments.insert(arguments.end(), rest.begin(), rest.end());
		return arguments;
	};

	EXPECT_EQ(
		TrialArguments(target, ParseArgs({"--preset", "main"}), trial, "result.json"),
		startWith({
			"--override",
			"Training/Batch Size=100000;Training/Epochs=2",
			"--exec",
			"Environment/Games=512;Environment/Collection Threads=14",
			"--checkpoint-path",
			target.checkpointPath.string(),
			"--warmup-iterations",
			"7",
			"--iterations",
			"12",
			"--json",
			"result.json",
		})
	);

	target.stageOverrides.clear();
	target.checkpointPath.clear();
	trial.settings.clear();
	EXPECT_EQ(
		TrialArguments(target, ParseArgs({}), trial, "result.json"),
		startWith({"--warmup-iterations", "7", "--iterations", "12", "--json", "result.json"})
	);

	const std::vector<std::string> withOpponents =
		TrialArguments(target, ParseArgs({"--recent-opponents", "--static-opponents", "Nexto"}), trial, "result.json");
	EXPECT_EQ(std::ranges::count(withOpponents, "--recent-opponents"), 1);

	const auto staticOpponents = std::ranges::find(withOpponents, "--static-opponents");
	ASSERT_NE(staticOpponents, withOpponents.end());
	EXPECT_EQ(*std::next(staticOpponents), "Nexto");
}

TEST(RunTuning, WritesOnlyChangedSettingsAndABackup) {
	Fixture fixture({Setting("Training", "Training CUDA Graphs", "false"), Setting("Environment", THREADS, "8")});
	const std::string before = ReadFile(fixture.run.settingsPath);

	EXPECT_EQ(fixture.Run(), 0) << fixture.out.str();

	using Values = std::vector<std::pair<std::string, std::string>>;
	EXPECT_EQ(SettingsIn(fixture.run.settingsPath), (Values{{"Training CUDA Graphs", "false"}, {THREADS, "22"}, {SPIN, "50"}}));
	EXPECT_EQ(ReadFile(fixture.BackupPath()), before);
	EXPECT_TRUE(fs::exists(fixture.run.logPath));

	// Everything a container needs, the file's own entries included.
	EXPECT_TRUE(
		fixture.Printed("\"Training/Training CUDA Graphs=false;Environment/Collection Threads=22;Environment/Idle Spin Microseconds=50\"")
	) << fixture.out.str();
	EXPECT_TRUE(fixture.Printed("200,000 -> 242,000 SPS (+21%)")) << fixture.out.str();
}

TEST(RunTuning, ATrialsOutputThatIsNotUtf8StaysInTheLog) {
	Fixture fixture;
	fixture.change = [](int, TrialOutcome& outcome) {
		outcome.end = TrialEnd::Failed;
		outcome.failure = "exit code 1: can't open C:/Users/Andr\xE9/checkpoints";
	};

	EXPECT_EQ(fixture.Run(), 1);
	EXPECT_NE(ReadFile(fixture.run.logPath).find("can't open C:/Users/Andr"), std::string::npos) << fixture.out.str();
}

TEST(RunTuning, SaysWhatThisMachineCannotTune) {
	Fixture fixture;
	fixture.run.inputs.tuned = {TunableSetting::MicroBatchSize};
	fixture.run.inputs.usesCuda = false;

	EXPECT_EQ(fixture.Run(), 0);
	EXPECT_EQ(fixture.trials, 1);
	EXPECT_TRUE(fixture.Printed("Micro Batch Size")) << fixture.out.str();
	EXPECT_TRUE(fixture.Printed("skipped: training here doesn't use CUDA")) << fixture.out.str();
	EXPECT_FALSE(fixture.Printed("About ")) << fixture.out.str();
}

TEST(RunTuning, CreatesTheFileWhenThereIsNone) {
	Fixture fixture(Overrides{});

	EXPECT_EQ(fixture.Run(), 0) << fixture.out.str();

	EXPECT_EQ(SettingsIn(fixture.run.settingsPath).size(), size_t(2));
	EXPECT_FALSE(fs::exists(fixture.BackupPath()));
}

TEST(RunTuning, LeavesTheFileAlone) {
	const struct {
		const char* label;
		bool dryRun;
		std::function<void(int index, TrialOutcome&)> change;
		int expectedExitCode;
		const char* expectedText;
	} cases[] = {
		{"dry run", true, {}, 0, "Environment/Collection Threads=22"},
		{"nothing faster", false, [](int, TrialOutcome& outcome) { outcome.result.overallSps = 200'000; }, 0, "unchanged"},
		{"stopped",
		 false,
		 [](int index, TrialOutcome& outcome) {
			 if (index == 10)
				 outcome.end = TrialEnd::Stopped;
		 },
		 1,
		 "Stopped"},
		{"failed baseline",
		 false,
		 [](int, TrialOutcome& outcome) {
			 outcome.end = TrialEnd::Failed;
			 outcome.failure = "exit code 1: no such stage";
		 },
		 1,
		 "no such stage"},
	};

	for (const auto& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		Fixture fixture;
		fixture.run.dryRun = testCase.dryRun;
		fixture.change = testCase.change;
		const std::string before = ReadFile(fixture.run.settingsPath);

		EXPECT_EQ(fixture.Run(), testCase.expectedExitCode);
		EXPECT_TRUE(fixture.Printed(testCase.expectedText)) << fixture.out.str();
		EXPECT_EQ(ReadFile(fixture.run.settingsPath), before);
		EXPECT_FALSE(fs::exists(fixture.BackupPath()));
		EXPECT_TRUE(fs::exists(fixture.run.logPath));
	}
}

TEST(RunTuning, AFailedFinalCheckLeavesTheFileAlone) {
	Fixture lasting;
	ASSERT_EQ(lasting.Run(), 0);

	// The final check is the last eight trials.
	const int finalCheckStart = lasting.trials - 8;
	Fixture fixture;
	fixture.change = [finalCheckStart](int index, TrialOutcome& outcome) {
		if (index >= finalCheckStart)
			outcome.result.overallSps = 200'000;
	};
	const std::string before = ReadFile(fixture.run.settingsPath);

	EXPECT_EQ(fixture.Run(), 0);
	EXPECT_TRUE(fixture.Printed("Final check")) << fixture.out.str();
	EXPECT_EQ(ReadFile(fixture.run.settingsPath), before);
	EXPECT_FALSE(fs::exists(fixture.BackupPath()));
}

TEST(RunTuning, KeepsEditsMadeWhileItRan) {
	Fixture fixture;
	fixture.change = [&fixture](int index, TrialOutcome&) {
		if (index != 0)
			return;

		const Overrides edited = {Setting("Training", "Fisher Rows Per Chunk", "512"), Setting("Environment", THREADS, "6")};
		std::string error;
		EXPECT_TRUE(SaveMachineSettings(fixture.run.settingsPath, {edited}, &error)) << error;
	};

	EXPECT_EQ(fixture.Run(), 0);

	using Values = std::vector<std::pair<std::string, std::string>>;
	EXPECT_EQ(SettingsIn(fixture.run.settingsPath), (Values{{"Fisher Rows Per Chunk", "512"}, {THREADS, "6"}, {SPIN, "50"}}));
	EXPECT_TRUE(fixture.Printed("Left Environment/Collection Threads alone")) << fixture.out.str();
}

TEST(RunTuning, DoesNotReplaceAFileThatBecameInvalid) {
	const std::string broken = "{ \"executionOverrides\": [";
	Fixture fixture;
	fixture.change = [&](int index, TrialOutcome&) {
		if (index == 0)
			std::ofstream(fixture.run.settingsPath, std::ios::binary) << broken;
	};

	EXPECT_EQ(fixture.Run(), 1);
	EXPECT_EQ(ReadFile(fixture.run.settingsPath), broken);
	EXPECT_TRUE(fixture.Printed("Environment/Collection Threads=22")) << fixture.out.str();
}

TEST(RunTrialProcess, AProcessWithoutAResultFailed) {
	const fs::path resultPath = RocketForgeTests::TestTempDir() / "result.json";
	const auto runMode = [&resultPath](std::vector<std::string> mode, std::optional<double> timeLimitSeconds = {}) {
		mode.insert(mode.begin(), RocketForgeTests::CHILD_PROCESS_MODE_FLAG);
		return RunTrialProcess({.timeLimitSeconds = timeLimitSeconds}, mode, resultPath);
	};

	const TrialOutcome exited = runMode({"exit", "3"});
	EXPECT_EQ(exited.end, TrialEnd::Failed);
	EXPECT_NE(exited.failure.find("exit code 3"), std::string::npos) << exited.failure;

	// A result that an earlier trial left behind doesn't count.
	std::ofstream(resultPath) << R"({"overallSps": 1000})";
	const TrialOutcome silent = runMode({"echo", "first line", "last line"});
	EXPECT_EQ(silent.end, TrialEnd::Failed);
	EXPECT_NE(silent.failure.find("last line"), std::string::npos) << silent.failure;

	constexpr double SHORT_LIMIT_SECONDS = 0.2;
	EXPECT_EQ(runMode({"sleep"}, SHORT_LIMIT_SECONDS).end, TrialEnd::TimedOut);
}
