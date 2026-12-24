#include <gtest/gtest.h>

#include "Cli/CliArgs.h"
#include "Cli/CliErrors.h"
#include "Commands/Commands.h"
#include "Commands/TrainingBenchmarkResult.h"
#include "Settings/ForgeSettings.h"
#include "TestSupport.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

using namespace RocketForge::Cli;

namespace fs = std::filesystem;

TEST(OutputFile, CreatesTheMissingFolderAndLeavesNoProbe) {
	const fs::path folder = RocketForgeTests::TestTempDir("benchmark_export_create") / "results" / "nested";
	const fs::path exportPath = folder / "run.xml";

	PrepareOutputFile(exportPath);

	EXPECT_TRUE(fs::is_directory(folder));
	EXPECT_TRUE(fs::is_empty(folder));
}

TEST(OutputFile, RejectsAnExistingFolder) {
	const fs::path folder = RocketForgeTests::TestTempDir("benchmark_export_folder") / "results";
	fs::create_directories(folder);

	EXPECT_THROW(PrepareOutputFile(folder), CliUsageError);
}

TEST(OutputFile, KeepsAnEarlierFilesContents) {
	const fs::path outputPath = RocketForgeTests::TestTempDir("output_file_kept") / "scores.csv";
	const std::string earlier = "results of an earlier run";
	fs::create_directories(outputPath.parent_path());
	std::ofstream(outputPath) << earlier;

	PrepareOutputFile(outputPath);

	std::ostringstream contents;
	contents << std::ifstream(outputPath).rdbuf();
	EXPECT_EQ(contents.str(), earlier);
}

TEST(OutputFile, FailsOnAFileThatCannotBeWritten) {
	const fs::path outputPath = RocketForgeTests::TestTempDir("output_file_locked") / "scores.csv";
	fs::create_directories(outputPath.parent_path());
	std::ofstream(outputPath) << "read-only";
	fs::permissions(outputPath, fs::perms::owner_read);
	if (std::ofstream(outputPath, std::ios::app).is_open())
		GTEST_SKIP() << "this user, such as root, can write read-only files";

	EXPECT_THROW(PrepareOutputFile(outputPath), CliRuntimeError);

	fs::permissions(outputPath, fs::perms::owner_all);
}

TEST(OutputFile, FailsWhenTheFolderCannotBeCreated) {
	const fs::path root = RocketForgeTests::TestTempDir("benchmark_export_blocked");
	fs::create_directories(root);
	std::ofstream(root / "blocker") << "a file where the folder should go";

	try {
		PrepareOutputFile(root / "blocker" / "run.xml");
		ADD_FAILURE() << "expected CliRuntimeError";
	} catch (const CliRuntimeError& error) {
		EXPECT_NE(std::string(error.what()).find("blocker"), std::string::npos) << error.what();
	}
}

TEST(ModelBenchmarkSettingsFile, AMistypedGameModeIsAUsageErrorInsteadOfASoccarRun) {
	const fs::path path = RocketForgeTests::TestTempDir("benchmark_game_mode") / "settings.json";
	std::ofstream(path) << R"({"gameMode":"Dropshott"})";

	try {
		ReadModelBenchmarkSettings(path);
		ADD_FAILURE() << "expected CliUsageError";
	} catch (const CliUsageError& error) {
		EXPECT_NE(std::string(error.what()).find("gameMode"), std::string::npos) << error.what();
	}
}

TEST(StartLibraryCommand, RefusesAnyModeButSoccar) {
	const fs::path folder = RocketForgeTests::TestTempDir("start_library_game_mode");
	const fs::path path = folder / "settings.json";

	const std::vector<CliCommand> commands = EvaluationCommands();
	const auto command =
		std::find_if(commands.begin(), commands.end(), [](const CliCommand& entry) { return entry.name == "start-library"; });
	ASSERT_NE(command, commands.end());

	for (const char* mode : {"Dropshot", "Dropshott"}) {
		SCOPED_TRACE(mode);
		std::ofstream(path) << nlohmann::json{{"gameMode", mode}}.dump();

		const std::vector<std::string> arguments =
			{"--out", (folder / "starts.bin").string(), "--states", "1", "--settings", path.string()};
		EXPECT_THROW(command->run(CliArgs::Parse(arguments, command->options)), CliUsageError);
	}
}

TEST(CheckGraphs, TheReportTellsGraphsThatChangeTrainingFromTrainingThatNeverRepeats) {
	constexpr double SAME = 0, FAR = 0.5, UNDEFINED = std::numeric_limits<double>::quiet_NaN();

	struct Case {
		double graphDifference, repeatDifference;
		int exitCode;
		const char* message;
	};

	const Case cases[] = {
		{SAME, SAME, 0, "Every network trains the same"},
		{FAR, SAME, 1, "Graphs change what these learn: head"},
		{UNDEFINED, SAME, 1, "Graphs change what these learn: head"},
		{FAR, FAR, 1, "these can't be checked: head"},
		{SAME, UNDEFINED, 1, "these can't be checked: head"}
	};

	for (const Case& expected : cases) {
		SCOPED_TRACE(testing::Message() << expected.graphDifference << ", " << expected.repeatDifference);
		RocketForge::TrainingGraphComparison comparison;
		comparison.networks = {{"policy", SAME, SAME}, {"head", expected.graphDifference, expected.repeatDifference}};
		std::ostringstream out;

		EXPECT_EQ(ReportGraphComparison(comparison, out), expected.exitCode);
		EXPECT_NE(out.str().find(expected.message), std::string::npos) << out.str();
	}
}

TEST(CheckGraphs, AMetricThatDiffersIsListedAndFailsNothing) {
	RocketForge::TrainingGraphComparison comparison;
	comparison.networks = {{"policy", 0, 0}};
	comparison.metrics = {{"Add-Ons/Steady", 0, 0}, {"Add-Ons/Frozen", 0.5, 0}};
	std::ostringstream out;

	EXPECT_EQ(ReportGraphComparison(comparison, out), 0);
	EXPECT_NE(out.str().find("Metric that differs: Add-Ons/Frozen (50.000% with graphs"), std::string::npos) << out.str();
	EXPECT_EQ(out.str().find("Add-Ons/Steady"), std::string::npos) << out.str();
}

TEST(CheckGraphs, RolloutCountsOutOfRangeAreUsageErrors) {
	const auto commands = GraphCheckCommands();
	const std::vector<std::string> target = {"--agent", "example-agent", "--stage", "example-basic-score", "--rollouts"};

	for (const char* rollouts : {"0", "101"}) {
		SCOPED_TRACE(rollouts);
		std::vector<std::string> arguments = target;
		arguments.push_back(rollouts);
		EXPECT_THROW(RunCheckGraphsCommand(CliArgs::Parse(arguments, commands.front().options)), CliUsageError);
	}
}

TEST(TrainingBenchmarkOverrides, RolloutGraphsFollowTheStageUnlessExplicitlyOverridden) {
	const auto commands = BenchmarkCommands();
	const auto command = std::ranges::find(commands, "training-benchmark", &CliCommand::name);
	ASSERT_NE(command, commands.end());

	for (const bool stageDefault : {false, true}) {
		SCOPED_TRACE(stageDefault);
		EXPECT_EQ(ResolveBenchmarkRolloutGraphs(CliArgs::Parse({}, command->options), stageDefault), stageDefault);
		EXPECT_TRUE(ResolveBenchmarkRolloutGraphs(CliArgs::Parse({"--graphs"}, command->options), stageDefault));
		EXPECT_FALSE(ResolveBenchmarkRolloutGraphs(CliArgs::Parse({"--no-rollout-graphs"}, command->options), stageDefault));
		EXPECT_EQ(ResolveBenchmarkRolloutGraphs(CliArgs::Parse({"--no-training-graphs"}, command->options), stageDefault), stageDefault);
	}

	const CliArgs conflict = CliArgs::Parse({"--graphs", "--no-rollout-graphs"}, command->options);
	EXPECT_THROW(ResolveBenchmarkRolloutGraphs(conflict, true), CliUsageError);
}

TEST(TrainingBenchmarkOverrides, BatchSizeIsOneIterationUnlessOverridden) {
	constexpr int64_t TIMESTEPS = 600'000;
	constexpr int64_t STAGE_BATCH = 50'000;

	const struct {
		const char* overrides;
		int64_t expected;
	} cases[] = {
		{"Training/Learning Rate=0.001", TIMESTEPS},
		{"reward:Batch Size=2", TIMESTEPS},
		{"Training/Batch Size=50000", STAGE_BATCH},
		{"Training/Learning Rate=0.001;Training/Batch Size=50000", STAGE_BATCH},
	};

	EXPECT_EQ(ResolveBenchmarkBatchSize(TIMESTEPS, STAGE_BATCH, {}), TIMESTEPS);

	for (const auto& testCase : cases) {
		SCOPED_TRACE(testCase.overrides);
		EXPECT_EQ(ResolveBenchmarkBatchSize(TIMESTEPS, STAGE_BATCH, ParseBenchmarkOverrides(testCase.overrides)), testCase.expected);
	}
}

TEST(TrainingBenchmarkOverrides, ParsesHyperparametersAndRewardWeights)
{
	using RocketForgeTraining::StageParameterOverrideKind;

	const std::vector<RocketForgeTraining::StageParameterOverride> overrides =
		ParseBenchmarkOverrides("Training/Self Imitation=false;Training/Entropy Controller=off;reward:Goal=2.5");

	ASSERT_EQ(overrides.size(), size_t(3));
	EXPECT_EQ(overrides[0].kind, StageParameterOverrideKind::Hyperparameter);
	EXPECT_EQ(overrides[0].group, "Training");
	EXPECT_EQ(overrides[0].name, "Self Imitation");
	EXPECT_EQ(overrides[0].value, "false");
	EXPECT_EQ(overrides[1].name, "Entropy Controller");
	EXPECT_EQ(overrides[1].value, "off");
	EXPECT_EQ(overrides[2].kind, StageParameterOverrideKind::RewardWeight);
	EXPECT_EQ(overrides[2].name, "Goal");
	EXPECT_EQ(overrides[2].value, "2.5");
}

TEST(TrainingBenchmarkOverrides, RejectsMalformedOrUnknownItems)
{
	const char* badItems[] = {
		"Training/Self Imitation",
		"Self Imitation=false",
		"Training/No Such Setting=1",
		"Training/Self Imitation=maybe",
		"reward:Goal=heavy",
		";",
	};

	for (const char* text : badItems) {
		SCOPED_TRACE(text);
		EXPECT_THROW(ParseBenchmarkOverrides(text), CliUsageError);
	}
}

TEST(TrainingBenchmarkOverrides, LaterOverrideReplacesTheSameSetting)
{
	const std::vector<RocketForgeTraining::StageParameterOverride> preset =
		ParseBenchmarkOverrides("Training/Self Imitation=true;Training/Entropy Controller=off");
	const std::vector<RocketForgeTraining::StageParameterOverride> commandLine = ParseBenchmarkOverrides("Training/Self Imitation=false");

	const std::vector<RocketForgeTraining::StageParameterOverride> layered =
		RocketForgeTraining::LayerParameterOverrides(preset, commandLine);

	ASSERT_EQ(layered.size(), size_t(2));
	EXPECT_EQ(layered[0].name, "Entropy Controller");
	EXPECT_EQ(layered[1].name, "Self Imitation");
	EXPECT_EQ(layered[1].value, "false");
}

TEST(TrainingBenchmarkOverrides, PresetStageOverridesComeFromTheFirstMatchingQueueEntry)
{
	RocketForgeTraining::ForgeSettings settings = {};
	settings.stages.resize(3);
	settings.stages[0].stageName = "example-ball-chase";
	settings.stages[1].stageName = "example-basic-score";
	settings.stages[1].parameterOverrides = ParseBenchmarkOverrides("Training/Self Imitation=false");
	settings.stages[2].stageName = "example-basic-score";
	settings.stages[2].parameterOverrides = ParseBenchmarkOverrides("Training/Self Imitation=true");

	const std::vector<RocketForgeTraining::StageParameterOverride> overrides = PresetStageOverrides(settings, "example-basic-score");

	ASSERT_EQ(overrides.size(), size_t(1));
	EXPECT_EQ(overrides[0].value, "false");
	EXPECT_THROW(PresetStageOverrides(settings, "example-advanced"), CliUsageError);
}

TEST(TrainingBenchmarkOverrides, SettingsFileOverridesApplyUnderCommandLineOverrides)
{
	RocketForgeTraining::ForgeSettings settings = {};
	settings.agentName = "example-agent";
	settings.stages.resize(1);
	settings.stages[0].stageName = "example-basic-score";
	settings.stages[0].parameterOverrides = ParseBenchmarkOverrides("Training/Self Imitation=true;Training/Entropy Controller=off");

	const fs::path settingsPath = RocketForgeTests::TestTempDir("benchmark_overrides_file") / "settings.json";
	std::string saveError;
	ASSERT_TRUE(RocketForge::JsonSaveToFile(settings, settingsPath, &saveError)) << saveError;

	const CliOptionSpec spec = {{"--preset", "--file", "--preset-stage", "--override"}, {"--all-features"}};
	const CliArgs args =
		CliArgs::Parse({"--file", settingsPath.string(), "--override", "Training/Self Imitation=false", "--all-features"}, spec);

	const std::vector<RocketForgeTraining::StageParameterOverride> overrides =
		ResolveTrainingBenchmarkOverrides(args, "example-agent", "example-basic-score");

	ASSERT_EQ(overrides.size(), size_t(2));
	EXPECT_EQ(overrides[0].name, "Entropy Controller");
	EXPECT_EQ(overrides[1].name, "Self Imitation");
	EXPECT_EQ(overrides[1].value, "false");
}

TEST(TrainingBenchmarkOverrides, NormalRunsUseStageFeaturesAndLeanRunsHonorOverrides) {
	const CliOptionSpec spec = {{"--preset", "--file", "--preset-stage", "--override"}, {"--all-features", "--lean"}};
	EXPECT_TRUE(ResolveTrainingBenchmarkOverrides(CliArgs::Parse({}, spec), "example-agent", "example-basic-score").empty());
	EXPECT_THROW(
		ResolveTrainingBenchmarkOverrides(CliArgs::Parse({"--lean", "--all-features"}, spec), "example-agent", "example-basic-score"),
		CliUsageError
	);

	const auto valueOf = [](const std::vector<RocketForgeTraining::StageParameterOverride>& overrides, const std::string& name) {
		std::vector<std::string> values;
		for (const auto& item : overrides)
			if (item.name == name)
				values.push_back(item.value);
		return values;
	};

	const CliArgs lean = CliArgs::Parse({"--lean", "--override", "Training/Self Imitation=true"}, spec);
	const auto leanOverrides = ResolveTrainingBenchmarkOverrides(lean, "example-agent", "example-basic-score");

	EXPECT_EQ(valueOf(leanOverrides, "Self Imitation"), std::vector<std::string>{"true"});
	EXPECT_EQ(valueOf(leanOverrides, "Critic Networks"), std::vector<std::string>{"1"});
	EXPECT_EQ(valueOf(leanOverrides, "Policy Optimizer"), std::vector<std::string>{"ADAM"});
	EXPECT_EQ(valueOf(leanOverrides, "Reachability"), std::vector<std::string>{"false"});

	const CliArgs full = CliArgs::Parse({"--override", "Training/Self Imitation=true", "--all-features"}, spec);
	const auto fullOverrides = ResolveTrainingBenchmarkOverrides(full, "example-agent", "example-basic-score");

	ASSERT_EQ(fullOverrides.size(), size_t(1));
	EXPECT_EQ(fullOverrides[0].name, "Self Imitation");
}

TEST(TrainingBenchmarkOverrides, FormatOverrideListReadsBack) {
	const std::string text = "Environment/Games=512;Training/Micro Batch Size=100000;reward:Touch=2";

	EXPECT_EQ(FormatOverrideList(ParseBenchmarkOverrides(text)), text);
	EXPECT_EQ(FormatOverrideList({}), "");
}

namespace {
	/** The usage error training-benchmark's workload options give for these arguments, or "" when they're accepted. */
	std::string WorkloadUsageError(const std::vector<std::string>& arguments) {
		const std::vector<CliCommand> commands = BenchmarkCommands();
		const auto command = std::ranges::find(commands, "training-benchmark", &CliCommand::name);

		try {
			RequireCompatibleWorkloadOptions(CliArgs::Parse(arguments, command->options));
		} catch (const CliUsageError& error) {
			return error.what();
		}

		return {};
	}
}

TEST(TrainingBenchmarkWorkload, RejectsOptionsThatSetTheSameValues) {
	const std::vector<std::vector<std::string>> conflicts = {
		{"--arenas", "256"},
		{"--timesteps", "1000"},
		{"--microbatch", "1000"},
		{"--graphs"},
		{"--no-rollout-graphs"},
		{"--no-training-graphs"},
		{"--tf32"},
	};

	for (const std::vector<std::string>& conflict : conflicts) {
		SCOPED_TRACE(conflict[0]);
		EXPECT_EQ(WorkloadUsageError(conflict), "");

		std::vector<std::string> withStageWorkload = conflict;
		withStageWorkload.push_back("--stage-workload");
		EXPECT_NE(WorkloadUsageError(withStageWorkload).find(conflict[0]), std::string::npos) << WorkloadUsageError(withStageWorkload);
	}
}

TEST(TrainingBenchmarkWorkload, ExecNeedsTheStageWorkload) {
	const std::string games = "Environment/Games=512";
	const std::string withoutWorkload = WorkloadUsageError({"--exec", games});
	EXPECT_NE(withoutWorkload.find("--stage-workload"), std::string::npos) << withoutWorkload;

	// --exec already carries Performance Cores Only.
	const std::string twoSources = WorkloadUsageError({"--stage-workload", "--exec", games, "--performance-cores"});
	EXPECT_NE(twoSources.find("--performance-cores"), std::string::npos) << twoSources;

	EXPECT_EQ(WorkloadUsageError({"--stage-workload"}), "");
	EXPECT_EQ(WorkloadUsageError({"--stage-workload", "--performance-cores"}), "");
	EXPECT_EQ(WorkloadUsageError({"--stage-workload", "--exec", games}), "");
}

TEST(TrainingBenchmarkResult, SurvivesAFile) {
	const TrainingBenchmarkResult written = {
		.overallSps = 171209.5,
		.collectionSps = 250000.25,
		.consumptionSps = 543210.75,
		.measuredIterations = 4,
		.microBatchRows = 56576,
		.stepsPerArena = 1024,
	};
	const fs::path path = RocketForgeTests::TestTempDir() / "result.json";
	std::string saveError;
	ASSERT_TRUE(RocketForge::JsonSaveToFile(written, path, &saveError)) << saveError;

	TrainingBenchmarkResult read;
	std::vector<RocketForge::JsonError> loadErrors;
	ASSERT_TRUE(RocketForge::JsonLoadFromFile(path, read, loadErrors));
	EXPECT_TRUE(loadErrors.empty());
	EXPECT_EQ(read.overallSps, written.overallSps);
	EXPECT_EQ(read.collectionSps, written.collectionSps);
	EXPECT_EQ(read.consumptionSps, written.consumptionSps);
	EXPECT_EQ(read.measuredIterations, written.measuredIterations);
	EXPECT_EQ(read.microBatchRows, written.microBatchRows);
	EXPECT_EQ(read.stepsPerArena, written.stepsPerArena);
}
