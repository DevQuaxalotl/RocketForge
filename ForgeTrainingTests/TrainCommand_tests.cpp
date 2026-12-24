#include <gtest/gtest.h>

#include "Cli/CliErrors.h"
#include "Commands/Commands.h"
#include "Commands/TrainCommand.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "Settings/MachineSettings.h"
#include "Storage/BuildStorage.h"
#include "TestSupport.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <filesystem>
#include <string>
#include <vector>

using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace {

	const std::filesystem::path SETTINGS_PATH = "Bots/Test/Agent/forge_settings.json";

	CliArgs ParseTrainArgs(const std::vector<std::string>& arguments)
	{
		return CliArgs::Parse(arguments, TrainingCommands().front().options);
	}

	ForgeSettings MakeLoadedSettings()
	{
		ForgeSettings loaded;
		loaded.agentName = "test-agent";

		StageSettings queued;
		queued.stageName = "queued-stage";
		queued.targetTotalTimesteps = 1000;
		loaded.stages = { queued, queued };

		return loaded;
	}

	ParamTestArm MakeArm(const std::string& name)
	{
		ParamTestArm arm;
		arm.name = name;
		return arm;
	}

	/** Two chain stages, ball-chase then basic-score, starting new; arms as given, expanded into stages. */
	ForgeSettings MakeParamTestSettings(const std::vector<ParamTestArm>& arms)
	{
		ForgeSettings settings;
		settings.agentName = "test-agent";

		ParamTestSettings paramTest;
		paramTest.chain = { { "ball-chase", 1000 }, { "basic-score", 2000 } };
		paramTest.arms = arms;
		settings.paramTest = paramTest;

		ExpandParamTest(settings);
		return settings;
	}

	/** One fresh plan entry per expanded stage: each arm a new major, each later stage from the one before it. */
	std::vector<QueuePlanEntry> MakeFreshPlan(const ForgeSettings& settings)
	{
		std::vector<QueuePlanEntry> plan;
		for (size_t i = 0; i < settings.stages.size(); ++i) {
			const ParamTestOrigin origin = *settings.stages[i].paramTestOrigin;
			const std::string major = std::to_string(plan.size() / 2 + 1);

			QueuePlanEntry entry;
			entry.stageIndex = i;
			entry.stageName = settings.stages[i].stageName;
			entry.kind = ActionKind::StartNew;
			entry.segmentId = "v" + major + ".0" + std::to_string(origin.chainIndex);

			if (origin.chainIndex > 0) {
				entry.sourceStage = plan.back().stageName;
				entry.sourceSegmentId = plan.back().segmentId;
			}

			plan.push_back(entry);
		}

		return plan;
	}

}

TEST(TrainCommand, ParamTestPreviewPrintsOneBlockPerArm)
{
	const ForgeSettings settings = MakeParamTestSettings({ MakeArm("baseline"), MakeArm("wide") });

	EXPECT_EQ(
		FormatParamTestPlan(settings, MakeFreshPlan(settings)),
		"Param test: 2 arms x 2 stages, start: new\n"
		"Arm baseline  (branch baseline)\n"
		"  1. ball-chase  new v1.00\n"
		"  2. basic-score  new v1.01 from ball-chase v1.00\n"
		"Arm wide  (branch wide)\n"
		"  1. ball-chase  new v2.00\n"
		"  2. basic-score  new v2.01 from ball-chase v2.00\n");
}

TEST(TrainCommand, ParamTestPreviewShowsSkippedArms)
{
	ParamTestArm skipped = MakeArm("bf16");
	skipped.skipped = true;

	ForgeSettings settings = MakeParamTestSettings({ skipped, MakeArm("baseline") });
	settings.paramTest->start.mode = ParamTestStart::Mode::Segment;
	settings.paramTest->start.sourceStage = "warm-up";
	settings.paramTest->start.sourceSegmentId = "v1.03";

	EXPECT_EQ(
		FormatParamTestPlan(settings, MakeFreshPlan(settings)),
		"Param test: 2 arms x 2 stages, start: v1.03 (warm-up)\n"
		"Arm bf16  (branch bf16)  skipped\n"
		"Arm baseline  (branch baseline)\n"
		"  1. ball-chase  new v1.00\n"
		"  2. basic-score  new v1.01 from ball-chase v1.00\n");
}

TEST(TrainCommand, ParamTestPreviewShowsArmOverrides)
{
	ParamTestArm muon = MakeArm("muon");
	muon.parameterOverrides = {
		{ StageParameterOverrideKind::Hyperparameter, "Training", "Optimizer Type", "MUON" },
		{ StageParameterOverrideKind::RewardWeight, "", "TouchBall", "0.5" },
	};

	const ForgeSettings settings = MakeParamTestSettings({ muon });
	const std::string text = FormatParamTestPlan(settings, MakeFreshPlan(settings));

	EXPECT_NE(text.find("Arm muon  (branch muon)  overrides: Training / Optimizer Type = MUON, Reward / TouchBall = 0.5\n"), std::string::npos)
		<< text;
}

TEST(TrainCommand, ParamTestResultsNameEachArmsFinalSegment)
{
	ParamTestArm skipped = MakeArm("bf16");
	skipped.skipped = true;

	ForgeSettings settings = MakeParamTestSettings({ MakeArm("baseline"), MakeArm("wide"), skipped });
	settings.stages[0].createdSegmentId = "v1.00";
	settings.stages[1].createdSegmentId = "v1.01";
	settings.stages[2].createdSegmentId = "v2.00";

	RunResult written;
	written.benchmarkSetupWritten = true;

	RunResult failed;
	failed.benchmarkSetupError = "disk full";

	const std::filesystem::path benchmarkPath = "bench.json";
	const std::string arms = "baseline: v1.01\nwide: not finished\nbf16: skipped\n";

	EXPECT_EQ(FormatParamTestResults(settings, written, benchmarkPath), arms + "Model Benchmark setup written to bench.json\n");
	EXPECT_EQ(FormatParamTestResults(settings, failed, benchmarkPath), arms + "Model Benchmark setup not written: disk full\n");
}

TEST(TrainCommand, OneOffStageRunDropsTheParamTest)
{
	const ForgeSettings loaded = MakeParamTestSettings({ MakeArm("baseline"), MakeArm("wide") });

	const TrainRequest request = BuildTrainRequest(ParseTrainArgs({ "--stage", "s" }), loaded, SETTINGS_PATH);

	EXPECT_FALSE(request.settings.paramTest.has_value());
	ASSERT_EQ(request.settings.stages.size(), 1u);
	EXPECT_EQ(request.settings.stages[0].stageName, "s");
	EXPECT_TRUE(request.persistence.paramTestBenchmarkSetupPath.empty());
}

TEST(TrainCommand, ParamTestRequestWritesTheBenchmarkSetup)
{
	const TrainRequest paramTest = BuildTrainRequest(ParseTrainArgs({}), MakeParamTestSettings({ MakeArm("baseline") }), SETTINGS_PATH);
	const TrainRequest queue = BuildTrainRequest(ParseTrainArgs({}), MakeLoadedSettings(), SETTINGS_PATH);

	EXPECT_FALSE(paramTest.persistence.paramTestBenchmarkSetupPath.empty());
	EXPECT_TRUE(queue.persistence.paramTestBenchmarkSetupPath.empty());
}

TEST(TrainCommand, QueueRunKeepsOverridesOutOfPersistedGlobals)
{
	ForgeSettings loaded = MakeLoadedSettings();
	loaded.globals.metricsEnabled = true;

	const TrainRequest request = BuildTrainRequest(ParseTrainArgs({"--no-metrics"}), loaded, SETTINGS_PATH);

	EXPECT_FALSE(request.settings.globals.metricsEnabled);
	EXPECT_EQ(request.settings.stages.size(), loaded.stages.size());
	EXPECT_EQ(request.persistence.settingsPath, SETTINGS_PATH);
	ASSERT_TRUE(request.persistence.persistedGlobals.has_value());
	EXPECT_TRUE(request.persistence.persistedGlobals->metricsEnabled);
	EXPECT_FALSE(request.preview);
}

TEST(TrainCommand, DeletesNewerFilesOnlyWhenAsked) {
	const std::vector<std::pair<std::vector<std::string>, bool>> cases = {
		{{}, false},
		{{"--delete-newer"}, true},
		{{"--stage", "s", "--delete-newer"}, true},
	};

	for (const auto& [arguments, expected] : cases) {
		SCOPED_TRACE(testing::PrintToString(arguments));
		const TrainRequest request = BuildTrainRequest(ParseTrainArgs(arguments), MakeLoadedSettings(), SETTINGS_PATH);
		EXPECT_EQ(request.settings.globals.deleteUnusedPolicies, expected);
	}
}

TEST(TrainCommand, AdHocStageNeverPersists)
{
	struct Case {
		std::string label;
		std::vector<std::string> arguments;
		AdHocSegments segments;
		BootstrapConfig::Mode expectedMode;
		std::string expectedSelectedId;
		std::string expectedSourceStage;
		std::string expectedSourceId;
		bool expectedKeepRunId;
	};

	const std::vector<Case> cases = {
		{ "continues the newest segment", { "--stage", "s" }, { "v1.7", "" }, BootstrapConfig::Mode::ContinueExisting, "v1.7", "", "", false },
		{ "no segment starts new", { "--stage", "s" }, { "", "" }, BootstrapConfig::Mode::New, "", "", "", false },
		{ "new ignores the segment", { "--stage", "s", "--new" }, { "v1.7", "" }, BootstrapConfig::Mode::New, "", "", "", false },
		{ "from another stage", { "--stage", "s", "--from-stage", "t", "--keep-run-id" }, { "v1.7", "v2.3" },
			BootstrapConfig::Mode::LoadFromOtherStage, "", "t", "v2.3", true },
	};

	const ForgeSettings loaded = MakeLoadedSettings();

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		const TrainRequest request = BuildTrainRequest(ParseTrainArgs(testCase.arguments), loaded, SETTINGS_PATH, testCase.segments);

		ASSERT_EQ(request.settings.stages.size(), 1u);
		const StageSettings& stage = request.settings.stages[0];
		EXPECT_EQ(stage.stageName, "s");
		EXPECT_EQ(stage.targetTotalTimesteps, UINT64_MAX);
		EXPECT_EQ(stage.bootstrap.mode, testCase.expectedMode);
		EXPECT_EQ(stage.bootstrap.selectedExistingVersionId, testCase.expectedSelectedId);
		EXPECT_EQ(stage.bootstrap.sourceStage, testCase.expectedSourceStage);
		EXPECT_EQ(stage.bootstrap.sourceVersionId, testCase.expectedSourceId);
		EXPECT_EQ(stage.keepRunId, testCase.expectedKeepRunId);
		EXPECT_TRUE(request.persistence.settingsPath.empty());
		EXPECT_FALSE(request.persistence.persistedGlobals.has_value());
		EXPECT_EQ(loaded.stages.size(), 2u);
		EXPECT_EQ(loaded.stages[0].stageName, "queued-stage");
	}
}

TEST(TrainCommand, OneOffTransferUsesItsOwnTeacherAndUnlimitedTarget) {
	const auto request = BuildTrainRequest(ParseTrainArgs({ "--stage", "s", "--teacher-agent", "teacher", "--teacher-checkpoint", "saved/100" }),
		MakeLoadedSettings(), SETTINGS_PATH);
	const auto& stage = request.settings.stages.at(0);
	ASSERT_TRUE(stage.transfer);
	EXPECT_EQ(stage.transfer->teacherAgent, "teacher");
	EXPECT_EQ(stage.transfer->teacherCheckpoint, "saved/100");
	EXPECT_EQ(stage.EffectiveTarget(), UINT64_MAX);
}

TEST(TrainCommand, RejectsBootstrapFlagsWithoutStage)
{
	const std::vector<std::vector<std::string>> cases = {
		{ "--new" },
		{ "--from-stage", "t" },
		{ "--keep-run-id" },
		{ "--stage", "s", "--new", "--from-stage", "t" },
		{ "--stage", "s", "--keep-run-id" },
		{ "--stage", "s", "--teacher-agent", "teacher" },
		{ "--stage", "s", "--teacher-checkpoint", "saved/100" },
		{ "--teacher-agent", "teacher", "--teacher-checkpoint", "saved/100" },
	};

	const ForgeSettings loaded = MakeLoadedSettings();
	const AdHocSegments segments = { "v1.1", "v1.2" };

	for (const std::vector<std::string>& arguments : cases) {
		SCOPED_TRACE(arguments.back());

		EXPECT_THROW(BuildTrainRequest(ParseTrainArgs(arguments), loaded, SETTINGS_PATH, segments), CliUsageError);
	}
}

TEST(TrainCommand, MissingNamedSettingsFileIsAUsageError)
{
	const std::filesystem::path missing = RocketForgeTests::TestTempDir("train_missing_file") / "forge_settngs.json";

	const std::vector<std::vector<std::string>> cases = {
		{ "--file", missing.string() },
		{ "--file", missing.string(), "--preview" },
		{ "--file", missing.string(), "--stage", "example-basic-score" },
	};

	for (const std::vector<std::string>& arguments : cases) {
		SCOPED_TRACE(arguments.back());

		try {
			std::vector<std::string> withAgent = arguments;
			withAgent.insert(withAgent.end(), { "--agent", "example-agent" });
			RunTrainCommand(ParseTrainArgs(withAgent));
			ADD_FAILURE() << "expected CliUsageError";
		} catch (const CliUsageError& error) {
			EXPECT_NE(std::string(error.what()).find("settings file not found"), std::string::npos) << error.what();
		}

		EXPECT_FALSE(std::filesystem::exists(missing));
	}
}

TEST(TrainCommand, FromStageWithoutSourceSegmentNamesTheListCommand)
{
	const ForgeSettings loaded = MakeLoadedSettings();

	try {
		BuildTrainRequest(ParseTrainArgs({ "--stage", "s", "--from-stage", "t" }), loaded, SETTINGS_PATH, { "v1.1", "" });
		FAIL() << "expected CliUsageError";
	} catch (const CliUsageError& error) {
		EXPECT_NE(std::string(error.what()).find("list segments"), std::string::npos);
	}
}

TEST(TrainCommand, AdHocRequestsPlanToTheirSegments)
{
	struct Case {
		std::string label;
		std::vector<std::string> arguments;
		AdHocSegments segments;
		ActionKind expectedKind;
		std::string expectedSegmentId;
		std::string expectedSourceStage;
		std::string expectedSourceSegmentId;
	};

	const std::vector<Case> cases = {
		{ "continues the stage's segment", { "--stage", "s" }, { "v1.7", "" }, ActionKind::Continue, "v1.7", "", "" },
		{ "starts new without a segment", { "--stage", "s" }, { "", "" }, ActionKind::StartNew, "", "", "" },
		{ "bootstraps a new segment from the source", { "--stage", "s", "--from-stage", "t" }, { "v1.7", "v2.3" }, ActionKind::StartNew, "", "t", "v2.3" },
	};

	const SegmentInspector inspect = [](const std::string&, const std::string&, const std::string& segmentId) {
		CheckpointInfo info;
		info.segmentExists = true;
		info.hasCheckpoints = true;
		info.latestTimesteps = 5'000'000;
		info.stageName = segmentId == "v2.3" ? "t" : "s";
		return info;
	};

	ForgeSettings loaded = MakeLoadedSettings();
	loaded.buildName = "V1";

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		const TrainRequest request = BuildTrainRequest(ParseTrainArgs(testCase.arguments), loaded, SETTINGS_PATH, testCase.segments);
		BuildStorage storage(RocketForgeTests::TestTempDir("train_plan"), "V1");

		const std::vector<QueuePlanEntry> plan = PlanQueue(request.settings, storage, inspect);

		ASSERT_EQ(plan.size(), 1u);
		EXPECT_EQ(plan[0].kind, testCase.expectedKind);
		EXPECT_EQ(plan[0].sourceStage, testCase.expectedSourceStage);
		EXPECT_EQ(plan[0].sourceSegmentId, testCase.expectedSourceSegmentId);

		if (!testCase.expectedSegmentId.empty())
			EXPECT_EQ(plan[0].segmentId, testCase.expectedSegmentId);
	}
}

TEST(TrainCommand, PreviewFlowsIntoTheRequest) {
	const TrainRequest request = BuildTrainRequest(ParseTrainArgs({"--preview"}), MakeLoadedSettings(), SETTINGS_PATH);

	EXPECT_TRUE(request.preview);
}

TEST(TrainCommand, FormatsEachPlanKind)
{
	QueuePlanEntry continued;
	continued.stageIndex = 0;
	continued.stageName = "ball-chase";
	continued.kind = ActionKind::Continue;
	continued.segmentId = "v1.3";
	continued.currentTimesteps = 12'000'000;
	continued.targetTotalTimesteps = 50'000'000;

	QueuePlanEntry unlimited = continued;
	unlimited.stageIndex = 4;
	unlimited.stageName = "one-off";
	unlimited.targetTotalTimesteps = UINT64_MAX;

	QueuePlanEntry fresh;
	fresh.stageIndex = 1;
	fresh.stageName = "kickoff";
	fresh.kind = ActionKind::StartNew;
	fresh.segmentId = "v1.4";

	QueuePlanEntry bootstrapped = fresh;
	bootstrapped.stageIndex = 2;
	bootstrapped.stageName = "aerials";
	bootstrapped.sourceStage = "kickoff";
	bootstrapped.sourceSegmentId = "v1.3";

	QueuePlanEntry skipped;
	skipped.stageIndex = 3;
	skipped.stageName = "done-stage";
	skipped.kind = ActionKind::Skip;
	skipped.skipReason = "already reached its target";

	EXPECT_EQ(
		FormatQueuePlan({ continued, fresh, bootstrapped, skipped, unlimited }),
		"1. ball-chase  continue v1.3 (12.0M / 50.0M)\n"
		"2. kickoff  new v1.4\n"
		"3. aerials  new v1.4 from kickoff v1.3\n"
		"4. done-stage  skip: already reached its target\n"
		"5. one-off  continue v1.3 (12.0M / no limit)\n");
}

namespace {
	StageParameterOverride TrainingSetting(const char* name, const char* value) {
		StageParameterOverride override;
		override.group = "Training";
		override.name = name;
		override.value = value;
		return override;
	}

	std::filesystem::path WriteMachineFile(const std::vector<StageParameterOverride>& overrides) {
		const std::filesystem::path path = RocketForgeTests::TestTempDir("machine") / "forge_machine_settings.json";
		MachineSettings settings;
		settings.executionOverrides = overrides;
		EXPECT_TRUE(SaveMachineSettings(path, settings, nullptr));
		return path;
	}

	const StageParameterOverride* FindResolved(const std::vector<ResolvedExecutionOverride>& resolved, const std::string& name) {
		for (const ResolvedExecutionOverride& entry : resolved) {
			if (entry.override.name == name)
				return &entry.override;
		}
		return nullptr;
	}

	/** The CliUsageError message ResolveExecutionOverrides throws, or empty when it doesn't throw. */
	std::string ExecUsageError(const std::vector<std::string>& arguments, const std::filesystem::path& machineFile) {
		try {
			ResolveExecutionOverrides(ParseTrainArgs(arguments), machineFile);
		} catch (const CliUsageError& error) {
			return error.what();
		}
		return {};
	}
}

TEST(TrainExecOverrides, LaunchItemsLayerOverTheMachineFile) {
	const std::filesystem::path machineFile =
		WriteMachineFile({TrainingSetting("Micro Batch Size", "50000"), TrainingSetting("Training CUDA Graphs", "false")});

	const std::vector<ResolvedExecutionOverride> resolved =
		ResolveExecutionOverrides(ParseTrainArgs({"--exec", "Training/Micro Batch Size=100000"}), machineFile);

	ASSERT_EQ(resolved.size(), size_t(2));
	ASSERT_NE(FindResolved(resolved, "Micro Batch Size"), nullptr);
	EXPECT_EQ(FindResolved(resolved, "Micro Batch Size")->value, "100000");
	ASSERT_NE(FindResolved(resolved, "Training CUDA Graphs"), nullptr);
	EXPECT_EQ(FindResolved(resolved, "Training CUDA Graphs")->value, "false");
	EXPECT_EQ(resolved[0].source, "forge_machine_settings.json");
	EXPECT_EQ(resolved[1].source, "--exec");
}

TEST(TrainExecOverrides, ExecSetsPerformanceCoresOnlyOverTheMachineFile) {
	const std::filesystem::path machineFile =
		WriteMachineFile({{.group = "Environment", .name = "Performance Cores Only", .value = "true"}});

	const std::vector<ResolvedExecutionOverride> resolved =
		ResolveExecutionOverrides(ParseTrainArgs({"--exec", "Environment/Performance Cores Only=false"}), machineFile);

	ASSERT_EQ(resolved.size(), size_t(1));
	EXPECT_EQ(resolved[0].override.value, "false");
	EXPECT_EQ(resolved[0].source, "--exec");
}

TEST(TrainExecOverrides, ExecSetsCollectionThreadsOverTheMachineFile) {
	const std::filesystem::path machineFile = WriteMachineFile({{.group = "Environment", .name = "Collection Threads", .value = "14"}});

	const std::vector<ResolvedExecutionOverride> resolved =
		ResolveExecutionOverrides(ParseTrainArgs({"--exec", "Environment/Collection Threads=1"}), machineFile);

	ASSERT_EQ(resolved.size(), size_t(1));
	EXPECT_EQ(resolved[0].override.value, "1");
	EXPECT_EQ(resolved[0].source, "--exec");
}

TEST(TrainExecOverrides, NoMachineFileAndNoExecResolvesNothing) {
	const std::filesystem::path missing = RocketForgeTests::TestTempDir() / "forge_machine_settings.json";

	EXPECT_TRUE(ResolveExecutionOverrides(ParseTrainArgs({}), missing).empty());
}

TEST(TrainExecOverrides, ExecFileIsReadLikeTheMachineFile) {
	const std::filesystem::path machineFile = WriteMachineFile({TrainingSetting("Micro Batch Size", "50000")});
	const std::filesystem::path execFile = WriteMachineFile({TrainingSetting("Micro Batch Size", "25000")});
	std::filesystem::rename(execFile, execFile.parent_path() / "launch.json");

	const std::vector<ResolvedExecutionOverride> resolved =
		ResolveExecutionOverrides(ParseTrainArgs({"--exec", (execFile.parent_path() / "launch.json").string()}), machineFile);

	ASSERT_EQ(resolved.size(), size_t(1));
	EXPECT_EQ(resolved[0].override.value, "25000");
	EXPECT_EQ(resolved[0].source, "--exec");
}

TEST(TrainExecOverrides, IdentitySettingIsAUsageError) {
	const std::string error = ExecUsageError({"--exec", "Training/Batch Size=1"}, WriteMachineFile({}));

	EXPECT_NE(error.find("Batch Size"), std::string::npos) << error;
}

TEST(TrainExecOverrides, RewardItemIsAUsageError) {
	const std::string error = ExecUsageError({"--exec", "reward:Goal=2"}, WriteMachineFile({}));

	EXPECT_NE(error.find("Goal"), std::string::npos) << error;
}

TEST(TrainExecOverrides, MissingJsonPathIsAUsageError) {
	const std::string error = ExecUsageError({"--exec", "missing.json"}, WriteMachineFile({}));

	EXPECT_NE(error.find("missing.json"), std::string::npos) << error;
}

TEST(TrainExecOverrides, InvalidMachineFileIsAUsageError) {
	const std::filesystem::path machineFile = WriteMachineFile({TrainingSetting("Batch Size", "1")});

	const std::string error = ExecUsageError({}, machineFile);

	EXPECT_NE(error.find(machineFile.string()), std::string::npos) << error;
	EXPECT_NE(error.find("Batch Size"), std::string::npos) << error;
}

TEST(TrainExecOverrides, NothingIsWrittenBack) {
	ForgeSettings settings = MakeLoadedSettings();
	settings.globals.executionOverrides = {TrainingSetting("Micro Batch Size", "50000")};
	const std::filesystem::path path = RocketForgeTests::TestTempDir() / "forge_settings.json";

	ASSERT_TRUE(RocketForge::JsonSaveToFile(settings, path));
	std::ifstream saved(path);
	const std::string text((std::istreambuf_iterator<char>(saved)), std::istreambuf_iterator<char>());

	EXPECT_EQ(text.find("Micro Batch Size"), std::string::npos);
}
