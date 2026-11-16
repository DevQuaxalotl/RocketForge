#include <gtest/gtest.h>

#include "Cli/CliErrors.h"
#include "Commands/Commands.h"
#include "Commands/TrainCommand.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "Storage/BuildStorage.h"
#include "TestSupport.h"

#include <cstdint>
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
	loaded.globals.performanceCoresOnly = false;

	const TrainRequest request = BuildTrainRequest(ParseTrainArgs({ "--no-metrics", "--performance-cores" }), loaded, SETTINGS_PATH);

	EXPECT_FALSE(request.settings.globals.metricsEnabled);
	EXPECT_TRUE(request.settings.globals.performanceCoresOnly);
	EXPECT_EQ(request.settings.stages.size(), loaded.stages.size());
	EXPECT_EQ(request.persistence.settingsPath, SETTINGS_PATH);
	ASSERT_TRUE(request.persistence.persistedGlobals.has_value());
	EXPECT_TRUE(request.persistence.persistedGlobals->metricsEnabled);
	EXPECT_FALSE(request.persistence.persistedGlobals->performanceCoresOnly);
	EXPECT_FALSE(request.preview);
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

TEST(TrainCommand, RejectsBootstrapFlagsWithoutStage)
{
	const std::vector<std::vector<std::string>> cases = {
		{ "--new" },
		{ "--from-stage", "t" },
		{ "--keep-run-id" },
		{ "--stage", "s", "--new", "--from-stage", "t" },
		{ "--stage", "s", "--keep-run-id" },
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
		{ "--file", missing.string(), "--stage", "example-ball-chase" },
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

TEST(TrainCommand, PruneSourceAndPreviewFlowIntoTheRequest)
{
	const TrainRequest request =
		BuildTrainRequest(ParseTrainArgs({ "--prune-source", "--preview" }), MakeLoadedSettings(), SETTINGS_PATH);

	EXPECT_TRUE(request.settings.globals.pruneSourceCheckpoints);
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
