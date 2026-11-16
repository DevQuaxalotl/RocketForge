#include <gtest/gtest.h>

#include "TestSupport.h"

#include "ParamTesting/ParamTestBenchmarkSetup.h"
#include "Settings/ForgeSettings.h"
#include "Storage/BuildStorage.h"

#include <GigaLearnInfer/AgentRegistry.h>
#include <GigaLearnInfer/JsonArchive.h>

#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace RocketForgeTraining;

namespace {
	const std::string BENCHMARK_AGENT = "benchmark-setup-test";
	const std::string BENCHMARK_BUILD = "BenchmarkSetupTest";
	const std::string BENCHMARK_STAGE = "benchmark-stage";
	constexpr uint64_t FIRST_TARGET = 100;
	constexpr uint64_t FINAL_TARGET = 200;

	/** A temp build with hand-written segments, standing in for the result of a param test run. */
	struct BenchmarkSetupBuild {
		fs::path root = RocketForgeTests::TestTempDir();
		BuildStorage storage{ root / "Models", BENCHMARK_BUILD };

		BenchmarkSetupBuild()
		{
			const fs::path modelsRoot = root / "Models";
			AgentRegistry::Register(BENCHMARK_AGENT, [modelsRoot] {
				std::unique_ptr<Agent> agent = std::make_unique<Agent>();
				agent->agentName = BENCHMARK_AGENT;
				agent->modelPath = modelsRoot;
				return agent;
			});

			storage.EnsureBuildExists();
		}

		/** A zero checkpointTimesteps leaves the segment without a checkpoint. */
		void AddSegment(const std::string& segmentId, uint64_t checkpointTimesteps) const
		{
			TrainingSegmentMetadata segment;
			segment.segmentId = segmentId;
			segment.stageName = BENCHMARK_STAGE;
			segment.folderName = storage.MakeSegmentFolderName(segmentId, BENCHMARK_STAGE);
			storage.SaveSegment(segment);

			if (checkpointTimesteps > 0)
				fs::create_directories(storage.SegmentCheckpointsRoot(segment.folderName) / std::to_string(checkpointTimesteps));
		}
	};

	ParamTestArm MakeArm(const std::string& name, const std::vector<std::string>& segmentIds, bool skipped = false)
	{
		ParamTestArm arm;
		arm.name = name;
		arm.segmentIds = segmentIds;
		arm.skipped = skipped;
		return arm;
	}

	ForgeSettings MakeParamTest(const std::vector<ParamTestArm>& arms, const ParamTestStart& start = {})
	{
		ForgeSettings settings;
		settings.agentName = BENCHMARK_AGENT;
		settings.buildName = BENCHMARK_BUILD;

		ParamTestSettings paramTest;
		paramTest.start = start;
		paramTest.arms = arms;

		for (uint64_t target : { FIRST_TARGET, FINAL_TARGET }) {
			ParamTestChainStage stage;
			stage.stageName = BENCHMARK_STAGE;
			stage.targetTotalTimesteps = target;
			paramTest.chain.push_back(stage);
		}

		settings.paramTest = paramTest;
		return settings;
	}

	std::vector<std::string> SourceLabels(const ParamTestBenchmarkSetup& setup)
	{
		std::vector<std::string> labels;
		for (const ModelBenchmarkSelectedModelSettings& model : setup.models)
			labels.push_back(model.sourceLabel);

		return labels;
	}

	/** Two finished arms on segments v1.00/v1.01 and v2.00/v2.01. */
	void AddTwoFinishedArms(const BenchmarkSetupBuild& build)
	{
		build.AddSegment("v1.00", FIRST_TARGET);
		build.AddSegment("v1.01", FINAL_TARGET);
		build.AddSegment("v2.00", FIRST_TARGET);
		build.AddSegment("v2.01", FINAL_TARGET + 44);
	}
}

TEST(ParamTestBenchmarkSetup, ListsFinishedArmsByName)
{
	const BenchmarkSetupBuild build;
	AddTwoFinishedArms(build);

	const ForgeSettings settings = MakeParamTest({ MakeArm("arm-a", { "v1.00", "v1.01" }), MakeArm("arm-b", { "v2.00", "v2.01" }) });
	const ParamTestBenchmarkSetup setup = BuildParamTestBenchmarkSetup(settings);

	ASSERT_EQ(setup.models.size(), size_t(2));
	EXPECT_EQ(SourceLabels(setup), (std::vector<std::string>{ "arm-a", "arm-b" }));
	EXPECT_EQ(setup.models[0].versionId, "v1.01");
	EXPECT_EQ(setup.models[1].versionId, "v2.01");
	EXPECT_EQ(setup.models[1].latestTimesteps, FINAL_TARGET + 44);
	EXPECT_EQ(setup.models[0].agentName, BENCHMARK_AGENT);
	EXPECT_EQ(setup.models[0].buildName, BENCHMARK_BUILD);
	EXPECT_EQ(setup.models[0].stageName, BENCHMARK_STAGE);
	EXPECT_TRUE(setup.excludedArms.empty());
}

TEST(ParamTestBenchmarkSetup, IncludesTheStartSegmentAsStart)
{
	const BenchmarkSetupBuild build;
	AddTwoFinishedArms(build);
	build.AddSegment("v0.01", 50);

	ParamTestStart start;
	start.mode = ParamTestStart::Mode::Segment;
	start.sourceStage = BENCHMARK_STAGE;
	start.sourceSegmentId = "v0.01";

	const ForgeSettings settings = MakeParamTest({ MakeArm("arm-a", { "v1.00", "v1.01" }) }, start);
	const ParamTestBenchmarkSetup setup = BuildParamTestBenchmarkSetup(settings);

	ASSERT_EQ(setup.models.size(), size_t(2));
	EXPECT_EQ(setup.finishedArms, size_t(1));
	EXPECT_EQ(SourceLabels(setup), (std::vector<std::string>{ "start", "arm-a" }));
	EXPECT_EQ(setup.models[0].versionId, "v0.01");
}

TEST(ParamTestBenchmarkSetup, LeavesOutSkippedAndUnfinishedArms)
{
	const BenchmarkSetupBuild build;
	AddTwoFinishedArms(build);
	build.AddSegment("v3.00", FIRST_TARGET);
	build.AddSegment("v4.00", FIRST_TARGET);
	build.AddSegment("v4.01", FINAL_TARGET - 1);

	const ForgeSettings settings = MakeParamTest({
		MakeArm("finished", { "v1.00", "v1.01" }),
		MakeArm("skipped", { "v2.00", "v2.01" }, true),
		MakeArm("one-stage-only", { "v3.00", "" }),
		MakeArm("short-of-target", { "v4.00", "v4.01" }),
		MakeArm("untrained", {}),
	});
	const ParamTestBenchmarkSetup setup = BuildParamTestBenchmarkSetup(settings);

	EXPECT_EQ(SourceLabels(setup), (std::vector<std::string>{ "finished" }));
	EXPECT_EQ(setup.finishedArms, size_t(1));
	ASSERT_EQ(setup.excludedArms.size(), size_t(4));

	const char* expectedPrefixes[] = { "skipped: ", "one-stage-only: ", "short-of-target: ", "untrained: " };
	for (size_t i = 0; i < setup.excludedArms.size(); ++i) {
		SCOPED_TRACE(setup.excludedArms[i]);
		EXPECT_EQ(setup.excludedArms[i].rfind(expectedPrefixes[i], 0), size_t(0));
		EXPECT_GT(setup.excludedArms[i].size(), std::string(expectedPrefixes[i]).size());
	}
}

TEST(ParamTestBenchmarkSetup, MarksTheSegmentsEligible)
{
	const BenchmarkSetupBuild build;
	AddTwoFinishedArms(build);

	ParamTestStart start;
	start.mode = ParamTestStart::Mode::Segment;
	start.sourceStage = BENCHMARK_STAGE;
	start.sourceSegmentId = "v1.00";

	const ForgeSettings settings = MakeParamTest({ MakeArm("arm-a", { "v1.00", "v1.01" }), MakeArm("arm-b", { "v2.00", "v2.01" }) }, start);
	BuildParamTestBenchmarkSetup(settings);

	struct Case {
		std::string segmentId;
		bool eligible;
	};
	const Case cases[] = { { "v1.00", true }, { "v1.01", true }, { "v2.00", false }, { "v2.01", true } };

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.segmentId);
		const std::optional<TrainingSegmentMetadata> segment = build.storage.LoadSegmentById(testCase.segmentId);
		ASSERT_TRUE(segment);
		EXPECT_EQ(segment->eligibleBenchmark, testCase.eligible);
	}
}

TEST(ParamTestBenchmarkSetup, ThrowsForAQueue)
{
	ForgeSettings settings;
	settings.agentName = BENCHMARK_AGENT;

	EXPECT_THROW(BuildParamTestBenchmarkSetup(settings), std::runtime_error);
}

TEST(ParamTestBenchmarkSetup, KeepsTheOtherBenchmarkSettings)
{
	const fs::path path = RocketForgeTests::TestTempDir() / "benchmark_settings.json";

	ModelBenchmarkSettings existing;
	existing.maxGamesPerMode = 77;
	ModelBenchmarkSelectedModelSettings unrelated;
	unrelated.sourceLabel = "unrelated";
	existing.selectedModels.push_back(unrelated);
	std::string error;
	ASSERT_TRUE(GGL::JsonSaveToFile(existing, path, &error)) << error;

	ParamTestBenchmarkSetup setup;
	ModelBenchmarkSelectedModelSettings model;
	model.sourceLabel = "arm-a";
	setup.models.push_back(model);
	setup.finishedArms = 1;
	ASSERT_TRUE(WriteParamTestBenchmarkSetup(setup, path, &error)) << error;

	const ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(path);
	ASSERT_TRUE(loaded.ok);
	EXPECT_EQ(loaded.value.maxGamesPerMode, 77);
	ASSERT_EQ(loaded.value.selectedModels.size(), size_t(1));
	EXPECT_EQ(loaded.value.selectedModels[0].sourceLabel, "arm-a");
}

TEST(ParamTestBenchmarkSetup, WritesToAFileThatDoesNotExistYet)
{
	const fs::path path = RocketForgeTests::TestTempDir() / "nested" / "benchmark_settings.json";

	ParamTestBenchmarkSetup setup;
	setup.models.emplace_back();
	setup.finishedArms = 1;
	std::string error;
	ASSERT_TRUE(WriteParamTestBenchmarkSetup(setup, path, &error)) << error;

	const ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(path);
	ASSERT_TRUE(loaded.ok);
	EXPECT_EQ(loaded.value.selectedModels.size(), size_t(1));
}

TEST(ParamTestBenchmarkSetup, WriteRefusesASetupWithNoFinishedArm)
{
	const fs::path path = RocketForgeTests::TestTempDir() / "benchmark_settings.json";

	ModelBenchmarkSettings existing;
	ModelBenchmarkSelectedModelSettings chosen;
	chosen.sourceLabel = "chosen by hand";
	existing.selectedModels.push_back(chosen);
	std::string error;
	ASSERT_TRUE(GGL::JsonSaveToFile(existing, path, &error)) << error;

	ParamTestBenchmarkSetup startOnly;
	ModelBenchmarkSelectedModelSettings start;
	start.sourceLabel = "start";
	startOnly.models.push_back(start);

	EXPECT_FALSE(ParamTestBenchmarkSetupBlocker(startOnly).empty());
	EXPECT_FALSE(WriteParamTestBenchmarkSetup(startOnly, path, &error));
	EXPECT_EQ(error, ParamTestBenchmarkSetupBlocker(startOnly));

	const ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(path);
	ASSERT_TRUE(loaded.ok);
	ASSERT_EQ(loaded.value.selectedModels.size(), size_t(1));
	EXPECT_EQ(loaded.value.selectedModels[0].sourceLabel, "chosen by hand");
}

TEST(ParamTestBenchmarkSetup, UsesTheDefaultBuildWhenTheBuildNameIsEmpty)
{
	const BenchmarkSetupBuild build;
	BuildStorage defaultStorage(build.root / "Models", GGL::DEFAULT_BUILD_NAME);
	defaultStorage.EnsureBuildExists();

	TrainingSegmentMetadata segment;
	segment.segmentId = "v1.01";
	segment.stageName = BENCHMARK_STAGE;
	segment.folderName = defaultStorage.MakeSegmentFolderName(segment.segmentId, BENCHMARK_STAGE);
	defaultStorage.SaveSegment(segment);
	fs::create_directories(defaultStorage.SegmentCheckpointsRoot(segment.folderName) / std::to_string(FINAL_TARGET));

	ForgeSettings settings = MakeParamTest({ MakeArm("arm-a", { "v1.00", "v1.01" }) });
	settings.buildName.clear();
	const ParamTestBenchmarkSetup setup = BuildParamTestBenchmarkSetup(settings);

	ASSERT_EQ(setup.models.size(), size_t(1));
	EXPECT_EQ(setup.models[0].buildName, GGL::DEFAULT_BUILD_NAME);
	EXPECT_EQ(setup.models[0].versionId, "v1.01");
}

TEST(ParamTestBenchmarkSetup, ListsAnUnusableStartSegmentAndKeepsTheArms)
{
	const BenchmarkSetupBuild build;
	AddTwoFinishedArms(build);
	build.AddSegment("v0.01", 0);

	ParamTestStart start;
	start.mode = ParamTestStart::Mode::Segment;
	start.sourceStage = BENCHMARK_STAGE;
	start.sourceSegmentId = "v0.01";

	const ForgeSettings settings = MakeParamTest({ MakeArm("arm-a", { "v1.00", "v1.01" }) }, start);
	const ParamTestBenchmarkSetup setup = BuildParamTestBenchmarkSetup(settings);

	EXPECT_EQ(SourceLabels(setup), (std::vector<std::string>{ "arm-a" }));
	ASSERT_EQ(setup.excludedArms.size(), size_t(1));
	EXPECT_EQ(setup.excludedArms[0].rfind("start: ", 0), size_t(0));

	const std::optional<TrainingSegmentMetadata> segment = build.storage.LoadSegmentById("v0.01");
	ASSERT_TRUE(segment);
	EXPECT_FALSE(segment->eligibleBenchmark);
}
