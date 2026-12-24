#include <gtest/gtest.h>

#include "TestSupport.h"

#include "ParamTesting/ParamTestExpansion.h"
#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"
#include "Storage/BuildStorage.h"

#include <RocketForgeInference/Core/JsonArchive.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace RocketForgeTraining;

namespace {
	StageParameterOverride Hyperparameter(const std::string& group, const std::string& name, const std::string& value)
	{
		StageParameterOverride override;
		override.kind = StageParameterOverrideKind::Hyperparameter;
		override.group = group;
		override.name = name;
		override.value = value;
		return override;
	}

	StageParameterOverride RewardWeight(const std::string& name, const std::string& value)
	{
		StageParameterOverride override;
		override.kind = StageParameterOverrideKind::RewardWeight;
		override.group = "Rewards";
		override.name = name;
		override.value = value;
		return override;
	}

	/** Three arms ("baseline", "lr 1e-4", "muon") over a four-stage chain with ascending targets 1000..4000. */
	ForgeSettings ThreeArmParamTest()
	{
		const char* stageNames[] = { "example-ball-chase", "example-basic-score", "example-advanced", "example-advanced" };

		ParamTestSettings paramTest;
		for (size_t chainIndex = 0; chainIndex < 4; ++chainIndex) {
			ParamTestChainStage stage;
			stage.stageName = stageNames[chainIndex];
			stage.targetTotalTimesteps = 1000 * (chainIndex + 1);
			paramTest.chain.push_back(stage);
		}

		for (const char* armName : { "baseline", "lr 1e-4", "muon" }) {
			ParamTestArm arm;
			arm.name = armName;
			paramTest.arms.push_back(arm);
		}

		ForgeSettings settings;
		settings.agentName = "example-agent";
		settings.buildName = "ParamTest";
		settings.paramTest = paramTest;
		return settings;
	}

	ForgeSettings ExpandedThreeArmParamTest()
	{
		ForgeSettings settings = ThreeArmParamTest();
		ExpandParamTest(settings);
		return settings;
	}

	size_t EntryIndex(size_t armIndex, size_t chainIndex)
	{
		return armIndex * 4 + chainIndex;
	}

	void SaveSegment(BuildStorage& storage, const std::string& segmentId)
	{
		TrainingSegmentMetadata segment = {};
		segment.segmentId = segmentId;
		segment.folderName = storage.MakeSegmentFolderName(segmentId, "stage");
		storage.SaveSegment(segment);
	}

	struct RecordedSegment {
		std::string segmentId;
		std::string stageName;
		std::string parentSegmentId;
		uint64_t latestTimesteps = 0;
	};

	SegmentInspector InspectorForSegments(std::vector<RecordedSegment> segments)
	{
		return [segments = std::move(segments)](const std::string&, const std::string&, const std::string& id) {
			CheckpointInfo info;
			for (const RecordedSegment& segment : segments) {
				if (segment.segmentId != id)
					continue;

				info.segmentExists = true;
				info.hasCheckpoints = true;
				info.latestTimesteps = segment.latestTimesteps;
				info.stageName = segment.stageName;
				info.parentSegmentId = segment.parentSegmentId;
			}
			return info;
		};
	}

	std::vector<std::string> PlannedSegmentIds(const std::vector<QueuePlanEntry>& plan)
	{
		std::vector<std::string> ids;
		for (const QueuePlanEntry& planEntry : plan)
			ids.push_back(planEntry.segmentId);
		return ids;
	}
}

TEST(ParamTestExpansion, ProducesOneEntryPerArmAndChainStageInArmOrder)
{
	const ForgeSettings settings = ExpandedThreeArmParamTest();

	ASSERT_EQ(settings.stages.size(), 12u);
	for (size_t armIndex = 0; armIndex < 3; ++armIndex) {
		for (size_t chainIndex = 0; chainIndex < 4; ++chainIndex) {
			const StageSettings& entry = settings.stages[EntryIndex(armIndex, chainIndex)];
			ASSERT_TRUE(entry.paramTestOrigin.has_value());
			ASSERT_EQ(entry.paramTestOrigin->armIndex, armIndex);
			ASSERT_EQ(entry.paramTestOrigin->chainIndex, chainIndex);
			ASSERT_EQ(entry.stageName, settings.paramTest->chain[chainIndex].stageName);
			ASSERT_EQ(entry.targetTotalTimesteps, settings.paramTest->chain[chainIndex].targetTotalTimesteps);
		}
	}

	for (const ParamTestArm& arm : settings.paramTest->arms)
		ASSERT_EQ(arm.segmentIds.size(), 4u);
}

TEST(ParamTestExpansion, FreshArmStartsAChainWithAMajorBump)
{
	const ForgeSettings settings = ExpandedThreeArmParamTest();

	for (size_t armIndex = 0; armIndex < 3; ++armIndex) {
		const StageSettings& chainStart = settings.stages[EntryIndex(armIndex, 0)];
		ASSERT_TRUE(chainStart.startsNewChain);
		ASSERT_TRUE(chainStart.bootstrap.mode == BootstrapConfig::Mode::New);
		ASSERT_TRUE(chainStart.bootstrap.branchMode == BootstrapConfig::BranchMode::CreateNew);
		ASSERT_TRUE(chainStart.versionIncrement == VersionIncrement::Major);

		for (size_t chainIndex = 1; chainIndex < 4; ++chainIndex) {
			const StageSettings& entry = settings.stages[EntryIndex(armIndex, chainIndex)];
			ASSERT_FALSE(entry.startsNewChain);
			ASSERT_FALSE(IsChainStart(settings, EntryIndex(armIndex, chainIndex)));
			ASSERT_TRUE(entry.versionIncrement == VersionIncrement::Minor);
			ASSERT_TRUE(entry.createdSegmentId.empty());
		}
	}
}

TEST(ParamTestExpansion, SegmentStartUsesMinorBumpsOnly)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->start = { ParamTestStart::Mode::Segment, "stage-a", "v5.12" };
	ExpandParamTest(settings);

	for (size_t armIndex = 0; armIndex < 3; ++armIndex) {
		const StageSettings& chainStart = settings.stages[EntryIndex(armIndex, 0)];
		ASSERT_TRUE(chainStart.startsNewChain);
		ASSERT_TRUE(chainStart.bootstrap.mode == BootstrapConfig::Mode::LoadFromOtherStage);
		ASSERT_EQ(chainStart.bootstrap.sourceStage, std::string("stage-a"));
		ASSERT_EQ(chainStart.bootstrap.sourceVersionId, std::string("v5.12"));
		ASSERT_TRUE(chainStart.bootstrap.branchMode == BootstrapConfig::BranchMode::CreateNew);
		ASSERT_TRUE(chainStart.versionIncrement == VersionIncrement::Minor);
	}

	for (const StageSettings& entry : settings.stages)
		ASSERT_FALSE(entry.versionIncrement == VersionIncrement::Major);
}

TEST(ParamTestExpansion, ArmOverrideWinsOverChainOverride)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->chain[2].parameterOverrides = {
		Hyperparameter("Training", "Epochs", "2"),
		Hyperparameter("Training", "Batch Size", "50000"),
	};
	settings.paramTest->arms[1].parameterOverrides = { Hyperparameter("Training", "Epochs", "4") };
	ExpandParamTest(settings);

	const std::vector<StageParameterOverride>& overrides = settings.stages[EntryIndex(1, 2)].parameterOverrides;
	const auto isEpochs = [](const StageParameterOverride& override) { return override.name == "Epochs"; };
	ASSERT_EQ(std::count_if(overrides.begin(), overrides.end(), isEpochs), 1);

	const auto epochs = std::find_if(overrides.begin(), overrides.end(), isEpochs);
	ASSERT_EQ(epochs->value, std::string("4"));

	const auto batchSize = std::find_if(
		overrides.begin(), overrides.end(), [](const StageParameterOverride& override) { return override.name == "Batch Size"; });
	ASSERT_TRUE(batchSize != overrides.end());
	ASSERT_EQ(batchSize->value, std::string("50000"));

	const std::vector<StageParameterOverride>& otherArm = settings.stages[EntryIndex(0, 2)].parameterOverrides;
	ASSERT_EQ(otherArm.size(), 2u);
	ASSERT_EQ(std::find_if(otherArm.begin(), otherArm.end(), isEpochs)->value, std::string("2"));
}

TEST(ParamTestExpansion, ArmNameBecomesTheBranchName)
{
	const ForgeSettings settings = ExpandedThreeArmParamTest();
	const std::string expected = BuildStorage::SanitizeFolderPart("lr 1e-4");

	ASSERT_EQ(ParamTestBranchName(settings.paramTest->arms[1]), expected);
	for (size_t chainIndex = 0; chainIndex < 4; ++chainIndex)
		ASSERT_EQ(settings.stages[EntryIndex(1, chainIndex)].branchName, expected);
}

TEST(ParamTestExpansion, NotesNameTheArmStartAndOverrides)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->start = { ParamTestStart::Mode::Segment, "stage-a", "v5.12" };
	settings.paramTest->chain[0].notes = "Shared warmup";
	settings.paramTest->arms[2].notes = "Muon on hidden matrices";
	settings.paramTest->arms[2].parameterOverrides = {
		Hyperparameter("Training", "Optimizer Type", "MUON"),
		RewardWeight("TouchBall", "0.5"),
	};
	ExpandParamTest(settings);

	const std::string expectedWithChainNotes =
		"Shared warmup\n"
		"\n"
		"Param test arm: muon\n"
		"Muon on hidden matrices\n"
		"Start: v5.12 (stage-a)\n"
		"Overrides:\n"
		"- Training / Optimizer Type = MUON\n"
		"- Reward / TouchBall = 0.5";
	ASSERT_EQ(settings.stages[EntryIndex(2, 0)].versionNotes, expectedWithChainNotes);

	ASSERT_EQ(settings.stages[EntryIndex(0, 1)].versionNotes, std::string("Param test arm: baseline\nStart: v5.12 (stage-a)"));

	ForgeSettings fresh = ExpandedThreeArmParamTest();
	ASSERT_EQ(fresh.stages[EntryIndex(1, 3)].versionNotes, std::string("Param test arm: lr 1e-4\nStart: new"));
}

TEST(ParamTestExpansion, RecordedSlotsExpandAsContinueTargets)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->arms[0].segmentIds = { "v1.00", "v1.01", "", "" };
	ExpandParamTest(settings);

	const StageSettings& first = settings.stages[EntryIndex(0, 0)];
	ASSERT_EQ(first.createdSegmentId, std::string("v1.00"));
	ASSERT_TRUE(first.bootstrap.mode == BootstrapConfig::Mode::ContinueExisting);
	ASSERT_TRUE(first.versionIncrement == VersionIncrement::None);
	ASSERT_TRUE(first.startsNewChain);

	const StageSettings& second = settings.stages[EntryIndex(0, 1)];
	ASSERT_EQ(second.createdSegmentId, std::string("v1.01"));
	ASSERT_TRUE(second.bootstrap.mode == BootstrapConfig::Mode::ContinueExisting);
	ASSERT_TRUE(second.versionIncrement == VersionIncrement::None);
	ASSERT_FALSE(second.startsNewChain);

	const StageSettings& third = settings.stages[EntryIndex(0, 2)];
	ASSERT_TRUE(third.createdSegmentId.empty());
	ASSERT_TRUE(third.versionIncrement == VersionIncrement::Minor);
}

TEST(ParamTestExpansion, SkippedArmIsLeftOut)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->arms[1].skipped = true;
	ExpandParamTest(settings);

	ASSERT_EQ(settings.stages.size(), 8u);
	for (const StageSettings& entry : settings.stages)
		ASSERT_NE(entry.paramTestOrigin->armIndex, 1u);

	ASSERT_EQ(settings.stages[4].paramTestOrigin->armIndex, 2u);
	ASSERT_TRUE(settings.stages[4].startsNewChain);
}

TEST(ParamTestExpansion, RecordProgressWritesIdsBackToTheirArm)
{
	ForgeSettings settings = ExpandedThreeArmParamTest();
	settings.paramTest->arms[0].segmentIds = { "v1.00", "v1.01", "v1.02", "v1.03" };
	settings.stages[EntryIndex(0, 0)].createdSegmentId = "v1.00";
	settings.stages[EntryIndex(0, 1)].createdSegmentId = "v1.01";
	settings.stages[EntryIndex(0, 2)].createdSegmentId = "v1.02";
	settings.stages[EntryIndex(0, 3)].createdSegmentId = "v1.03";
	settings.stages[5].createdSegmentId = "v2.01";

	RecordParamTestProgress(settings);

	const std::vector<std::string> expectedArm0 = { "v1.00", "v1.01", "v1.02", "v1.03" };
	const std::vector<std::string> expectedArm1 = { "", "v2.01", "", "" };
	const std::vector<std::string> expectedArm2 = { "", "", "", "" };
	ASSERT_EQ(settings.paramTest->arms[0].segmentIds, expectedArm0);
	ASSERT_EQ(settings.paramTest->arms[1].segmentIds, expectedArm1);
	ASSERT_EQ(settings.paramTest->arms[2].segmentIds, expectedArm2);
}

TEST(ParamTestReset, ClearsEveryArmOrOneArm)
{
	const auto recordedSettings = [] {
		ForgeSettings settings = ThreeArmParamTest();
		settings.paramTest->arms[0].segmentIds = { "v1.00", "v1.01", "v1.02", "v1.03" };
		settings.paramTest->arms[1].segmentIds = { "v2.00", "", "", "" };
		settings.paramTest->arms[1].skipped = true;
		settings.paramTest->arms[2].segmentIds = { "v3.00", "v3.01", "", "" };
		ExpandParamTest(settings);
		return settings;
	};
	const std::vector<std::string> noProgress = { "", "", "", "" };

	ForgeSettings oneArm = recordedSettings();
	ASSERT_TRUE(ResetParamTestProgress(oneArm, "lr 1e-4"));
	EXPECT_FALSE(oneArm.paramTest->arms[1].skipped);
	EXPECT_EQ(oneArm.paramTest->arms[1].segmentIds, noProgress);
	EXPECT_EQ(oneArm.paramTest->arms[0].segmentIds, (std::vector<std::string>{ "v1.00", "v1.01", "v1.02", "v1.03" }));
	EXPECT_EQ(oneArm.paramTest->arms[2].segmentIds, (std::vector<std::string>{ "v3.00", "v3.01", "", "" }));

	ASSERT_EQ(oneArm.stages.size(), 12u);
	EXPECT_TRUE(oneArm.stages[EntryIndex(1, 0)].createdSegmentId.empty());
	EXPECT_EQ(oneArm.stages[EntryIndex(1, 0)].bootstrap.mode, BootstrapConfig::Mode::New);

	ForgeSettings everyArm = recordedSettings();
	ASSERT_TRUE(ResetParamTestProgress(everyArm));
	for (const ParamTestArm& arm : everyArm.paramTest->arms) {
		SCOPED_TRACE(arm.name);
		EXPECT_FALSE(arm.skipped);
		EXPECT_EQ(arm.segmentIds, noProgress);
	}

	ASSERT_EQ(everyArm.stages.size(), 12u);
	for (const StageSettings& entry : everyArm.stages)
		EXPECT_TRUE(entry.createdSegmentId.empty());

	ForgeSettings unknownArm = recordedSettings();
	EXPECT_FALSE(ResetParamTestProgress(unknownArm, "no such arm"));
	EXPECT_TRUE(unknownArm.paramTest->arms[1].skipped);
	EXPECT_EQ(unknownArm.paramTest->arms[0].segmentIds[0], "v1.00");
}

TEST(ParamTestExpansion, LatestArmSegmentIdIsTheLastRecordedSlot)
{
	ParamTestArm arm;
	ASSERT_TRUE(LatestArmSegmentId(arm).empty());

	arm.segmentIds = { "v1.00", "v1.01", "", "" };
	ASSERT_EQ(LatestArmSegmentId(arm), std::string("v1.01"));
}

TEST(ParamTestExpansion, LoadExpandsAParamTestFile)
{
	const fs::path path = RocketForgeTests::TestTempDir("param_test_load") / "preset.json";
	ASSERT_TRUE(RocketForge::JsonSaveToFile(ThreeArmParamTest(), path));

	const ForgeSettingsLoadResult loaded = LoadForgeSettings(path);
	ASSERT_TRUE(loaded.ok);
	ASSERT_TRUE(loaded.value.paramTest.has_value());
	ASSERT_EQ(loaded.value.stages.size(), 12u);
}

TEST(ParamTestExpansion, LoadRejectsAFileWithStagesAndParamTest)
{
	ForgeSettings queue = MakeDefaultForgeSettings("example-agent", "example-ball-chase");
	nlohmann::json document;
	RocketForge::JsonSave(queue, document);

	nlohmann::json paramTestDocument;
	RocketForge::JsonSave(ThreeArmParamTest(), paramTestDocument);
	document["paramTest"] = paramTestDocument["paramTest"];
	document["schemaVersion"] = 2;

	const fs::path path = RocketForgeTests::TestTempDir("param_test_both") / "preset.json";
	{
		std::ofstream out(path);
		out << document.dump(2);
	}

	const ForgeSettingsLoadResult loaded = LoadForgeSettings(path);
	ASSERT_FALSE(loaded.ok);

	const bool namesTheConflict = std::any_of(loaded.errors.begin(), loaded.errors.end(), [](const RocketForge::JsonError& error) {
		return error.message == "a preset holds either stages or paramTest, not both";
	});
	ASSERT_TRUE(namesTheConflict);
}

TEST(ParamTestExpansion, PlanPredictsOneVersionLinePerFreshArm)
{
	const ForgeSettings settings = ExpandedThreeArmParamTest();

	const fs::path root = RocketForgeTests::TestTempDir("param_test_plan_fresh");
	BuildStorage storage(root, "ParamTest");

	const std::vector<std::string> expected = {
		"v1.00", "v1.01", "v1.02", "v1.03",
		"v2.00", "v2.01", "v2.02", "v2.03",
		"v3.00", "v3.01", "v3.02", "v3.03",
	};
	ASSERT_EQ(PlannedSegmentIds(PlanQueue(settings, storage, InspectorForSegments({}))), expected);
}

TEST(ParamTestExpansion, PlanFromASegmentNeverLeavesItsMajor)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->start = { ParamTestStart::Mode::Segment, "stage-a", "v5.12" };
	settings.paramTest->chain.resize(2);
	settings.paramTest->arms.resize(2);
	ExpandParamTest(settings);

	const fs::path root = RocketForgeTests::TestTempDir("param_test_plan_segment");
	BuildStorage storage(root, "ParamTest");
	SaveSegment(storage, "v5.12");

	SegmentInspector inspect = InspectorForSegments({ { "v5.12", "stage-a", "", 100 } });
	const std::vector<std::string> expected = { "v5.13", "v5.14", "v5.15", "v5.16" };
	ASSERT_EQ(PlannedSegmentIds(PlanQueue(settings, storage, inspect)), expected);
}

TEST(ParamTestExpansion, RenamedChainStageRetrainsFromThatStagePerArm)
{
	ForgeSettings settings = ThreeArmParamTest();
	const std::string originalStageName = settings.paramTest->chain[1].stageName;
	settings.paramTest->arms[0].segmentIds = { "v1.00", "v1.01", "v1.02", "" };
	settings.paramTest->arms[1].segmentIds = { "v2.00", "", "", "" };
	settings.paramTest->chain[1].stageName = "example-renamed";
	ExpandParamTest(settings);

	SegmentInspector inspect = InspectorForSegments({
		{ "v1.00", settings.paramTest->chain[0].stageName, "", 1000 },
		{ "v1.01", originalStageName, "v1.00", 2000 },
		{ "v1.02", settings.paramTest->chain[2].stageName, "v1.01", 3000 },
		{ "v2.00", settings.paramTest->chain[0].stageName, "", 1000 },
	});

	ASSERT_TRUE(PrepareQueueLineage(settings, inspect));
	RecordParamTestProgress(settings);

	const std::vector<std::string> expectedArm0 = { "v1.00", "", "", "" };
	const std::vector<std::string> expectedArm1 = { "v2.00", "", "", "" };
	ASSERT_EQ(settings.paramTest->arms[0].segmentIds, expectedArm0);
	ASSERT_EQ(settings.paramTest->arms[1].segmentIds, expectedArm1);
}

TEST(ParamTestArmStatus, ReadsEachArmFromItsBookkeepingAndThePlan)
{
	ForgeSettings settings = ThreeArmParamTest();
	std::vector<ParamTestArm>& arms = settings.paramTest->arms;
	arms[0].segmentIds = { "v1.00", "v1.01", "v1.02", "v1.03" };
	arms[1].segmentIds = { "v2.00", "", "", "" };
	arms.push_back(ParamTestArm{ "abandoned", "", {}, { "v3.00", "", "", "" }, true });
	ExpandParamTest(settings);

	const fs::path root = RocketForgeTests::TestTempDir("param_test_arm_status");
	BuildStorage storage(root, "ParamTest");
	for (const char* segmentId : { "v1.00", "v1.01", "v1.02", "v1.03", "v2.00", "v3.00" })
		SaveSegment(storage, segmentId);

	const std::vector<ParamTestChainStage>& chain = settings.paramTest->chain;
	SegmentInspector inspect = InspectorForSegments({
		{ "v1.00", chain[0].stageName, "", 1000 },
		{ "v1.01", chain[1].stageName, "v1.00", 2000 },
		{ "v1.02", chain[2].stageName, "v1.01", 3000 },
		{ "v1.03", chain[3].stageName, "v1.02", 4000 },
		{ "v2.00", chain[0].stageName, "", 1000 },
		{ "v3.00", chain[0].stageName, "", 500 },
	});

	const std::vector<ParamTestArmStatus> statuses = DescribeParamTestArms(settings, PlanQueue(settings, storage, inspect));
	ASSERT_EQ(statuses.size(), size_t(4));

	EXPECT_EQ(statuses[0].state, ParamTestArmStatus::State::Finished);
	EXPECT_EQ(statuses[0].segmentIds, arms[0].segmentIds);

	EXPECT_EQ(statuses[1].state, ParamTestArmStatus::State::InProgress);
	EXPECT_EQ(statuses[1].nextChainIndex, size_t(1));
	EXPECT_EQ(statuses[1].segmentIds[0], "v2.00");
	EXPECT_FALSE(statuses[1].segmentIds[1].empty());

	EXPECT_EQ(statuses[2].state, ParamTestArmStatus::State::NotStarted);
	EXPECT_FALSE(statuses[2].segmentIds[0].empty());

	EXPECT_EQ(statuses[3].state, ParamTestArmStatus::State::Skipped);
	EXPECT_EQ(statuses[3].segmentIds[0], "v3.00");
}

TEST(ParamTestArmStatus, WithoutAPlanReadsTheRecordedSlots)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->arms[0].segmentIds = { "v1.00", "v1.01", "", "" };
	settings.paramTest->arms[2].segmentIds = { "v3.00", "v3.01", "v3.02", "v3.03" };
	ExpandParamTest(settings);

	const std::vector<ParamTestArmStatus> statuses = DescribeParamTestArms(settings, {});
	ASSERT_EQ(statuses.size(), size_t(3));
	EXPECT_EQ(statuses[0].state, ParamTestArmStatus::State::InProgress);
	EXPECT_EQ(statuses[0].nextChainIndex, size_t(2));
	EXPECT_EQ(statuses[1].state, ParamTestArmStatus::State::NotStarted);
	EXPECT_EQ(statuses[2].state, ParamTestArmStatus::State::Finished);
}

TEST(ParamTestAdoptProgress, RecordedBookkeepingWinsByArmNameAndMatchingStage)
{
	ForgeSettings recorded = ThreeArmParamTest();
	recorded.paramTest->arms[0].segmentIds = { "v1.00", "v1.01", "v1.02", "" };
	recorded.paramTest->arms[1].skipped = true;

	ForgeSettings edited = ThreeArmParamTest();
	edited.paramTest->arms[0].notes = "edited";
	edited.paramTest->arms[1].segmentIds = { "stale", "", "", "" };
	edited.paramTest->arms[2].name = "renamed";
	edited.paramTest->arms[2].segmentIds = { "kept", "", "", "" };
	edited.paramTest->chain[2].stageName = "example-renamed";

	AdoptRecordedParamTestProgress(*edited.paramTest, *recorded.paramTest);

	const std::vector<std::string> expectedFirst = { "v1.00", "v1.01", "", "" };
	EXPECT_EQ(edited.paramTest->arms[0].segmentIds, expectedFirst);
	EXPECT_EQ(edited.paramTest->arms[0].notes, "edited");

	const std::vector<std::string> expectedSecond = { "", "", "", "" };
	EXPECT_EQ(edited.paramTest->arms[1].segmentIds, expectedSecond);
	EXPECT_TRUE(edited.paramTest->arms[1].skipped);

	const std::vector<std::string> expectedRenamed = { "kept", "", "", "" };
	EXPECT_EQ(edited.paramTest->arms[2].segmentIds, expectedRenamed);
}

namespace {
	ForgeSettings ParamTestFromSegment()
	{
		ForgeSettings settings = ThreeArmParamTest();
		settings.paramTest->start = { ParamTestStart::Mode::Segment, "stage-a", "v5.12" };
		return settings;
	}
}

TEST(ParamTestBuildCheck, MissingStartSegmentIsReported)
{
	const ForgeSettings settings = ParamTestFromSegment();
	ASSERT_TRUE(ValidateParamTestAgainstBuild(settings, InspectorForSegments({ { "v5.12", "stage-a", "", 100 } })).empty());

	const std::vector<std::string> errors = ValidateParamTestAgainstBuild(settings, InspectorForSegments({}));
	ASSERT_EQ(errors.size(), 1u);
	ASSERT_NE(errors[0].find("v5.12"), std::string::npos);
	ASSERT_NE(errors[0].find("ParamTest"), std::string::npos);
}

TEST(ParamTestBuildCheck, StartSegmentMustBeTrainedAsTheSourceStage)
{
	const std::vector<std::string> errors =
		ValidateParamTestAgainstBuild(ParamTestFromSegment(), InspectorForSegments({ { "v5.12", "stage-b", "", 100 } }));

	ASSERT_EQ(errors.size(), 1u);
	ASSERT_NE(errors[0].find("stage-b"), std::string::npos);
	ASSERT_NE(errors[0].find("stage-a"), std::string::npos);
}

TEST(ParamTestBuildCheck, FirstTargetMustExceedTheStartSegment)
{
	const ForgeSettings settings = ParamTestFromSegment();
	ASSERT_TRUE(ValidateParamTestAgainstBuild(settings, InspectorForSegments({ { "v5.12", "stage-a", "", 999 } })).empty());

	SegmentInspector reachedTarget = InspectorForSegments({ { "v5.12", "stage-a", "", 1000 } });
	const std::vector<std::string> errors = ValidateParamTestAgainstBuild(settings, reachedTarget);
	ASSERT_EQ(errors.size(), 1u);
	ASSERT_NE(errors[0].find("1000"), std::string::npos);
}

TEST(ParamTestBuildCheck, DeletedRecordedSegmentNamesTheArmAndTheFix)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->arms[2].segmentIds = { "v3.00", "v3.01", "", "" };

	SegmentInspector inspect = InspectorForSegments({ { "v3.00", "example-ball-chase", "", 1000 } });
	const std::vector<std::string> errors = ValidateParamTestAgainstBuild(settings, inspect);

	const std::vector<std::string> expected = {
		"arm 'muon' records segment v3.01, which is not in build ParamTest; run `reset-progress --arm \"muon\"`",
	};
	ASSERT_EQ(errors, expected);
}

TEST(ParamTestBuildCheck, FirstRecordedSegmentMustMatchTheFirstChainStage)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->arms[0].segmentIds = { "v1.00", "", "", "" };

	SegmentInspector inspect = InspectorForSegments({ { "v1.00", "example-basic-score", "", 1000 } });
	const std::vector<std::string> errors = ValidateParamTestAgainstBuild(settings, inspect);

	ASSERT_EQ(errors.size(), 1u);
	ASSERT_NE(errors[0].find("arm 'baseline'"), std::string::npos);
	ASSERT_NE(errors[0].find("v1.00"), std::string::npos);
	ASSERT_NE(errors[0].find("example-ball-chase"), std::string::npos);
	ASSERT_NE(errors[0].find("reset-progress --arm \"baseline\""), std::string::npos);
}

TEST(ParamTestBuildCheck, FirstRecordedSegmentMustBranchFromTheTestStart)
{
	struct Case {
		const char* label;
		ParamTestStart start;
		std::string recordedParent;
		bool valid;
		const char* expectedStartText;
	};

	const ParamTestStart fresh = {};
	const ParamTestStart fromSegment = { ParamTestStart::Mode::Segment, "stage-a", "v5.12" };
	const Case cases[] = {
		{ "new start, no parent", fresh, "", true, "" },
		{ "new start, recorded from a segment", fresh, "v5.12", false, "the test starts from a new model" },
		{ "segment start, same parent", fromSegment, "v5.12", true, "" },
		{ "segment start, other parent", fromSegment, "v4.03", false, "the test starts from v5.12" },
		{ "segment start, recorded fresh", fromSegment, "", false, "branched from a new model" },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		ForgeSettings settings = ThreeArmParamTest();
		settings.paramTest->start = testCase.start;
		settings.paramTest->arms[1].segmentIds = { "v1.00", "", "", "" };

		SegmentInspector inspect = InspectorForSegments({
			{ "v5.12", "stage-a", "", 100 },
			{ "v1.00", "example-ball-chase", testCase.recordedParent, 1000 },
		});
		const std::vector<std::string> errors = ValidateParamTestAgainstBuild(settings, inspect);

		if (testCase.valid) {
			EXPECT_TRUE(errors.empty());
			continue;
		}

		ASSERT_EQ(errors.size(), 1u);
		EXPECT_NE(errors[0].find("arm 'lr 1e-4'"), std::string::npos);
		EXPECT_NE(errors[0].find(testCase.expectedStartText), std::string::npos);
		EXPECT_NE(errors[0].find("reset-progress --arm \"lr 1e-4\""), std::string::npos);
	}
}

TEST(ParamTestBuildCheck, SkippedArmsAreNotChecked)
{
	ForgeSettings settings = ThreeArmParamTest();
	settings.paramTest->arms[1].segmentIds = { "v2.00", "v2.01", "", "" };
	settings.paramTest->arms[1].skipped = true;

	ASSERT_TRUE(ValidateParamTestAgainstBuild(settings, InspectorForSegments({})).empty());
}

TEST(ParamTestBuildCheck, QueueHasNothingToCheck)
{
	ForgeSettings settings = MakeDefaultForgeSettings("example-agent", "example-ball-chase");
	ASSERT_TRUE(ValidateParamTestAgainstBuild(settings, InspectorForSegments({})).empty());
}
