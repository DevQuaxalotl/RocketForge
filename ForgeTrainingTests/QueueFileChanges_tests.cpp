#include <gtest/gtest.h>

#include "StageQueue/QueueFileChanges.h"
#include "StageQueue/StageQueueRunner.h"

#include <functional>
#include <string>
#include <vector>

using namespace RocketForgeTraining;

namespace {
	ForgeSettings MakeTwoRowQueue() {
		ForgeSettings settings;
		settings.agentName = "agent";
		settings.buildName = "V1";

		for (uint64_t target : {1000, 2000}) {
			StageSettings stage;
			stage.stageName = "stage";
			stage.targetTotalTimesteps = target;
			settings.stages.push_back(stage);
		}

		return settings;
	}

	/** Changes an entry the way a run does when it creates segmentId for it. */
	void RecordSegment(StageSettings& entry, const std::string& segmentId) {
		SaveRequestedSetup(entry);
		entry.createdSegmentId = segmentId;
		entry.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
		entry.bootstrap.selectedExistingVersionId = segmentId;
	}
}

TEST(AdoptRecordedQueueProgress, TakesTheProgressAndKeepsTheEdits) {
	const ForgeSettings file = MakeTwoRowQueue();
	const QueueEditBase base = {file, file};

	ForgeSettings edited = file;
	edited.globals.debugMetrics = true;
	edited.stages[0].versionNotes = "edited here";
	edited.stages[1].targetTotalTimesteps = 5000;

	ForgeSettings onDisk = file;
	RecordSegment(onDisk.stages[0], "v1.00");
	RecordSegment(onDisk.stages[1], "v1.01");

	ASSERT_TRUE(AdoptRecordedQueueProgress(edited, base, onDisk));

	EXPECT_EQ(edited.stages[0].createdSegmentId, "v1.00");
	EXPECT_EQ(edited.stages[0].bootstrap.selectedExistingVersionId, "v1.00");
	EXPECT_EQ(edited.stages[1].createdSegmentId, "v1.01");
	EXPECT_TRUE(edited.globals.debugMetrics);
	EXPECT_EQ(edited.stages[0].versionNotes, "edited here");
	EXPECT_EQ(edited.stages[1].targetTotalTimesteps, 5000u);

	ASSERT_TRUE(RestoreRequestedSetup(edited.stages[1]));
	EXPECT_EQ(edited.stages[1].targetTotalTimesteps, 5000u);
}

TEST(AdoptRecordedQueueProgress, TakesASkippedStagesNewTarget) {
	const ForgeSettings file = MakeTwoRowQueue();
	const QueueEditBase base = {file, file};

	ForgeSettings onDisk = file;
	RecordSegment(onDisk.stages[0], "v1.00");
	onDisk.stages[0].targetTotalTimesteps = 400;

	ForgeSettings edited = file;
	ASSERT_TRUE(AdoptRecordedQueueProgress(edited, base, onDisk));
	EXPECT_EQ(edited.stages[0].targetTotalTimesteps, 400u);
}

TEST(AdoptRecordedQueueProgress, TakesAFinishedRunsReset) {
	ForgeSettings file = MakeTwoRowQueue();
	RecordSegment(file.stages[0], "v1.00");
	const QueueEditBase base = {file, file};

	ForgeSettings onDisk = file;
	ResetQueueProgress(onDisk);
	onDisk.finishedRunSegmentIds = {"v1.00", "v1.01"};

	ForgeSettings edited = file;
	ASSERT_TRUE(AdoptRecordedQueueProgress(edited, base, onDisk));
	EXPECT_TRUE(edited.stages[0].createdSegmentId.empty());
	EXPECT_EQ(edited.finishedRunSegmentIds, onDisk.finishedRunSegmentIds);
}

TEST(AdoptRecordedQueueProgress, IgnoresHowTheEditorWordsAnUntouchedStart) {
	const ForgeSettings file = MakeTwoRowQueue();
	ForgeSettings shown = file;
	shown.stages[0].versionIncrement = VersionIncrement::Minor;
	const QueueEditBase base = {file, shown};

	ForgeSettings onDisk = file;
	RecordSegment(onDisk.stages[0], "v1.00");

	ForgeSettings edited = shown;
	ASSERT_TRUE(AdoptRecordedQueueProgress(edited, base, onDisk));
	EXPECT_EQ(edited.stages[0].bootstrap.selectedExistingVersionId, "v1.00");
}

TEST(AdoptRecordedQueueProgress, KeepsAnotherStageOnARowThatDidNotTrain) {
	const ForgeSettings file = MakeTwoRowQueue();
	const QueueEditBase base = {file, file};

	ForgeSettings onDisk = file;
	RecordSegment(onDisk.stages[0], "v1.00");

	ForgeSettings edited = file;
	edited.stages[1].stageName = "other";
	ASSERT_TRUE(AdoptRecordedQueueProgress(edited, base, onDisk));
	EXPECT_EQ(edited.stages[0].createdSegmentId, "v1.00");
	EXPECT_EQ(edited.stages[1].stageName, "other");
}

TEST(AdoptRecordedQueueProgress, RefusesProgressOfABuildTheEditorDoesNotShow) {
	const ForgeSettings file = MakeTwoRowQueue();
	ForgeSettings shown = file;
	shown.buildName = "another build";
	const QueueEditBase base = {file, shown};

	ForgeSettings onDisk = file;
	RecordSegment(onDisk.stages[0], "v1.00");

	ForgeSettings edited = shown;
	EXPECT_FALSE(AdoptRecordedQueueProgress(edited, base, onDisk));
	EXPECT_TRUE(edited.stages[0].createdSegmentId.empty());
}

TEST(AdoptRecordedQueueProgress, RefusesChangesItCannotCombine) {
	struct Case {
		std::string name;
		std::function<void(ForgeSettings& edited, ForgeSettings& onDisk)> change;
	};

	const std::vector<Case> cases = {
		{"another build", [](ForgeSettings& edited, ForgeSettings&) { edited.buildName = "V2"; }},
		{"another stage picked for the trained row", [](ForgeSettings& edited, ForgeSettings&) { edited.stages[0].stageName = "other"; }},
		{"the trained row starts a new chain", [](ForgeSettings& edited, ForgeSettings&) { edited.stages[0].startsNewChain = true; }},
		{"the trained row became a transfer", [](ForgeSettings& edited, ForgeSettings&) { edited.stages[0].transfer.emplace(); }},
		{"a row deleted here", [](ForgeSettings& edited, ForgeSettings&) { edited.stages.pop_back(); }},
		{"a row added to the file", [](ForgeSettings&, ForgeSettings& onDisk) { onDisk.stages.push_back(onDisk.stages[0]); }},
		{"another stage in the file", [](ForgeSettings&, ForgeSettings& onDisk) { onDisk.stages[1].stageName = "other"; }},
		{"another setting in the file", [](ForgeSettings&, ForgeSettings& onDisk) { onDisk.globals.metricsEnabled = false; }},
		{"the target changed on both sides",
		 [](ForgeSettings& edited, ForgeSettings& onDisk) {
			 edited.stages[0].targetTotalTimesteps = 3000;
			 onDisk.stages[0].targetTotalTimesteps = 400;
		 }},
		{"the start changed on both sides",
		 [](ForgeSettings& edited, ForgeSettings&) { edited.stages[0].bootstrap.mode = BootstrapConfig::Mode::ContinueLatest; }},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.name);
		const ForgeSettings file = MakeTwoRowQueue();
		const QueueEditBase base = {file, file};
		ForgeSettings edited = file;
		ForgeSettings onDisk = file;
		RecordSegment(onDisk.stages[0], "v1.00");
		testCase.change(edited, onDisk);
		const ForgeSettings before = edited;

		EXPECT_FALSE(AdoptRecordedQueueProgress(edited, base, onDisk));
		EXPECT_TRUE(IsSameSettingsFile(edited, before));
	}
}
