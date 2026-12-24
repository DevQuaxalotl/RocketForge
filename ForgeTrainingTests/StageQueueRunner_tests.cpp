#include <gtest/gtest.h>

#include "TestSupport.h"

#include "ForgeTraining.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"
#include "StageRegistry.h"
#include "StaticOpponents/StaticOpponentSelection.h"
#include "StaticOpponents/StaticOpponentSelectionInternal.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingStage.h"

#include <ATen/Parallel.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketSim/Engine.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace RocketForgeTraining;

namespace {
	fs::path TempStageQueueStorageRoot(const std::string& name)
	{
		return RocketForgeTests::TestTempDir(name);
	}

	void SaveSegmentForVersionTest(BuildStorage& storage, const std::string& segmentId)
	{
		TrainingSegmentMetadata segment = {};
		segment.segmentId = segmentId;
		segment.folderName = storage.MakeSegmentFolderName(segmentId, "stage");
		storage.SaveSegment(segment);
	}

	SegmentInspector NullInspector()
	{
		return [](const std::string&, const std::string&, const std::string&) {
			return CheckpointInfo{};
		};
	}

	SegmentInspector InspectorFor(const std::string& segmentId, uint64_t timesteps)
	{
		return [=](const std::string&, const std::string&, const std::string& id) {
			CheckpointInfo info;
			if (id == segmentId) {
				info.segmentExists = true;
				info.hasCheckpoints = true;
				info.latestTimesteps = timesteps;
			}
			return info;
		};
	}
}

TEST(Runner, FirstStageNew_StartsNew)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::New;
	s.stages = { st };

	StageAction a = DecideAction(s, 0, NullInspector());
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_TRUE(a.startNewSourceStage.empty());
	ASSERT_TRUE(a.startNewSourceSegmentId.empty());
}

TEST(Runner, CreatedSegmentAtTarget_IsSkipped)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.00";
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.00";
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v1.00", 1500));
	ASSERT_TRUE(a.kind == ActionKind::Skip);
	ASSERT_EQ(a.skipSegmentId, std::string("v1.00"));
}

TEST(Runner, CreatedSegmentBelowTarget_IsContinued)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.00";
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.00";
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v1.00", 500));
	ASSERT_TRUE(a.kind == ActionKind::Continue);
	ASSERT_EQ(a.continueSegmentId, std::string("v1.00"));
}

TEST(Runner, CreatedSegmentExistsButNoCheckpoints_ReusesId)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.00";
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.00";
	s.stages = { st };
	SegmentInspector phantom = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		if (id == "v1.00")
			info.segmentExists = true;
		return info;
	};

	StageAction a = DecideAction(s, 0, phantom);
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewReuseSegmentId, std::string("v1.00"));
}

TEST(Runner, ContinueExistingSelectedSegmentWithoutCheckpoints_ReusesId)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.00";
	s.stages = { st };
	SegmentInspector phantom = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		if (id == "v1.00")
			info.segmentExists = true;
		return info;
	};

	StageAction a = DecideAction(s, 0, phantom);
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewReuseSegmentId, std::string("v1.00"));
	ASSERT_TRUE(a.startNewSourceSegmentId.empty());
}

TEST(Runner, VersionIncrementFromSegmentWithoutCheckpoints_ReusesIdInsteadOfBranching)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.00";
	st.versionIncrement = VersionIncrement::Minor;
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.00";
	s.stages = { st };
	SegmentInspector phantom = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		if (id == "v1.00")
			info.segmentExists = true;
		return info;
	};

	StageAction a = DecideAction(s, 0, phantom);
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewReuseSegmentId, std::string("v1.00"));
	ASSERT_TRUE(a.startNewSourceSegmentId.empty());
}

TEST(Runner, LoadFromOwnSegmentWithoutCheckpoints_DoesNotUseItselfAsSource)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.07";
	st.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	st.bootstrap.sourceStage = "x";
	st.bootstrap.sourceVersionId = "v1.07";
	s.stages = { st };
	SegmentInspector phantom = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		if (id == "v1.07")
			info.segmentExists = true;
		return info;
	};

	StageAction a = DecideAction(s, 0, phantom);
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewReuseSegmentId, std::string("v1.07"));
	ASSERT_TRUE(a.startNewSourceSegmentId.empty());
}

TEST(Runner, RetrainedSegmentWithoutCheckpoints_StartsFromItsRecordedParent)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.07";
	st.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	st.bootstrap.sourceStage = "x";
	st.bootstrap.sourceVersionId = "v1.07";
	s.stages = { st };
	SegmentInspector inspect = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		if (id == "v1.07") {
			info.segmentExists = true;
			info.parentSegmentId = "v1.05";
		} else if (id == "v1.05") {
			info.segmentExists = true;
			info.hasCheckpoints = true;
			info.latestTimesteps = 500;
		}
		return info;
	};

	StageAction a = DecideAction(s, 0, inspect);
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewReuseSegmentId, std::string("v1.07"));
	ASSERT_EQ(a.startNewSourceSegmentId, std::string("v1.05"));
}

TEST(Runner, ContinueExisting_HonorsSelectedSegment)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.00";
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.01";
	s.stages = { st };
	SegmentInspector inspect = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		if (id == "v1.00") {
			info.segmentExists = true;
			info.hasCheckpoints = true;
			info.latestTimesteps = 500;
		} else if (id == "v1.01") {
			info.segmentExists = true;
			info.hasCheckpoints = true;
			info.latestTimesteps = 100;
		}
		return info;
	};

	StageAction a = DecideAction(s, 0, inspect);
	ASSERT_TRUE(a.kind == ActionKind::Continue);
	ASSERT_EQ(a.continueSegmentId, std::string("v1.01"));
}

TEST(Runner, NewMode_CreatedSegmentWithCheckpoints_StartsFreshSegment)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.00";
	st.bootstrap.mode = BootstrapConfig::Mode::New;
	st.versionIncrement = VersionIncrement::Minor;
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v1.00", 500));
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_TRUE(a.startNewReuseSegmentId.empty());
	ASSERT_TRUE(a.continueSegmentId.empty());
}

TEST(Runner, SecondStageWithoutCreatedSegment_BootstrapsFromPreviousSegment)
{
	ForgeSettings s;
	StageSettings a;
	a.stageName = "ball-chase";
	a.targetTotalTimesteps = 1000;
	a.createdSegmentId = "v1.00";
	StageSettings b;
	b.stageName = "tactics";
	b.targetTotalTimesteps = 2000;
	s.stages = { a, b };

	StageAction act = DecideAction(s, 1, NullInspector());
	ASSERT_TRUE(act.kind == ActionKind::StartNew);
	ASSERT_EQ(act.startNewSourceStage, std::string("ball-chase"));
	ASSERT_EQ(act.startNewSourceSegmentId, std::string("v1.00"));
}

TEST(Runner, SecondStageBelowPreviousCheckpoint_IsSkippedWithPreviousSegment)
{
	ForgeSettings s;
	StageSettings a;
	a.stageName = "ball-chase";
	a.targetTotalTimesteps = 1000;
	a.createdSegmentId = "v1.00";
	StageSettings b;
	b.stageName = "tactics";
	b.targetTotalTimesteps = 2000;
	s.stages = { a, b };

	StageAction act = DecideAction(s, 1, InspectorFor("v1.00", 3000));
	ASSERT_TRUE(act.kind == ActionKind::Skip);
	ASSERT_EQ(act.skipSegmentId, std::string("v1.00"));
}

TEST(Runner, LoadFromOtherStage_NoIncrement_ContinuesSelectedSource)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	st.bootstrap.sourceStage = "prev-stage";
	st.bootstrap.sourceVersionId = "v2.03";
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v2.03", 500));
	ASSERT_TRUE(a.kind == ActionKind::Continue);
	ASSERT_EQ(a.continueSegmentId, std::string("v2.03"));
}

TEST(Runner, ContinueLatest_NoIncrement_ContinuesResolvedLatest)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueLatest;
	st.bootstrap.selectedExistingVersionId = "v2.03";
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v2.03", 500));
	ASSERT_TRUE(a.kind == ActionKind::Continue);
	ASSERT_EQ(a.continueSegmentId, std::string("v2.03"));
}

TEST(Runner, ContinueLatest_AtTarget_SkipsWithResolvedSegment)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueLatest;
	st.bootstrap.selectedExistingVersionId = "v2.03";
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v2.03", 1500));
	ASSERT_TRUE(a.kind == ActionKind::Skip);
	ASSERT_EQ(a.skipSegmentId, std::string("v2.03"));
}

TEST(Runner, LoadFromOtherStage_WithMinorIncrement_StartsNewFromSource)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.versionIncrement = VersionIncrement::Minor;
	st.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	st.bootstrap.sourceStage = "prev-stage";
	st.bootstrap.sourceVersionId = "v2.03";
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v2.03", 500));
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewSourceStage, std::string("prev-stage"));
	ASSERT_EQ(a.startNewSourceSegmentId, std::string("v2.03"));
}

TEST(Runner, CreateNewBranchFromSource_StartsNewWithoutRevisionIncrement)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	st.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
	st.bootstrap.sourceStage = "prev-stage";
	st.bootstrap.sourceVersionId = "v2.03";
	st.branchName = "experiment";
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v2.03", 500));
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewSourceStage, std::string("prev-stage"));
	ASSERT_EQ(a.startNewSourceSegmentId, std::string("v2.03"));
}

TEST(Runner, SelectExistingBranchFromSource_StartsNewWithoutRevisionIncrement)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	st.bootstrap.branchMode = BootstrapConfig::BranchMode::ContinueSelected;
	st.bootstrap.sourceStage = "prev-stage";
	st.bootstrap.sourceVersionId = "v2.03";
	st.branchName = "Triple Entropy";
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v2.03", 500));
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewSourceStage, std::string("prev-stage"));
	ASSERT_EQ(a.startNewSourceSegmentId, std::string("v2.03"));
}

TEST(Runner, SelectExistingBranchOnLaterCreatedSegment_StartsNewFromPreviousSegment)
{
	ForgeSettings s;
	StageSettings first;
	first.stageName = "warmup";
	first.targetTotalTimesteps = 1000;
	first.createdSegmentId = "v1.00";
	StageSettings second;
	second.stageName = "main";
	second.targetTotalTimesteps = 2000;
	second.createdSegmentId = "v1.01";
	second.bootstrap.branchMode = BootstrapConfig::BranchMode::ContinueSelected;
	second.branchName = "Triple Entropy";
	s.stages = { first, second };

	StageAction a = DecideAction(s, 1, InspectorFor("v1.01", 500));
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewSourceStage, std::string("warmup"));
	ASSERT_EQ(a.startNewSourceSegmentId, std::string("v1.00"));
	ASSERT_TRUE(a.continueSegmentId.empty());
}

TEST(Runner, ContinueExisting_WithVersionOverride_StartsNewFromSelectedSameStage)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.00";
	st.versionOverride = RocketForge::SegmentVersionNumber{1, 1};
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v1.00", 500));
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewSourceStage, std::string("x"));
	ASSERT_EQ(a.startNewSourceSegmentId, std::string("v1.00"));
	ASSERT_TRUE(a.continueSegmentId.empty());
}

TEST(Runner, ContinueExisting_WithMinorIncrement_StartsNewFromSelectedSameStage)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.00";
	st.versionIncrement = VersionIncrement::Minor;
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v1.00", 500));
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_EQ(a.startNewSourceStage, std::string("x"));
	ASSERT_EQ(a.startNewSourceSegmentId, std::string("v1.00"));
	ASSERT_TRUE(a.continueSegmentId.empty());
}

TEST(Runner, NextMinorFromSelectedSegment_StaysInSelectedMajor)
{
	fs::path root = TempStageQueueStorageRoot("minor_selected_major");
	BuildStorage storage(root, "V1");
	SaveSegmentForVersionTest(storage, "v1.00");
	SaveSegmentForVersionTest(storage, "v1.03");
	SaveSegmentForVersionTest(storage, "v2.04");

	StageSettings st;
	st.versionIncrement = VersionIncrement::Minor;

	ASSERT_EQ(ResolveNewSegmentId(storage, st, {}, "v1.00"), std::string("v1.04"));

	fs::remove_all(root);
}

TEST(Runner, NextMajorFromSelectedSegment_UsesHighestExistingMajor)
{
	fs::path root = TempStageQueueStorageRoot("major_global");
	BuildStorage storage(root, "V1");
	SaveSegmentForVersionTest(storage, "v1.03");
	SaveSegmentForVersionTest(storage, "v2.04");

	StageSettings st;
	st.versionIncrement = VersionIncrement::Major;

	ASSERT_EQ(ResolveNewSegmentId(storage, st, {}, "v1.03"), std::string("v3.00"));

	fs::remove_all(root);
}

TEST(Runner, NewVersionOverrideNeverTakesAnExistingId) {
	fs::path root = TempStageQueueStorageRoot("override_taken");
	BuildStorage storage(root, "V1");
	SaveSegmentForVersionTest(storage, "v1.00");

	StageSettings st;
	st.versionOverride = RocketForge::SegmentVersionNumber{1, 0};
	EXPECT_THROW(ResolveNewSegmentId(storage, st, {}, {}), SegmentVersionTakenError) << "a saved segment's id";

	st.versionOverride = RocketForge::SegmentVersionNumber{1, 1};
	EXPECT_THROW(ResolveNewSegmentId(storage, st, {}, {}, {"v1.01"}), SegmentVersionTakenError) << "an id planned for an earlier row";
	EXPECT_EQ(ResolveNewSegmentId(storage, st, {}, {}), std::string("v1.01"));

	fs::remove_all(root);
}

// A new segment that took the number of a damaged one would train into the damaged one's folder.
TEST(Runner, NewSegmentSkipsTheIdOfAFolderItCannotRead) {
	const fs::path root = RocketForgeTests::TestTempDir();
	BuildStorage storage(root, "V1");
	SaveSegmentForVersionTest(storage, "v1.00");
	SaveSegmentForVersionTest(storage, "v1.01");
	std::ofstream(storage.SegmentRoot(storage.MakeSegmentFolderName("v1.01", "stage")) / "segment.json") << "{ damaged";
	ASSERT_FALSE(storage.LoadSegmentById("v1.01").has_value());

	StageSettings next;
	EXPECT_EQ(ResolveNewSegmentId(storage, next, {}, "v1.00"), "v1.02");

	next.versionOverride = RocketForge::SegmentVersionNumber{1, 1};
	EXPECT_THROW(ResolveNewSegmentId(storage, next, {}, {}), SegmentVersionTakenError);
}

TEST(Runner, ContinueExisting_WithAllocatedOverrideTarget_ResumesCreatedSegment)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.01";
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.01";
	st.versionOverride = RocketForge::SegmentVersionNumber{1, 1};
	s.stages = { st };

	StageAction a = DecideAction(s, 0, InspectorFor("v1.01", 500));
	ASSERT_TRUE(a.kind == ActionKind::Continue);
	ASSERT_EQ(a.continueSegmentId, std::string("v1.01"));
}

TEST(Runner, QueueLineage_ClearsCreatedSegmentIdsAfterFreshFirstStage)
{
	ForgeSettings s;
	StageSettings a;
	a.stageName = "warmup";
	a.targetTotalTimesteps = 1000;
	a.bootstrap.mode = BootstrapConfig::Mode::New;
	a.createdSegmentId = "v1.00";
	StageSettings b;
	b.stageName = "main";
	b.targetTotalTimesteps = 2000;
	b.createdSegmentId = "v2.00";
	s.stages = { a, b };

	bool mutated = PrepareQueueLineage(s, NullInspector());
	ASSERT_TRUE(mutated);
	ASSERT_EQ(s.stages[0].createdSegmentId, std::string("v1.00"));
	ASSERT_TRUE(s.stages[1].createdSegmentId.empty());
}

TEST(Runner, QueueLineage_PreservesCompletedMatchingSegments)
{
	ForgeSettings s;
	StageSettings a;
	a.stageName = "warmup";
	a.targetTotalTimesteps = 1000;
	a.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	a.bootstrap.selectedExistingVersionId = "v1.00";
	a.createdSegmentId = "v1.00";
	StageSettings b;
	b.stageName = "main";
	b.targetTotalTimesteps = 2000;
	b.createdSegmentId = "v2.00";
	s.stages = { a, b };

	SegmentInspector inspect = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		info.segmentExists = true;
		info.hasCheckpoints = true;
		if (id == "v1.00") {
			info.latestTimesteps = 1000;
			info.stageName = "warmup";
		} else if (id == "v2.00") {
			info.latestTimesteps = 2000;
			info.stageName = "main";
			info.parentSegmentId = "v1.00";
		}
		return info;
	};

	bool mutated = PrepareQueueLineage(s, inspect);
	ASSERT_TRUE(!mutated);
	ASSERT_EQ(s.stages[0].createdSegmentId, std::string("v1.00"));
	ASSERT_EQ(s.stages[1].createdSegmentId, std::string("v2.00"));
}

TEST(Runner, QueueLineage_ClearsLaterIdsWhenFirstStageCreatesBranch)
{
	ForgeSettings s;
	StageSettings a;
	a.stageName = "warmup";
	a.targetTotalTimesteps = 1000;
	a.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	a.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
	a.bootstrap.sourceStage = "source";
	a.bootstrap.sourceVersionId = "v1.00";
	a.createdSegmentId = "v1.01";
	StageSettings b;
	b.stageName = "main";
	b.targetTotalTimesteps = 2000;
	b.createdSegmentId = "v2.00";
	s.stages = { a, b };

	bool mutated = PrepareQueueLineage(s, NullInspector());
	ASSERT_TRUE(mutated);
	ASSERT_EQ(s.stages[0].createdSegmentId, std::string("v1.01"));
	ASSERT_TRUE(s.stages[1].createdSegmentId.empty());
}

TEST(Runner, QueueLineage_ClearsLaterIdsWhenFirstStageSelectionChanges)
{
	ForgeSettings s;
	StageSettings first;
	first.stageName = "warmup";
	first.targetTotalTimesteps = 1000;
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	first.bootstrap.selectedExistingVersionId = "v1.01";
	first.createdSegmentId = "v1.00";
	StageSettings second;
	second.stageName = "main";
	second.targetTotalTimesteps = 2000;
	second.createdSegmentId = "v1.02";
	StageSettings third;
	third.stageName = "finetune";
	third.targetTotalTimesteps = 3000;
	third.createdSegmentId = "v1.03";
	s.stages = { first, second, third };

	bool mutated = PrepareQueueLineage(s, NullInspector());
	ASSERT_TRUE(mutated);
	ASSERT_EQ(s.stages[0].createdSegmentId, std::string("v1.00"));
	ASSERT_TRUE(s.stages[1].createdSegmentId.empty());
	ASSERT_TRUE(s.stages[2].createdSegmentId.empty());
}

TEST(Runner, QueueLineage_ClearsLaterIdsWhenEarlierSegmentWillContinue)
{
	ForgeSettings s;
	StageSettings first;
	first.stageName = "warmup";
	first.targetTotalTimesteps = 1000;
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	first.bootstrap.selectedExistingVersionId = "v1.00";
	first.createdSegmentId = "v1.00";
	StageSettings second;
	second.stageName = "main";
	second.targetTotalTimesteps = 2000;
	second.createdSegmentId = "v1.01";
	s.stages = { first, second };

	bool mutated = PrepareQueueLineage(s, InspectorFor("v1.00", 500));
	ASSERT_TRUE(mutated);
	ASSERT_EQ(s.stages[0].createdSegmentId, std::string("v1.00"));
	ASSERT_TRUE(s.stages[1].createdSegmentId.empty());
}

// Recording a segment replaces the row's numbering, which the segment that takes its place still needs.
TEST(Runner, QueueLineage_RecreatedRowKeepsTheNumberingItWasGiven) {
	StageSettings first;
	first.stageName = "warmup";
	first.targetTotalTimesteps = 1000;
	FlipBootstrapToContinueExisting(first, "v1.00");

	StageSettings major;
	major.stageName = "main";
	major.targetTotalTimesteps = 2000;
	major.versionIncrement = VersionIncrement::Major;

	StageSettings branch = major;
	branch.versionIncrement = VersionIncrement::None;
	branch.branchName = "experiment";
	branch.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;

	StageSettings numbered = major;
	numbered.versionIncrement = VersionIncrement::None;
	numbered.versionOverride = RocketForge::SegmentVersionNumber{3, 0};

	ForgeSettings s;
	s.stages = {first, major, branch, numbered};
	const std::vector<std::string> trainedIds = {"v1.00", "v2.00", "v2.01", "v3.00"};

	for (size_t i = 1; i < s.stages.size(); i++) {
		SaveRequestedSetup(s.stages[i]);
		s.stages[i].branchName = "main";
		FlipBootstrapToContinueExisting(s.stages[i], trainedIds[i]);
	}

	// The first row's segment is behind its target, so every later row is trained again.
	const SegmentInspector inspect = [&](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		info.segmentExists = info.hasCheckpoints = std::ranges::find(trainedIds, id) != trainedIds.end();
		info.latestTimesteps = 500;
		return info;
	};
	ASSERT_TRUE(PrepareQueueLineage(s, inspect));

	for (size_t i = 1; i < s.stages.size(); i++)
		EXPECT_TRUE(s.stages[i].createdSegmentId.empty()) << i;

	EXPECT_EQ(s.stages[1].versionIncrement, VersionIncrement::Major);
	EXPECT_EQ(s.stages[2].branchName, "experiment");
	EXPECT_EQ(s.stages[2].bootstrap.branchMode, BootstrapConfig::BranchMode::CreateNew);
	ASSERT_TRUE(s.stages[3].versionOverride.has_value());
	EXPECT_EQ(s.stages[3].versionOverride->major, 3);
	EXPECT_EQ(s.stages[3].versionOverride->minor, 1) << "v3.00 still exists, so its replacement is the next one";
}

// A row after a parent in the requested major version would otherwise take the same number as a plain row before it.
TEST(Runner, QueueLineage_RecreatedOverrideLeavesPlainRowsTheirNumbers) {
	StageSettings first;
	first.stageName = "warmup";
	first.targetTotalTimesteps = 1000;
	FlipBootstrapToContinueExisting(first, "v1.00");

	StageSettings plain;
	plain.stageName = "main";
	plain.targetTotalTimesteps = 2000;

	StageSettings startsMajor = plain;
	startsMajor.versionOverride = RocketForge::SegmentVersionNumber{3, 0};

	StageSettings laterMinor = plain;
	laterMinor.versionOverride = RocketForge::SegmentVersionNumber{3, 5};

	ForgeSettings s;
	s.stages = {first, startsMajor, plain, laterMinor};
	const std::vector<std::string> trainedIds = {"v1.00", "v3.00", "v3.01", "v3.05"};

	for (size_t i = 1; i < s.stages.size(); i++) {
		SaveRequestedSetup(s.stages[i]);
		FlipBootstrapToContinueExisting(s.stages[i], trainedIds[i]);
	}

	const SegmentInspector inspect = [&](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		info.segmentExists = info.hasCheckpoints = std::ranges::find(trainedIds, id) != trainedIds.end();
		info.latestTimesteps = 500;
		return info;
	};
	ASSERT_TRUE(PrepareQueueLineage(s, inspect));

	ASSERT_TRUE(s.stages[1].versionOverride.has_value()) << "its parent is in another major version";
	EXPECT_EQ(s.stages[1].versionOverride->major, 3);
	EXPECT_EQ(s.stages[1].versionOverride->minor, 2);
	EXPECT_FALSE(s.stages[2].versionOverride.has_value());
	EXPECT_FALSE(s.stages[3].versionOverride.has_value()) << "a plain minor revision is the next free one";
}

TEST(Runner, QueueLineage_LaterBranchChangeClearsOnlyDescendants)
{
	ForgeSettings s;
	StageSettings first;
	first.stageName = "warmup";
	first.targetTotalTimesteps = 1000;
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	first.bootstrap.selectedExistingVersionId = "v1.00";
	first.createdSegmentId = "v1.00";
	StageSettings second;
	second.stageName = "main";
	second.targetTotalTimesteps = 2000;
	second.createdSegmentId = "v1.01";
	second.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
	StageSettings third;
	third.stageName = "finetune";
	third.targetTotalTimesteps = 3000;
	third.createdSegmentId = "v1.02";
	s.stages = { first, second, third };

	SegmentInspector inspect = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		info.segmentExists = true;
		info.hasCheckpoints = true;
		if (id == "v1.00") {
			info.latestTimesteps = 1000;
			info.stageName = "warmup";
		} else if (id == "v1.01") {
			info.latestTimesteps = 2000;
			info.stageName = "main";
			info.parentSegmentId = "v1.00";
		}
		return info;
	};

	bool mutated = PrepareQueueLineage(s, inspect);
	ASSERT_TRUE(mutated);
	ASSERT_EQ(s.stages[1].createdSegmentId, std::string("v1.01"));
	ASSERT_TRUE(s.stages[2].createdSegmentId.empty());
}

TEST(Runner, QueueLineage_StageEditClearsEditedSegmentAndDescendants)
{
	ForgeSettings s;
	StageSettings first;
	first.stageName = "warmup";
	first.targetTotalTimesteps = 1000;
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	first.bootstrap.selectedExistingVersionId = "v1.00";
	first.createdSegmentId = "v1.00";
	StageSettings second;
	second.stageName = "new-main";
	second.targetTotalTimesteps = 2000;
	second.createdSegmentId = "v1.01";
	StageSettings third;
	third.stageName = "finetune";
	third.targetTotalTimesteps = 3000;
	third.createdSegmentId = "v1.02";
	s.stages = { first, second, third };

	SegmentInspector inspect = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		info.segmentExists = true;
		info.hasCheckpoints = true;
		if (id == "v1.00") {
			info.latestTimesteps = 1000;
			info.stageName = "warmup";
		} else if (id == "v1.01") {
			info.latestTimesteps = 2000;
			info.stageName = "old-main";
			info.parentSegmentId = "v1.00";
		}
		return info;
	};

	bool mutated = PrepareQueueLineage(s, inspect);
	ASSERT_TRUE(mutated);
	ASSERT_TRUE(s.stages[1].createdSegmentId.empty());
	ASSERT_TRUE(s.stages[2].createdSegmentId.empty());
}

TEST(Runner, LaterCreatedSegment_WithMinorIncrementStartsNewFromPrevious)
{
	ForgeSettings s;
	StageSettings first;
	first.stageName = "warmup";
	first.createdSegmentId = "v1.00";
	StageSettings second;
	second.stageName = "main";
	second.createdSegmentId = "v1.01";
	second.versionIncrement = VersionIncrement::Minor;
	s.stages = { first, second };

	StageAction action = DecideAction(s, 1, InspectorFor("v1.01", 500));
	ASSERT_TRUE(action.kind == ActionKind::StartNew);
	ASSERT_EQ(action.startNewSourceStage, std::string("warmup"));
	ASSERT_EQ(action.startNewSourceSegmentId, std::string("v1.00"));
}

TEST(Runner, NewSegmentCreated_FlipsBootstrapToContinueExisting)
{
	StageSettings entry;
	entry.bootstrap.mode = BootstrapConfig::Mode::New;
	entry.versionIncrement = VersionIncrement::Major;
	entry.versionOverride = RocketForge::SegmentVersionNumber{2, 0};

	FlipBootstrapToContinueExisting(entry, "v1.05");
	ASSERT_EQ(entry.createdSegmentId, std::string("v1.05"));
	ASSERT_TRUE(entry.bootstrap.mode == BootstrapConfig::Mode::ContinueExisting);
	ASSERT_TRUE(entry.bootstrap.branchMode == BootstrapConfig::BranchMode::ContinueExisting);
	ASSERT_EQ(entry.bootstrap.selectedExistingVersionId, std::string("v1.05"));
	ASSERT_TRUE(entry.versionIncrement == VersionIncrement::None);
	ASSERT_FALSE(entry.versionOverride.has_value());
	ASSERT_TRUE(entry.bootstrap.sourceStage.empty());
	ASSERT_TRUE(entry.bootstrap.sourceVersionId.empty());
}

TEST(Runner, LoadFromOtherStageCreatedSegment_FlipsBootstrapAndClearsSource)
{
	StageSettings entry;
	entry.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	entry.bootstrap.sourceStage = "prev";
	entry.bootstrap.sourceVersionId = "v2.03";

	FlipBootstrapToContinueExisting(entry, "v1.07");
	ASSERT_TRUE(entry.bootstrap.mode == BootstrapConfig::Mode::ContinueExisting);
	ASSERT_EQ(entry.bootstrap.selectedExistingVersionId, std::string("v1.07"));
	ASSERT_TRUE(entry.bootstrap.sourceStage.empty());
	ASSERT_TRUE(entry.bootstrap.sourceVersionId.empty());
}

TEST(Runner, ContinueExisting_EmptySelectedVersionId_FallsBackToStartNew)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "x";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	s.stages = { st };

	StageAction a = DecideAction(s, 0, NullInspector());
	ASSERT_TRUE(a.kind == ActionKind::StartNew);
	ASSERT_TRUE(a.continueSegmentId.empty());
	ASSERT_TRUE(a.startNewSourceStage.empty());
}

TEST(ResolveQueueStart, EmptyQueue_NotResolved)
{
	ForgeSettings s;
	fs::path root = TempStageQueueStorageRoot("rqs_empty");
	BuildStorage storage(root, "V1");

	QueueStart start = ResolveQueueStart(s, storage, NullInspector());
	ASSERT_TRUE(!start.resolved);
}

TEST(ResolveQueueStart, FreshFirstStage_PredictsNewSegment)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "ball-chase";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::New;
	s.stages = { st };

	fs::path root = TempStageQueueStorageRoot("rqs_fresh");
	BuildStorage storage(root, "V1");

	QueueStart start = ResolveQueueStart(s, storage, NullInspector());
	ASSERT_TRUE(start.resolved);
	ASSERT_TRUE(start.isNew);
	ASSERT_EQ(start.stageName, std::string("ball-chase"));
	ASSERT_EQ(start.segmentId, std::string("v1.00"));
}

TEST(ResolveQueueStart, SkipsCompleteThenContinues)
{
	ForgeSettings s;

	StageSettings s0;
	s0.stageName = "ball-chase";
	s0.targetTotalTimesteps = 1000;
	s0.createdSegmentId = "v1.00";
	s0.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	s0.bootstrap.selectedExistingVersionId = "v1.00";

	StageSettings s1;
	s1.stageName = "basic-score";
	s1.targetTotalTimesteps = 1000;
	s1.createdSegmentId = "v1.01";
	s1.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	s1.bootstrap.selectedExistingVersionId = "v1.01";

	s.stages = { s0, s1 };

	// v1.00 is at/over target (skip); v1.01 is below target (continue).
	SegmentInspector inspect = [](const std::string&, const std::string&, const std::string& id) {
		CheckpointInfo info;
		info.segmentExists = true;
		info.hasCheckpoints = true;
		if (id == "v1.00") {
			info.latestTimesteps = 1500;
			info.stageName = "ball-chase";
		} else {
			info.latestTimesteps = 500;
			info.stageName = "basic-score";
			info.parentSegmentId = "v1.00";
		}
		return info;
	};

	fs::path root = TempStageQueueStorageRoot("rqs_continue");
	BuildStorage storage(root, "V1");

	QueueStart start = ResolveQueueStart(s, storage, inspect);
	ASSERT_TRUE(start.resolved);
	ASSERT_TRUE(!start.isNew);
	ASSERT_EQ(start.stageName, std::string("basic-score"));
	ASSERT_EQ(start.segmentId, std::string("v1.01"));
}

TEST(ResolveQueueStart, PropagatesSkippedSegmentThroughQueue)
{
	ForgeSettings s;
	StageSettings first;
	first.stageName = "warmup";
	first.targetTotalTimesteps = 1000;
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	first.bootstrap.selectedExistingVersionId = "v1.00";
	StageSettings second;
	second.stageName = "main";
	second.targetTotalTimesteps = 2000;
	StageSettings third;
	third.stageName = "finetune";
	third.targetTotalTimesteps = 6000;
	s.stages = { first, second, third };

	fs::path root = TempStageQueueStorageRoot("rqs_skip_chain");
	BuildStorage storage(root, "V1");

	QueueStart start = ResolveQueueStart(s, storage, InspectorFor("v1.00", 5000));
	ASSERT_TRUE(start.resolved);
	ASSERT_TRUE(start.isNew);
	ASSERT_EQ(start.stageName, std::string("finetune"));
	ASSERT_EQ(start.segmentId, std::string("v1.01"));
}

TEST(ResolveQueueStart, AllComplete_NotResolved)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "ball-chase";
	st.targetTotalTimesteps = 1000;
	st.createdSegmentId = "v1.00";
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	st.bootstrap.selectedExistingVersionId = "v1.00";
	s.stages = { st };

	fs::path root = TempStageQueueStorageRoot("rqs_done");
	BuildStorage storage(root, "V1");

	QueueStart start = ResolveQueueStart(s, storage, InspectorFor("v1.00", 5000));
	ASSERT_TRUE(!start.resolved);
}

TEST(PlanQueue, DescribesEveryEntry)
{
	struct Case {
		std::string label;
		std::function<ForgeSettings()> makeSettings;
		SegmentInspector inspect;
		std::vector<QueuePlanEntry> expected;
	};

	const auto continueEntry = [](const std::string& stage, const std::string& segmentId, uint64_t target) {
		StageSettings entry;
		entry.stageName = stage;
		entry.targetTotalTimesteps = target;
		entry.createdSegmentId = segmentId;
		entry.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
		entry.bootstrap.selectedExistingVersionId = segmentId;
		return entry;
	};

	const auto row = [](ActionKind kind, const std::string& segmentId, const std::string& sourceStage, const std::string& sourceSegmentId,
						uint64_t current, uint64_t target) {
		QueuePlanEntry planEntry;
		planEntry.kind = kind;
		planEntry.segmentId = segmentId;
		planEntry.sourceStage = sourceStage;
		planEntry.sourceSegmentId = sourceSegmentId;
		planEntry.currentTimesteps = current;
		planEntry.targetTotalTimesteps = target;
		return planEntry;
	};

	const Case cases[] = {
		{
			"fresh queue starts a new segment",
			[] {
				ForgeSettings s;
				StageSettings entry;
				entry.stageName = "ball-chase";
				entry.targetTotalTimesteps = 1000;
				entry.bootstrap.mode = BootstrapConfig::Mode::New;
				s.stages = { entry };
				return s;
			},
			NullInspector(),
			{ row(ActionKind::StartNew, "v1.00", "", "", 0, 1000) },
		},
		{
			"existing segment below target continues",
			[&] {
				ForgeSettings s;
				s.stages = { continueEntry("ball-chase", "v1.00", 1000) };
				return s;
			},
			InspectorFor("v1.00", 500),
			{ row(ActionKind::Continue, "v1.00", "", "", 500, 1000) },
		},
		{
			"complete entry is skipped and the next starts from it",
			[&] {
				ForgeSettings s;
				StageSettings next;
				next.stageName = "basic-score";
				next.targetTotalTimesteps = 2000;
				next.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
				next.bootstrap.sourceStage = "ball-chase";
				s.stages = { continueEntry("ball-chase", "v1.00", 1000), next };
				return s;
			},
			InspectorFor("v1.00", 1500),
			{
				row(ActionKind::Skip, "v1.00", "", "", 1500, 1000),
				row(ActionKind::StartNew, "v1.01", "ball-chase", "v1.00", 0, 2000),
			},
		},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		const ForgeSettings settings = testCase.makeSettings();
		const fs::path root = TempStageQueueStorageRoot("plan_queue");
		BuildStorage storage(root, "V1");

		const std::vector<QueuePlanEntry> plan = PlanQueue(settings, storage, testCase.inspect);
		ASSERT_EQ(plan.size(), testCase.expected.size());

		for (size_t i = 0; i < plan.size(); ++i) {
			SCOPED_TRACE(i);
			const QueuePlanEntry& expected = testCase.expected[i];
			EXPECT_EQ(plan[i].stageIndex, i);
			EXPECT_EQ(plan[i].stageName, settings.stages[i].stageName);
			EXPECT_EQ(plan[i].kind, expected.kind);
			EXPECT_EQ(plan[i].segmentId, expected.segmentId);
			EXPECT_EQ(plan[i].sourceStage, expected.sourceStage);
			EXPECT_EQ(plan[i].sourceSegmentId, expected.sourceSegmentId);
			EXPECT_EQ(plan[i].currentTimesteps, expected.currentTimesteps);
			EXPECT_EQ(plan[i].targetTotalTimesteps, expected.targetTotalTimesteps);
		}

		fs::remove_all(root);
	}
}

namespace {
	struct SegmentFixture {
		std::string segmentId;
		std::string stageName;
		std::string parentSegmentId;
		uint64_t latestTimesteps = 0;
	};

	SegmentInspector InspectorForSegments(std::vector<SegmentFixture> segments)
	{
		return [segments = std::move(segments)](const std::string&, const std::string&, const std::string& id) {
			CheckpointInfo info;
			for (const SegmentFixture& segment : segments) {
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

	StageSettings RecordedEntry(const std::string& stageName, const std::string& segmentId, uint64_t target)
	{
		StageSettings entry;
		entry.stageName = stageName;
		entry.targetTotalTimesteps = target;
		FlipBootstrapToContinueExisting(entry, segmentId);
		return entry;
	}

	StageSettings FreshChainStart(const std::string& stageName, uint64_t target)
	{
		StageSettings entry;
		entry.stageName = stageName;
		entry.targetTotalTimesteps = target;
		entry.startsNewChain = true;
		entry.bootstrap.mode = BootstrapConfig::Mode::New;
		return entry;
	}

	/** Two finished chains: entries 0-1 end at v1.01, entries 2-3 (2 starts the chain) end at v2.01. */
	ForgeSettings TwoFinishedChains()
	{
		ForgeSettings settings;
		StageSettings secondChainStart = RecordedEntry("arm-a", "v2.00", 1000);
		secondChainStart.startsNewChain = true;
		settings.stages = {
			RecordedEntry("warmup", "v1.00", 1000),
			RecordedEntry("main", "v1.01", 2000),
			secondChainStart,
			RecordedEntry("arm-b", "v2.01", 2000),
		};
		return settings;
	}
}

TEST(ChainStart, OnlyTheFirstEntryAndMarkedEntriesStartAChain)
{
	ForgeSettings settings = TwoFinishedChains();

	ASSERT_TRUE(IsChainStart(settings, 0));
	ASSERT_FALSE(IsChainStart(settings, 1));
	ASSERT_TRUE(IsChainStart(settings, 2));
	ASSERT_FALSE(IsChainStart(settings, 3));
}

TEST(ChainStart, LaterEntryMarkedAsChainStartHonorsItsOwnBootstrap)
{
	ForgeSettings settings;
	settings.stages = { RecordedEntry("warmup", "v1.00", 1000), FreshChainStart("arm-a", 2000) };

	StageAction action = DecideAction(settings, 1, InspectorFor("v1.00", 1000));
	ASSERT_TRUE(action.kind == ActionKind::StartNew);
	ASSERT_TRUE(action.startNewSourceStage.empty());
	ASSERT_TRUE(action.startNewSourceSegmentId.empty());
}

TEST(ChainStart, LoadFromOtherStageOnALaterChainStartBranchesFromItsSource)
{
	StageSettings chainStart;
	chainStart.stageName = "arm-a";
	chainStart.targetTotalTimesteps = 9000;
	chainStart.startsNewChain = true;
	chainStart.branchName = "arm-a";
	chainStart.versionIncrement = VersionIncrement::Minor;
	chainStart.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	chainStart.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
	chainStart.bootstrap.sourceStage = "main";
	chainStart.bootstrap.sourceVersionId = "v5.12";

	ForgeSettings settings;
	settings.stages = { RecordedEntry("warmup", "v1.00", 1000), chainStart };

	SegmentInspector inspect = InspectorForSegments({ { "v1.00", "warmup", "", 1000 }, { "v5.12", "main", "", 5000 } });
	StageAction action = DecideAction(settings, 1, inspect);
	ASSERT_TRUE(action.kind == ActionKind::StartNew);
	ASSERT_EQ(action.startNewSourceStage, std::string("main"));
	ASSERT_EQ(action.startNewSourceSegmentId, std::string("v5.12"));
}

TEST(ChainStart, EarlierChainContinuingNeverClearsALaterChainsIds)
{
	ForgeSettings settings = TwoFinishedChains();
	SegmentInspector inspect = InspectorForSegments({
		{ "v1.00", "warmup", "", 500 },
		{ "v1.01", "main", "v1.00", 2000 },
		{ "v2.00", "arm-a", "", 1000 },
		{ "v2.01", "arm-b", "v2.00", 2000 },
	});

	ASSERT_TRUE(PrepareQueueLineage(settings, inspect));
	ASSERT_EQ(settings.stages[0].createdSegmentId, std::string("v1.00"));
	ASSERT_TRUE(settings.stages[1].createdSegmentId.empty());
	ASSERT_EQ(settings.stages[2].createdSegmentId, std::string("v2.00"));
	ASSERT_EQ(settings.stages[3].createdSegmentId, std::string("v2.01"));
}

TEST(ChainStart, ChainStartNeverAdoptsThePreviousChainsOutput)
{
	ForgeSettings settings;
	settings.stages = {
		RecordedEntry("warmup", "v1.00", 1000),
		RecordedEntry("main", "v1.01", 2000),
		FreshChainStart("arm-a", 1000),
	};
	SegmentInspector inspect = InspectorForSegments({ { "v1.00", "warmup", "", 1000 }, { "v1.01", "main", "v1.00", 2000 } });

	const fs::path root = TempStageQueueStorageRoot("chain_start_plan");
	BuildStorage storage(root, "V1");

	const std::vector<QueuePlanEntry> plan = PlanQueue(settings, storage, inspect);
	ASSERT_EQ(plan.size(), 3u);
	ASSERT_TRUE(plan[2].kind == ActionKind::StartNew);
	ASSERT_TRUE(plan[2].sourceStage.empty());
	ASSERT_TRUE(plan[2].sourceSegmentId.empty());
}

TEST(ChainStart, StaleCheckStillAppliesInsideALaterChain)
{
	ForgeSettings settings = TwoFinishedChains();
	SegmentInspector inspect = InspectorForSegments({
		{ "v1.00", "warmup", "", 1000 },
		{ "v1.01", "main", "v1.00", 2000 },
		{ "v2.00", "arm-a", "", 1000 },
		{ "v2.01", "arm-b", "v1.01", 2000 },
	});

	ASSERT_TRUE(PrepareQueueLineage(settings, inspect));
	ASSERT_EQ(settings.stages[0].createdSegmentId, std::string("v1.00"));
	ASSERT_EQ(settings.stages[1].createdSegmentId, std::string("v1.01"));
	ASSERT_EQ(settings.stages[2].createdSegmentId, std::string("v2.00"));
	ASSERT_TRUE(settings.stages[3].createdSegmentId.empty());
}

namespace {
	bool ContainsId(const std::vector<std::string>& ids, const std::string& id)
	{
		return std::find(ids.begin(), ids.end(), id) != ids.end();
	}
}

TEST(ResolveQueueSegmentIds, FreshFirstStage_ListsPredictedNewId)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "ball-chase";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::New;
	s.stages = { st };

	fs::path root = TempStageQueueStorageRoot("rqsi_fresh");
	BuildStorage storage(root, "V1");

	std::vector<std::string> ids = ResolveQueueSegmentIds(s, storage, NullInspector());
	ASSERT_EQ(ids.size(), size_t(1));
	ASSERT_EQ(ids[0], std::string("v1.00"));

	fs::remove_all(root);
}

TEST(ResolveQueueSegmentIds, CollectsSettingsIdsAndNextNewId)
{
	ForgeSettings s;

	StageSettings s0;
	s0.stageName = "ball-chase";
	s0.targetTotalTimesteps = 1000;
	s0.createdSegmentId = "v1.01";
	s0.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	s0.bootstrap.sourceStage = "warmup";
	s0.bootstrap.sourceVersionId = "v1.00";

	StageSettings s1;
	s1.stageName = "basic-score";
	s1.targetTotalTimesteps = 1000;

	s.stages = { s0, s1 };

	fs::path root = TempStageQueueStorageRoot("rqsi_next");
	BuildStorage storage(root, "V1");
	SaveSegmentForVersionTest(storage, "v1.00");
	SaveSegmentForVersionTest(storage, "v1.01");

	// Stage 0 resumes its selected source v1.00 (below target); stage 1 then starts new from it
	// and receives the next minor id after the highest existing v1.x segment (v1.01) -> v1.02.
	std::vector<std::string> ids = ResolveQueueSegmentIds(s, storage, InspectorFor("v1.00", 500));
	ASSERT_TRUE(ContainsId(ids, "v1.00"));
	ASSERT_TRUE(ContainsId(ids, "v1.01"));
	ASSERT_TRUE(ContainsId(ids, "v1.02"));
	ASSERT_EQ(ids.size(), size_t(3));

	fs::remove_all(root);
}

TEST(ResolveQueueSegmentIds, ContinueLatest_ResolvesActiveSegment)
{
	ForgeSettings s;
	StageSettings st;
	st.stageName = "ball-chase";
	st.targetTotalTimesteps = 1000;
	st.bootstrap.mode = BootstrapConfig::Mode::ContinueLatest;
	s.stages = { st };

	fs::path root = TempStageQueueStorageRoot("rqsi_latest");
	BuildStorage storage(root, "V1");
	SaveSegmentForVersionTest(storage, "v1.03");
	BuildMetadata build = storage.LoadBuild();
	build.activeSegmentId = "v1.03";
	storage.SaveBuild(build);

	std::vector<std::string> ids = ResolveQueueSegmentIds(s, storage, InspectorFor("v1.03", 500));
	ASSERT_TRUE(ContainsId(ids, "v1.03"));

	fs::remove_all(root);
}

TEST(ResolveQueueSegmentIds, SkippedSegment_IsCollected)
{
	ForgeSettings s;

	StageSettings s0;
	s0.stageName = "ball-chase";
	s0.targetTotalTimesteps = 1000;
	s0.createdSegmentId = "v1.00";
	s0.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	s0.bootstrap.selectedExistingVersionId = "v1.00";

	StageSettings s1;
	s1.stageName = "basic-score";
	s1.targetTotalTimesteps = 1000;

	s.stages = { s0, s1 };

	fs::path root = TempStageQueueStorageRoot("rqsi_skip");
	BuildStorage storage(root, "V1");

	// v1.00 is past both targets, so stage 0 skips on it and stage 1 skips on its predecessor's output.
	std::vector<std::string> ids = ResolveQueueSegmentIds(s, storage, InspectorFor("v1.00", 1500));
	ASSERT_TRUE(ContainsId(ids, "v1.00"));
	ASSERT_EQ(ids.size(), size_t(1));

	fs::remove_all(root);
}

namespace {
	const std::string ENGINE_QUEUE_AGENT = "EngineQueueTest";
	const std::string ENGINE_QUEUE_STAGE = "EngineQueueTest";
	const std::string ENGINE_QUEUE_BUILD = "EngineQueueTest";
	constexpr uint64_t ENGINE_QUEUE_ITERATION = 256;

	class EngineQueueStage : public RocketForge::TrainingStage {
	public:
		explicit EngineQueueStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			stageName = ENGINE_QUEUE_STAGE;
			timestepsPerIteration = ENGINE_QUEUE_ITERATION;
			learnerConfig.numGames = 2;
			learnerConfig.PPO().useEntropyController.reset();
			learnerConfig.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
			learnerConfig.rollout.timestepsPerIteration = ENGINE_QUEUE_ITERATION;
			learnerConfig.rollout.batchSize = ENGINE_QUEUE_ITERATION;
			learnerConfig.rollout.microBatchSize = ENGINE_QUEUE_ITERATION;
			learnerConfig.PPO().epochs = 1;
			learnerConfig.tsPerSave = ENGINE_QUEUE_ITERATION;
			learnerConfig.skillTracker.enabled = false;
			learnerConfig.sendMetrics = false;
			learnerConfig.randomSeed = 123;
		}
	};

	/** A fixture stage that enables static opponents itself. */
	class StaticEngineQueueStage : public EngineQueueStage {
	public:
		explicit StaticEngineQueueStage(std::unique_ptr<Agent> agent) : EngineQueueStage(std::move(agent)) {
			learnerConfig.opponents.trainAgainstStaticOpponents = true;
		}
	};

	/**
	 * Restores torch's intra-op thread count, which every Learner sets for the whole process.
	 * Later tests compare float outputs whose reduction order depends on it.
	 */
	class TorchThreadCountGuard {
	public:
		TorchThreadCountGuard() : _threads(at::get_num_threads()) {}
		~TorchThreadCountGuard() { at::set_num_threads(_threads); }

	private:
		int _threads;
	};

	/** (Re)registers the fixture agent with its own default engines; a zero prediction engine follows the training engine. */
	void RegisterEngineQueueFixtures(
		const fs::path& modelsRoot,
		int engineVersion,
		int predictionEngineVersion = 0,
		std::optional<int> actionDelay = std::nullopt
	) {
		AgentRegistry::RegisterOrReplace(ENGINE_QUEUE_AGENT, [modelsRoot, engineVersion, predictionEngineVersion, actionDelay] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = ENGINE_QUEUE_AGENT;
			agent->trainingEngineVersion = engineVersion;
			agent->ballPredictionEngineVersion = predictionEngineVersion;
			if (actionDelay)
				agent->actionDelay = *actionDelay;

			agent->modelPath = modelsRoot;
			agent->sharedHead.layerSizes = { 16 };
			agent->policy.layerSizes = { 16 };
			agent->critic.layerSizes = { 16 };
			return agent;
		});
		RocketForge::StageRegistry::RegisterOrReplace(
			ENGINE_QUEUE_STAGE,
			[](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<EngineQueueStage>(std::move(agent)); },
			{}
		);
	}

	StageSettings MakeEngineQueueStage(uint64_t targetTimesteps) {
		StageSettings stage;
		stage.stageName = ENGINE_QUEUE_STAGE;
		stage.targetTotalTimesteps = targetTimesteps;
		return stage;
	}

	ForgeSettings MakeEngineQueue(std::vector<StageSettings> stages) {
		ForgeSettings settings;
		settings.agentName = ENGINE_QUEUE_AGENT;
		settings.buildName = ENGINE_QUEUE_BUILD;
		settings.globals.metricsEnabled = false;
		settings.globals.skillTestingEnabled = false;
		settings.stages = std::move(stages);
		return settings;
	}

	std::set<std::string> SegmentIds(const BuildStorage& storage) {
		std::set<std::string> ids;
		for (const TrainingSegmentMetadata& segment : storage.ListSegments())
			ids.insert(segment.segmentId);
		return ids;
	}

	/** Trains one iteration of a new segment and returns its id, or empty when no segment was created. */
	std::string TrainNewSegment(const BuildStorage& storage, const fs::path& settingsPath) {
		const std::set<std::string> before = SegmentIds(storage);

		ForgeSettings settings = MakeEngineQueue({ MakeEngineQueueStage(ENGINE_QUEUE_ITERATION) });
		if (RunTraining(settings, settingsPath).status != RunStatus::Completed)
			return {};

		for (const std::string& id : SegmentIds(storage))
			if (!before.count(id))
				return id;
		return {};
	}

	fs::path TrainingSetupPath(const BuildStorage& storage, const TrainingSegmentMetadata& segment) {
		return storage.SegmentRoot(segment.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME;
	}

	/** Rewrites a segment's training_setup.json as it was saved before snapshots recorded an engine. */
	bool StripRecordedEngine(const BuildStorage& storage, const std::string& segmentId) {
		const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(segmentId);
		if (!segment)
			return false;

		const fs::path path = TrainingSetupPath(storage, *segment);
		nlohmann::json setup;
		std::ifstream(path) >> setup;
		setup.erase("engine_version");
		setup.erase("engine_revision");
		setup.at("agent_setup").erase("training_engine_version");
		setup.at("agent_setup").erase("ball_prediction_engine_version");
		std::ofstream(path) << setup.dump(2);
		return true;
	}

	int RecordedEngineVersion(const BuildStorage& storage, const TrainingSegmentMetadata& segment) {
		const std::optional<RocketForge::TrainingSetupSnapshot> snapshot = RocketForge::LoadTrainingSetupSnapshot(TrainingSetupPath(storage, segment));
		return snapshot ? snapshot->engineVersion : -1;
	}

	std::optional<TrainingSegmentMetadata> ChildSegment(const BuildStorage& storage, const std::string& parentSegmentId) {
		for (const TrainingSegmentMetadata& segment : storage.ListSegments())
			if (segment.parentSegmentId == parentSegmentId)
				return segment;
		return std::nullopt;
	}
}

TEST(StageQueueRunner, TransferTargetHandsItsCheckpointToTheNextStage)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(root / "Models", 2);
	const std::string teacherId = TrainNewSegment(storage, root / "teacher.json");
	const auto teacher = storage.LoadSegmentById(teacherId);
	ASSERT_TRUE(teacher);
	const auto checkpoint = storage.LatestSegmentCheckpoint(teacher->folderName);
	ASSERT_TRUE(checkpoint);

	StageSettings transfer = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	transfer.transfer.emplace();
	transfer.transfer->teacherAgent = ENGINE_QUEUE_AGENT;
	transfer.transfer->teacherCheckpoint = checkpoint->folder.string();
	ForgeSettings queue = MakeEngineQueue({ transfer, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2) });
	std::vector<std::string> started;
	StageEvents events;
	events.onStageStarted = [&](int, const std::string&, const std::string& id) { started.push_back(id); };
	const RunResult result = RunTraining(queue, root / "queue.json", events);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	ASSERT_EQ(started.size(), 2u);

	const auto student = storage.LoadSegmentById(started[0]);
	const auto next = storage.LoadSegmentById(started[1]);
	ASSERT_TRUE(student && next);
	ASSERT_GE(student->endTimestep, transfer.targetTotalTimesteps);
	EXPECT_LT(student->endTimestep, ENGINE_QUEUE_ITERATION * 2);
	EXPECT_TRUE(fs::exists(storage.SegmentCheckpointsRoot(student->folderName) / std::to_string(student->endTimestep) / "TRANSFER_ADAM.lt"));
	EXPECT_EQ(next->parentSegmentId, student->segmentId);
	EXPECT_EQ(next->startTimestep, student->endTimestep);
	EXPECT_GE(next->endTimestep, ENGINE_QUEUE_ITERATION * 2);
}

TEST(StageQueueRunner, FinishedQueueListsItsSegmentsUntilTheNextRun) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(root / "Models", 2);

	const fs::path settingsPath = root / "queue.json";
	const std::string firstId = TrainNewSegment(storage, settingsPath);
	ASSERT_FALSE(firstId.empty());

	const ForgeSettingsLoadResult finished = LoadForgeSettings(settingsPath);
	ASSERT_TRUE(finished.ok);
	EXPECT_TRUE(finished.value.stages[0].createdSegmentId.empty());
	EXPECT_EQ(finished.value.finishedRunSegmentIds, std::vector<std::string>({firstId}));

	const SegmentInspector inspect = [](const std::string&, const std::string&, const std::string&) { return CheckpointInfo{}; };
	const std::vector<std::string> ids = ResolveQueueSegmentIds(finished.value, storage, inspect);
	EXPECT_NE(std::find(ids.begin(), ids.end(), firstId), ids.end());

	// The list a run saves while it trains belongs to that run alone.
	ForgeSettings nextRun = finished.value;
	std::vector<std::string> listedWhileTraining = {"not read"};
	StageEvents events;
	events.onStageStarted = [&](int, const std::string&, const std::string&) {
		listedWhileTraining = LoadForgeSettings(settingsPath).value.finishedRunSegmentIds;
	};
	const RunResult result = RunTraining(nextRun, settingsPath, events);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_TRUE(listedWhileTraining.empty());
}

TEST(StageQueueRunner, ContinuedTransferKeepsItsSegmentAndFade) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(root / "Models", 2);
	const std::string teacherId = TrainNewSegment(storage, root / "teacher.json");
	const auto teacher = storage.LoadSegmentById(teacherId);
	ASSERT_TRUE(teacher);
	const auto checkpoint = storage.LatestSegmentCheckpoint(teacher->folderName);
	ASSERT_TRUE(checkpoint);

	StageSettings transfer = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	transfer.transfer.emplace();
	transfer.transfer->teacherAgent = ENGINE_QUEUE_AGENT;
	transfer.transfer->teacherCheckpoint = checkpoint->folder.string();
	std::vector<std::string> started;
	StageEvents events;
	events.onStageStarted = [&](int, const std::string&, const std::string& id) { started.push_back(id); };
	ForgeSettings firstRun = MakeEngineQueue({transfer});
	RunResult result = RunTraining(firstRun, root / "queue.json", events);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	ASSERT_EQ(started.size(), 1u);

	transfer.targetTotalTimesteps = ENGINE_QUEUE_ITERATION * 2;
	FlipBootstrapToContinueExisting(transfer, started[0]);
	ForgeSettings secondRun = MakeEngineQueue({transfer});
	result = RunTraining(secondRun, root / "queue.json", events);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	ASSERT_EQ(started.size(), 2u);
	EXPECT_EQ(started[1], started[0]);

	const auto student = storage.LoadSegmentById(started[0]);
	ASSERT_TRUE(student);
	const auto finished = storage.LatestSegmentCheckpoint(student->folderName);
	ASSERT_TRUE(finished);
	std::ifstream statsFile(finished->folder / "RUNNING_STATS.json");
	const nlohmann::json stats = nlohmann::json::parse(statsFile);
	EXPECT_GE(student->endTimestep, transfer.targetTotalTimesteps);
	EXPECT_EQ(stats.at("transfer_timesteps"), stats.at("total_timesteps"));
}

TEST(StageQueueRunner, FreshStartHandsItsOwnCheckpointAndCurrentDelayToTheNextStage) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	const fs::path models = root / "Models";
	BuildStorage storage(models, ENGINE_QUEUE_BUILD);
	constexpr int trainingEngine = 2;
	constexpr int samePredictionEngine = 0;
	constexpr int savedDelay = 7;
	constexpr int currentDelay = 0;
	RegisterEngineQueueFixtures(models, trainingEngine, samePredictionEngine, savedDelay);
	const std::string previousId = TrainNewSegment(storage, root / "previous.json");
	const auto previous = storage.LoadSegmentById(previousId);
	ASSERT_TRUE(previous);
	const auto saved = RocketForge::LoadTrainingSetupSnapshot(TrainingSetupPath(storage, *previous));
	ASSERT_TRUE(saved && saved->agentSetup);
	ASSERT_EQ(saved->agentSetup->actionDelay, savedDelay);

	RegisterEngineQueueFixtures(models, trainingEngine, samePredictionEngine, currentDelay);
	StageSettings first = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	first.bootstrap.mode = BootstrapConfig::Mode::New;
	first.versionIncrement = VersionIncrement::Minor;
	first.createdSegmentId = previousId;
	ForgeSettings queue = MakeEngineQueue({first, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2)});

	// Even a stale in-memory choice from a previous preflight must not override a fresh chain.
	for (StageSettings& entry : queue.stages)
		entry.agentSetupOverride = saved->agentSetup;

	// A completed queue clears its progress, so record the ids while the stages run.
	std::vector<std::string> started;
	std::vector<int> delays;
	StageEvents events;
	events.onStageStarted = [&](int, const std::string&, const std::string& id) { started.push_back(id); };
	events.onStageCreated = [&](int, RocketForge::TrainingStage* stage) { delays.push_back(stage->learnerConfig.actionDelay); };

	const RunResult result = RunTraining(queue, root / "queue.json", events);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	ASSERT_EQ(started.size(), 2u);
	EXPECT_EQ(delays, (std::vector<int>{currentDelay, currentDelay}));

	const auto fresh = storage.LoadSegmentById(started[0]);
	const auto next = storage.LoadSegmentById(started[1]);
	ASSERT_TRUE(fresh && next);
	EXPECT_NE(fresh->segmentId, previousId);
	EXPECT_TRUE(fresh->parentSegmentId.empty());
	EXPECT_TRUE(fresh->sourceCheckpointPath.empty());
	EXPECT_EQ(fresh->startTimestep, 0u);

	const auto checkpoint = storage.LatestSegmentCheckpoint(fresh->folderName);
	ASSERT_TRUE(checkpoint);
	EXPECT_EQ(next->parentSegmentId, fresh->segmentId);
	EXPECT_EQ(next->sourceCheckpointPath, storage.MakeRelativeToBuild(checkpoint->folder));
	EXPECT_EQ(next->startTimestep, fresh->endTimestep);
	EXPECT_GT(next->endTimestep, next->startTimestep);
}

// Builds from before checkpoints counted game ticks can have trained their segments at different tick skips.
TEST(StageQueueRunner, UncountedGameTicksUseEachSegmentsTickSkip) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	const int engine = 2;
	RegisterEngineQueueFixtures(root / "Models", engine);

	const auto runningStats = [&](const TrainingSegmentMetadata& segment) {
		return storage.LatestSegmentCheckpoint(segment.folderName).value().folder / "RUNNING_STATS.json";
	};
	const auto forgetGameTicks = [&](const TrainingSegmentMetadata& segment) {
		const fs::path path = runningStats(segment);
		nlohmann::json stats;
		std::ifstream(path) >> stats;
		EXPECT_EQ(stats.erase("total_game_ticks"), 1u);
		std::ofstream(path) << stats;
	};

	const auto gameTicks = [&](const TrainingSegmentMetadata& segment) {
		std::ifstream file(runningStats(segment));
		return nlohmann::json::parse(file).at("total_game_ticks").get<uint64_t>();
	};

	const auto continueFrom = [](const TrainingSegmentMetadata& segment) {
		StageSettings stage = MakeEngineQueueStage(segment.endTimestep + ENGINE_QUEUE_ITERATION);
		FlipBootstrapToContinueExisting(stage, segment.segmentId);
		return stage;
	};

	// Trains stage to its target at tickSkip and returns the segment it trained.
	const auto train = [&](StageSettings stage, int tickSkip) {
		stage.parameterOverrides = {{StageParameterOverrideKind::Hyperparameter, "Environment", "Tick Skip", std::to_string(tickSkip)}};

		std::string started;
		StageEvents events;
		events.onStageStarted = [&](int, const std::string&, const std::string& id) { started = id; };
		ForgeSettings queue = MakeEngineQueue({stage});
		const RunResult result = RunTraining(queue, root / "queue.json", events);
		EXPECT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

		return storage.LoadSegmentById(started);
	};

	const int firstTickSkip = 8, secondTickSkip = 4;
	const auto first = train(MakeEngineQueueStage(ENGINE_QUEUE_ITERATION), firstTickSkip);
	ASSERT_TRUE(first);
	forgetGameTicks(*first);

	// The changed tick skip starts a new segment from the first one's checkpoint.
	const auto second = train(continueFrom(*first), secondTickSkip);
	ASSERT_TRUE(second);
	ASSERT_EQ(second->parentSegmentId, first->segmentId);
	EXPECT_EQ(gameTicks(*second), first->endTimestep * firstTickSkip + (second->endTimestep - second->startTimestep) * secondTickSkip);

	// Continuing the second segment has to look past it, to the tick skip of its parent.
	forgetGameTicks(*second);
	const auto continued = train(continueFrom(*second), secondTickSkip);
	ASSERT_TRUE(continued);
	ASSERT_EQ(continued->segmentId, second->segmentId);
	EXPECT_EQ(
		gameTicks(*continued),
		first->endTimestep * firstTickSkip + (continued->endTimestep - continued->startTimestep) * secondTickSkip
	);

	// A stage told to branch from the first segment never continues it, so it reads the parent's setup on its own path.
	StageSettings branchStage = MakeEngineQueueStage(first->endTimestep + ENGINE_QUEUE_ITERATION);
	branchStage.branchName = "branch";
	branchStage.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	branchStage.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
	branchStage.bootstrap.sourceStage = first->stageName;
	branchStage.bootstrap.sourceVersionId = first->segmentId;
	const auto branch = train(branchStage, secondTickSkip);
	ASSERT_TRUE(branch);
	ASSERT_EQ(branch->parentSegmentId, first->segmentId);
	EXPECT_EQ(gameTicks(*branch), first->endTimestep * firstTickSkip + (branch->endTimestep - branch->startTimestep) * secondTickSkip);

	// Allowing the mismatch keeps the segment and overwrites the tick skip its setup recorded.
	StageSettings mismatched = continueFrom(*first);
	mismatched.allowSegmentSetupMismatch = true;
	const auto kept = train(mismatched, secondTickSkip);
	ASSERT_TRUE(kept);
	ASSERT_EQ(kept->segmentId, first->segmentId);
	EXPECT_EQ(gameTicks(*kept), first->endTimestep * firstTickSkip + (kept->endTimestep - first->endTimestep) * secondTickSkip);
}

TEST(StageQueueRunner, SkippingTheFirstRowBeforeItStartsKeepsItsStartingPoint) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	const fs::path settingsPath = root / "forge_settings.json";
	const BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(root / "Models", 2);

	const std::string chosenId = TrainNewSegment(storage, settingsPath);
	ASSERT_FALSE(chosenId.empty());

	StageSettings skipped = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2);
	skipped.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	skipped.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
	skipped.bootstrap.selectedExistingVersionId = chosenId;
	ForgeSettings settings = MakeEngineQueue({skipped, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2)});

	// Creating the agent comes after the run clears old signals and before its first row.
	const auto createAgent = [modelsRoot = root / "Models", skipRequested = std::make_shared<bool>(false)] {
		if (!std::exchange(*skipRequested, true))
			RequestSkipStage();

		auto agent = std::make_unique<Agent>();
		agent->agentName = ENGINE_QUEUE_AGENT;
		agent->trainingEngineVersion = 2;
		agent->modelPath = modelsRoot;
		agent->sharedHead.layerSizes = agent->policy.layerSizes = agent->critic.layerSizes = {16};
		return agent;
	};
	AgentRegistry::RegisterOrReplace(ENGINE_QUEUE_AGENT, createAgent);

	std::vector<int> skippedRows;
	StageEvents events;
	StageSettings recorded;
	events.onStageSkipped = [&](int index, const std::string&) {
		skippedRows.push_back(index);
		recorded = LoadForgeSettings(settingsPath).value.stages.at(0);
	};
	const RunResult result = RunTraining(settings, settingsPath, events);

	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_EQ(skippedRows, std::vector<int>{0});
	EXPECT_EQ(recorded.createdSegmentId, chosenId);
	EXPECT_EQ(recorded.targetTotalTimesteps, ENGINE_QUEUE_ITERATION) << "a relaunch must not train the chosen segment further";
	EXPECT_TRUE(ChildSegment(storage, chosenId)) << "the next row trains from the chosen segment, not from scratch";
}

TEST(StageQueueRunner, StaleCreatedSegmentIdDoesNotChangeTheBootstrapEngine)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);

	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	const fs::path settingsPath = root / "forge_settings.json";
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);

	RegisterEngineQueueFixtures(root / "Models", 2);
	const std::string legacySegmentId = TrainNewSegment(storage, settingsPath);
	ASSERT_FALSE(legacySegmentId.empty());
	ASSERT_TRUE(StripRecordedEngine(storage, legacySegmentId));

	RegisterEngineQueueFixtures(root / "Models", 3);
	const std::string v3SegmentId = TrainNewSegment(storage, settingsPath);
	ASSERT_FALSE(v3SegmentId.empty());

	// Stage 0 branches off the legacy segment while its createdSegmentId still names the v3 segment.
	// Stage 1 bootstraps from stage 0's new v2 segment, so both stages must train on v2.
	StageSettings first = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2);
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	first.bootstrap.selectedExistingVersionId = legacySegmentId;
	first.versionIncrement = VersionIncrement::Minor;
	first.createdSegmentId = v3SegmentId;
	ForgeSettings settings = MakeEngineQueue({ first, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 3) });

	ForgeSettings resolved = settings;
	EXPECT_EQ(ResolveTrainingSimulation(resolved), std::vector<RocketSim::EngineId>{ RocketSim::EngineId::V2 });
	ASSERT_TRUE(resolved.stages[1].agentSetupOverride);
	EXPECT_EQ(resolved.stages[1].agentSetupOverride->trainingEngineVersion, 2);

	testing::internal::CaptureStdout();
	const RunResult result = RunTraining(settings, settingsPath);
	const std::string log = testing::internal::GetCapturedStdout();

	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_NE(log.find("Training simulator: RocketSim v2"), std::string::npos);
	EXPECT_EQ(log.find("Training simulator: RocketSim v3"), std::string::npos);

	const std::optional<TrainingSegmentMetadata> firstSegment = ChildSegment(storage, legacySegmentId);
	ASSERT_TRUE(firstSegment);
	EXPECT_EQ(RecordedEngineVersion(storage, *firstSegment), 2);

	const std::optional<TrainingSegmentMetadata> secondSegment = ChildSegment(storage, firstSegment->segmentId);
	ASSERT_TRUE(secondSegment);
	EXPECT_EQ(RecordedEngineVersion(storage, *secondSegment), 2);
}

TEST(StageQueueRunner, UnavailableEngineFailsBeforeAnyWork)
{
	const RocketSim::Testing::ScopedEngineUnavailable unavailable(RocketSim::EngineId::V3, "test reason");

	const fs::path root = RocketForgeTests::TestTempDir();
	RegisterEngineQueueFixtures(root / "Models", 3);

	ForgeSettings settings = MakeEngineQueue({ MakeEngineQueueStage(ENGINE_QUEUE_ITERATION) });
	const RunResult result = RunTraining(settings, root / "forge_settings.json");

	EXPECT_EQ(result.status, RunStatus::Error);
	EXPECT_EQ(result.errorMessage, "test reason");
	EXPECT_EQ(result.unavailableEngine, std::optional<RocketSim::EngineId>(RocketSim::EngineId::V3));
	EXPECT_FALSE(fs::exists(root / "Models" / ENGINE_QUEUE_BUILD / "segments"));
}

TEST(StageQueueRunner, StopDuringPreparationEndsTheRunBeforeAnyStage)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	const fs::path modelsRoot = root / "Models";
	BuildStorage storage(modelsRoot, ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(modelsRoot, 2);

	// The engine precheck creates the agent before any stage, so a stop raised there arrives mid-preparation.
	const std::shared_ptr<bool> stopRaised = std::make_shared<bool>(false);
	AgentRegistry::RegisterOrReplace(ENGINE_QUEUE_AGENT, [modelsRoot, stopRaised] {
		if (!*stopRaised) {
			*stopRaised = true;
			RequestStop();
		}

		auto agent = std::make_unique<Agent>();
		agent->agentName = ENGINE_QUEUE_AGENT;
		agent->trainingEngineVersion = 2;
		agent->modelPath = modelsRoot;
		agent->sharedHead.layerSizes = { 16 };
		agent->policy.layerSizes = { 16 };
		agent->critic.layerSizes = { 16 };
		return agent;
	});

	ForgeSettings settings = MakeEngineQueue({ MakeEngineQueueStage(ENGINE_QUEUE_ITERATION) });
	const RunResult result = RunTraining(settings, root / "forge_settings.json");

	EXPECT_TRUE(*stopRaised);
	EXPECT_EQ(result.status, RunStatus::Stopped);
	EXPECT_TRUE(SegmentIds(storage).empty());
}

TEST(StageQueueRunner, UnavailablePredictionEngineFailsBeforeAnyWork)
{
	const RocketSim::Testing::ScopedEngineUnavailable unavailable(RocketSim::EngineId::V3, "test reason");

	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	RegisterEngineQueueFixtures(root / "Models", 2, 3);

	ForgeSettings settings = MakeEngineQueue({ MakeEngineQueueStage(ENGINE_QUEUE_ITERATION) });
	const RunResult result = RunTraining(settings, root / "forge_settings.json");

	EXPECT_EQ(result.status, RunStatus::Error);
	EXPECT_EQ(result.errorMessage, "test reason");
	EXPECT_EQ(result.unavailableEngine, std::optional<RocketSim::EngineId>(RocketSim::EngineId::V3));
	EXPECT_FALSE(fs::exists(root / "Models" / ENGINE_QUEUE_BUILD / "segments"));
}

TEST(StageQueueRunner, MissingSourceSegmentFailsTheEnginePrecheck)
{
	const fs::path root = RocketForgeTests::TestTempDir();
	RegisterEngineQueueFixtures(root / "Models", 2);

	StageSettings stage = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	stage.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	stage.bootstrap.selectedExistingVersionId = "v9.00";
	ForgeSettings settings = MakeEngineQueue({ stage });

	EXPECT_THROW(ResolveTrainingSimulation(settings), std::runtime_error);
}

namespace {
	const std::string OPPONENT_BUILD = "EngineQueueOpponent";

	/** Saves one checkpointed segment of the fixture agent in OPPONENT_BUILD, with `setupText` as its training_setup.json (none when empty). */
	StaticOpponentSelectionEntry MakeOpponentSegment(const fs::path& modelsRoot, const std::string& setupText) {
		BuildStorage storage(modelsRoot, OPPONENT_BUILD);
		storage.EnsureBuildExists();
		TrainingSegmentMetadata segment;
		segment.segmentId = "v1.00";
		segment.stageName = ENGINE_QUEUE_STAGE;
		segment.buildName = OPPONENT_BUILD;
		segment.folderName = storage.MakeSegmentFolderName(segment.segmentId, segment.stageName);
		storage.SaveSegment(segment);
		const fs::path checkpoint = storage.SegmentCheckpointsRoot(segment.folderName) / "100";
		fs::create_directories(checkpoint);
		std::ofstream(checkpoint / "POLICY.lt") << "policy";
		if (!setupText.empty())
			std::ofstream(storage.SegmentRoot(segment.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME) << setupText;

		StaticOpponentSelectionEntry entry;
		entry.sourceAgentName = ENGINE_QUEUE_AGENT;
		entry.sourceBuildName = OPPONENT_BUILD;
		entry.sourceStageName = ENGINE_QUEUE_STAGE;
		entry.sourceVersionId = segment.segmentId;
		return entry;
	}

	std::string SetupTextWithTrainingEngine(int engineVersion) {
		RocketForge::TrainingSetupSnapshot snapshot;
		snapshot.engineVersion = engineVersion;
		snapshot.agentSetup = RocketForge::CaptureAgentSetupSnapshot(*AgentRegistry::Create(ENGINE_QUEUE_AGENT));
		snapshot.agentSetup->trainingEngineVersion = engineVersion;
		snapshot.agentSetup->ballPredictionEngineVersion = 0;
		nlohmann::json saved;
		RocketForge::JsonSave(snapshot, saved);
		return saved.dump();
	}
}

TEST(StaticOpponentSource, LegacySegmentsRunOnV2AndBrokenSetupsThrow)
{
	using namespace RocketForgeTraining::StaticOpponentSelectionInternal;
	const fs::path root = RocketForgeTests::TestTempDir();
	RegisterEngineQueueFixtures(root / "Models", 3);

	const StaticOpponentSelectionEntry legacy = MakeOpponentSegment(root / "Models", "");
	const RocketForge::AgentSetupSnapshot setup = ResolveSourceVersion(legacy).entry.agentSetup.value();
	EXPECT_EQ(setup.trainingEngineVersion, 2);
	EXPECT_EQ(setup.ballPredictionEngineVersion, 2);

	// A stale setup captured at selection time must not stand in for the segment's own record.
	StaticOpponentSelectionEntry cached = legacy;
	cached.agentSetup = RocketForge::CaptureAgentSetupSnapshot(*AgentRegistry::Create(ENGINE_QUEUE_AGENT));
	EXPECT_EQ(ResolveSourceVersion(cached).entry.agentSetup->trainingEngineVersion, 2);

	const StaticOpponentSelectionEntry broken = MakeOpponentSegment(root / "Models", "broken");
	EXPECT_THROW(ResolveSourceVersion(broken), std::runtime_error);
}

TEST(StageQueueRunner, UnavailableStaticOpponentEngineFailsBeforeAnyWork)
{
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	RegisterEngineQueueFixtures(root / "Models", 2);
	const StaticOpponentSelectionEntry opponent = MakeOpponentSegment(root / "Models", SetupTextWithTrainingEngine(3));
	SaveStaticOpponentSelection(ENGINE_QUEUE_AGENT, ENGINE_QUEUE_BUILD, { opponent });

	StageSettings stage = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	stage.staticOpponentsEnabled = true;
	ForgeSettings settings = MakeEngineQueue({ stage });
	EXPECT_EQ(ResolveTrainingSimulation(settings), (std::vector<RocketSim::EngineId>{ RocketSim::EngineId::V2, RocketSim::EngineId::V3 }));

	const RocketSim::Testing::ScopedEngineUnavailable unavailable(RocketSim::EngineId::V3, "test reason");
	settings = MakeEngineQueue({ stage });
	const RunResult result = RunTraining(settings, root / "forge_settings.json");

	EXPECT_EQ(result.status, RunStatus::Error);
	EXPECT_EQ(result.unavailableEngine, std::optional<RocketSim::EngineId>(RocketSim::EngineId::V3));
	EXPECT_FALSE(fs::exists(root / "Models" / ENGINE_QUEUE_BUILD / "segments"));
}

TEST(StageQueueRunner, UnsetStaticOpponentsSettingFollowsTheStageWhenPickingEngines) {
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	RegisterEngineQueueFixtures(root / "Models", 2);
	RocketForge::StageRegistry::RegisterOrReplace(
		"EngineQueueStaticTest",
		[](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<StaticEngineQueueStage>(std::move(agent)); },
		{}
	);
	const StaticOpponentSelectionEntry opponent = MakeOpponentSegment(root / "Models", SetupTextWithTrainingEngine(3));
	SaveStaticOpponentSelection(ENGINE_QUEUE_AGENT, ENGINE_QUEUE_BUILD, {opponent});

	StageSettings stage = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	stage.stageName = "EngineQueueStaticTest";
	ForgeSettings followsStage = MakeEngineQueue({stage});
	EXPECT_EQ(
		ResolveTrainingSimulation(followsStage),
		(std::vector<RocketSim::EngineId>{RocketSim::EngineId::V2, RocketSim::EngineId::V3})
	);

	stage.staticOpponentsEnabled = false;
	ForgeSettings turnedOff = MakeEngineQueue({stage});
	EXPECT_EQ(ResolveTrainingSimulation(turnedOff), (std::vector<RocketSim::EngineId>{RocketSim::EngineId::V2}));
}

TEST(StageQueueRunner, PersistedGlobalsKeepRunOverridesOutOfTheSettingsFile)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	const fs::path settingsPath = root / "forge_settings.json";
	RegisterEngineQueueFixtures(root / "Models", 2);

	ForgeSettings saved = MakeEngineQueue({ MakeEngineQueueStage(ENGINE_QUEUE_ITERATION) });
	saved.globals.persistSegmentSnapshotsDuringTraining = false;
	ASSERT_TRUE(RocketForge::JsonSaveToFile(saved, settingsPath));

	ForgeSettings run = saved;
	run.globals.persistSegmentSnapshotsDuringTraining = true;
	RunPersistence persistence{ settingsPath, saved.globals };
	ASSERT_EQ(RunTraining(run, persistence).status, RunStatus::Completed);

	ForgeSettings reloaded;
	std::vector<RocketForge::JsonError> errors;
	ASSERT_TRUE(RocketForge::JsonLoadFromFile(settingsPath, reloaded, errors));
	EXPECT_FALSE(reloaded.globals.persistSegmentSnapshotsDuringTraining);
	ASSERT_EQ(reloaded.stages.size(), 1u);

	// The completion reset is runner bookkeeping and must still reach the file.
	EXPECT_TRUE(reloaded.stages[0].createdSegmentId.empty());
	EXPECT_FALSE(reloaded.stages[0].requestedSetup.has_value());
}

TEST(StageQueueRunner, RefusesASettingsFileThatChangedWhileItStarted) {
	const fs::path root = RocketForgeTests::TestTempDir();
	const fs::path settingsPath = root / "forge_settings.json";
	RegisterEngineQueueFixtures(root / "Models", 2);

	ForgeSettings run = MakeEngineQueue({MakeEngineQueueStage(ENGINE_QUEUE_ITERATION)});
	RunPersistence persistence{settingsPath};
	persistence.loadedFile = run;

	ForgeSettings changed = run;
	changed.stages[0].targetTotalTimesteps *= 2;
	ASSERT_TRUE(RocketForge::JsonSaveToFile(changed, settingsPath));

	const RunResult result = RunTraining(run, persistence);
	EXPECT_EQ(result.status, RunStatus::Error);
	EXPECT_NE(result.errorMessage.find("changed while the run was starting"), std::string::npos) << result.errorMessage;

	const ForgeSettingsLoadResult kept = LoadForgeSettings(settingsPath);
	ASSERT_TRUE(kept.ok);
	EXPECT_EQ(kept.value.stages[0].targetTotalTimesteps, changed.stages[0].targetTotalTimesteps);
}

TEST(StageQueueRunner, EmptySettingsPathNeverWritesTheSettingsFile)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	const fs::path settingsPath = root / "forge_settings.json";
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(root / "Models", 2);

	const ForgeSettings queue = MakeEngineQueue({ MakeEngineQueueStage(ENGINE_QUEUE_ITERATION), MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2) });
	ASSERT_TRUE(RocketForge::JsonSaveToFile(queue, settingsPath));

	const auto readBytes = [&] {
		std::ifstream in(settingsPath, std::ios::binary);
		return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
	};
	const std::string before = readBytes();
	const size_t segmentsBefore = SegmentIds(storage).size();

	ForgeSettings adHoc = MakeEngineQueue({ MakeEngineQueueStage(ENGINE_QUEUE_ITERATION) });
	ASSERT_EQ(RunTraining(adHoc, RunPersistence{}).status, RunStatus::Completed);

	EXPECT_EQ(readBytes(), before);
	EXPECT_EQ(SegmentIds(storage).size(), segmentsBefore + 1);
}

namespace {
	StageSettings ChainStartFromSource(const std::string& stageName, VersionIncrement increment, const std::string& sourceSegmentId)
	{
		StageSettings entry;
		entry.stageName = stageName;
		entry.targetTotalTimesteps = 1000;
		entry.startsNewChain = true;
		entry.versionIncrement = increment;
		entry.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
		entry.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
		entry.bootstrap.sourceStage = "main";
		entry.bootstrap.sourceVersionId = sourceSegmentId;
		return entry;
	}

	StageSettings MinorFollower(const std::string& stageName)
	{
		StageSettings entry;
		entry.stageName = stageName;
		entry.targetTotalTimesteps = 2000;
		entry.versionIncrement = VersionIncrement::Minor;
		return entry;
	}

	std::vector<std::string> PlannedSegmentIds(const std::vector<QueuePlanEntry>& plan)
	{
		std::vector<std::string> ids;
		for (const QueuePlanEntry& planEntry : plan)
			ids.push_back(planEntry.segmentId);
		return ids;
	}
}

TEST(PlanQueue, ConsecutiveMajorBumpsGetDistinctIds)
{
	ForgeSettings settings;
	StageSettings firstChain = FreshChainStart("arm-a", 1000);
	firstChain.versionIncrement = VersionIncrement::Major;
	StageSettings secondChain = FreshChainStart("arm-b", 1000);
	secondChain.versionIncrement = VersionIncrement::Major;
	settings.stages = { firstChain, MinorFollower("arm-a-late"), secondChain, MinorFollower("arm-b-late") };

	const fs::path root = TempStageQueueStorageRoot("plan_distinct_majors");
	BuildStorage storage(root, "V1");

	const std::vector<std::string> expected = { "v1.00", "v1.01", "v2.00", "v2.01" };
	ASSERT_EQ(PlannedSegmentIds(PlanQueue(settings, storage, NullInspector())), expected);

	fs::remove_all(root);
}

TEST(PlanQueue, MinorChainStartsFromOneSourceContinueTheNumbering)
{
	ForgeSettings settings;
	settings.stages = {
		ChainStartFromSource("arm-a", VersionIncrement::Minor, "v5.12"),
		MinorFollower("arm-a-late"),
		ChainStartFromSource("arm-b", VersionIncrement::Minor, "v5.12"),
		MinorFollower("arm-b-late"),
	};

	const fs::path root = TempStageQueueStorageRoot("plan_minor_chain_starts");
	BuildStorage storage(root, "V1");
	SaveSegmentForVersionTest(storage, "v5.12");

	SegmentInspector inspect = InspectorForSegments({ { "v5.12", "main", "", 5000 } });
	const std::vector<std::string> expected = { "v5.13", "v5.14", "v5.15", "v5.16" };
	ASSERT_EQ(PlannedSegmentIds(PlanQueue(settings, storage, inspect)), expected);

	fs::remove_all(root);
}

TEST(PlanQueue, NamesTheSegmentAnEntryNeedsAndTheBuildLacks) {
	StageSettings continued;
	continued.stageName = "main";
	continued.targetTotalTimesteps = 1000;
	continued.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	continued.bootstrap.selectedExistingVersionId = "v5.12";

	struct Case {
		std::string label;
		StageSettings start;
	};

	const std::vector<Case> cases = {
		{"continues a segment", continued},
		{"starts from a segment", ChainStartFromSource("arm", VersionIncrement::Minor, "v5.12")},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		ForgeSettings settings;
		settings.stages = {testCase.start, MinorFollower("late")};
		const BuildStorage storage(TempStageQueueStorageRoot("plan_missing_segment"), "V1");

		const std::vector<QueuePlanEntry> missing = PlanQueue(settings, storage, NullInspector());
		EXPECT_EQ(missing[0].missingSegmentId, "v5.12");
		EXPECT_TRUE(missing[1].missingSegmentId.empty());

		const std::vector<QueuePlanEntry> present = PlanQueue(settings, storage, InspectorFor("v5.12", 500));
		EXPECT_TRUE(present[0].missingSegmentId.empty());
	}
}

TEST(PlanQueue, NamesATrainedSegmentWhoseCheckpointsAreElsewhere) {
	StageSettings start = ChainStartFromSource("arm", VersionIncrement::Minor, "v5.12");
	ForgeSettings settings;
	settings.stages = {start, MinorFollower("late")};
	const BuildStorage storage(TempStageQueueStorageRoot("plan_missing_checkpoints"), "V1");

	for (const bool trained : {false, true}) {
		SCOPED_TRACE(trained);
		const auto inspect = [trained](const std::string&, const std::string&, const std::string& id) {
			CheckpointInfo info;
			info.segmentExists = id == "v5.12";
			info.trained = info.segmentExists && trained;
			return info;
		};

		const std::vector<QueuePlanEntry> plan = PlanQueue(settings, storage, inspect);
		EXPECT_EQ(plan[0].missingCheckpointsSegmentId, trained ? "v5.12" : "");
		EXPECT_TRUE(plan[0].missingSegmentId.empty());
		EXPECT_TRUE(plan[1].missingCheckpointsSegmentId.empty());
	}
}

TEST(PlanQueue, MajorBumpInABuildWithHistoryStartsAfterTheNewestMajor)
{
	ForgeSettings settings;
	StageSettings chain = FreshChainStart("arm-a", 1000);
	chain.versionIncrement = VersionIncrement::Major;
	settings.stages = { chain };

	const fs::path root = TempStageQueueStorageRoot("plan_major_with_history");
	BuildStorage storage(root, "V1");
	SaveSegmentForVersionTest(storage, "v5.12");

	const std::vector<std::string> expected = { "v6.00" };
	ASSERT_EQ(PlannedSegmentIds(PlanQueue(settings, storage, NullInspector())), expected);

	fs::remove_all(root);
}

namespace {
	/** A param test over the EngineQueue fixture: one arm per name and one chain stage per target, expanded. */
	ForgeSettings MakeEngineParamTest(const std::vector<std::string>& armNames, const std::vector<uint64_t>& targets, const ParamTestStart& start = {})
	{
		ParamTestSettings paramTest;
		paramTest.start = start;

		for (uint64_t target : targets) {
			ParamTestChainStage stage;
			stage.stageName = ENGINE_QUEUE_STAGE;
			stage.targetTotalTimesteps = target;
			paramTest.chain.push_back(stage);
		}

		for (const std::string& armName : armNames) {
			ParamTestArm arm;
			arm.name = armName;
			paramTest.arms.push_back(arm);
		}

		ForgeSettings settings = MakeEngineQueue({});
		settings.paramTest = paramTest;
		ExpandParamTest(settings);
		return settings;
	}

	/** A temp build of the EngineQueue fixture agent with its own settings file. */
	struct EngineParamTestBuild {
		fs::path root = RocketForgeTests::TestTempDir();
		fs::path settingsPath = root / "forge_settings.json";
		BuildStorage storage{ root / "Models", ENGINE_QUEUE_BUILD };

		EngineParamTestBuild() { RegisterEngineQueueFixtures(root / "Models", 2); }

		/** Saves settings as the build's settings file, then runs them with progress recorded into it. */
		RunResult Run(ForgeSettings& settings, const StageEvents& events = {}) const
		{
			RunResult result;
			std::string error;
			if (!RocketForge::JsonSaveToFile(settings, settingsPath, &error)) {
				result.status = RunStatus::Error;
				result.errorMessage = error;
				return result;
			}

			return RunTraining(settings, RunPersistence{ settingsPath }, events);
		}

		/** The settings file as the next run loads it; default settings (no param test) when it fails to load. */
		ForgeSettings Reload() const { return LoadForgeSettings(settingsPath).value; }

		std::string ParentOf(const std::string& segmentId) const
		{
			const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(segmentId);
			return segment ? segment->parentSegmentId : "<missing " + segmentId + ">";
		}
	};

	StageEvents OnStageStarted(size_t stageIndex, const std::function<void()>& action)
	{
		StageEvents events;
		events.onStageStarted = [stageIndex, action](int index, const std::string&, const std::string&) {
			if ((size_t)index == stageIndex)
				action();
		};
		return events;
	}

	std::optional<std::string> RecordedCriticOptimizer(const BuildStorage& storage, const std::string& segmentId)
	{
		const std::optional<TrainingSegmentMetadata> segment = storage.LoadSegmentById(segmentId);
		if (!segment)
			return std::nullopt;

		const std::optional<RocketForge::TrainingSetupSnapshot> snapshot = RocketForge::LoadTrainingSetupSnapshot(TrainingSetupPath(storage, *segment));
		if (!snapshot)
			return std::nullopt;

		for (const RocketForge::TrainingSetupParameter& parameter : snapshot->hyperparameters)
			if (parameter.group == "Training" && parameter.name == "Critic Optimizer")
				return parameter.value;
		return std::nullopt;
	}

	const std::vector<std::string> TWO_ARMS = { "arm-a", "arm-b" };
	const std::vector<uint64_t> TWO_TARGETS = { ENGINE_QUEUE_ITERATION, ENGINE_QUEUE_ITERATION * 2 };
}

TEST(ParamTestRun, FreshArmsTrainTheWholeChainOnTheirOwnBranches)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);
	const RunResult result = build.Run(settings);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	const std::set<std::string> expectedIds = { "v1.00", "v1.01", "v2.00", "v2.01" };
	EXPECT_EQ(SegmentIds(build.storage), expectedIds);

	struct Case {
		std::string segmentId;
		std::string armName;
		std::string parentSegmentId;
	};
	const Case cases[] = {
		{ "v1.00", "arm-a", "" },
		{ "v1.01", "arm-a", "v1.00" },
		{ "v2.00", "arm-b", "" },
		{ "v2.01", "arm-b", "v2.00" },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.segmentId);
		const std::optional<TrainingSegmentMetadata> segment = build.storage.LoadSegmentById(testCase.segmentId);
		ASSERT_TRUE(segment);

		ParamTestArm arm;
		arm.name = testCase.armName;
		EXPECT_EQ(segment->branchName, ParamTestBranchName(arm));
		EXPECT_EQ(segment->parentSegmentId, testCase.parentSegmentId);
		if (testCase.parentSegmentId.empty())
			EXPECT_EQ(segment->startTimestep, 0u);
	}

	nlohmann::json saved;
	std::ifstream(build.settingsPath) >> saved;
	EXPECT_FALSE(saved.contains("stages"));

	const ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	EXPECT_EQ(reloaded.paramTest->arms[0].segmentIds, (std::vector<std::string>{ "v1.00", "v1.01" }));
	EXPECT_EQ(reloaded.paramTest->arms[1].segmentIds, (std::vector<std::string>{ "v2.00", "v2.01" }));
}

TEST(ParamTestRun, CompletedParamTestRerunsAsANoOp)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);
	ASSERT_EQ(build.Run(settings).status, RunStatus::Completed);
	const std::set<std::string> afterFirstRun = SegmentIds(build.storage);

	ForgeSettings rerun = build.Reload();
	const RunResult result = build.Run(rerun);

	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_EQ(SegmentIds(build.storage), afterFirstRun);

	const ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	EXPECT_EQ(reloaded.paramTest->arms[1].segmentIds, (std::vector<std::string>{ "v2.00", "v2.01" }));
}

TEST(ParamTestBenchmarkSetup, RunWritesTheSetupWhenAPathIsGiven)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	const fs::path benchmarkPath = build.root / "benchmark_settings.json";
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);

	RunPersistence persistence;
	persistence.settingsPath = build.settingsPath;
	persistence.paramTestBenchmarkSetupPath = benchmarkPath;
	const RunResult result = RunTraining(settings, persistence);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_TRUE(result.benchmarkSetupWritten);
	EXPECT_TRUE(result.benchmarkSetupError.empty()) << result.benchmarkSetupError;

	const ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(benchmarkPath);
	ASSERT_TRUE(loaded.ok);
	ASSERT_EQ(loaded.value.selectedModels.size(), size_t(2));
	EXPECT_EQ(loaded.value.selectedModels[0].sourceLabel, "arm-a");
	EXPECT_EQ(loaded.value.selectedModels[0].versionId, "v1.01");
	EXPECT_EQ(loaded.value.selectedModels[1].sourceLabel, "arm-b");
	EXPECT_EQ(loaded.value.selectedModels[1].versionId, "v2.01");
}

TEST(ParamTestBenchmarkSetup, RunWritesNothingWithoutAPath)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);
	ASSERT_EQ(build.Run(settings).status, RunStatus::Completed);

	// Building the setup marks segments eligible, so an untouched flag shows it never ran.
	for (const TrainingSegmentMetadata& segment : build.storage.ListSegments())
		EXPECT_FALSE(segment.eligibleBenchmark) << segment.segmentId;
}

TEST(ParamTestBenchmarkSetup, RunStaysCompletedWhenTheSetupCannotBeWritten)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	const fs::path benchmarkPath = build.root / "benchmark_settings.json";
	std::ofstream(benchmarkPath) << "this is not json";
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);

	RunPersistence persistence;
	persistence.settingsPath = build.settingsPath;
	persistence.paramTestBenchmarkSetupPath = benchmarkPath;
	const RunResult result = RunTraining(settings, persistence);

	EXPECT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_FALSE(result.benchmarkSetupWritten);
	EXPECT_NE(result.benchmarkSetupError.find("could not read the existing"), std::string::npos) << result.benchmarkSetupError;
}

TEST(ParamTestBenchmarkSetup, RunLeavesTheSetupAloneWhenNoArmFinished)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	const fs::path benchmarkPath = build.root / "benchmark_settings.json";
	ForgeSettings settings = MakeEngineParamTest({ "arm-a" }, TWO_TARGETS);

	RunPersistence persistence;
	persistence.settingsPath = build.settingsPath;
	persistence.paramTestBenchmarkSetupPath = benchmarkPath;
	const RunResult result = RunTraining(settings, persistence, OnStageStarted(0, [] { RequestSkipStage(); }));

	EXPECT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_FALSE(result.benchmarkSetupWritten);
	EXPECT_NE(result.benchmarkSetupError.find("no finished arm"), std::string::npos) << result.benchmarkSetupError;
	EXPECT_FALSE(fs::exists(benchmarkPath));
}

TEST(ParamTestRun, AddedArmTrainsAlone)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);
	ASSERT_EQ(build.Run(settings).status, RunStatus::Completed);
	std::set<std::string> expectedIds = SegmentIds(build.storage);

	ForgeSettings extended = build.Reload();
	ASSERT_TRUE(extended.paramTest);
	ParamTestArm addedArm;
	addedArm.name = "arm-c";
	extended.paramTest->arms.push_back(addedArm);
	ExpandParamTest(extended);

	const RunResult result = build.Run(extended);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	expectedIds.insert({ "v3.00", "v3.01" });
	EXPECT_EQ(SegmentIds(build.storage), expectedIds);
}

TEST(ParamTestRun, ArmsFromASegmentStayInItsMajor)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ASSERT_EQ(TrainNewSegment(build.storage, build.root / "seed_settings.json"), "v1.00");

	ParamTestStart start;
	start.mode = ParamTestStart::Mode::Segment;
	start.sourceStage = ENGINE_QUEUE_STAGE;
	start.sourceSegmentId = "v1.00";
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, { ENGINE_QUEUE_ITERATION * 2, ENGINE_QUEUE_ITERATION * 3 }, start);

	const RunResult result = build.Run(settings);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	const std::set<std::string> expectedIds = { "v1.00", "v1.01", "v1.02", "v1.03", "v1.04" };
	EXPECT_EQ(SegmentIds(build.storage), expectedIds);
	EXPECT_EQ(build.ParentOf("v1.01"), "v1.00");
	EXPECT_EQ(build.ParentOf("v1.02"), "v1.01");
	EXPECT_EQ(build.ParentOf("v1.03"), "v1.00");
	EXPECT_EQ(build.ParentOf("v1.04"), "v1.03");
}

TEST(ParamTestRun, StopInTheSecondArmResumesWhereItStopped)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);
	ASSERT_EQ(build.Run(settings, OnStageStarted(2, [] { RequestStop(); })).status, RunStatus::Stopped);

	ForgeSettings resumed = build.Reload();
	ASSERT_TRUE(resumed.paramTest);
	const std::string stoppedSegmentId = resumed.paramTest->arms[1].segmentIds[0];
	EXPECT_EQ(stoppedSegmentId, "v2.00");

	const RunResult result = build.Run(resumed);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	const std::set<std::string> expectedIds = { "v1.00", "v1.01", "v2.00", "v2.01" };
	EXPECT_EQ(SegmentIds(build.storage), expectedIds);

	const ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	EXPECT_EQ(reloaded.paramTest->arms[1].segmentIds, (std::vector<std::string>{ stoppedSegmentId, "v2.01" }));
}

TEST(ParamTestRun, SkipAbandonsTheArmAndMovesToTheNext)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);

	StageEvents events = OnStageStarted(0, [] { RequestSkipStage(); });
	std::vector<std::pair<int, std::string>> skips;
	events.onStageSkipped = [&skips](int index, const std::string& message) { skips.emplace_back(index, message); };

	const RunResult result = build.Run(settings, events);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	const std::vector<std::pair<int, std::string>> expectedSkips = { { 0, "Arm 'arm-a' abandoned." } };
	EXPECT_EQ(skips, expectedSkips);

	ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	const ParamTestArm& abandoned = reloaded.paramTest->arms[0];
	EXPECT_TRUE(abandoned.skipped);
	EXPECT_EQ(abandoned.segmentIds, (std::vector<std::string>{ "v1.00", "" }));
	EXPECT_EQ(reloaded.paramTest->arms[1].segmentIds, (std::vector<std::string>{ "v2.00", "v2.01" }));

	const std::set<std::string> afterFirstRun = SegmentIds(build.storage);
	ASSERT_EQ(build.Run(reloaded).status, RunStatus::Completed);
	EXPECT_EQ(SegmentIds(build.storage), afterFirstRun);

	const ForgeSettings rerun = build.Reload();
	ASSERT_TRUE(rerun.paramTest);
	EXPECT_TRUE(rerun.paramTest->arms[0].skipped);
}

TEST(ParamTestRun, SkipBetweenStagesAbandonsTheArm)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);

	StageEvents events;
	events.onStageCompleted = [](int index) {
		if (index == 0)
			RequestSkipStage();
	};
	std::vector<std::pair<int, std::string>> skips;
	events.onStageSkipped = [&skips](int index, const std::string& message) { skips.emplace_back(index, message); };

	const RunResult result = build.Run(settings, events);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	const std::vector<std::pair<int, std::string>> expectedSkips = { { 1, "Arm 'arm-a' abandoned." } };
	EXPECT_EQ(skips, expectedSkips);

	const ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	EXPECT_TRUE(reloaded.paramTest->arms[0].skipped);
	EXPECT_EQ(reloaded.paramTest->arms[0].segmentIds, (std::vector<std::string>{ "v1.00", "" }));
	EXPECT_FALSE(reloaded.paramTest->arms[1].skipped);
	EXPECT_EQ(reloaded.paramTest->arms[1].segmentIds, (std::vector<std::string>{ "v2.00", "v2.01" }));
}

TEST(ParamTestRun, SkipAfterTheFinalStageReachedItsTargetKeepsTheArm)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest({ "arm-a" }, TWO_TARGETS);

	// One iteration reaches the final target, so the skip arrives once the arm is already complete.
	StageEvents events = OnStageStarted(1, [] { RequestSkipStage(); });
	std::vector<int> completed;
	events.onStageCompleted = [&completed](int index) { completed.push_back(index); };

	const RunResult result = build.Run(settings, events);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_EQ(completed, (std::vector<int>{ 0, 1 }));

	const ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	EXPECT_FALSE(reloaded.paramTest->arms[0].skipped);
	EXPECT_EQ(reloaded.paramTest->arms[0].segmentIds, (std::vector<std::string>{ "v1.00", "v1.01" }));
}

TEST(ParamTestRun, ResetOneArmTrainsItAgainWithNewIds)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);
	ASSERT_EQ(build.Run(settings).status, RunStatus::Completed);

	ForgeSettings reset = build.Reload();
	ASSERT_TRUE(ResetParamTestProgress(reset, "arm-a"));
	const RunResult result = build.Run(reset);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	const std::set<std::string> expectedIds = { "v1.00", "v1.01", "v2.00", "v2.01", "v3.00", "v3.01" };
	EXPECT_EQ(SegmentIds(build.storage), expectedIds);

	const ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	EXPECT_EQ(reloaded.paramTest->arms[0].segmentIds, (std::vector<std::string>{ "v3.00", "v3.01" }));
	EXPECT_EQ(reloaded.paramTest->arms[1].segmentIds, (std::vector<std::string>{ "v2.00", "v2.01" }));
}

TEST(ParamTestRun, EachArmSeesOnlyItsOwnLineage)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);
	ASSERT_EQ(build.Run(settings).status, RunStatus::Completed);

	const ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	const std::vector<std::string>& firstArmIds = reloaded.paramTest->arms[0].segmentIds;

	// The parent chain is what feeds a segment's opponent pool and skill benchmarks.
	std::vector<std::string> lineage;
	for (std::string id = LatestArmSegmentId(reloaded.paramTest->arms[1]); !id.empty(); id = build.ParentOf(id)) {
		ASSERT_LT(lineage.size(), 8u) << "parent chain does not end";
		lineage.push_back(id);
	}

	EXPECT_EQ(lineage, (std::vector<std::string>{ "v2.01", "v2.00" }));
	for (const std::string& id : lineage)
		EXPECT_EQ(std::find(firstArmIds.begin(), firstArmIds.end(), id), firstArmIds.end()) << id;
}

TEST(ParamTestRun, ExtendedChainTrainsOnlyTheNewStage)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings settings = MakeEngineParamTest(TWO_ARMS, TWO_TARGETS);
	ASSERT_EQ(build.Run(settings).status, RunStatus::Completed);
	const std::set<std::string> before = SegmentIds(build.storage);

	ForgeSettings extended = build.Reload();
	ASSERT_TRUE(extended.paramTest);
	ParamTestChainStage lastStage;
	lastStage.stageName = ENGINE_QUEUE_STAGE;
	lastStage.targetTotalTimesteps = ENGINE_QUEUE_ITERATION * 3;
	extended.paramTest->chain.push_back(lastStage);
	ExpandParamTest(extended);

	const RunResult result = build.Run(extended);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_EQ(SegmentIds(build.storage).size(), before.size() + 2);

	const ForgeSettings reloaded = build.Reload();
	ASSERT_TRUE(reloaded.paramTest);
	for (const ParamTestArm& arm : reloaded.paramTest->arms) {
		SCOPED_TRACE(arm.name);
		ASSERT_EQ(arm.segmentIds.size(), 3u);
		EXPECT_FALSE(before.count(arm.segmentIds[2]));
		EXPECT_EQ(build.ParentOf(arm.segmentIds[2]), arm.segmentIds[1]);
	}
}

TEST(ParamTestRun, OptimizerArmResumesWithoutASetupMismatch)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;

	// The first stage needs two iterations, so the resumed run continues the stopped segment and compares its saved setup.
	ForgeSettings settings = MakeEngineParamTest({ "muon" }, { ENGINE_QUEUE_ITERATION * 2, ENGINE_QUEUE_ITERATION * 3 });
	StageParameterOverride optimizer;
	optimizer.kind = StageParameterOverrideKind::Hyperparameter;
	optimizer.group = "Training";
	optimizer.name = "Optimizer Type";
	optimizer.value = "MUON";
	settings.paramTest->arms[0].parameterOverrides = { optimizer };
	ExpandParamTest(settings);

	ASSERT_EQ(build.Run(settings, OnStageStarted(0, [] { RequestStop(); })).status, RunStatus::Stopped);

	ForgeSettings resumed = build.Reload();
	const RunResult result = build.Run(resumed);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	const std::set<std::string> ids = SegmentIds(build.storage);
	EXPECT_EQ(ids.size(), 2u);
	for (const std::string& id : ids)
		EXPECT_EQ(RecordedCriticOptimizer(build.storage, id), std::optional<std::string>("MUON")) << id;
}

TEST(QueueReset, MatchesAQueueThatJustCompleted)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings queue = MakeEngineQueue({ MakeEngineQueueStage(ENGINE_QUEUE_ITERATION), MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 3) });
	ASSERT_EQ(build.Run(queue, OnStageStarted(1, [] { RequestStop(); })).status, RunStatus::Stopped);

	ForgeSettings halfRun = build.Reload();
	ASSERT_EQ(halfRun.stages.size(), 2u);
	ASSERT_FALSE(halfRun.stages[1].createdSegmentId.empty());

	ForgeSettings reset = halfRun;
	ResetQueueProgress(reset);

	ASSERT_EQ(build.Run(halfRun).status, RunStatus::Completed);
	ForgeSettings completed = build.Reload();

	// Only a completed queue lists what it trained, for remote sync.
	EXPECT_EQ(completed.finishedRunSegmentIds, std::vector<std::string>({"v1.00", "v1.01"}));
	completed.finishedRunSegmentIds.clear();

	nlohmann::json resetJson;
	nlohmann::json completedJson;
	RocketForge::JsonSave(reset, resetJson);
	RocketForge::JsonSave(completed, completedJson);
	EXPECT_EQ(resetJson, completedJson);
}

TEST(QueueReset, CompletedQueueKeepsTheBranchItWasGiven)
{
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	StageSettings first = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	first.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
	first.branchName = "experiment";
	ForgeSettings queue = MakeEngineQueue({ first, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2) });

	ASSERT_EQ(build.Run(queue).status, RunStatus::Completed);
	const ForgeSettings completed = build.Reload();

	ASSERT_EQ(completed.stages.size(), 2u);
	EXPECT_EQ(completed.stages[0].bootstrap.branchMode, BootstrapConfig::BranchMode::CreateNew);
	EXPECT_EQ(completed.stages[0].branchName, "experiment");
	for (const StageSettings& entry : completed.stages) {
		EXPECT_TRUE(entry.createdSegmentId.empty());
		EXPECT_FALSE(entry.requestedSetup.has_value());
	}
}

TEST(QueueReset, PutsBackWhatTheRunRewrote)
{
	StageSettings first;
	first.stageName = "stage-a";
	first.targetTotalTimesteps = 1000;
	first.branchName = "experiment";
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	first.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
	first.bootstrap.selectedExistingVersionId = "v1.00";
	first.versionIncrement = VersionIncrement::Major;

	StageSettings second;
	second.stageName = "stage-b";
	second.targetTotalTimesteps = 3000;
	second.versionIncrement = VersionIncrement::Minor;

	ForgeSettings settings;
	settings.stages = { first, second };

	for (StageSettings& entry : settings.stages)
		SaveRequestedSetup(entry);

	FlipBootstrapToContinueExisting(settings.stages[0], "v2.00");
	FlipBootstrapToContinueExisting(settings.stages[1], "v2.01");
	settings.stages[1].targetTotalTimesteps = 2500;
	for (StageSettings& entry : settings.stages)
		entry.branchName = "main";

	ResetQueueProgress(settings);

	const std::vector<StageSettings> requested = { first, second };
	for (size_t i = 0; i < requested.size(); ++i) {
		nlohmann::json resetJson;
		nlohmann::json requestedJson;
		RocketForge::JsonSave(settings.stages[i], resetJson);
		RocketForge::JsonSave(requested[i], requestedJson);
		EXPECT_EQ(resetJson, requestedJson) << i;
	}
}

TEST(QueueReset, EntriesRecordedWithoutARequestedSetupStartEveryChainFromScratch)
{
	StageSettings laterChainStart = FreshChainStart("arm-b", 2000);
	laterChainStart.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	laterChainStart.bootstrap.sourceStage = "warmup";
	laterChainStart.bootstrap.sourceVersionId = "v1.00";

	ForgeSettings settings;
	settings.stages = { FreshChainStart("arm-a", 1000), MinorFollower("arm-a-late"), laterChainStart };

	FlipBootstrapToContinueExisting(settings.stages[0], "v1.00");
	FlipBootstrapToContinueExisting(settings.stages[1], "v1.01");
	settings.stages[2].createdSegmentId = "v2.00";
	for (StageSettings& entry : settings.stages)
		entry.branchName = "arm";

	ResetQueueProgress(settings);

	for (size_t i = 0; i < settings.stages.size(); ++i) {
		SCOPED_TRACE(i);
		const StageSettings& entry = settings.stages[i];
		EXPECT_TRUE(entry.createdSegmentId.empty());
		EXPECT_EQ(entry.branchName, "main");

		if (IsChainStart(settings, i)) {
			EXPECT_EQ(entry.bootstrap.mode, BootstrapConfig::Mode::New);
			EXPECT_EQ(entry.bootstrap.branchMode, BootstrapConfig::BranchMode::ContinueExisting);
			EXPECT_TRUE(entry.bootstrap.selectedExistingVersionId.empty());
		}
	}
}

TEST(QueueReset, SavedSetupSurvivesUntilTheEntryStartsOver)
{
	StageSettings entry;
	entry.stageName = "stage-a";
	entry.targetTotalTimesteps = 1000;
	SaveRequestedSetup(entry);

	entry.targetTotalTimesteps = 2000;
	SaveRequestedSetup(entry);
	ASSERT_TRUE(entry.requestedSetup.has_value());
	EXPECT_EQ(entry.requestedSetup->targetTotalTimesteps, 2000u) << "an entry with no recorded segment saves its latest edits";

	entry.createdSegmentId = "v1.00";
	entry.targetTotalTimesteps = 1500;
	SaveRequestedSetup(entry);
	EXPECT_EQ(entry.requestedSetup->targetTotalTimesteps, 2000u) << "a recorded entry keeps the setup it ran with";
}

TEST(Runner, MetricsProjectFallsBackToTheAgentName) {
	ForgeSettings settings;
	settings.agentName = "agent";
	EXPECT_EQ(MetricsProjectName(settings), "agent");

	settings.globals.metricsProject = "shared";
	EXPECT_EQ(MetricsProjectName(settings), "shared");
}

TEST(Runner, RunNamesStartWithTheBranchOffMain) {
	TrainingSegmentMetadata segment;
	segment.segmentId = "v1.02";
	segment.stageName = "stage";
	EXPECT_EQ(MakeWandbRunName("V1", segment), "V1 - v1.02 - stage");

	segment.branchName = "fisher-on";
	EXPECT_EQ(MakeWandbRunName("V1", segment), "fisher-on - V1 - v1.02 - stage");
}

TEST(StageQueueRunner, NewRowWithATakenVersionLeavesThatSegmentAlone) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(root / "Models", static_cast<int>(RocketSim::EngineId::V2));

	const std::string existingId = TrainNewSegment(storage, root / "seed.json");
	ASSERT_EQ(existingId, "v1.00");

	StageSettings fresh = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2);
	fresh.bootstrap.mode = BootstrapConfig::Mode::New;
	fresh.versionOverride = RocketForge::SegmentVersionNumber{1, 0};
	fresh.versionNotes = "replacement";
	ForgeSettings settings = MakeEngineQueue({fresh});

	EXPECT_EQ(RunTraining(settings, root / "fresh.json").status, RunStatus::Error);

	const std::optional<TrainingSegmentMetadata> existing = storage.LoadSegmentById(existingId);
	ASSERT_TRUE(existing.has_value());
	EXPECT_EQ(existing->endTimestep, ENGINE_QUEUE_ITERATION);
	EXPECT_NE(existing->notes, "replacement");
}

TEST(StageQueueRunner, SegmentWithOnlyAnAutosaveResumesFromIt) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const fs::path root = RocketForgeTests::TestTempDir();
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(root / "Models", static_cast<int>(RocketSim::EngineId::V2));

	ForgeSettings seed = MakeEngineQueue({MakeEngineQueueStage(ENGINE_QUEUE_ITERATION), MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2)});
	const RunResult seeded = RunTraining(seed, root / "seed.json");
	ASSERT_EQ(seeded.status, RunStatus::Completed) << seeded.errorMessage;

	std::optional<TrainingSegmentMetadata> child = storage.LoadSegmentById("v1.01");
	ASSERT_TRUE(child.has_value());
	const std::optional<ResolvedCheckpoint> source = storage.LatestSegmentCheckpoint(child->folderName);
	ASSERT_TRUE(source.has_value());

	// A copy of the child as a crash leaves it: an autosave in temp_checkpoints and no durable save.
	const fs::path setup = TrainingSetupPath(storage, *child);
	child->segmentId = "v1.02";
	child->folderName = storage.MakeSegmentFolderName(child->segmentId, child->stageName);
	child->checkpoints.clear();
	child->endTimestep = 0;
	storage.SaveSegment(*child);
	fs::copy_file(setup, TrainingSetupPath(storage, *child));

	const fs::path autosave = storage.SegmentTempCheckpointsRoot(child->folderName) / std::to_string(source->timesteps);
	fs::create_directories(autosave.parent_path());
	fs::copy(source->folder, autosave, fs::copy_options::recursive);

	StageSettings row = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 3);
	row.createdSegmentId = child->segmentId;
	row.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	row.bootstrap.selectedExistingVersionId = child->segmentId;
	ForgeSettings settings = MakeEngineQueue({row});

	const std::vector<QueueCheckpoint> plan = ResolveQueueCheckpoints(settings, storage);
	ASSERT_EQ(plan.size(), 1u);
	EXPECT_EQ(plan[0].kind, ActionKind::Continue);
	EXPECT_EQ(plan[0].segmentId, child->segmentId);

	testing::internal::CaptureStdout();
	const RunResult resumed = RunTraining(settings, root / "resume.json");
	const std::string output = testing::internal::GetCapturedStdout();
	ASSERT_EQ(resumed.status, RunStatus::Completed) << resumed.errorMessage;
	EXPECT_NE(output.find("v1.02_" + std::string(ENGINE_QUEUE_STAGE)), std::string::npos) << output;
	EXPECT_EQ(output.find("v1.00_" + std::string(ENGINE_QUEUE_STAGE)), std::string::npos) << "resumed from the parent instead";
}

TEST(StageQueueRunner, EmptyCheckpointFolderNeverCompletesAStage) {
	const fs::path root = RocketForgeTests::TestTempDir();
	BuildStorage storage(root / "Models", ENGINE_QUEUE_BUILD);
	RegisterEngineQueueFixtures(root / "Models", static_cast<int>(RocketSim::EngineId::V2));

	TrainingSegmentMetadata saved;
	saved.segmentId = "v1.00";
	saved.stageName = ENGINE_QUEUE_STAGE;
	saved.folderName = storage.MakeSegmentFolderName(saved.segmentId, saved.stageName);
	storage.SaveSegment(saved);
	fs::create_directories(storage.SegmentCheckpointsRoot(saved.folderName) / std::to_string(ENGINE_QUEUE_ITERATION));

	StageSettings row = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	row.createdSegmentId = saved.segmentId;
	row.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	row.bootstrap.selectedExistingVersionId = saved.segmentId;

	const std::vector<QueueCheckpoint> plan = ResolveQueueCheckpoints(MakeEngineQueue({row}), storage);
	ASSERT_EQ(plan.size(), 1u);
	EXPECT_NE(plan[0].kind, ActionKind::Skip);
}

namespace {
	StageParameterOverride EnvironmentOverride(const std::string& name, const std::string& value) {
		StageParameterOverride override;
		override.kind = StageParameterOverrideKind::Hyperparameter;
		override.group = "Environment";
		override.name = name;
		override.value = value;
		return override;
	}

	/** Runs a two-row queue and stops it in the second row, so the first is finished and still recorded. */
	ForgeSettings RunUntilFirstRowFinished(const EngineParamTestBuild& build, const StageSettings& first) {
		ForgeSettings queue = MakeEngineQueue({first, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 3)});
		EXPECT_EQ(build.Run(queue, OnStageStarted(1, [] { RequestStop(); })).status, RunStatus::Stopped);
		return build.Reload();
	}
}

TEST(FinishedEntryChanges, ReportsOnlyOverridesEditedAfterTraining) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;

	StageSettings first = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	first.parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1"), EnvironmentOverride("Tick Skip", "8")};
	ForgeSettings queue = RunUntilFirstRowFinished(build, first);
	ASSERT_EQ(queue.stages.size(), 2u);
	const std::string finished = queue.stages[0].createdSegmentId;
	ASSERT_FALSE(finished.empty());

	const std::optional<TrainingSegmentMetadata> segment = build.storage.LoadSegmentById(finished);
	ASSERT_TRUE(segment);
	const auto recorded = RocketForge::LoadTrainingSetupSnapshot(TrainingSetupPath(build.storage, *segment));
	ASSERT_TRUE(recorded);
	EXPECT_EQ(recorded->parameterOverrides, first.parameterOverrides);
	EXPECT_TRUE(FindFinishedEntriesWithChangedOverrides(queue, build.storage).empty());

	std::reverse(queue.stages[0].parameterOverrides.begin(), queue.stages[0].parameterOverrides.end());
	EXPECT_TRUE(FindFinishedEntriesWithChangedOverrides(queue, build.storage).empty()) << "the order means nothing";

	queue.stages[0].parameterOverrides = {EnvironmentOverride("Tick Skip", "8"), EnvironmentOverride("Team Sizes", "1v1 x2")};
	const std::vector<FinishedEntryChange> changed = FindFinishedEntriesWithChangedOverrides(queue, build.storage);
	ASSERT_EQ(changed.size(), 1u);
	EXPECT_EQ(changed[0].stageIndex, 0u);
	EXPECT_EQ(changed[0].segmentId, finished);
	EXPECT_FALSE(changed[0].changes.empty());
}

TEST(FinishedEntryChanges, OverridesAreNotPartOfTheSetupHash) {
	RocketForge::TrainingSetupSnapshot plain;
	plain.stageName = "stage-a";
	RocketForge::TrainingSetupSnapshot overridden = plain;
	overridden.parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1")};
	EXPECT_EQ(BuildStorage::MakeSetupHash(plain), BuildStorage::MakeSetupHash(overridden));

	nlohmann::json json;
	RocketForge::JsonSave(plain, json);
	EXPECT_FALSE(json.contains("parameter_overrides"));
}

TEST(FinishedEntryChanges, ResetEntryTrainsAgainAsANewSegment) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings queue = RunUntilFirstRowFinished(build, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION));
	ASSERT_EQ(queue.stages.size(), 2u);
	const std::string finished = queue.stages[0].createdSegmentId;
	const std::string follower = queue.stages[1].createdSegmentId;

	queue.stages[0].parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1 x2")};
	ResetEntryProgress(queue, 0);
	EXPECT_TRUE(queue.stages[0].createdSegmentId.empty());
	EXPECT_FALSE(queue.stages[0].requestedSetup.has_value());

	std::vector<std::string> started;
	StageEvents events;
	events.onStageStarted = [&](int, const std::string&, const std::string& segmentId) { started.push_back(segmentId); };
	ASSERT_EQ(build.Run(queue, events).status, RunStatus::Completed);

	ASSERT_EQ(started.size(), 2u);
	EXPECT_NE(started[0], finished);
	EXPECT_NE(started[1], follower) << "a row built on the retrained one starts over too";
	EXPECT_TRUE(build.storage.LoadSegmentById(finished)) << "the finished segment stays in the build";
}

TEST(FinishedEntryChanges, SkippedRowWithEditedOverridesIsReported) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings queue = RunUntilFirstRowFinished(build, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION));
	ASSERT_EQ(queue.stages.size(), 2u);
	queue.stages[0].parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1 x2")};

	testing::internal::CaptureStderr();
	const RunResult result = build.Run(queue);
	const std::string output = testing::internal::GetCapturedStderr();
	EXPECT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_NE(output.find("the overrides of stage 1 changed after it finished"), std::string::npos) << output;
}

TEST(StageQueueRunner, LaterRowKeepsTheSegmentItsEditedSetupBranched) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings queue = RunUntilFirstRowFinished(build, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION));
	ASSERT_EQ(queue.stages.size(), 2u);
	const std::string first = queue.stages[0].createdSegmentId;
	const std::string partial = queue.stages[1].createdSegmentId;

	// Far enough that the branched segment is still unfinished after its first iteration.
	queue.stages[1].targetTotalTimesteps = ENGINE_QUEUE_ITERATION * 5;
	queue.stages[1].parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1 x2")};
	ASSERT_EQ(build.Run(queue, OnStageStarted(1, [] { RequestStop(); })).status, RunStatus::Stopped);
	ForgeSettings stopped = build.Reload();
	const std::string branched = stopped.stages[1].createdSegmentId;
	ASSERT_NE(branched, partial);

	const std::optional<TrainingSegmentMetadata> segment = build.storage.LoadSegmentById(branched);
	ASSERT_TRUE(segment);
	EXPECT_EQ(segment->parentSegmentId, partial);
	EXPECT_EQ(segment->rowParentSegmentId, first);

	const std::vector<QueueCheckpoint> plan = ResolveQueueCheckpoints(stopped, build.storage);
	ASSERT_EQ(plan.size(), 2u);
	EXPECT_EQ(plan[1].kind, ActionKind::Continue);
	EXPECT_EQ(plan[1].segmentId, branched);
}

TEST(StageQueueRunner, BranchedSegmentWithoutCheckpointsRetrainsFromTheRowsEarlierSegment) {
	ForgeSettings queue = MakeEngineQueue({MakeEngineQueueStage(ENGINE_QUEUE_ITERATION), MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 3)});
	queue.stages[0].createdSegmentId = "v1.00";
	queue.stages[1].createdSegmentId = "v1.02";

	const auto inspect = [](const std::string&, const std::string&, const std::string&) {
		CheckpointInfo info;
		info.segmentExists = true;
		info.parentSegmentId = "v1.01";
		info.rowParentSegmentId = "v1.00";
		return info;
	};

	const StageAction action = DecideAction(queue, 1, inspect);
	EXPECT_EQ(action.kind, ActionKind::StartNew);
	EXPECT_EQ(action.startNewReuseSegmentId, "v1.02");
	EXPECT_EQ(action.startNewSourceSegmentId, "v1.01");
}

namespace {
	/** Saves a segment's metadata without checkpoints. */
	void SaveBareSegment(BuildStorage& storage, const std::string& segmentId, const std::string& parentSegmentId) {
		TrainingSegmentMetadata segment;
		segment.segmentId = segmentId;
		segment.parentSegmentId = parentSegmentId;
		segment.stageName = ENGINE_QUEUE_STAGE;
		segment.folderName = storage.MakeSegmentFolderName(segmentId, segment.stageName);
		storage.SaveSegment(segment);
	}

	/** Records that the entry trained segmentId, as a run does. */
	void RecordTrained(StageSettings& entry, const std::string& segmentId) {
		SaveRequestedSetup(entry);
		FlipBootstrapToContinueExisting(entry, segmentId);
	}
}

TEST(RestartFinishedEntries, StartsWhereTheRowDidAndRestoresLaterRows) {
	BuildStorage storage(RocketForgeTests::TestTempDir() / "Models", ENGINE_QUEUE_BUILD);
	SaveBareSegment(storage, "v1.00", "");
	SaveBareSegment(storage, "v1.01", "v1.00");
	SaveBareSegment(storage, "v2.00", "v1.01");

	StageSettings first = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueLatest;
	first.versionIncrement = VersionIncrement::Minor;
	StageSettings second = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2);
	second.versionIncrement = VersionIncrement::Major;
	StageSettings neverRan = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 3);
	SaveRequestedSetup(neverRan);
	neverRan.targetTotalTimesteps = ENGINE_QUEUE_ITERATION * 4;

	ForgeSettings queue = MakeEngineQueue({first, second, neverRan});
	RecordTrained(queue.stages[0], "v1.01");
	RecordTrained(queue.stages[1], "v2.00");

	RestartFinishedEntries(queue, storage, {{0, "v1.01", {}}});

	EXPECT_TRUE(queue.stages[0].createdSegmentId.empty());
	EXPECT_EQ(queue.stages[0].bootstrap.mode, BootstrapConfig::Mode::ContinueExisting);
	EXPECT_EQ(queue.stages[0].bootstrap.selectedExistingVersionId, "v1.00") << "not v2.00, the latest segment now";
	EXPECT_TRUE(queue.stages[1].createdSegmentId.empty());
	EXPECT_EQ(queue.stages[1].versionIncrement, VersionIncrement::Major);
	EXPECT_EQ(queue.stages[2].targetTotalTimesteps, ENGINE_QUEUE_ITERATION * 4) << "a row that never ran keeps later edits";
}

TEST(RestartFinishedEntries, TakenVersionOverrideBecomesAMinorRevision) {
	BuildStorage storage(RocketForgeTests::TestTempDir() / "Models", ENGINE_QUEUE_BUILD);
	SaveBareSegment(storage, "v2.00", "");

	StageSettings row = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION);
	row.versionOverride = RocketForge::SegmentVersionNumber{2, 0};
	ForgeSettings queue = MakeEngineQueue({row});
	RecordTrained(queue.stages[0], "v2.00");

	RestartFinishedEntries(queue, storage, {{0, "v2.00", {}}});

	EXPECT_FALSE(queue.stages[0].versionOverride.has_value());
	EXPECT_EQ(queue.stages[0].versionIncrement, VersionIncrement::Minor);
}

TEST(StageQueueRunner, FinishedArmEditedAfterwardsIsNotReusedSilently) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;

	ForgeSettings settings = MakeEngineParamTest({"baseline"}, {ENGINE_QUEUE_ITERATION});
	ASSERT_EQ(build.Run(settings).status, RunStatus::Completed);
	ForgeSettings edited = build.Reload();
	ASSERT_TRUE(edited.paramTest);
	const std::string finished = edited.paramTest->arms[0].segmentIds.at(0);
	const std::optional<std::string> optimizer = RecordedCriticOptimizer(build.storage, finished);
	ASSERT_TRUE(optimizer);

	StageParameterOverride change;
	change.kind = StageParameterOverrideKind::Hyperparameter;
	change.group = "Training";
	change.name = "Optimizer Type";
	change.value = *optimizer == "MUON" ? "ADAM" : "MUON";
	edited.paramTest->arms[0].parameterOverrides = {change};
	ExpandParamTest(edited);

	bool started = false;
	const RunResult result = build.Run(edited, OnStageStarted(0, [&] { started = true; }));
	EXPECT_EQ(result.status, RunStatus::Error);
	EXPECT_NE(result.errorMessage.find("baseline"), std::string::npos) << result.errorMessage;
	EXPECT_FALSE(started);
	EXPECT_EQ(build.Reload().paramTest->arms[0].segmentIds.at(0), finished);
}

TEST(StageQueueRunner, TrainedSegmentWithoutItsCheckpointsIsNotRestarted) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	ForgeSettings queue = RunUntilFirstRowFinished(build, MakeEngineQueueStage(ENGINE_QUEUE_ITERATION));
	const std::string partial = queue.stages[1].createdSegmentId;
	const std::set<std::string> before = SegmentIds(build.storage);

	TrainingSegmentMetadata segment = build.storage.LoadSegmentById(partial).value();
	segment.lastTrainedAt = "20260101-010101";
	build.storage.SaveSegment(segment);
	fs::remove_all(build.storage.SegmentCheckpointsRoot(segment.folderName));
	fs::remove_all(build.storage.SegmentTempCheckpointsRoot(segment.folderName));

	const std::vector<std::string> errors = ValidateQueuePlan(queue);
	ASSERT_EQ(errors.size(), 1u);
	EXPECT_NE(errors[0].find(partial), std::string::npos) << errors[0];

	const RunResult result = build.Run(queue);
	EXPECT_EQ(result.status, RunStatus::Error);
	EXPECT_EQ(result.errorMessage, errors[0]);
	EXPECT_EQ(SegmentIds(build.storage), before);
	EXPECT_EQ(build.Reload().stages[1].createdSegmentId, partial) << "the row must resume once the checkpoints are pulled";
}

TEST(StageQueueRunner, ReplacedSetupIsSavedOnlyOnceTheModelLoads) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	const std::string trained = TrainNewSegment(build.storage, build.settingsPath);
	ASSERT_FALSE(trained.empty());

	const fs::path setupPath = TrainingSetupPath(build.storage, build.storage.LoadSegmentById(trained).value());
	const auto readSetup = [&setupPath] {
		nlohmann::json setup;
		std::ifstream(setupPath) >> setup;
		return setup;
	};
	const nlohmann::json original = readSetup();

	StageSettings row = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2);
	row.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	row.bootstrap.selectedExistingVersionId = trained;
	row.allowSegmentSetupMismatch = true;

	// The networks no longer fit the checkpoint.
	const fs::path models = build.root / "Models";
	AgentRegistry::RegisterOrReplace(ENGINE_QUEUE_AGENT, [models] {
		auto agent = std::make_unique<Agent>();
		agent->agentName = ENGINE_QUEUE_AGENT;
		agent->trainingEngineVersion = static_cast<int>(RocketSim::EngineId::V2);
		agent->modelPath = models;
		agent->sharedHead.layerSizes = {32};
		agent->policy.layerSizes = {32};
		agent->critic.layerSizes = {32};
		return agent;
	});

	ForgeSettings unfit = MakeEngineQueue({row});
	EXPECT_EQ(build.Run(unfit).status, RunStatus::Error);
	EXPECT_EQ(readSetup(), original);
	EXPECT_TRUE(build.Reload().stages[0].allowSegmentSetupMismatch);

	RegisterEngineQueueFixtures(models, static_cast<int>(RocketSim::EngineId::V2));
	row.parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1 x2")};
	ForgeSettings fitting = MakeEngineQueue({row});
	const RunResult result = build.Run(fitting);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
	EXPECT_NE(readSetup(), original);
	EXPECT_EQ(SegmentIds(build.storage), std::set<std::string>{trained});
}

TEST(StageQueueRunner, SavedAgentSetupReachesTheRowsThatFollow) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	const fs::path models = build.root / "Models";
	const int engine = static_cast<int>(RocketSim::EngineId::V2);
	const int followTrainingEngine = 0;
	const int savedDelay = 3;
	const int currentDelay = 0;

	RegisterEngineQueueFixtures(models, engine, followTrainingEngine, savedDelay);
	const std::string trained = TrainNewSegment(build.storage, build.settingsPath);
	const auto recordedDelay = [&](const std::string& segmentId) {
		const TrainingSegmentMetadata segment = build.storage.LoadSegmentById(segmentId).value();
		return RocketForge::LoadTrainingSetupSnapshot(TrainingSetupPath(build.storage, segment))->agentSetup->actionDelay;
	};
	ASSERT_EQ(recordedDelay(trained), savedDelay);
	RegisterEngineQueueFixtures(models, engine, followTrainingEngine, currentDelay);

	StageSettings first = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2);
	first.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
	first.bootstrap.selectedExistingVersionId = trained;
	first.preserveRestoredAgentSetup = true;
	first.agentSetupOverride =
		RocketForge::LoadTrainingSetupSnapshot(TrainingSetupPath(build.storage, build.storage.LoadSegmentById(trained).value()))
			->agentSetup;

	StageSettings second = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 3);
	second.preserveRestoredAgentSetup = true;
	second.agentSetupOverride = first.agentSetupOverride;

	ForgeSettings queue = MakeEngineQueue({first, second});
	const RunResult result = build.Run(queue);
	ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;

	const std::optional<TrainingSegmentMetadata> child = ChildSegment(build.storage, trained);
	ASSERT_TRUE(child);
	EXPECT_EQ(recordedDelay(child->segmentId), savedDelay);
}

TEST(StageQueueRunner, NewerFilesAreDeletedOnlyWhenAsked) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;

	for (const bool deleteNewer : {false, true}) {
		SCOPED_TRACE(deleteNewer);
		const EngineParamTestBuild build;
		const std::string trained = TrainNewSegment(build.storage, build.settingsPath);

		const fs::path newer = build.storage.SkillBenchmarksRoot() / "newer";
		fs::create_directories(newer);
		std::ofstream(
			newer / "STATS.json"
		) << nlohmann::json({{"source_version_id", trained}, {"timesteps", ENGINE_QUEUE_ITERATION * 50}}).dump();

		StageSettings row = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2);
		row.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
		row.bootstrap.selectedExistingVersionId = trained;
		row.versionIncrement = VersionIncrement::Minor;
		ForgeSettings queue = MakeEngineQueue({row});
		queue.globals.deleteUnusedPolicies = deleteNewer;

		testing::internal::CaptureStdout();
		const RunResult result = build.Run(queue);
		const std::string output = testing::internal::GetCapturedStdout();
		ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
		EXPECT_EQ(fs::exists(newer), !deleteNewer);
		EXPECT_NE(output.find(deleteNewer ? "Deleting 1 skill benchmark" : "Keeping 1 skill benchmark"), std::string::npos) << output;
	}
}

TEST(ParamTestRun, ArmWhoseSetupChangedPartwayStops) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;

	// Stops after the first iteration of a segment that needs several.
	ForgeSettings settings = MakeEngineParamTest({"baseline"}, {ENGINE_QUEUE_ITERATION * 4});
	ASSERT_EQ(build.Run(settings, OnStageStarted(0, [] { RequestStop(); })).status, RunStatus::Stopped);
	ForgeSettings edited = build.Reload();
	const std::set<std::string> before = SegmentIds(build.storage);
	ASSERT_EQ(before.size(), 1u);

	edited.paramTest->arms[0].parameterOverrides = {EnvironmentOverride("Team Sizes", "1v1 x2")};
	ExpandParamTest(edited);
	const RunResult result = build.Run(edited);

	EXPECT_EQ(result.status, RunStatus::Error);
	EXPECT_NE(result.errorMessage.find("baseline"), std::string::npos) << result.errorMessage;
	EXPECT_NE(result.errorMessage.find("Reset the arm"), std::string::npos) << result.errorMessage;
	EXPECT_EQ(SegmentIds(build.storage), before) << "the arm must not branch into a second segment";
}

TEST(StageQueueRunner, HeadsTheStageTurnsOnStayOffUntilTheUserConfirms) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;

	for (const bool confirmed : {false, true}) {
		SCOPED_TRACE(confirmed);
		const EngineParamTestBuild build;
		const std::string trained = TrainNewSegment(build.storage, build.settingsPath);
		ASSERT_FALSE(trained.empty());
		const fs::path setupPath = TrainingSetupPath(build.storage, build.storage.LoadSegmentById(trained).value());

		RocketForge::StageRegistry::RegisterOrReplace(
			ENGINE_QUEUE_STAGE,
			[](std::unique_ptr<Agent> agent) {
				auto stage = RocketForge::TrainingStage::Create<EngineQueueStage>(std::move(agent));
				stage->learnerConfig.critic.useHlGauss.emplace();
				return stage;
			},
			{}
		);

		StageSettings row = MakeEngineQueueStage(ENGINE_QUEUE_ITERATION * 2);
		row.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
		row.bootstrap.selectedExistingVersionId = trained;
		row.allowSegmentSetupMismatch = confirmed;
		row.setupChangesConfirmed = confirmed;
		ForgeSettings queue = MakeEngineQueue({row});

		const RunResult result = build.Run(queue);
		ASSERT_EQ(result.status, RunStatus::Completed) << result.errorMessage;
		EXPECT_EQ(SegmentIds(build.storage), std::set<std::string>{trained});

		const auto setup = RocketForge::LoadTrainingSetupSnapshot(setupPath);
		ASSERT_TRUE(setup);
		const bool savedOn = std::any_of(setup->hyperparameters.begin(), setup->hyperparameters.end(), [](const auto& parameter) {
			return parameter.name == "HL-Gauss" && parameter.value == "true";
		});
		EXPECT_EQ(savedOn, confirmed);
	}

	RegisterEngineQueueFixtures(fs::path(), static_cast<int>(RocketSim::EngineId::V2));
}

TEST(StageQueueRunner, OlderSegmentRecordsItsStageSetupWhenItContinues) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();
	const TorchThreadCountGuard threadCountGuard;
	const EngineParamTestBuild build;
	const std::string trained = TrainNewSegment(build.storage, build.settingsPath);
	ASSERT_FALSE(trained.empty());

	const fs::path setupPath = TrainingSetupPath(build.storage, build.storage.LoadSegmentById(trained).value());
	RocketForge::TrainingSetupSnapshot setup = RocketForge::LoadTrainingSetupSnapshot(setupPath).value();
	const RocketForge::StageSetupRecord recorded = setup.stageSetup;
	ASSERT_FALSE(recorded.empty());

	const auto continueTo = [&](uint64_t target) {
		StageSettings row = MakeEngineQueueStage(target);
		row.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
		row.bootstrap.selectedExistingVersionId = trained;
		ForgeSettings queue = MakeEngineQueue({row});
		return build.Run(queue).status;
	};

	setup.stageSetup.clear();
	ASSERT_TRUE(RocketForge::JsonSaveToFile(setup, setupPath));
	ASSERT_EQ(continueTo(ENGINE_QUEUE_ITERATION * 2), RunStatus::Completed);
	EXPECT_EQ(SegmentIds(build.storage), std::set<std::string>{trained}) << "a missing record must not split the segment";
	setup = RocketForge::LoadTrainingSetupSnapshot(setupPath).value();
	EXPECT_EQ(setup.stageSetup, recorded);

	setup.stageSetup.begin()->second["Changed"] = "since";
	ASSERT_TRUE(RocketForge::JsonSaveToFile(setup, setupPath));
	ASSERT_EQ(continueTo(ENGINE_QUEUE_ITERATION * 3), RunStatus::Completed);
	EXPECT_EQ(SegmentIds(build.storage).size(), 2u) << "a changed record starts a new segment";
}
