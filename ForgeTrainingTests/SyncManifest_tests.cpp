#include <gtest/gtest.h>

#include "TestSupport.h"

#include "ParamTesting/ParamTestExpansion.h"
#include "StageQueue/SyncManifest.h"
#include "StageQueue/StageQueueRunner.h"
#include "StaticOpponents/StaticOpponentSelectionInternal.h"
#include "Storage/BuildStorage.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace RocketForgeTraining;

namespace {
	const std::string MODELS_REL = "Bots/test-bot/TestAgent/Models";
	const std::string BUILD_REL = MODELS_REL + "/V1";
	const std::string NEXTO_MODELS_REL = "Bots/PublicBots/Nexto/Models";
	const std::string NEXTO_REL = NEXTO_MODELS_REL + "/Imported Models/RLBotPack";

	fs::path TempManifestStorageRoot(const std::string& name)
	{
		return RocketForgeTests::TestTempDir(name);
	}

	void SaveSegment(BuildStorage& storage, const std::string& segmentId, const std::string& stageName, const std::string& parentId)
	{
		TrainingSegmentMetadata segment = {};
		segment.segmentId = segmentId;
		segment.stageName = stageName;
		segment.parentSegmentId = parentId;
		segment.folderName = storage.MakeSegmentFolderName(segmentId, stageName);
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

	bool Contains(const std::vector<std::string>& values, const std::string& value)
	{
		return std::find(values.begin(), values.end(), value) != values.end();
	}

	SyncManifestContext TestContext()
	{
		SyncManifestContext context;
		context.modelsRel = MODELS_REL;
		context.settingsRel = "Bots/test-bot/TestAgent/forge_settings.json";
		context.staticOpponentGlobs = { NEXTO_REL };
		return context;
	}

	StageSettings ContinueStage(const std::string& stageName, const std::string& segmentId)
	{
		StageSettings st;
		st.stageName = stageName;
		st.targetTotalTimesteps = 1000;
		st.createdSegmentId = segmentId;
		st.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
		st.bootstrap.selectedExistingVersionId = segmentId;
		return st;
	}
}

TEST(SyncManifest, ListsFixedMetadataFiles)
{
	ForgeSettings s;
	s.stages = { ContinueStage("score", "v1.01") };

	fs::path root = TempManifestStorageRoot("metadata");
	BuildStorage storage(root, "V1");

	SyncManifest manifest = BuildSyncManifest(s, storage, NullInspector(), TestContext());

	ASSERT_TRUE(Contains(manifest.metadataPaths, "Bots/test-bot/TestAgent/forge_settings.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, MODELS_REL + "/builds.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, MODELS_REL + "/save_format.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, BUILD_REL + "/build.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, BUILD_REL + "/static_opponents.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, BUILD_REL + "/skill_references.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, BUILD_REL + "/rlbot_exports.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, BUILD_REL + "/recent_policy_versions/recent_policy_versions.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, BUILD_REL + "/skill_benchmarks/benchmarks.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, BUILD_REL + "/segments/*/segment.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, BUILD_REL + "/segments/*/training_setup.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, NEXTO_MODELS_REL + "/save_format.json"))
		<< "a static opponent's folder has its own marker";
	ASSERT_EQ(manifest.metadataPaths.size(), size_t(12));

	fs::remove_all(root);
}

TEST(SyncManifest, ContinuedSegment_IncludesSegmentAndLineagePools)
{
	ForgeSettings s;
	s.stages = { ContinueStage("score", "v1.01") };

	fs::path root = TempManifestStorageRoot("lineage");
	BuildStorage storage(root, "V1");
	SaveSegment(storage, "v1.00", "warmup", "");
	SaveSegment(storage, "v1.01", "score", "v1.00");
	SaveSegment(storage, "v1.02", "aerial", "v1.01");

	SyncManifest manifest = BuildSyncManifest(s, storage, InspectorFor("v1.01", 500), TestContext());

	// Only the continued segment syncs whole; its parent contributes pools only.
	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/segments/v1.01_*/**"));
	ASSERT_FALSE(Contains(manifest.folderGlobs, BUILD_REL + "/segments/v1.00_*/**"));
	ASSERT_FALSE(Contains(manifest.folderGlobs, BUILD_REL + "/segments/v1.02_*/**"));

	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/recent_policy_versions/v1.01_*/**"));
	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/recent_policy_versions/v1.00_*/**"));
	ASSERT_FALSE(Contains(manifest.folderGlobs, BUILD_REL + "/recent_policy_versions/v1.02_*/**"));

	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/skill_benchmarks/v1.01_*/**"));
	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/skill_benchmarks/v1.00_*/**"));
	ASSERT_FALSE(Contains(manifest.folderGlobs, BUILD_REL + "/skill_benchmarks/v1.02_*/**"));

	fs::remove_all(root);
}

TEST(SyncManifest, TempCheckpointGlobs_CoverQueueSegmentsOnly)
{
	ForgeSettings s;
	s.stages = { ContinueStage("score", "v1.01") };

	fs::path root = TempManifestStorageRoot("temp_checkpoints");
	BuildStorage storage(root, "V1");
	SaveSegment(storage, "v1.00", "warmup", "");
	SaveSegment(storage, "v1.01", "score", "v1.00");
	SaveSegment(storage, "v1.02", "aerial", "v1.01");

	SyncManifest manifest = BuildSyncManifest(s, storage, InspectorFor("v1.01", 500), TestContext());

	ASSERT_TRUE(Contains(manifest.tempCheckpointGlobs, BUILD_REL + "/segments/v1.01_*/temp_checkpoints/**"));
	ASSERT_FALSE(Contains(manifest.tempCheckpointGlobs, BUILD_REL + "/segments/v1.00_*/temp_checkpoints/**"));
	ASSERT_FALSE(Contains(manifest.tempCheckpointGlobs, BUILD_REL + "/segments/v1.02_*/temp_checkpoints/**"));
	ASSERT_EQ(manifest.tempCheckpointGlobs.size(), size_t(1));

	// The default folder set must keep excluding temp checkpoints.
	ASSERT_FALSE(Contains(manifest.folderGlobs, BUILD_REL + "/segments/v1.01_*/temp_checkpoints/**"));

	fs::remove_all(root);
}

TEST(SyncManifest, FinishedQueue_StillListsItsLastRunsSegments) {
	StageSettings stage;
	stage.stageName = "score";
	stage.targetTotalTimesteps = 1000;

	ForgeSettings s;
	s.stages = {stage};
	s.finishedRunSegmentIds = {"v1.04"};

	fs::path root = TempManifestStorageRoot("finished");
	BuildStorage storage(root, "V1");

	SyncManifest manifest = BuildSyncManifest(s, storage, NullInspector(), TestContext());

	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/segments/v1.04_*/**"));
	ASSERT_TRUE(Contains(manifest.tempCheckpointGlobs, BUILD_REL + "/segments/v1.04_*/temp_checkpoints/**"));

	// Asking for the version by number can't be planned again now that the segment exists.
	s.stages[0].versionOverride = RocketForge::SegmentVersionNumber{1, 4};
	SaveSegment(storage, "v1.04", "score", "");
	manifest = BuildSyncManifest(s, storage, NullInspector(), TestContext());
	ASSERT_FALSE(manifest.folderGlobs.empty());

	fs::remove_all(root);
}

TEST(SyncManifest, UnsavedAutosaves_ListOnlyTheNewestAheadOfTheLastCheckpoint) {
	ForgeSettings s;
	s.stages = {ContinueStage("score", "v1.01"), ContinueStage("aerial", "v1.02")};

	fs::path root = TempManifestStorageRoot("unsaved_autosaves");
	BuildStorage storage(root, "V1");
	SaveSegment(storage, "v1.01", "score", "");
	SaveSegment(storage, "v1.02", "aerial", "v1.01");

	const std::string ahead = storage.MakeSegmentFolderName("v1.01", "score");
	RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(ahead) / "100");
	RocketForgeTests::MakeCheckpointFolder(storage.SegmentTempCheckpointsRoot(ahead) / "150");
	RocketForgeTests::MakeCheckpointFolder(storage.SegmentTempCheckpointsRoot(ahead) / "200");

	const std::string saved = storage.MakeSegmentFolderName("v1.02", "aerial");
	RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(saved) / "300");
	RocketForgeTests::MakeCheckpointFolder(storage.SegmentTempCheckpointsRoot(saved) / "250");

	SyncManifest manifest = BuildSyncManifest(s, storage, NullInspector(), TestContext());

	const std::vector<std::string> expected = {BUILD_REL + "/segments/" + ahead + "/temp_checkpoints/200/**"};
	ASSERT_EQ(manifest.unsavedAutosaveGlobs, expected);

	const std::string expectedFilter = "+ /test-bot/TestAgent/Models/V1/segments/" + ahead + "/temp_checkpoints/200/**\n- **\n";
	ASSERT_EQ(FormatRcloneFilter(manifest, SyncManifestScope::UnsavedAutosaves), expectedFilter);

	fs::remove_all(root);
}

TEST(SyncManifest, SecondStageWithoutSegment_IncludesPredictedNewId)
{
	ForgeSettings s;
	StageSettings s1;
	s1.stageName = "aerial";
	s1.targetTotalTimesteps = 1000;
	s.stages = { ContinueStage("score", "v1.01"), s1 };

	fs::path root = TempManifestStorageRoot("predicted");
	BuildStorage storage(root, "V1");
	SaveSegment(storage, "v1.00", "warmup", "");
	SaveSegment(storage, "v1.01", "score", "v1.00");

	SyncManifest manifest = BuildSyncManifest(s, storage, InspectorFor("v1.01", 500), TestContext());

	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/segments/v1.02_*/**"));
	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/recent_policy_versions/v1.02_*/**"));

	fs::remove_all(root);
}

TEST(SyncManifest, CreatedSegmentMissingLocally_StillIncludedById)
{
	ForgeSettings s;
	s.stages = { ContinueStage("score", "v1.05") };

	fs::path root = TempManifestStorageRoot("missing");
	BuildStorage storage(root, "V1");

	SyncManifest manifest = BuildSyncManifest(s, storage, NullInspector(), TestContext());

	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/segments/v1.05_*/**"));
	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/recent_policy_versions/v1.05_*/**"));
	ASSERT_TRUE(Contains(manifest.folderGlobs, BUILD_REL + "/skill_benchmarks/v1.05_*/**"));

	fs::remove_all(root);
}

TEST(SyncManifest, StaticOpponents_AppearAsFolderGlobs)
{
	ForgeSettings s;
	s.stages = { ContinueStage("score", "v1.01") };

	fs::path root = TempManifestStorageRoot("static");
	BuildStorage storage(root, "V1");

	SyncManifest manifest = BuildSyncManifest(s, storage, NullInspector(), TestContext());

	ASSERT_TRUE(Contains(manifest.folderGlobs, NEXTO_REL + "/**"));

	fs::remove_all(root);
}

namespace {
	/** A queue whose one stage distills from the given teacher checkpoint. */
	ForgeSettings TransferQueue(const std::string& teacherCheckpoint) {
		ForgeSettings s;
		s.stages = {ContinueStage("score", "v1.01")};
		s.stages[0].transfer.emplace();
		s.stages[0].transfer->teacherAgent = "test-agent";
		s.stages[0].transfer->teacherCheckpoint = teacherCheckpoint;

		return s;
	}
}

TEST(SyncManifest, TransferTeacherSavedOnAnotherMachine_ListsItsCheckpointAndSetup) {
	const ForgeSettings s = TransferQueue("Z:\\elsewhere\\Bots\\test-bot\\TestAgent\\Models\\V0\\segments\\v0.01_score\\checkpoints\\100");

	fs::path root = TempManifestStorageRoot("teacher_segment");
	BuildStorage storage(root, "V1");

	SyncManifest manifest = BuildSyncManifest(s, storage, NullInspector(), TestContext());

	const std::string segment = MODELS_REL + "/V0/segments/v0.01_score";
	ASSERT_TRUE(Contains(manifest.folderGlobs, segment + "/checkpoints/100/**"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, segment + "/segment.json"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, segment + "/training_setup.json"));

	fs::remove_all(root);
}

TEST(SyncManifest, ImportedTransferTeacher_ListsItsFolderAndSaveFormat) {
	const ForgeSettings s = TransferQueue("Z:/elsewhere/Bots/PublicBots/Other/Models/Imported Models/Teacher");

	fs::path root = TempManifestStorageRoot("teacher_imported");
	BuildStorage storage(root, "V1");

	SyncManifest manifest = BuildSyncManifest(s, storage, NullInspector(), TestContext());

	ASSERT_TRUE(Contains(manifest.folderGlobs, "Bots/PublicBots/Other/Models/Imported Models/Teacher/**"));
	ASSERT_TRUE(Contains(manifest.metadataPaths, "Bots/PublicBots/Other/Models/save_format.json"));

	fs::remove_all(root);
}

TEST(SyncManifest, TransferTeacherOutsideBots_Fails) {
	const ForgeSettings s = TransferQueue("Z:/elsewhere/teacher");

	fs::path root = TempManifestStorageRoot("teacher_outside");
	BuildStorage storage(root, "V1");

	ASSERT_THROW(BuildSyncManifest(s, storage, NullInspector(), TestContext()), std::runtime_error);

	fs::remove_all(root);
}

namespace {
	/** A fresh-start param test over the chain [stage-a, stage-b] with one unrecorded arm per name. */
	ForgeSettings TwoStageParamTest(const std::vector<std::string>& armNames)
	{
		ParamTestSettings paramTest;
		for (const char* stageName : { "stage-a", "stage-b" }) {
			ParamTestChainStage stage;
			stage.stageName = stageName;
			stage.targetTotalTimesteps = 1000 * (paramTest.chain.size() + 1);
			paramTest.chain.push_back(stage);
		}

		for (const std::string& armName : armNames) {
			ParamTestArm arm;
			arm.name = armName;
			paramTest.arms.push_back(arm);
		}

		ForgeSettings settings;
		settings.paramTest = paramTest;
		return settings;
	}

	/** Reports each listed segment as existing with a checkpoint at the given timesteps. */
	SegmentInspector InspectorForAll(const std::vector<std::pair<std::string, uint64_t>>& segments)
	{
		return [=](const std::string&, const std::string&, const std::string& id) {
			CheckpointInfo info;
			for (const auto& [segmentId, timesteps] : segments) {
				if (segmentId != id)
					continue;

				info.segmentExists = true;
				info.hasCheckpoints = true;
				info.latestTimesteps = timesteps;
			}
			return info;
		};
	}

	bool ListsSegment(const SyncManifest& manifest, const std::string& segmentId)
	{
		return Contains(manifest.folderGlobs, BUILD_REL + "/segments/" + segmentId + "_*/**")
			&& Contains(manifest.tempCheckpointGlobs, BUILD_REL + "/segments/" + segmentId + "_*/temp_checkpoints/**");
	}
}

TEST(SyncManifest, ListsThePresetsOwnSettingsFile)
{
	ForgeSettings s;
	s.stages = { ContinueStage("score", "v1.01") };

	fs::path root = TempManifestStorageRoot("preset_settings");
	BuildStorage storage(root, "V1");

	SyncManifestContext context = TestContext();
	context.settingsRel = "Bots/test-bot/TestAgent/presets/p.json";

	SyncManifest manifest = BuildSyncManifest(s, storage, NullInspector(), context);

	ASSERT_TRUE(Contains(manifest.metadataPaths, "Bots/test-bot/TestAgent/presets/p.json"));
	ASSERT_FALSE(Contains(manifest.metadataPaths, "Bots/test-bot/TestAgent/forge_settings.json"));

	fs::remove_all(root);
}

TEST(SyncManifest, ListsEveryArmsSegments)
{
	ForgeSettings s = TwoStageParamTest({ "a", "b" });
	s.paramTest->arms[0].segmentIds = { "v1.00", "v1.01" };
	ExpandParamTest(s);

	fs::path root = TempManifestStorageRoot("param_test_arms");
	BuildStorage storage(root, "V1");
	SaveSegment(storage, "v1.00", "stage-a", "");
	SaveSegment(storage, "v1.01", "stage-b", "v1.00");

	SyncManifest manifest = BuildSyncManifest(s, storage, InspectorForAll({ { "v1.00", 1000 }, { "v1.01", 2000 } }), TestContext());

	for (const char* segmentId : { "v1.00", "v1.01", "v2.00", "v2.01" }) {
		SCOPED_TRACE(segmentId);
		ASSERT_TRUE(ListsSegment(manifest, segmentId));
	}

	fs::remove_all(root);
}

TEST(SyncManifest, ListsASkippedArmsRecordedSegments)
{
	ForgeSettings s = TwoStageParamTest({ "abandoned", "b" });
	s.paramTest->arms[0].segmentIds = { "v1.00", "" };
	s.paramTest->arms[0].skipped = true;
	ExpandParamTest(s);

	fs::path root = TempManifestStorageRoot("param_test_skipped");
	BuildStorage storage(root, "V1");
	SaveSegment(storage, "v1.00", "stage-a", "");

	SyncManifest manifest = BuildSyncManifest(s, storage, InspectorForAll({ { "v1.00", 500 } }), TestContext());

	ASSERT_TRUE(ListsSegment(manifest, "v1.00"));

	fs::remove_all(root);
}

TEST(SelectionSyncPaths, SkillReferencesShareStaticOpponentFolders)
{
	StaticOpponentSelectionEntry imported;
	imported.sourceAgentName = "example-agent";
	imported.sourceStageName = StaticOpponentSelectionInternal::IMPORTED_MODEL_STAGE_KEY;
	imported.sourceVersionId = "RLBotPack";

	StaticOpponentSelectionEntry referenceOnly = imported;
	referenceOnly.sourceVersionId = "Reference";

	const std::vector<std::string> staticPaths = StaticOpponentSelectionInternal::ListSelectionSyncPaths({ imported });
	const std::vector<std::string> combinedPaths =
		StaticOpponentSelectionInternal::ListSelectionSyncPaths({ imported, imported, referenceOnly });

	const std::string modelsRel = "Bots/ExampleBot/ExampleAgent/Models";
	ASSERT_EQ(staticPaths, std::vector<std::string>({ modelsRel + "/Imported Models/RLBotPack" }));
	ASSERT_EQ(combinedPaths, std::vector<std::string>({
		modelsRel + "/Imported Models/RLBotPack",
		modelsRel + "/Imported Models/Reference" }));
}

TEST(StaticOpponentSyncPath, ImportedEntry_UsesImportedModelsFolder)
{
	fs::path root = TempManifestStorageRoot("static_imported");
	BuildStorage storage(root, "V1");

	StaticOpponentSelectionEntry entry;
	entry.sourceAgentName = "nexto";
	entry.sourceStageName = StaticOpponentSelectionInternal::IMPORTED_MODEL_STAGE_KEY;
	entry.sourceVersionId = "RLBotPack";

	const std::string path = StaticOpponentSelectionInternal::MakeStaticOpponentSyncPath(entry, MODELS_REL, storage);
	ASSERT_EQ(path, MODELS_REL + "/Imported Models/RLBotPack");

	fs::remove_all(root);
}

TEST(StaticOpponentSyncPath, SegmentEntry_UsesOnDiskSegmentFolder)
{
	fs::path root = TempManifestStorageRoot("static_segment");
	BuildStorage storage(root, "Main 6M");
	SaveSegment(storage, "v1.04", "ground", "");

	StaticOpponentSelectionEntry entry;
	entry.sourceAgentName = "source-agent";
	entry.sourceBuildName = "Main 6M";
	entry.sourceStageName = "ground";
	entry.sourceVersionId = "v1.04";

	const std::string path = StaticOpponentSelectionInternal::MakeStaticOpponentSyncPath(entry, MODELS_REL, storage);
	ASSERT_EQ(path, MODELS_REL + "/Main_6M/segments/v1.04_ground");

	fs::remove_all(root);
}

TEST(StaticOpponentSyncPath, SegmentEntryMissingLocally_PredictsFolderName)
{
	fs::path root = TempManifestStorageRoot("static_segment_missing");
	BuildStorage storage(root, "V1");

	StaticOpponentSelectionEntry entry;
	entry.sourceAgentName = "source-agent";
	entry.sourceBuildName = "V1";
	entry.sourceStageName = "aerial-stage";
	entry.sourceVersionId = "v2.01";

	const std::string path = StaticOpponentSelectionInternal::MakeStaticOpponentSyncPath(entry, MODELS_REL, storage);
	ASSERT_EQ(path, MODELS_REL + "/V1/segments/" + storage.MakeSegmentFolderName("v2.01", "aerial-stage"));

	fs::remove_all(root);
}

TEST(StaticOpponentSyncPath, EmptyVersionId_ContributesNothing)
{
	fs::path root = TempManifestStorageRoot("static_empty_version");
	BuildStorage storage(root, "V1");

	StaticOpponentSelectionEntry entry;
	entry.sourceAgentName = "source-agent";
	entry.sourceStageName = "ground";

	ASSERT_TRUE(StaticOpponentSelectionInternal::MakeStaticOpponentSyncPath(entry, MODELS_REL, storage).empty());

	fs::remove_all(root);
}

TEST(StaticOpponentSyncPath, EscapesGlobMetacharactersInNames)
{
	fs::path root = TempManifestStorageRoot("escape");
	BuildStorage storage(root, "V1");

	StaticOpponentSelectionEntry entry;
	entry.sourceAgentName = "odd";
	entry.sourceStageName = StaticOpponentSelectionInternal::IMPORTED_MODEL_STAGE_KEY;
	entry.sourceVersionId = "Pack*";

	const std::string path = StaticOpponentSelectionInternal::MakeStaticOpponentSyncPath(entry, "Bots/Odd[1]/Models", storage);
	ASSERT_EQ(path, "Bots/Odd\\[1\\]/Models/Imported Models/Pack\\*");

	fs::remove_all(root);
}

TEST(StaticOpponentSyncPath, SegmentEntryWithoutStageMatchesAnyStageFolder)
{
	fs::path root = TempManifestStorageRoot("static_segment_no_stage");
	BuildStorage storage(root, "V1");

	StaticOpponentSelectionEntry entry;
	entry.sourceAgentName = "source-agent";
	entry.sourceBuildName = "V1";
	entry.sourceVersionId = "v2.01";

	const std::string path = StaticOpponentSelectionInternal::MakeStaticOpponentSyncPath(entry, MODELS_REL, storage);
	ASSERT_EQ(path, MODELS_REL + "/V1/segments/v2.01_*");

	fs::remove_all(root);
}

TEST(FormatRcloneFilter, FullMode_OrdersExcludesIncludesTerminator)
{
	SyncManifest manifest;
	manifest.metadataPaths = { "Bots/test-bot/TestAgent/forge_settings.json", BUILD_REL + "/segments/*/segment.json" };
	manifest.folderGlobs = { BUILD_REL + "/segments/v1.01_*/**", NEXTO_REL + "/**" };

	const std::string expected =
		"- temp_checkpoints/**\n"
		"- Temp Checkpoints/**\n"
		"+ /test-bot/TestAgent/forge_settings.json\n"
		"+ /test-bot/TestAgent/Models/V1/segments/*/segment.json\n"
		"+ /test-bot/TestAgent/Models/V1/segments/v1.01_*/**\n"
		"+ /PublicBots/Nexto/Models/Imported Models/RLBotPack/**\n"
		"- **\n";

	ASSERT_EQ(FormatRcloneFilter(manifest, SyncManifestScope::Full), expected);
}

TEST(FormatRcloneFilter, MetadataOnly_OmitsFolderRules)
{
	SyncManifest manifest;
	manifest.metadataPaths = { "Bots/test-bot/TestAgent/forge_settings.json" };
	manifest.folderGlobs = { BUILD_REL + "/segments/v1.01_*/**" };

	const std::string expected =
		"- temp_checkpoints/**\n"
		"- Temp Checkpoints/**\n"
		"+ /test-bot/TestAgent/forge_settings.json\n"
		"- **\n";

	ASSERT_EQ(FormatRcloneFilter(manifest, SyncManifestScope::MetadataOnly), expected);
}

TEST(FormatRcloneFilter, TempCheckpoints_ListsOnlyTempGlobs)
{
	SyncManifest manifest;
	manifest.metadataPaths = { "Bots/test-bot/TestAgent/forge_settings.json" };
	manifest.folderGlobs = { BUILD_REL + "/segments/v1.01_*/**" };
	manifest.tempCheckpointGlobs = { BUILD_REL + "/segments/v1.01_*/temp_checkpoints/**" };

	const std::string expected =
		"+ /test-bot/TestAgent/Models/V1/segments/v1.01_*/temp_checkpoints/**\n"
		"- **\n";

	ASSERT_EQ(FormatRcloneFilter(manifest, SyncManifestScope::TempCheckpoints), expected);
}

TEST(FormatRcloneFilter, PathOutsideBots_IsRootedAsIs)
{
	SyncManifest manifest;
	manifest.metadataPaths = { "Other/file.json" };

	const std::string expected =
		"- temp_checkpoints/**\n"
		"- Temp Checkpoints/**\n"
		"+ /Other/file.json\n"
		"- **\n";

	ASSERT_EQ(FormatRcloneFilter(manifest, SyncManifestScope::MetadataOnly), expected);
}

namespace {
	StageSettings NewMinorStage(const std::string& stageName)
	{
		StageSettings st;
		st.stageName = stageName;
		st.targetTotalTimesteps = 1000;
		st.bootstrap.mode = BootstrapConfig::Mode::New;
		st.versionIncrement = VersionIncrement::Minor;
		return st;
	}
}

TEST(MergeRecordedSegmentIds, AdoptsRemoteSegmentAndKeepsLocalEdits)
{
	ForgeSettings local;
	local.stages = { ContinueStage("stage-a", "v1.00"), NewMinorStage("stage-b") };
	local.stages[1].targetTotalTimesteps = 5000;
	local.stages[1].versionNotes = "local notes";

	ForgeSettings remote;
	remote.stages = { ContinueStage("stage-a", "v1.00"), ContinueStage("stage-b", "v1.01") };
	remote.stages[1].branchName = "side";

	ASSERT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 1);

	const StageSettings& merged = local.stages[1];
	ASSERT_EQ(merged.createdSegmentId, "v1.01");
	ASSERT_EQ(merged.bootstrap.mode, BootstrapConfig::Mode::ContinueExisting);
	ASSERT_EQ(merged.bootstrap.selectedExistingVersionId, "v1.01");
	ASSERT_EQ(merged.versionIncrement, VersionIncrement::None);
	ASSERT_EQ(merged.branchName, "side");
	ASSERT_EQ(merged.targetTotalTimesteps, 5000u);
	ASSERT_EQ(merged.versionNotes, "local notes");

	ASSERT_TRUE(merged.requestedSetup.has_value());
	EXPECT_EQ(merged.requestedSetup->bootstrap.mode, BootstrapConfig::Mode::New);
	EXPECT_EQ(merged.requestedSetup->versionIncrement, VersionIncrement::Minor);
	EXPECT_EQ(merged.requestedSetup->branchName, "main");
}

TEST(MergeRecordedSegmentIds, LeavesEntriesTheRemoteCannotVouchFor)
{
	struct Case {
		std::string label;
		StageSettings remoteStage;
	};

	const Case cases[] = {
		{ "different stage at that index", ContinueStage("stage-other", "v1.01") },
		{ "remote has no recorded id", NewMinorStage("stage-b") },
		{ "same id already recorded", ContinueStage("stage-b", "v1.00") },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		ForgeSettings local;
		local.stages = { ContinueStage("stage-b", "v1.00") };
		local.stages[0].versionNotes = "local notes";
		const StageSettings before = local.stages[0];

		ForgeSettings remote;
		remote.stages = { testCase.remoteStage };

		ASSERT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 0);
		ASSERT_EQ(local.stages[0].createdSegmentId, before.createdSegmentId);
		ASSERT_EQ(local.stages[0].versionNotes, before.versionNotes);
	}
}

TEST(MergeRecordedSegmentIds, AFinishedRemoteRunStartsItsEntriesOver) {
	ForgeSettings local;
	local.stages = {NewMinorStage("stage-a"), ContinueStage("stage-b", "v3.00")};
	SaveRequestedSetup(local.stages[0]);
	FlipBootstrapToContinueExisting(local.stages[0], "v1.01");

	ForgeSettings remote;
	remote.stages = {NewMinorStage("stage-a"), NewMinorStage("stage-b")};
	remote.finishedRunSegmentIds = {"v1.01", "v1.02"};

	// One entry reset, and the finished run listed.
	ASSERT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 2);
	EXPECT_TRUE(local.stages[0].createdSegmentId.empty());
	EXPECT_EQ(local.stages[0].bootstrap.mode, BootstrapConfig::Mode::New);
	EXPECT_EQ(local.stages[1].createdSegmentId, "v3.00");
	EXPECT_EQ(local.finishedRunSegmentIds, remote.finishedRunSegmentIds);

	EXPECT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 0);
}

TEST(MergeRecordedSegmentIds, AdoptsNothingFromAnotherBuild) {
	ForgeSettings local;
	local.stages = {NewMinorStage("stage-a")};

	ForgeSettings remote;
	remote.buildName = "Other";
	remote.stages = {ContinueStage("stage-a", "v1.01")};

	EXPECT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 0);
	EXPECT_TRUE(local.stages[0].createdSegmentId.empty());
}

TEST(MergeRecordedSegmentIds, ALocalResetSurvivesUntilTheRemoteRecordsMore) {
	ForgeSettings lastSynced;
	lastSynced.stages = {ContinueStage("stage-a", "v1.00")};

	ForgeSettings local;
	local.stages = {NewMinorStage("stage-a")};

	ForgeSettings remote = lastSynced;
	const RecordedProgressMerge unchanged = MergeRecordedSegmentIds(local, remote, &lastSynced);
	EXPECT_EQ(unchanged.updated, 0);
	EXPECT_TRUE(unchanged.unplacedSegmentIds.empty());
	EXPECT_TRUE(local.stages[0].createdSegmentId.empty());

	remote.stages[0] = ContinueStage("stage-a", "v1.01");
	const RecordedProgressMerge recorded = MergeRecordedSegmentIds(local, remote, &lastSynced);
	EXPECT_EQ(recorded.updated, 1);
	EXPECT_EQ(recorded.adoptedSegmentIds, std::vector<std::string>({"v1.01"}));
	EXPECT_EQ(local.stages[0].createdSegmentId, "v1.01");
}

TEST(MergeRecordedSegmentIds, KeepsASegmentRecordedHereSinceTheLastSync) {
	ForgeSettings lastSynced;
	lastSynced.stages = {NewMinorStage("stage-a")};

	ForgeSettings local;
	local.stages = {ContinueStage("stage-a", "v1.01")};

	ForgeSettings remote;
	remote.stages = {ContinueStage("stage-a", "v1.02")};

	const RecordedProgressMerge merge = MergeRecordedSegmentIds(local, remote, &lastSynced);
	EXPECT_EQ(merge.updated, 0);
	EXPECT_EQ(merge.unplacedSegmentIds, std::vector<std::string>({"v1.02"}));
	EXPECT_EQ(local.stages[0].createdSegmentId, "v1.01");
}

TEST(MergeRecordedSegmentIds, FollowsEntriesOfAReorderedQueue) {
	StageSettings shortRun = NewMinorStage("stage-a");
	StageSettings longRun = NewMinorStage("stage-a");
	longRun.targetTotalTimesteps = 9000;

	ForgeSettings local;
	local.stages = {longRun, shortRun};

	ForgeSettings remote;
	remote.stages = {shortRun, longRun};
	SaveRequestedSetup(remote.stages[0]);
	FlipBootstrapToContinueExisting(remote.stages[0], "v1.01");

	EXPECT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 1);
	EXPECT_TRUE(local.stages[0].createdSegmentId.empty());
	EXPECT_EQ(local.stages[1].createdSegmentId, "v1.01");
}

TEST(MergeRecordedSegmentIds, TakesASkippedStagesTargetUnlessItWasEditedHere) {
	struct Case {
		uint64_t localTarget;
		uint64_t expectedTarget;
	};

	const Case cases[] = {{1000, 400}, {5000, 5000}};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.localTarget);

		ForgeSettings local;
		local.stages = {NewMinorStage("stage-a")};
		local.stages[0].targetTotalTimesteps = testCase.localTarget;

		ForgeSettings remote;
		remote.stages = {NewMinorStage("stage-a")};
		SaveRequestedSetup(remote.stages[0]);
		FlipBootstrapToContinueExisting(remote.stages[0], "v1.01");
		remote.stages[0].targetTotalTimesteps = 400;

		MergeRecordedSegmentIds(local, remote, nullptr);
		EXPECT_EQ(local.stages[0].createdSegmentId, "v1.01");
		EXPECT_EQ(local.stages[0].targetTotalTimesteps, testCase.expectedTarget);
	}
}

TEST(MergeRecordedSegmentIds, ANewerFinishedRunReplacesTheListTheLastSyncLeft) {
	ForgeSettings lastSynced;
	lastSynced.stages = {NewMinorStage("stage-a")};
	lastSynced.finishedRunSegmentIds = {"v1.00"};

	ForgeSettings remote = lastSynced;
	remote.finishedRunSegmentIds = {"v1.01"};

	ForgeSettings local = lastSynced;
	MergeRecordedSegmentIds(local, remote, &lastSynced);
	EXPECT_EQ(local.finishedRunSegmentIds, std::vector<std::string>({"v1.01"}));

	// A run that finished here since still has its own segments to upload.
	local.finishedRunSegmentIds = {"v2.00"};
	MergeRecordedSegmentIds(local, remote, &lastSynced);
	EXPECT_EQ(local.finishedRunSegmentIds, std::vector<std::string>({"v2.00", "v1.01"}));
}

TEST(MergeRecordedSegmentIds, AnArmResetHereStaysReset) {
	ForgeSettings lastSynced = TwoStageParamTest({"a"});
	lastSynced.paramTest->arms[0].segmentIds = {"v1.00", ""};
	lastSynced.paramTest->arms[0].skipped = true;

	ForgeSettings local = TwoStageParamTest({"a"});
	ExpandParamTest(local);

	EXPECT_EQ(MergeRecordedSegmentIds(local, lastSynced, &lastSynced).updated, 0);
	EXPECT_FALSE(local.paramTest->arms[0].skipped);
	EXPECT_FALSE(local.stages.empty());
}

TEST(MergeRecordedSegmentIds, IgnoresRemoteStagesBeyondTheLocalQueue)
{
	ForgeSettings local;
	local.stages = { ContinueStage("stage-a", "v1.00") };

	ForgeSettings remote;
	remote.stages = { ContinueStage("stage-a", "v1.00"), ContinueStage("stage-b", "v1.01") };

	ASSERT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 0);
	ASSERT_EQ(local.stages.size(), 1u);
}

namespace {
	const ParamTestArm& ArmNamed(const ForgeSettings& settings, const std::string& name)
	{
		const std::vector<ParamTestArm>& arms = settings.paramTest->arms;
		return *std::find_if(arms.begin(), arms.end(), [&](const ParamTestArm& arm) { return arm.name == name; });
	}

	const std::vector<std::string> NO_PROGRESS = { "", "" };
}

TEST(MergeRecordedSegmentIds, AdoptsArmProgressByName)
{
	ForgeSettings local = TwoStageParamTest({ "b", "a", "new" });
	ExpandParamTest(local);

	ForgeSettings remote = TwoStageParamTest({ "a", "b", "gone" });
	remote.paramTest->arms[0].segmentIds = { "v1.00", "v1.01" };
	remote.paramTest->arms[1].segmentIds = { "v2.00", "" };
	remote.paramTest->arms[2].segmentIds = { "v3.00", "" };

	ASSERT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 3);

	ASSERT_EQ(ArmNamed(local, "a").segmentIds, std::vector<std::string>({ "v1.00", "v1.01" }));
	ASSERT_EQ(ArmNamed(local, "b").segmentIds, std::vector<std::string>({ "v2.00", "" }));
	ASSERT_EQ(ArmNamed(local, "new").segmentIds, NO_PROGRESS);

	// The queue is rebuilt from the arms, so local arm "a" (second in file order) now continues its adopted segments.
	ASSERT_EQ(local.stages.size(), 6u);
	ASSERT_EQ(local.stages[2].createdSegmentId, "v1.00");
	ASSERT_EQ(local.stages[3].createdSegmentId, "v1.01");
	ASSERT_EQ(local.stages[3].bootstrap.mode, BootstrapConfig::Mode::ContinueExisting);
}

TEST(MergeRecordedSegmentIds, IgnoresASlotWhoseChainStageChanged)
{
	ForgeSettings local = TwoStageParamTest({ "a" });
	local.paramTest->chain[1].stageName = "stage-renamed";
	ExpandParamTest(local);

	ForgeSettings remote = TwoStageParamTest({ "a" });
	remote.paramTest->arms[0].segmentIds = { "v1.00", "v1.01" };

	ASSERT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 1);
	ASSERT_EQ(ArmNamed(local, "a").segmentIds, std::vector<std::string>({ "v1.00", "" }));
}

TEST(MergeRecordedSegmentIds, AdoptsTheSkippedFlag)
{
	ForgeSettings local = TwoStageParamTest({ "a", "b" });
	local.paramTest->arms[1].skipped = true;
	ExpandParamTest(local);

	ForgeSettings remote = TwoStageParamTest({ "a", "b" });
	remote.paramTest->arms[0].segmentIds = { "v1.00", "" };
	remote.paramTest->arms[0].skipped = true;

	// One slot and one flag; the remote never clears a local skip.
	ASSERT_EQ(MergeRecordedSegmentIds(local, remote, nullptr).updated, 2);
	ASSERT_TRUE(ArmNamed(local, "a").skipped);
	ASSERT_TRUE(ArmNamed(local, "b").skipped);
	ASSERT_TRUE(local.stages.empty());
}

TEST(MergeRecordedSegmentIds, QueueAndParamTestDoNotMix)
{
	ForgeSettings paramTest = TwoStageParamTest({ "a" });
	paramTest.paramTest->arms[0].segmentIds = { "v1.00", "" };
	ExpandParamTest(paramTest);

	ForgeSettings queue;
	queue.stages = { ContinueStage("stage-a", "v1.05") };

	ForgeSettings localQueue = queue;
	ASSERT_EQ(MergeRecordedSegmentIds(localQueue, paramTest, nullptr).updated, 0);
	ASSERT_EQ(localQueue.stages[0].createdSegmentId, "v1.05");

	ForgeSettings localParamTest = paramTest;
	ASSERT_EQ(MergeRecordedSegmentIds(localParamTest, queue, nullptr).updated, 0);
	ASSERT_EQ(ArmNamed(localParamTest, "a").segmentIds, std::vector<std::string>({ "v1.00", "" }));
	ASSERT_EQ(localParamTest.stages[0].createdSegmentId, "v1.00");
}
