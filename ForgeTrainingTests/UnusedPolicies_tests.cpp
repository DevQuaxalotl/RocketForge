#include <gtest/gtest.h>

#include "TestSupport.h"

#include "ForgeTraining.h"
#include "Settings/ForgePresets.h"
#include "StageQueue/UnusedPolicies.h"
#include "StageRegistry.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingStage.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeLearner/Versions/PolicyCompatibility.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace RocketForgeTraining;

namespace {
	const std::string UNUSED_AGENT = "unused-policies-test-agent";
	const std::string UNUSED_BUILD = "Main";
	const std::string UNUSED_STAGE = "unused-policies-test-stage";
	constexpr int TRAINED_TICK_SKIP = 8;

	class UnusedPoliciesStage : public RocketForge::TrainingStage {
	public:
		explicit UnusedPoliciesStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) { stageName = UNUSED_STAGE; }
	};

	/** v1.00, trained to 100, and v1.01, trained from it to 200, with files from before and after step 100. */
	struct TrainedBuild {
		fs::path models = RocketForgeTests::TestTempDir() / "Agent" / "Models";
		BuildStorage storage{models, UNUSED_BUILD};

		TrainedBuild() {
			AgentRegistry::RegisterOrReplace(UNUSED_AGENT, [folder = models] {
				auto agent = std::make_unique<Agent>();
				agent->agentName = UNUSED_AGENT;
				agent->modelPath = folder;
				agent->tickSkip = TRAINED_TICK_SKIP;
				return agent;
			});
			RocketForge::StageRegistry::RegisterOrReplace(
				UNUSED_STAGE,
				[](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<UnusedPoliciesStage>(std::move(agent)); },
				{}
			);
			fs::create_directories(GetPresetsFolder(UNUSED_AGENT));
			storage.EnsureBuildExists();

			AddSegment("v1.00", "", 100, "20260101-000000");
			AddSegment("v1.01", "v1.00", 200, "20260102-000000");

			AddPolicy(storage.SkillBenchmarksRoot(), "kept-benchmark", "v1.00", 50);
			AddPolicy(storage.SkillBenchmarksRoot(), "newer-benchmark", "v1.00", 150);
			AddPolicy(storage.SkillBenchmarksRoot(), "child-benchmark", "v1.01", 180);
			AddPolicy(storage.RecentPolicyVersionsRoot(), "kept-opponent", "v1.00", 100);
			AddPolicy(storage.RecentPolicyVersionsRoot(), "child-opponent", "v1.01", 200);
		}

		void AddSegment(const std::string& id, const std::string& parent, uint64_t timesteps, const std::string& trainedAt) const {
			TrainingSegmentMetadata segment;
			segment.segmentId = id;
			segment.parentSegmentId = parent;
			segment.stageName = UNUSED_STAGE;
			segment.folderName = storage.MakeSegmentFolderName(id, segment.stageName);
			segment.lastTrainedAt = trainedAt;
			segment.endTimestep = timesteps;
			RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / std::to_string(timesteps));
			storage.SaveSegment(segment);

			const std::unique_ptr<RocketForge::TrainingStage> stage =
				CreateTrainingStage(UNUSED_AGENT, UNUSED_STAGE, GlobalSettings(), StageSettings());
			EXPECT_TRUE(RocketForge::JsonSaveToFile(
				RocketForge::MakeTrainingSetupSnapshot(stage.get(), id),
				storage.SegmentRoot(segment.folderName) / RocketForge::TrainingSetupSnapshot::FILE_NAME
			));
		}

		static void AddPolicy(const fs::path& root, const std::string& name, const std::string& source, uint64_t timesteps) {
			fs::create_directories(root / name);
			std::ofstream(root / name / "STATS.json")
				<< nlohmann::json({{"source_version_id", source},
								   {"timesteps", timesteps},
								   {RocketForge::POLICY_COMPATIBILITY_JSON_KEY, {{"tick_skip", TRAINED_TICK_SKIP}}}}
				   ).dump();
		}

		std::set<std::string> PolicyNames() const {
			std::set<std::string> names;
			for (const fs::path& root : {storage.SkillBenchmarksRoot(), storage.RecentPolicyVersionsRoot()})
				for (const fs::directory_entry& entry : fs::directory_iterator(root))
					if (entry.is_directory())
						names.insert(entry.path().filename().string());

			return names;
		}
	};

	/** A queue whose one row goes on from segmentId, in a new minor revision when branch is set. */
	ForgeSettings QueueFrom(const std::string& segmentId, bool branch) {
		StageSettings row;
		row.stageName = UNUSED_STAGE;
		row.targetTotalTimesteps = 1000;
		row.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
		row.bootstrap.selectedExistingVersionId = segmentId;
		row.versionIncrement = branch ? VersionIncrement::Minor : VersionIncrement::None;

		ForgeSettings settings;
		settings.agentName = UNUSED_AGENT;
		settings.buildName = UNUSED_BUILD;
		settings.stages = {row};
		return settings;
	}

	std::set<std::string> FolderNames(const std::vector<UnusedPolicies>& unused) {
		std::set<std::string> names;
		for (const UnusedPolicies& entry : unused)
			for (const SavedPolicyFolder& folder : entry.folders)
				names.insert(folder.path.filename().string());

		return names;
	}

	const std::set<std::string> NEWER_FILES = {"newer-benchmark", "child-benchmark", "child-opponent"};
}

TEST(UnusedPolicies, GoingBackListsAndDeletesOnlyWhatLaterTrainingLeft) {
	const TrainedBuild build;

	for (const bool branch : {true, false}) {
		SCOPED_TRACE(branch);
		const std::vector<UnusedPolicies> unused = FindUnusedPolicies(QueueFrom("v1.00", branch), build.storage, {});
		ASSERT_EQ(unused.size(), 1u);
		EXPECT_EQ(unused[0].startSegmentId, "v1.00");
		EXPECT_EQ(FolderNames(unused), NEWER_FILES);
		EXPECT_EQ(DescribeUnusedPolicies(unused), "2 skill benchmarks and 1 saved opponent (1 MB)");
	}

	const bool branch = true;
	DeleteUnusedPolicies(build.storage, FindUnusedPolicies(QueueFrom("v1.00", branch), build.storage, {}).at(0));
	EXPECT_EQ(build.PolicyNames(), (std::set<std::string>{"kept-benchmark", "kept-opponent"}));
	EXPECT_TRUE(build.storage.LoadSegmentById("v1.01")) << "segments are deleted only in File Management";
}

TEST(UnusedPolicies, LeavesFilesThatSomethingStillUses) {
	const bool branch = true;

	struct Case {
		std::string label;
		std::function<void(const TrainedBuild&, ForgeSettings&)> change;
		std::set<std::string> expected;
	};

	const std::vector<Case> cases = {
		{"going on from the newest segment", [](const TrainedBuild&, ForgeSettings& settings) { settings = QueueFrom("v1.01", false); }, {}
		},
		{"another preset works on the later segment",
		 [](const TrainedBuild&, ForgeSettings&) {
			 ForgeSettings other = QueueFrom("v1.01", false);
			 other.stages[0].createdSegmentId = "v1.01";
			 ASSERT_TRUE(RocketForge::JsonSaveToFile(other, GetPresetSettingsPath(UNUSED_AGENT, "other")));
		 },
		 {}},
		{"another preset will go on from the later segment",
		 [](const TrainedBuild&, ForgeSettings&) {
			 ASSERT_TRUE(RocketForge::JsonSaveToFile(QueueFrom("v1.01", false), GetPresetSettingsPath(UNUSED_AGENT, "other")));
		 },
		 {}},
		{"another preset can't be read",
		 [](const TrainedBuild&, ForgeSettings&) { std::ofstream(GetPresetSettingsPath(UNUSED_AGENT, "other")) << "{"; },
		 {}},
		{"another chain works on a descendant of the later segment",
		 [](const TrainedBuild& build, ForgeSettings& settings) {
			 build.AddSegment("v1.02", "v1.01", 300, "20260103-000000");
			 StageSettings chain = QueueFrom("v1.02", false).stages[0];
			 chain.startsNewChain = true;
			 settings.stages.push_back(chain);
		 },
		 {}},
		{"the start segment has already trained on past the later one",
		 [](const TrainedBuild& build, ForgeSettings& settings) {
			 settings = QueueFrom("v1.00", false);
			 TrainingSegmentMetadata start = build.storage.LoadSegmentById("v1.00").value();
			 start.lastTrainedAt = "20260103-000000";
			 build.storage.SaveSegment(start);
		 },
		 {"newer-benchmark"}},
		{"a param test, whose arms share a start",
		 [](const TrainedBuild&, ForgeSettings& settings) { settings.paramTest = ParamTestSettings(); },
		 {}},
		{"a row that is already finished",
		 [](const TrainedBuild&, ForgeSettings& settings) {
			 settings = QueueFrom("v1.00", false);
			 settings.stages[0].targetTotalTimesteps = 100;
		 },
		 {}},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		const TrainedBuild build;
		ForgeSettings settings = QueueFrom("v1.00", branch);
		testCase.change(build, settings);
		EXPECT_EQ(FolderNames(FindUnusedPolicies(settings, build.storage, {})), testCase.expected);
	}
}

TEST(UnusedPolicies, OpponentsThatNoLongerFitAreListedUnlessSomethingElseCanPlayThem) {
	const auto withTickSkip = [](StageSettings row, int tickSkip) {
		row.parameterOverrides = {{StageParameterOverrideKind::Hyperparameter, "Environment", "Tick Skip", std::to_string(tickSkip)}};
		return row;
	};
	const bool branch = true;
	const int changedTickSkip = 4;
	const StageSettings start = QueueFrom("v1.00", branch).stages[0];
	StageSettings following;
	following.stageName = UNUSED_STAGE;
	following.targetTotalTimesteps = 2000;
	StageSettings otherChain = start;
	otherChain.startsNewChain = true;

	std::set<std::string> withOpponent = NEWER_FILES;
	withOpponent.insert("kept-opponent");

	struct Case {
		std::string label;
		std::vector<StageSettings> rows;
		std::set<std::string> expected;
	};

	const std::vector<Case> cases = {
		{"the same tick skip", {start}, NEWER_FILES},
		{"another tick skip", {withTickSkip(start, changedTickSkip)}, withOpponent},
		{"the next row has it too", {withTickSkip(start, changedTickSkip), withTickSkip(following, changedTickSkip)}, withOpponent},
		{"the next row goes back to the old one", {withTickSkip(start, changedTickSkip), following}, NEWER_FILES},
		{"another chain keeps the old one", {withTickSkip(start, changedTickSkip), otherChain}, NEWER_FILES},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		const TrainedBuild build;
		ForgeSettings settings = QueueFrom("v1.00", branch);
		settings.stages = testCase.rows;

		const std::vector<UnusedPolicies> unused = FindUnusedPolicies(settings, build.storage, {});
		EXPECT_EQ(FolderNames(unused), testCase.expected);

		size_t folders = 0;
		for (const UnusedPolicies& entry : unused)
			folders += entry.folders.size();

		EXPECT_EQ(folders, testCase.expected.size()) << "a later row must not delete what an earlier one has saved since";
	}

	const TrainedBuild build;
	const bool continues = false;
	ASSERT_TRUE(RocketForge::JsonSaveToFile(QueueFrom("v1.00", continues), GetPresetSettingsPath(UNUSED_AGENT, "other")));
	ForgeSettings settings = QueueFrom("v1.00", branch);
	settings.stages = {withTickSkip(start, changedTickSkip)};
	EXPECT_EQ(FolderNames(FindUnusedPolicies(settings, build.storage, {})), NEWER_FILES) << "another preset still plays the old opponents";
}

TEST(UnusedPolicies, KeptFilesAreMarkedForTheSegmentThatWentBack) {
	const TrainedBuild build;
	const bool branch = false;
	const ForgeSettings queue = QueueFrom("v1.00", branch);
	KeepUnusedPolicies(FindUnusedPolicies(queue, build.storage, {}).at(0), "v1.00");

	const auto unusedBy = [](const fs::path& folder) {
		std::ifstream file(folder / RocketForge::SAVED_POLICY_STATS_FILE_NAME);
		return nlohmann::json::parse(file).value(RocketForge::UNUSED_BY_JSON_KEY, nlohmann::json::array());
	};
	EXPECT_EQ(unusedBy(build.storage.SkillBenchmarksRoot() / "newer-benchmark"), nlohmann::json({"v1.00"}));
	EXPECT_EQ(unusedBy(build.storage.RecentPolicyVersionsRoot() / "kept-opponent"), nlohmann::json::array());

	// v1.01 comes from v1.00, so a mark by v1.00 would hide v1.01's own files from it.
	EXPECT_EQ(unusedBy(build.storage.SkillBenchmarksRoot() / "child-benchmark"), nlohmann::json::array());
	EXPECT_EQ(unusedBy(build.storage.RecentPolicyVersionsRoot() / "child-opponent"), nlohmann::json::array());

	// Once v1.00 has trained past v1.01, nothing is left to ask about.
	build.AddSegment("v1.00", "", 120, "20260103-000000");
	EXPECT_EQ(FolderNames(FindUnusedPolicies(queue, build.storage, {})), std::set<std::string>());
}
