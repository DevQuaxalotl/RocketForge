#include <gtest/gtest.h>

#include "ModelBenchmark/CheckpointFingerprint.h"
#include "ModelBenchmark/ModelBenchmarkExport.h"
#include "ModelBenchmark/ModelBenchmarkRoster.h"
#include "Storage/BuildStorage.h"
#include "TestSupport.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <string>

using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const char* const ROSTER_AGENT = "model-benchmark-roster-test-agent";
	const char* const ROSTER_BUILD = "V1";
	const char* const ROSTER_STAGE = "example-ball-chase";

	void WriteFile(const fs::path& path, const std::string& text)
	{
		fs::create_directories(path.parent_path());
		std::ofstream(path) << text;
	}

	/** Registers the test agent over a fresh temp Models folder holding build V1 with segments v1.0 and v1.1, each with a checkpoint at 400. */
	fs::path MakeRosterModels(const std::string& label)
	{
		const fs::path modelsRoot = RocketForgeTests::TestTempDir(label) / "Agent" / "Models";
		fs::create_directories(modelsRoot);

		AgentRegistry::RegisterOrReplace(ROSTER_AGENT, [modelsRoot] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = ROSTER_AGENT;
			agent->modelPath = modelsRoot;
			return agent;
		});

		BuildStorage storage(modelsRoot, ROSTER_BUILD);
		storage.EnsureBuildExists();

		for (const char* segmentId : { "v1.0", "v1.1" }) {
			TrainingSegmentMetadata segment;
			segment.segmentId = segmentId;
			segment.folderName = storage.MakeSegmentFolderName(segment.segmentId, ROSTER_STAGE);
			segment.buildName = ROSTER_BUILD;
			segment.stageName = ROSTER_STAGE;

			WriteFile(storage.SegmentCheckpointsRoot(segment.folderName) / "400" / "POLICY.lt", "policy weights");
			WriteFile(storage.SegmentRoot(segment.folderName) / "training_setup.json", "{}");
			storage.SaveSegment(segment);
		}

		return modelsRoot;
	}

	ModelBenchmarkSelectedModelSettings SegmentEntry(const std::string& versionId)
	{
		ModelBenchmarkSelectedModelSettings entry;
		entry.agentName = ROSTER_AGENT;
		entry.buildName = ROSTER_BUILD;
		entry.versionId = versionId;
		return entry;
	}

}

TEST(ModelBenchmarkRoster, ResolvesPathlessSegmentEntry)
{
	MakeRosterModels("roster-pathless");

	ModelBenchmarkSettings settings;
	settings.stochasticKickoff = true;
	settings.kickoffTemperature = 0.65f;
	settings.selectedModels = { SegmentEntry("v1.0"), SegmentEntry("v1.1") };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_TRUE(roster.errors.empty()) << roster.errors.front();
	ASSERT_EQ(roster.config.models.size(), 2u);
	ASSERT_EQ(roster.exportModels.size(), 2u);

	EXPECT_TRUE(roster.config.stochasticKickoff);
	EXPECT_FLOAT_EQ(roster.config.kickoffTemperature, 0.65f);
	EXPECT_EQ(roster.config.models[0].checkpointPath.filename().string(), "400");
	EXPECT_EQ(roster.config.models[0].trainingSetupPath.filename().string(), "training_setup.json");
	EXPECT_EQ(roster.config.models[0].stageName, ROSTER_STAGE);
	EXPECT_FALSE(roster.exportModels[0].fingerprint.empty());
	EXPECT_EQ(roster.exportModels[0].latestTimesteps, 400u);
	EXPECT_EQ(roster.exportModels[0].buildName, ROSTER_BUILD);
}

TEST(ModelBenchmarkRoster, ReportsEveryModelOfAnotherGameMode) {
	MakeRosterModels("roster-game-mode");

	ModelBenchmarkSettings settings;
	settings.gameMode = RocketSim::GameMode::DROPSHOT;
	settings.selectedModels = {SegmentEntry("v1.0"), SegmentEntry("v1.1")};

	const bool allPrimary = false;
	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, allPrimary);

	ASSERT_EQ(roster.errors.size(), size_t(2));
	for (const std::string& error : roster.errors)
		EXPECT_NE(error.find("is set up for Soccar, so it can't play a Dropshot benchmark"), std::string::npos) << error;
}

TEST(ModelBenchmarkRoster, SkipsExcludedAndResultsOnlyEntries)
{
	MakeRosterModels("roster-skips");

	ModelBenchmarkSelectedModelSettings excluded = SegmentEntry("v1.0");
	excluded.included = false;

	ModelBenchmarkSelectedModelSettings resultsOnly = SegmentEntry("v1.0");
	resultsOnly.resultsOnly = true;

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0"), SegmentEntry("v1.1"), excluded, resultsOnly };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	EXPECT_TRUE(roster.errors.empty());
	EXPECT_EQ(roster.config.models.size(), 2u);
}

TEST(ModelBenchmarkRoster, WarnsAboutEachLibraryOnlyOption)
{
	MakeRosterModels("roster-warnings");

	struct Case {
		const char* field;
		void (*change)(ModelBenchmarkSettings&);
	};
	const Case cases[] = {
		{ "fillMissingGames", [](ModelBenchmarkSettings& settings) { settings.fillMissingGames = false; } },
		{ "libraryPath", [](ModelBenchmarkSettings& settings) { settings.libraryPath = "x.db"; } },
		{ "reuseSelectedEngine", [](ModelBenchmarkSettings& settings) { settings.reuseSelectedEngine = false; } },
		{ "reuseEngineVersions", [](ModelBenchmarkSettings& settings) { settings.reuseEngineVersions = { 3 }; } },
		{ "reuseEnvironmentKeys", [](ModelBenchmarkSettings& settings) { settings.reuseEnvironmentKeys[2] = { "key" }; } },
	};

	ModelBenchmarkSettings defaults;
	defaults.selectedModels = { SegmentEntry("v1.0"), SegmentEntry("v1.1") };
	EXPECT_TRUE(ResolveModelBenchmarkRoster(defaults, false).warnings.empty());

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.field);

		ModelBenchmarkSettings settings = defaults;
		testCase.change(settings);

		const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

		ASSERT_EQ(roster.warnings.size(), 1u);
		EXPECT_EQ(roster.warnings[0], std::string(testCase.field) + " needs the GUI's results library and is ignored by the console benchmark");
	}
}

TEST(ModelBenchmarkRoster, GuiDefaultLibraryPathDoesNotWarn)
{
	MakeRosterModels("roster-default-library");

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0"), SegmentEntry("v1.1") };
	settings.libraryPath = DefaultModelBenchmarkLibraryPath();

	EXPECT_TRUE(ResolveModelBenchmarkRoster(settings, false).warnings.empty());
}

TEST(ModelBenchmarkRoster, UnresolvableEntryNamesTheListCommand)
{
	MakeRosterModels("roster-unresolvable");

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0"), SegmentEntry("v9.9") };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_FALSE(roster.errors.empty());
	EXPECT_NE(roster.errors[0].find("v9.9"), std::string::npos) << roster.errors[0];
	EXPECT_NE(roster.errors[0].find("list segments"), std::string::npos) << roster.errors[0];
}

TEST(ModelBenchmarkRoster, NeedsAtLeastTwoRunnableModels)
{
	MakeRosterModels("roster-too-few");

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0") };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_EQ(roster.errors.size(), 1u);
	EXPECT_NE(roster.errors[0].find("at least 2"), std::string::npos) << roster.errors[0];
}

TEST(ModelBenchmarkRoster, UnknownImportedModelNamesTheListCommand)
{
	MakeRosterModels("roster-imported");

	ModelBenchmarkSelectedModelSettings imported = SegmentEntry("missing-model");
	imported.sourceLabel = "Imported Model";

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0"), imported };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_FALSE(roster.errors.empty());
	EXPECT_NE(roster.errors[0].find("list imported-models"), std::string::npos) << roster.errors[0];
}

TEST(ModelBenchmarkRoster, AllPrimaryOverridesEntryRoles)
{
	MakeRosterModels("roster-all-primary");

	ModelBenchmarkSelectedModelSettings secondary = SegmentEntry("v1.1");
	secondary.primary = false;

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0"), secondary };

	EXPECT_FALSE(ResolveModelBenchmarkRoster(settings, false).config.models[1].primary);
	EXPECT_TRUE(ResolveModelBenchmarkRoster(settings, true).config.models[1].primary);
}

TEST(ModelBenchmarkRoster, ResolvedModelsRunOnTheCurrentAgentWithoutASavedSetup)
{
	const fs::path modelsRoot = MakeRosterModels("roster-current-agent");
	WriteFile(modelsRoot / "Imported Models" / "imp1" / "POLICY.lt", "imported weights");

	ModelBenchmarkSelectedModelSettings imported = SegmentEntry("imp1");
	imported.sourceLabel = "Imported Model";

	ModelBenchmarkSelectedModelSettings importedByBuild = SegmentEntry("imp1");
	importedByBuild.buildName = "Imported Model";

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0"), imported };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_TRUE(roster.errors.empty()) << roster.errors.front();
	ASSERT_EQ(roster.config.models.size(), 2u);

	// training_setup.json holds no agent setup, so the saved-setup path would make the engine throw.
	EXPECT_EQ(roster.config.models[0].agentSetupSource, ModelBenchmarkAgentSetupSource::CurrentAgent);

	const ModelBenchmarkModel& importedModel = roster.config.models[1];
	EXPECT_EQ(importedModel.checkpointPath, (modelsRoot / "Imported Models" / "imp1"));
	EXPECT_EQ(importedModel.agentSetupSource, ModelBenchmarkAgentSetupSource::CurrentAgent);
	EXPECT_EQ(importedModel.displayName, std::string(ROSTER_AGENT) + " / Imported Model / imp1");
	EXPECT_EQ(roster.exportModels[1].buildName, "Imported Model");
	EXPECT_FALSE(roster.exportModels[1].fingerprint.empty());

	settings.selectedModels = { SegmentEntry("v1.0"), importedByBuild };
	EXPECT_TRUE(ResolveModelBenchmarkRoster(settings, false).errors.empty());
}

TEST(ModelBenchmarkRoster, StalePathReResolvesAndRefreshesTheFingerprint)
{
	const fs::path modelsRoot = MakeRosterModels("roster-stale-path");

	ModelBenchmarkSelectedModelSettings stale = SegmentEntry("v1.0");
	stale.checkpointPath = modelsRoot / "gone" / "checkpoints" / "100";
	stale.fingerprint = "saved-for-the-old-checkpoint";

	ModelBenchmarkSettings settings;
	settings.selectedModels = { stale, SegmentEntry("v1.1") };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_TRUE(roster.errors.empty()) << roster.errors.front();
	EXPECT_EQ(roster.config.models[0].checkpointPath.filename().string(), "400");
	EXPECT_NE(roster.exportModels[0].fingerprint, stale.fingerprint);
	EXPECT_FALSE(roster.exportModels[0].fingerprint.empty());

	ASSERT_EQ(roster.warnings.size(), 1u);
	EXPECT_NE(roster.warnings[0].find("not found"), std::string::npos) << roster.warnings[0];
}

TEST(ModelBenchmarkRoster, ExistingPathKeepsItsSavedFingerprint)
{
	const fs::path modelsRoot = MakeRosterModels("roster-saved-fingerprint");

	ModelBenchmarkSelectedModelSettings entry = SegmentEntry("v1.0");
	entry.checkpointPath = modelsRoot / "Imported Models" / "elsewhere";
	fs::create_directories(entry.checkpointPath);
	entry.fingerprint = "saved";

	ModelBenchmarkSettings settings;
	settings.selectedModels = { entry, SegmentEntry("v1.1") };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_TRUE(roster.errors.empty()) << roster.errors.front();
	EXPECT_EQ(roster.exportModels[0].fingerprint, "saved");
	EXPECT_TRUE(roster.warnings.empty());
}

TEST(ModelBenchmarkRoster, ReplacedCheckpointGetsItsNewFingerprint) {
	const fs::path modelsRoot = MakeRosterModels("roster-replaced-checkpoint");

	ModelBenchmarkSettings selected;
	selected.selectedModels = {SegmentEntry("v1.0"), SegmentEntry("v1.1")};
	const ModelBenchmarkRoster first = ResolveModelBenchmarkRoster(selected, false);
	ASSERT_TRUE(first.errors.empty()) << first.errors.front();

	// The entry is saved with the path and fingerprint it resolved to, then the weights at that path are replaced.
	ModelBenchmarkSelectedModelSettings entry = SegmentEntry("v1.0");
	entry.checkpointPath = first.config.models[0].checkpointPath;
	entry.fingerprint = first.exportModels[0].fingerprint;
	ASSERT_FALSE(entry.fingerprint.empty());

	for (const fs::directory_entry& file : fs::directory_iterator(entry.checkpointPath)) {
		if (file.is_regular_file() && file.path().extension() == ".lt")
			std::ofstream(file.path(), std::ios::app) << "replaced";
	}

	ModelBenchmarkSettings settings;
	settings.selectedModels = {entry, SegmentEntry("v1.1")};
	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_TRUE(roster.errors.empty()) << roster.errors.front();
	EXPECT_NE(roster.exportModels[0].fingerprint, entry.fingerprint);
	EXPECT_FALSE(roster.exportModels[0].fingerprint.empty());
	ASSERT_EQ(roster.warnings.size(), 1u);
	EXPECT_NE(roster.warnings[0].find("changed since it was selected"), std::string::npos) << roster.warnings[0];
}

TEST(ModelBenchmarkRoster, AnotherSetupThanTheTrainedOneIsItsOwnModel) {
	const fs::path modelsRoot = MakeRosterModels("roster-current-setup");
	const int trainedTickSkip = 8, changedTickSkip = 4;

	const auto useSetup = [&](int tickSkip, std::vector<int> criticLayers) {
		AgentRegistry::RegisterOrReplace(ROSTER_AGENT, [modelsRoot, tickSkip, criticLayers] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = ROSTER_AGENT;
			agent->modelPath = modelsRoot;
			agent->tickSkip = tickSkip;
			agent->critic.layerSizes = criticLayers;

			return agent;
		});
	};
	const auto resolve = [](ModelBenchmarkAgentSetupSource source, const std::string& savedFingerprint = {}) {
		ModelBenchmarkSelectedModelSettings entry = SegmentEntry("v1.0");
		entry.agentSetupSource = source;
		entry.fingerprint = savedFingerprint;

		ModelBenchmarkSettings settings;
		settings.selectedModels = {entry, SegmentEntry("v1.1")};
		const bool allPrimary = false;

		return ResolveModelBenchmarkRoster(settings, allPrimary);
	};

	const std::vector<int> trainedCritic = {8}, changedCritic = {16};
	useSetup(trainedTickSkip, trainedCritic);
	const nlohmann::json trainedSetup =
		RocketForge::AgentSetupSnapshotToJson(RocketForge::CaptureAgentSetupSnapshot(*AgentRegistry::Create(ROSTER_AGENT)));
	const fs::path setupPath = resolve(ModelBenchmarkAgentSetupSource::SavedSegment).config.models.at(0).trainingSetupPath;
	WriteFile(setupPath, nlohmann::json{{"agent_setup", trainedSetup}}.dump());

	const ModelBenchmarkRoster trained = resolve(ModelBenchmarkAgentSetupSource::SavedSegment);
	ASSERT_TRUE(trained.errors.empty()) << trained.errors.front();
	ASSERT_EQ(trained.config.models[0].agentSetupSource, ModelBenchmarkAgentSetupSource::SavedSegment);
	const std::string trainedFingerprint = trained.exportModels[0].fingerprint;

	// Current settings that play like the trained ones share their games.
	useSetup(trainedTickSkip, changedCritic);
	const ModelBenchmarkRoster unchanged = resolve(ModelBenchmarkAgentSetupSource::CurrentAgent);
	ASSERT_TRUE(unchanged.errors.empty()) << unchanged.errors.front();
	EXPECT_EQ(unchanged.exportModels[0].fingerprint, trainedFingerprint);

	useSetup(changedTickSkip, trainedCritic);
	EXPECT_EQ(resolve(ModelBenchmarkAgentSetupSource::SavedSegment).exportModels.at(0).fingerprint, trainedFingerprint);

	const ModelBenchmarkRoster changed = resolve(ModelBenchmarkAgentSetupSource::CurrentAgent);
	ASSERT_TRUE(changed.errors.empty()) << changed.errors.front();
	const std::string changedFingerprint = changed.exportModels[0].fingerprint;
	EXPECT_NE(changedFingerprint, trainedFingerprint);
	EXPECT_EQ(CheckpointOfModelFingerprint(changedFingerprint), trainedFingerprint);
	EXPECT_EQ(changed.config.models[0].displayName, trained.config.models[0].displayName + " (Current setup)");
	EXPECT_EQ(resolve(ModelBenchmarkAgentSetupSource::CurrentAgent).exportModels.at(0).fingerprint, changedFingerprint);

	// A model selected with one setup warns once the agent has another.
	EXPECT_TRUE(resolve(ModelBenchmarkAgentSetupSource::CurrentAgent, changedFingerprint).warnings.empty());
	const int newerTickSkip = 2;
	useSetup(newerTickSkip, trainedCritic);
	EXPECT_EQ(resolve(ModelBenchmarkAgentSetupSource::CurrentAgent, changedFingerprint).warnings.size(), size_t(1));
}

TEST(ModelBenchmarkRoster, SameModelTwiceIsAnError)
{
	MakeRosterModels("roster-duplicate");

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0"), SegmentEntry("v1.0"), SegmentEntry("v1.1") };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_EQ(roster.errors.size(), 1u);
	EXPECT_NE(roster.errors[0].find("twice"), std::string::npos) << roster.errors[0];
	EXPECT_NE(roster.errors[0].find(std::string(ROSTER_AGENT) + " / V1 / v1.0"), std::string::npos) << roster.errors[0];
}

TEST(ModelBenchmarkRoster, StaleExternalPathHasItsOwnError)
{
	MakeRosterModels("roster-external");

	ModelBenchmarkSelectedModelSettings external;
	external.agentName = ROSTER_AGENT;
	external.sourceLabel = "External";
	external.checkpointPath = "Z:/no/such/model";

	ModelBenchmarkSettings settings;
	settings.selectedModels = { SegmentEntry("v1.0"), external };

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, false);

	ASSERT_FALSE(roster.errors.empty());
	EXPECT_NE(roster.errors[0].find("external model folder not found"), std::string::npos) << roster.errors[0];
	EXPECT_EQ(roster.errors[0].find("list segments"), std::string::npos) << roster.errors[0];
}
