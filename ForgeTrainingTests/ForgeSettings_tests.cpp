#include <gtest/gtest.h>

#include "TestSupport.h"

#include "ForgeTraining.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "SaveConverter/SettingsMigrations.h"
#include "Settings/ForgeSettings.h"
#include "StageRegistry.h"
#include "TrainingStage.h"

#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <RLGymCPP/Rewards/CommonRewards.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>

namespace fs = std::filesystem;
using namespace RocketForgeTraining;

namespace {

	fs::path TempPath(const std::string& name) {
		return RocketForgeTests::TestTempDir() / name;
	}

	ForgeSettings MakeSampleSettings() {
		ForgeSettings s;
		s.schemaVersion = kForgeSettingsSchemaVersion;
		s.agentName     = "example-agent";
		s.buildName     = "V2";
		s.globals.metricsEnabled         = false;
		s.globals.persistSegmentSnapshotsDuringTraining = true;
		s.globals.metricsProject = "shared-project";

		StageSettings a;
		a.stageName            = "ball-chase";
		a.targetTotalTimesteps = 100'000'000;
		a.branchName           = "main";
		a.warmStartPolicy      = false;
		a.warmStartIterations  = 5;
		a.keepRunId            = true;
		a.allowSegmentSetupMismatch = true;
		a.versionIncrement     = VersionIncrement::Major;
		a.versionNotes         = "first stage";
		a.bootstrap.mode       = BootstrapConfig::Mode::New;
		a.createdSegmentId     = "v1.00";
		s.stages.push_back(a);

		StageSettings b;
		b.stageName            = "tactics";
		b.targetTotalTimesteps = 250'000'000;
		s.stages.push_back(b);

		return s;
	}
}

TEST(ForgeSettings, RoundTripPreservesAllFields) {
	ForgeSettings original = MakeSampleSettings();
	fs::path path = TempPath("roundtrip.json");

	ASSERT_TRUE(RocketForge::JsonSaveToFile(original, path));
	ForgeSettingsLoadResult loaded = LoadForgeSettings(path);
	ASSERT_TRUE(loaded.ok);

	ASSERT_EQ(loaded.value.agentName, original.agentName);
	ASSERT_EQ(loaded.value.buildName, original.buildName);
	ASSERT_EQ(loaded.value.globals.metricsEnabled, original.globals.metricsEnabled);
	ASSERT_EQ(
		loaded.value.globals.persistSegmentSnapshotsDuringTraining,
		original.globals.persistSegmentSnapshotsDuringTraining);
	ASSERT_EQ(loaded.value.globals.metricsProject, original.globals.metricsProject);
	ASSERT_EQ(loaded.value.stages.size(), original.stages.size());
	ASSERT_EQ(loaded.value.stages[0].stageName, std::string("ball-chase"));
	ASSERT_EQ(loaded.value.stages[0].targetTotalTimesteps, uint64_t(100'000'000));
	ASSERT_EQ(loaded.value.stages[0].branchName, std::string("main"));
	ASSERT_EQ(loaded.value.stages[0].warmStartIterations, 5);
	ASSERT_TRUE(loaded.value.stages[0].keepRunId);
	ASSERT_TRUE(loaded.value.stages[0].allowSegmentSetupMismatch);
	ASSERT_TRUE(loaded.value.stages[0].versionIncrement == VersionIncrement::Major);
	ASSERT_EQ(loaded.value.stages[0].versionNotes, std::string("first stage"));
	ASSERT_EQ(loaded.value.stages[0].createdSegmentId, std::string("v1.00"));

	{
		std::ifstream saved(path);
		const std::string savedJson((std::istreambuf_iterator<char>(saved)), std::istreambuf_iterator<char>());
		ASSERT_TRUE(savedJson.find("createdVersionId") == std::string::npos);
	}

	fs::remove(path);
}

TEST(ForgeSettings, RoundTripPreservesBootstrapModes)
{
	struct Case {
		const char* fileName;
		BootstrapConfig::Mode mode;
		BootstrapConfig::BranchMode branchMode;
		const char* branchName;
		const char* selectedExistingVersionId;
	};

	const Case cases[] = {
		{ "continue_latest_branch_mode.json", BootstrapConfig::Mode::ContinueLatest, BootstrapConfig::BranchMode::CreateNew, "branch-test", "v1.02" },
		{ "selected_branch_mode.json", BootstrapConfig::Mode::New, BootstrapConfig::BranchMode::ContinueSelected, "Triple Entropy", "" },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.fileName);
		ForgeSettings original;
		original.schemaVersion = kForgeSettingsSchemaVersion;
		original.agentName = "example-agent";
		original.buildName = "V2";
		StageSettings stage;
		stage.stageName = "ball-chase";
		stage.targetTotalTimesteps = 1000;
		stage.branchName = testCase.branchName;
		stage.bootstrap.mode = testCase.mode;
		stage.bootstrap.branchMode = testCase.branchMode;
		stage.bootstrap.selectedExistingVersionId = testCase.selectedExistingVersionId;
		original.stages.push_back(stage);

		fs::path path = TempPath(testCase.fileName);
		ASSERT_TRUE(RocketForge::JsonSaveToFile(original, path));
		ForgeSettingsLoadResult loaded = LoadForgeSettings(path);
		ASSERT_TRUE(loaded.ok);
		ASSERT_TRUE(loaded.value.stages[0].bootstrap.mode == testCase.mode);
		ASSERT_TRUE(loaded.value.stages[0].bootstrap.branchMode == testCase.branchMode);
		ASSERT_EQ(loaded.value.stages[0].bootstrap.selectedExistingVersionId, std::string(testCase.selectedExistingVersionId));
		ASSERT_EQ(loaded.value.stages[0].branchName, std::string(testCase.branchName));

		fs::remove(path);
	}
}

TEST(ForgeSettings, LoadMigratesLegacyCreatedVersionId)
{
	fs::path path = TempPath("legacy_created_version_id.json");
	std::ofstream out(path);
	out << R"({
		"schemaVersion": 1,
		"agentName": "example-agent",
		"buildName": "V2",
		"globals": {},
		"stages": [
			{
				"stageName": "ball-chase",
				"targetTotalTimesteps": 1000,
				"bootstrap": { "mode": "new" },
				"createdVersionId": "v1.00"
			}
		]
	})";
	out.close();

	ForgeSettingsLoadResult loaded = LoadForgeSettings(path);
	ASSERT_TRUE(loaded.ok);
	ASSERT_EQ(loaded.value.stages[0].createdSegmentId, std::string("v1.00"));

	fs::remove(path);
}

TEST(ForgeSettings, OldEngineVersionKeyStillLoads)
{
	fs::path path = TempPath("old_engine_version.json");
	std::ofstream out(path);
	out << R"({
		"schemaVersion": 1,
		"agentName": "example-agent",
		"buildName": "V2",
		"globals": { "engineVersion": 3, "metricsEnabled": false },
		"stages": [ { "stageName": "ball-chase", "targetTotalTimesteps": 1000 } ]
	})";
	out.close();

	ForgeSettingsLoadResult loaded = LoadForgeSettings(path);
	EXPECT_TRUE(loaded.errors.empty());
	ASSERT_TRUE(loaded.ok);
	EXPECT_FALSE(loaded.value.globals.metricsEnabled);
	ASSERT_EQ(loaded.value.stages.size(), 1u);

	nlohmann::json saved;
	RocketForge::JsonSave(loaded.value, saved);
	EXPECT_FALSE(saved.at("globals").contains("engineVersion"));

	fs::remove(path);
}

TEST(ForgeSettings, RemovedPruneSourceKeyStillLoads) {
	fs::path path = TempPath("removed_prune_source.json");
	std::ofstream out(path);
	out << R"({
		"schemaVersion": 3,
		"agentName": "example-agent",
		"buildName": "V2",
		"globals": { "metricsEnabled": false, "pruneSourceCheckpoints": true },
		"stages": [ { "stageName": "ball-chase", "targetTotalTimesteps": 1000 } ]
	})";
	out.close();

	ForgeSettingsLoadResult loaded = LoadForgeSettings(path);
	EXPECT_TRUE(loaded.errors.empty());
	ASSERT_TRUE(loaded.ok);
	EXPECT_FALSE(loaded.value.globals.metricsEnabled);
	ASSERT_EQ(loaded.value.stages.size(), 1u);

	nlohmann::json saved;
	RocketForge::JsonSave(loaded.value, saved);
	EXPECT_FALSE(saved.at("globals").contains("pruneSourceCheckpoints"));

	fs::remove(path);
}

TEST(ModelBenchmarkSettings, LegacyRatingConvertsOnceAndLegacyStoppingWidthKeepsItsValue) {
	const auto old = DeserializeModelBenchmarkSettings(
		R"({"maxEloUncertaintyRange":25,"eloRangeConfidence":0.9,"selectedModels":[{"skillRating":-80,"hasSkillRating":true}]})"
	);

	ASSERT_TRUE(old.ok);
	ASSERT_EQ(old.value.maxMmrUncertaintyRange, 25.0f);
	ASSERT_EQ(old.value.mmrRangeConfidence, 0.9f);
	ASSERT_NEAR(old.value.selectedModels.at(0).skillRating, -80 * RocketForge::LEGACY_MMR_MULTIPLIER, 1e-6);

	const auto saved = DeserializeModelBenchmarkSettings(SerializeModelBenchmarkSettings(old.value));
	ASSERT_TRUE(saved.ok);

	ASSERT_EQ(saved.value.maxMmrUncertaintyRange, old.value.maxMmrUncertaintyRange);
	ASSERT_EQ(saved.value.selectedModels.at(0).skillRating, old.value.selectedModels.at(0).skillRating);
}

TEST(ModelBenchmarkSettings, PlaysOnV3UnlessTheFileNamesAnotherEngine) {
	const auto unnamed = DeserializeModelBenchmarkSettings("{}");
	ASSERT_TRUE(unnamed.ok);
	EXPECT_EQ(unnamed.value.engineVersion, 3);

	const auto v2 = DeserializeModelBenchmarkSettings(R"({"engineVersion":2})");
	ASSERT_TRUE(v2.ok);
	EXPECT_EQ(v2.value.engineVersion, 2);
}

TEST(ModelBenchmarkSettings, RetiredFieldsMigrateAndAreNotSavedAgain) {
	const auto old = DeserializeModelBenchmarkSettings(R"({"engineVersion":3,"includeOtherSimulatorResults":true,"allMatchups":true,)"
													   R"("matchSavedConditions":false,"ratingTargetsOnly":true})");

	ASSERT_TRUE(old.ok);
	EXPECT_FALSE(old.value.reuseSelectedEngine);
	EXPECT_EQ(old.value.reuseEngineVersions, (std::vector<int>{2, 3}));

	const nlohmann::json saved = nlohmann::json::parse(SerializeModelBenchmarkSettings(old.value));
	EXPECT_FALSE(saved.contains("includeOtherSimulatorResults"));
	EXPECT_FALSE(saved.contains("allMatchups"));
	EXPECT_FALSE(saved.contains("matchSavedConditions"));
	EXPECT_FALSE(saved.contains("ratingTargetsOnly"));
}

TEST(ModelBenchmarkSettings, RetiredEngineZeroMergesIntoV2) {
	nlohmann::json merged = {
		{"reuseEngineVersions", {0, 2, 3}},
		{"reuseEnvironmentKeys", {{"0", {"legacy-major:0,", "b"}}, {"2", {"a"}}, {"3", {"c"}}}},
	};
	RocketForge::MigrateModelBenchmarkSettings(merged);
	EXPECT_EQ(merged["reuseEngineVersions"], nlohmann::json({2, 3}));
	EXPECT_EQ(merged["reuseEnvironmentKeys"], nlohmann::json({{"2", {"a", "b", "legacy-major:2,"}}, {"3", {"c"}}}));

	// A missing entry selects every environment, so v2 keeps selecting all of them.
	nlohmann::json all = {{"reuseEngineVersions", {0}}, {"reuseEnvironmentKeys", {{"2", {"a"}}}}};
	RocketForge::MigrateModelBenchmarkSettings(all);
	EXPECT_EQ(all["reuseEngineVersions"], nlohmann::json({2}));
	EXPECT_EQ(all["reuseEnvironmentKeys"], nlohmann::json::object());
}

TEST(ModelBenchmarkSettings, RoundTripPreservesAllFields) {
	ModelBenchmarkSettings original;
	original.stageFilter = "ball-chase";
	original.hideImportedModels = true;
	original.libraryPath = fs::path("Model Benchmarks") / "shared.sqlite";
	original.numArenas = 128;
	original.maxGamesPerMode = 250;
	original.fillMissingGames = false;
	original.run2v2 = false;
	original.betterConfidence = 0.90f;
	original.stopWhenRankingKnown = true;
	original.mmrRangeConfidence = 0.99f;
	original.maxMmrUncertaintyRange = 25.0f;
	original.runUntilMaxGames = true;
	original.collectOptionalStats = false;
	original.seed = uint64_t{ 17375808098319191535ULL };
	ModelBenchmarkSelectedModelSettings selected;
	selected.agentName = "example-agent";
	selected.buildName = "V2";
	selected.stageName = "ball-chase";
	selected.sourceLabel = "RocketForge";
	selected.versionId = "v1.0";
	selected.checkpointPath = fs::path("Models") / "V2" / "segments" / "v1.00_ball_chase" / "checkpoints" / "123456";
	selected.trainingSetupPath = fs::path("Models") / "V2" / "segments" / "v1.00_ball_chase" / "training_setup.json";
	selected.agentSetupSource = ModelBenchmarkAgentSetupSource::CurrentAgent;
	selected.primary = false;
	selected.colorIndex = 4;
	selected.latestTimesteps = 123456;
	selected.notes = "benchmark model";
	selected.skillRating = 42.5;
	selected.hasSkillRating = true;
	original.selectedModels.push_back(selected);

	fs::path path = TempPath("model_benchmark_settings.json");
	ASSERT_TRUE(RocketForge::JsonSaveToFile(original, path));
	ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(path);
	ASSERT_TRUE(loaded.ok);

	ASSERT_EQ(loaded.value.stageFilter, std::string("ball-chase"));
	ASSERT_TRUE(loaded.value.hideImportedModels);
	ASSERT_EQ(loaded.value.libraryPath.string(), (fs::path("Model Benchmarks") / "shared.sqlite").string());
	ASSERT_EQ(loaded.value.numArenas, 128);
	ASSERT_EQ(loaded.value.maxGamesPerMode, 250);
	ASSERT_FALSE(loaded.value.fillMissingGames);
	ASSERT_FALSE(loaded.value.run2v2);
	ASSERT_EQ(loaded.value.betterConfidence, 0.90f);
	ASSERT_TRUE(loaded.value.stopWhenRankingKnown);
	ASSERT_EQ(loaded.value.mmrRangeConfidence, 0.99f);
	ASSERT_EQ(loaded.value.maxMmrUncertaintyRange, 25.0f);
	ASSERT_TRUE(loaded.value.runUntilMaxGames);
	ASSERT_FALSE(loaded.value.collectOptionalStats);
	ASSERT_EQ(loaded.value.seed, uint64_t{ 17375808098319191535ULL });
	ASSERT_EQ(loaded.value.selectedModels.size(), size_t(1));
	ASSERT_EQ(loaded.value.selectedModels[0].agentName, std::string("example-agent"));
	ASSERT_EQ(loaded.value.selectedModels[0].buildName, std::string("V2"));
	ASSERT_EQ(loaded.value.selectedModels[0].stageName, std::string("ball-chase"));
	ASSERT_EQ(loaded.value.selectedModels[0].sourceLabel, std::string("RocketForge"));
	ASSERT_EQ(loaded.value.selectedModels[0].versionId, std::string("v1.0"));
	ASSERT_EQ(
		loaded.value.selectedModels[0].checkpointPath.string(),
		(fs::path("Models") / "V2" / "segments" / "v1.00_ball_chase" / "checkpoints" / "123456").string());
	ASSERT_EQ(
		loaded.value.selectedModels[0].trainingSetupPath.string(),
		(fs::path("Models") / "V2" / "segments" / "v1.00_ball_chase" / "training_setup.json").string());
	ASSERT_TRUE(loaded.value.selectedModels[0].agentSetupSource == ModelBenchmarkAgentSetupSource::CurrentAgent);
	ASSERT_FALSE(loaded.value.selectedModels[0].primary);
	ASSERT_EQ(loaded.value.selectedModels[0].colorIndex, 4);
	ASSERT_EQ(loaded.value.selectedModels[0].latestTimesteps, uint64_t(123456));
	ASSERT_EQ(loaded.value.selectedModels[0].notes, std::string("benchmark model"));
	ASSERT_EQ(loaded.value.selectedModels[0].skillRating, 42.5);
	ASSERT_TRUE(loaded.value.selectedModels[0].hasSkillRating);

	fs::remove(path);
}

TEST(ModelBenchmarkSettings, EachGameModeRemembersItsOwnSetupAcrossAReload) {
	using RocketSim::GameMode;

	ModelBenchmarkSettings settings;
	EXPECT_EQ(nlohmann::json::parse(SerializeModelBenchmarkSettings(settings)).count("otherGameModes"), size_t(0));

	settings.presetName = "soccar preset";
	settings.reuseEnvironmentKeys[3] = {"soccar environment"};
	settings.selectedModels.emplace_back().versionId = "soccar model";
	settings.numArenas = 77;
	settings.reuseSelectedEngine = false;
	settings.reuseEngineVersions = {2, 3};

	// A mode used for the first time starts without models, but with the current test settings.
	settings.SwitchGameMode(GameMode::DROPSHOT);
	EXPECT_EQ(settings.gameMode, GameMode::DROPSHOT);
	EXPECT_TRUE(settings.presetName.empty());
	EXPECT_TRUE(settings.reuseEnvironmentKeys.empty());
	EXPECT_TRUE(settings.selectedModels.empty());
	EXPECT_EQ(settings.numArenas, 77);
	EXPECT_TRUE(settings.reuseSelectedEngine);
	EXPECT_TRUE(settings.reuseEngineVersions.empty());

	settings.selectedModels.emplace_back().versionId = "dropshot model";
	settings.numArenas = 20;
	settings.libraryPath = "shared.sqlite";

	ModelBenchmarkSettingsLoadResult loaded = DeserializeModelBenchmarkSettings(SerializeModelBenchmarkSettings(settings));
	ASSERT_TRUE(loaded.ok);
	EXPECT_EQ(loaded.value.gameMode, GameMode::DROPSHOT);

	loaded.value.SwitchGameMode(GameMode::SOCCAR);
	EXPECT_EQ(loaded.value.presetName, "soccar preset");
	EXPECT_EQ(loaded.value.numArenas, 77);
	EXPECT_FALSE(loaded.value.reuseSelectedEngine);
	EXPECT_EQ(loaded.value.reuseEngineVersions, (std::vector<int>{2, 3}));
	EXPECT_EQ(loaded.value.libraryPath, fs::path("shared.sqlite"));
	EXPECT_EQ(loaded.value.reuseEnvironmentKeys, (std::map<int, std::vector<std::string>>{{3, {"soccar environment"}}}));
	ASSERT_EQ(loaded.value.selectedModels.size(), size_t(1));
	EXPECT_EQ(loaded.value.selectedModels[0].versionId, "soccar model");

	loaded.value.SwitchGameMode(GameMode::HOOPS);
	loaded.value.SwitchGameMode(GameMode::DROPSHOT);
	ASSERT_EQ(loaded.value.selectedModels.size(), size_t(1));
	EXPECT_EQ(loaded.value.selectedModels[0].versionId, "dropshot model");
	EXPECT_EQ(loaded.value.otherGameModes.size(), size_t(2));
}

TEST(ModelBenchmarkSettings, IgnoresRememberedSetupsThatCannotBeSelected) {
	const nlohmann::json saved = {
		{"gameMode", "Soccar"},
		{"otherGameModes",
		 {{"Soccar", {{"presetName", "second Soccar"}}},
		  {"The Void", {{"presetName", "unsupported"}}},
		  {"Rugby", {{"presetName", "unknown"}}},
		  {"Hoops", {{"presetName", "hoops preset"}, {"gameMode", "Dropshot"}}}}}
	};

	const ModelBenchmarkSettings loaded = DeserializeModelBenchmarkSettings(saved.dump()).value;
	ASSERT_EQ(loaded.otherGameModes.size(), size_t(1));
	EXPECT_EQ(loaded.otherGameModes[0].gameMode, RocketSim::GameMode::HOOPS);
	EXPECT_EQ(loaded.otherGameModes[0].presetName, "hoops preset");
}

TEST(ModelBenchmarkSettings, AGameModeTheBenchmarkCannotPlayIsAnError) {
	EXPECT_EQ(DeserializeModelBenchmarkSettings("{}").value.gameMode, RocketSim::GameMode::SOCCAR);

	for (const char* mode : {"The Void", "Rugby"}) {
		SCOPED_TRACE(mode);
		const auto loaded = DeserializeModelBenchmarkSettings(nlohmann::json{{"gameMode", mode}}.dump());
		EXPECT_FALSE(loaded.ok);
		ASSERT_FALSE(loaded.errors.empty());
		EXPECT_EQ(loaded.errors[0].path, "gameMode");
	}
}

TEST(ModelBenchmarkSettings, LoadMissingPrimaryDefaultsTrue) {
	fs::path path = TempPath("model_benchmark_settings_legacy_primary.json");
	std::ofstream out(path);
	out << R"({
		"selectedModels": [
			{
				"agentName": "example-agent",
				"versionId": "v1.0",
				"checkpointPath": "Models/V1/checkpoints/123"
			}
		]
	})";
	out.close();

	ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(path);
	ASSERT_TRUE(loaded.ok);
	ASSERT_EQ(loaded.value.selectedModels.size(), size_t(1));
	ASSERT_TRUE(loaded.value.selectedModels[0].primary);
	ASSERT_TRUE(loaded.value.fillMissingGames);
	ASSERT_EQ(loaded.value.maxGamesPerMode, 500);
	ASSERT_EQ(loaded.value.selectedModels[0].colorIndex, -1);

	fs::remove(path);
}

TEST(ForgeSettings, LoadMissingFileReportsError) {
	fs::path nonexistent = TempPath("does-not-exist.json");
	fs::remove(nonexistent);
	ForgeSettingsLoadResult r = LoadForgeSettings(nonexistent);
	ASSERT_FALSE(r.ok);
	ASSERT_EQ(r.errors.empty(), false);
}

TEST(ForgeSettings, LoadWrongSchemaVersionReportsError) {
	fs::path path = TempPath("wrong_schema.json");
	std::ofstream out(path);
	out << R"({ "schemaVersion": 999, "agentName": "x", "globals": {}, "stages": [] })";
	out.close();
	ForgeSettingsLoadResult r = LoadForgeSettings(path);
	ASSERT_FALSE(r.ok);
	fs::remove(path);
}

TEST(ForgeSettings, ValidationRejectsEmptyStages) {
	ForgeSettings s;
	s.schemaVersion = kForgeSettingsSchemaVersion;
	s.agentName     = "example-agent";
	auto errors = ValidateForgeSettings(s);
	ASSERT_FALSE(errors.empty());
}

TEST(ForgeSettings, ValidationRejectsNonIncreasingTargets) {
	ForgeSettings s;
	s.schemaVersion = kForgeSettingsSchemaVersion;
	s.agentName     = "example-agent";
	StageSettings a; a.stageName = "example-basic-score"; a.targetTotalTimesteps = 100;
	StageSettings b; b.stageName = "tactics";            b.targetTotalTimesteps = 50;
	s.stages = { a, b };
	auto errors = ValidateForgeSettings(s);
	ASSERT_FALSE(errors.empty());
}

TEST(ForgeSettings, ValidationRejectsMetricsInABuildWithoutPython) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	ForgeSettings settings = MakeDefaultForgeSettings("example-agent", "example-basic-score");
	const bool buildHasMetrics = true;
	const bool buildLacksMetrics = false;

	settings.globals.metricsEnabled = true;
	EXPECT_TRUE(ValidateForgeSettings(settings, buildHasMetrics).empty());

	const std::vector<std::string> errors = ValidateForgeSettings(settings, buildLacksMetrics);
	ASSERT_EQ(errors.size(), 1u);
	EXPECT_NE(errors[0].find("ROCKETFORGE_WITH_PYTHON=OFF"), std::string::npos);

	settings.globals.metricsEnabled = false;
	EXPECT_TRUE(ValidateForgeSettings(settings, buildLacksMetrics).empty());
}

TEST(ForgeSettings, ValidationAllowsDuplicateStageNames) {
	RocketForge::StageRegistry::RegisterOrReplace(
		"test-duplicate-stage",
		[](std::unique_ptr<Agent> agent) { return std::make_unique<RocketForge::TrainingStage>(std::move(agent)); },
		RocketForge::StageCompatInfo{}
	);
	AgentRegistry::RegisterOrReplace("test-settings-agent", []() { return std::make_unique<Agent>(); });

	ForgeSettings s;
	s.schemaVersion = kForgeSettingsSchemaVersion;
	s.agentName     = "test-settings-agent";
	StageSettings a; a.stageName = "test-duplicate-stage"; a.targetTotalTimesteps = 100;
	StageSettings b; b.stageName = "test-duplicate-stage"; b.targetTotalTimesteps = 200;
	s.stages = { a, b };
	auto errors = ValidateForgeSettings(s);
	ASSERT_TRUE(errors.empty());

	StageSettings transfer = a;
	transfer.targetTotalTimesteps = 0;
	transfer.transfer.emplace();
	transfer.transfer->teacherAgent = s.agentName;
	transfer.transfer->teacherCheckpoint = "teacher/100";
	s.stages = { a, transfer, b };
	EXPECT_TRUE(ValidateForgeSettings(s).empty());
	s.stages.back().targetTotalTimesteps = a.targetTotalTimesteps;
	EXPECT_FALSE(ValidateForgeSettings(s).empty());
}

namespace {
	ForgeSettings MakeChainValidationSettings(std::vector<uint64_t> targets) {
		ForgeSettings settings;
		settings.schemaVersion = kForgeSettingsSchemaVersion;
		settings.agentName = "example-agent";

		for (uint64_t target : targets) {
			StageSettings stage;
			stage.stageName = "example-basic-score";
			stage.targetTotalTimesteps = target;
			settings.stages.push_back(stage);
		}
		return settings;
	}

	bool AnyErrorContains(const std::vector<std::string>& errors, const std::string& text) {
		return std::any_of(errors.begin(), errors.end(), [&](const std::string& error) { return error.find(text) != std::string::npos; });
	}
}

TEST(ForgeSettingsValidation, ArmCannotOverrideWhatTheMachineSets) {
	using namespace RocketForgeTraining;
	const auto games = [](const char* value) { return StageParameterOverride{.group = "Environment", .name = "Games", .value = value}; };

	ForgeSettings settings;
	settings.schemaVersion = kForgeSettingsSchemaVersion;
	settings.agentName = "example-agent";
	settings.paramTest.emplace();
	settings.paramTest->chain = {{"example-basic-score", 1000}};
	settings.paramTest->arms.resize(1);
	settings.paramTest->arms[0].name = "wide";
	settings.paramTest->arms[0].parameterOverrides = {games("256")};

	const auto hasClash = [&settings] {
		for (const std::string& error : ValidateForgeSettings(settings))
			if (error.find("Arm 'wide': Environment / Games would have no effect") != std::string::npos)
				return true;

		return false;
	};

	EXPECT_FALSE(hasClash());
	settings.globals.executionOverrides = {games("128")};
	EXPECT_TRUE(hasClash());
}

TEST(ForgeSettingsValidation, ChainStartRestartsTheAscendingTargetRule) {
	ForgeSettings settings = MakeChainValidationSettings({ 100, 200, 100 });
	ASSERT_TRUE(AnyErrorContains(ValidateForgeSettings(settings), "must be greater than previous stage's target"));

	settings.stages[2].startsNewChain = true;
	ASSERT_FALSE(AnyErrorContains(ValidateForgeSettings(settings), "must be greater than previous stage's target"));
}

TEST(ForgeSettingsValidation, LaterChainStartCannotContinueLatest) {
	const std::string continueLatestError = "only the first entry can continue the latest segment";

	ForgeSettings settings = MakeChainValidationSettings({ 100, 200 });
	settings.stages[0].bootstrap.mode = BootstrapConfig::Mode::ContinueLatest;
	ASSERT_FALSE(AnyErrorContains(ValidateForgeSettings(settings), continueLatestError));

	settings.stages[1].startsNewChain = true;
	settings.stages[1].bootstrap.mode = BootstrapConfig::Mode::ContinueLatest;
	ASSERT_TRUE(AnyErrorContains(ValidateForgeSettings(settings), continueLatestError));
}

TEST(ForgeSettingsValidation, LaterChainStartBootstrapIsChecked) {
	ForgeSettings settings = MakeChainValidationSettings({ 100, 200 });
	settings.stages[1].bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	ASSERT_FALSE(AnyErrorContains(ValidateForgeSettings(settings), "requires sourceStage and sourceVersionId"));

	settings.stages[1].startsNewChain = true;
	ASSERT_TRUE(AnyErrorContains(ValidateForgeSettings(settings), "requires sourceStage and sourceVersionId"));
}

TEST(ForgeSettings, SerializeRoundTripPreservesAllFields) {
	using namespace RocketForgeTraining;

	ForgeSettings settings;
	settings.agentName = "example-agent";
	settings.buildName = "V2";
	settings.globals.metricsEnabled = false;
	settings.globals.debug.gameSpeed = 2.f;

	StageSettings stage;
	stage.stageName = "example-basic-score";
	stage.targetTotalTimesteps = 1000000;
	stage.branchName = "experiment";
	stage.versionIncrement = VersionIncrement::Major;
	stage.versionOverride = RocketForge::SegmentVersionNumber{3, 1};
	stage.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	stage.bootstrap.sourceStage = "other-stage";
	stage.parameterOverrides.push_back({ StageParameterOverrideKind::RewardWeight, "Rewards", "TouchBall", "2.5" });
	stage.createdSegmentId = "v3.1";
	settings.stages.push_back(stage);

	nlohmann::json j;
	RocketForge::JsonSave(settings, j);

	// Spot-check exact on-disk key names (backward compatibility).
	ASSERT_EQ(j["stages"][0]["stageName"].get<std::string>(), "example-basic-score");
	ASSERT_EQ(j["stages"][0]["versionIncrement"].get<std::string>(), "major");
	ASSERT_EQ(j["stages"][0]["bootstrap"]["mode"].get<std::string>(), "loadFromOtherStage");
	ASSERT_EQ(j["stages"][0]["versionOverride"]["major"].get<int>(), 3);
	ASSERT_EQ(j["stages"][0]["parameterOverrides"][0]["kind"].get<std::string>(), "rewardWeight");
	ASSERT_TRUE(j["stages"][0]["bootstrap"]["sourceVersionId"].is_null());   // empty string -> null

	ForgeSettings loaded;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, loaded);
	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(loaded.stages[0].branchName, "experiment");
	ASSERT_TRUE(loaded.stages[0].versionOverride.has_value());
	ASSERT_EQ(loaded.stages[0].versionOverride->minor, 1);
	ASSERT_EQ(loaded.stages[0].parameterOverrides.size(), size_t(1));
}

TEST(ForgeSettings, MigrationDropsOverridesOfRetiredHyperparameters) {
	using namespace RocketForgeTraining;

	StageSettings stage;
	stage.stageName = "example-basic-score";
	stage.parameterOverrides.push_back({ StageParameterOverrideKind::Hyperparameter, "Training", "Use Half Precision", "true" });
	stage.parameterOverrides.push_back({ StageParameterOverrideKind::Hyperparameter, "Training", "Epochs", "3" });
	ForgeSettings settings;
	settings.stages.push_back(stage);

	nlohmann::json j;
	RocketForge::JsonSave(settings, j);
	RocketForge::MigrateForgeSettings(j);

	ForgeSettings loaded;
	ASSERT_TRUE(RocketForge::JsonLoad(j, loaded).empty());
	ASSERT_EQ(loaded.stages[0].parameterOverrides.size(), size_t(1));
	ASSERT_EQ(loaded.stages[0].parameterOverrides[0].name, std::string("Epochs"));
}

TEST(ForgeSettings, ParamTestMigrationDropsOverridesOfRetiredHyperparameters) {
	using namespace RocketForgeTraining;

	const StageParameterOverride retired = { StageParameterOverrideKind::Hyperparameter, "Training", "Use Half Precision", "true" };
	const StageParameterOverride kept = { StageParameterOverrideKind::Hyperparameter, "Training", "Epochs", "3" };

	ParamTestArm arm;
	arm.name = "arm";
	arm.parameterOverrides = { retired, kept };
	ParamTestChainStage chainStage;
	chainStage.stageName = "example-basic-score";
	chainStage.parameterOverrides = { retired, kept };

	nlohmann::json armJson, chainJson;
	RocketForge::JsonSave(arm, armJson);
	RocketForge::JsonSave(chainStage, chainJson);

	nlohmann::json settings = {{"paramTest", {{"arms", nlohmann::json::array({armJson})}, {"chain", nlohmann::json::array({chainJson})}}}};
	RocketForge::MigrateForgeSettings(settings);
	armJson = settings["paramTest"]["arms"][0];
	chainJson = settings["paramTest"]["chain"][0];

	ParamTestArm loadedArm;
	ParamTestChainStage loadedChainStage;
	ASSERT_TRUE(RocketForge::JsonLoad(armJson, loadedArm).empty());
	ASSERT_TRUE(RocketForge::JsonLoad(chainJson, loadedChainStage).empty());

	ASSERT_EQ(loadedArm.parameterOverrides.size(), size_t(1));
	ASSERT_EQ(loadedArm.parameterOverrides[0].name, std::string("Epochs"));
	ASSERT_EQ(loadedChainStage.parameterOverrides.size(), size_t(1));
	ASSERT_EQ(loadedChainStage.parameterOverrides[0].name, std::string("Epochs"));
}

TEST(ForgeSettings, MigratedCreatedVersionIdFillsAnEmptyCreatedSegmentId) {
	using namespace RocketForgeTraining;

	nlohmann::json stageJson = { { "stageName", "s" }, { "createdSegmentId", "" }, { "createdVersionId", "v1.2" } };
	nlohmann::json settings = {{"stages", nlohmann::json::array({stageJson})}};
	RocketForge::MigrateForgeSettings(settings);
	ASSERT_FALSE(settings["stages"][0].contains("createdVersionId"));

	StageSettings stage;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(settings["stages"][0], stage);
	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(stage.createdSegmentId, "v1.2");
}

TEST(ModelBenchmarkSettings, KickoffSamplingRoundTripsAndDefaultsForLegacyFiles)
{
	ModelBenchmarkSettings settings;
	settings.stochasticKickoff = true;
	settings.kickoffTemperature = 0.65f;
	const auto loaded = DeserializeModelBenchmarkSettings(SerializeModelBenchmarkSettings(settings));
	ASSERT_TRUE(loaded.ok);
	EXPECT_TRUE(loaded.value.stochasticKickoff);
	EXPECT_FLOAT_EQ(loaded.value.kickoffTemperature, 0.65f);

	const auto legacy = DeserializeModelBenchmarkSettings("{}");
	ASSERT_TRUE(legacy.ok);
	EXPECT_FALSE(legacy.value.stochasticKickoff);
	EXPECT_FLOAT_EQ(legacy.value.kickoffTemperature, 0.70f);
}

namespace {

	ParamTestSettings MakeSampleParamTest() {
		ParamTestSettings paramTest;
		paramTest.start.mode = ParamTestStart::Mode::Segment;
		paramTest.start.sourceStage = "example-basic-score";
		paramTest.start.sourceSegmentId = "v1.02";

		StageParameterOverride rewardOverride;
		rewardOverride.kind = StageParameterOverrideKind::RewardWeight;
		rewardOverride.group = "Rewards";
		rewardOverride.name = "VelocityPlayerToBall";
		rewardOverride.value = "0.5";

		ParamTestChainStage first;
		first.stageName = "example-basic-score";
		first.targetTotalTimesteps = 50'000'000;
		first.warmStartPolicy = false;
		first.warmStartIterations = 7;
		first.staticOpponentsEnabled = true;
		first.notes = "first link";
		first.parameterOverrides = { rewardOverride };

		ParamTestChainStage second;
		second.stageName = "tactics";
		second.targetTotalTimesteps = 90'000'000;
		paramTest.chain = { first, second };

		ParamTestArm baseline;
		baseline.name = "baseline";
		ParamTestArm variant;
		variant.name = "higher-weight";
		variant.notes = "doubled";
		variant.parameterOverrides = { rewardOverride };
		variant.segmentIds = { "v2.00", "v2.01" };
		variant.skipped = true;
		paramTest.arms = { baseline, variant };

		return paramTest;
	}

	ForgeSettings MakeParamTestFile() {
		ForgeSettings settings;
		settings.agentName = "example-agent";
		settings.buildName = "V2";
		settings.paramTest = MakeSampleParamTest();

		return settings;
	}

	nlohmann::json SaveToJson(const ForgeSettings& settings) {
		nlohmann::json saved;
		RocketForge::JsonSave(settings, saved);

		return saved;
	}

	ForgeSettingsLoadResult LoadFromText(const std::string& label, const std::string& text) {
		const fs::path path = TempPath(label + ".json");
		{
			std::ofstream out(path);
			out << text;
		}

		ForgeSettingsLoadResult result = LoadForgeSettings(path);
		fs::remove(path);

		return result;
	}
}

TEST(ForgeSettings, ParamTestRoundTripsThroughJson) {
	const ForgeSettings original = MakeParamTestFile();

	ForgeSettings loaded;
	const std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(SaveToJson(original), loaded);
	ASSERT_TRUE(errors.empty());
	ASSERT_TRUE(loaded.paramTest.has_value());

	const ParamTestSettings& expected = *original.paramTest;
	const ParamTestSettings& actual = *loaded.paramTest;
	ASSERT_TRUE(actual.start.mode == ParamTestStart::Mode::Segment);
	ASSERT_EQ(actual.start.sourceStage, expected.start.sourceStage);
	ASSERT_EQ(actual.start.sourceSegmentId, expected.start.sourceSegmentId);

	ASSERT_EQ(actual.chain.size(), expected.chain.size());
	for (size_t i = 0; i < expected.chain.size(); i++) {
		SCOPED_TRACE(expected.chain[i].stageName);
		ASSERT_EQ(actual.chain[i].stageName, expected.chain[i].stageName);
		ASSERT_EQ(actual.chain[i].targetTotalTimesteps, expected.chain[i].targetTotalTimesteps);
		ASSERT_EQ(actual.chain[i].warmStartPolicy, expected.chain[i].warmStartPolicy);
		ASSERT_EQ(actual.chain[i].warmStartIterations, expected.chain[i].warmStartIterations);
		ASSERT_EQ(actual.chain[i].staticOpponentsEnabled, expected.chain[i].staticOpponentsEnabled);
		ASSERT_EQ(actual.chain[i].notes, expected.chain[i].notes);
		ASSERT_EQ(actual.chain[i].parameterOverrides.size(), expected.chain[i].parameterOverrides.size());
	}

	ASSERT_EQ(actual.chain[0].parameterOverrides[0].name, std::string("VelocityPlayerToBall"));
	ASSERT_EQ(actual.chain[0].parameterOverrides[0].value, std::string("0.5"));

	ASSERT_EQ(actual.arms.size(), expected.arms.size());
	for (size_t i = 0; i < expected.arms.size(); i++) {
		SCOPED_TRACE(expected.arms[i].name);
		ASSERT_EQ(actual.arms[i].name, expected.arms[i].name);
		ASSERT_EQ(actual.arms[i].notes, expected.arms[i].notes);
		ASSERT_EQ(actual.arms[i].parameterOverrides.size(), expected.arms[i].parameterOverrides.size());
		ASSERT_EQ(actual.arms[i].segmentIds, expected.arms[i].segmentIds);
		ASSERT_EQ(actual.arms[i].skipped, expected.arms[i].skipped);
	}
}

TEST(ForgeSettings, ParamTestStartModeUsesLowercaseNames) {
	ForgeSettings settings = MakeParamTestFile();
	ASSERT_EQ(SaveToJson(settings)["paramTest"]["start"]["mode"].get<std::string>(), std::string("segment"));

	settings.paramTest->start.mode = ParamTestStart::Mode::New;
	ASSERT_EQ(SaveToJson(settings)["paramTest"]["start"]["mode"].get<std::string>(), std::string("new"));
}

TEST(ForgeSettings, ParamTestBookkeepingIsOnlyWrittenWhenSet) {
	const nlohmann::json saved = SaveToJson(MakeParamTestFile());
	const nlohmann::json& baselineArm = saved["paramTest"]["arms"][0];
	const nlohmann::json& variantArm = saved["paramTest"]["arms"][1];

	ASSERT_FALSE(baselineArm.contains("segmentIds"));
	ASSERT_FALSE(baselineArm.contains("skipped"));
	ASSERT_TRUE(variantArm.contains("segmentIds"));
	ASSERT_TRUE(variantArm.contains("skipped"));
}

TEST(ForgeSettings, ParamTestFileNeverWritesStages) {
	ForgeSettings settings = MakeParamTestFile();
	settings.stages = MakeSampleSettings().stages;
	ASSERT_FALSE(settings.stages.empty());

	const nlohmann::json saved = SaveToJson(settings);
	ASSERT_FALSE(saved.contains("stages"));
	ASSERT_TRUE(saved.contains("paramTest"));
}

TEST(ForgeSettings, QueueFileHasNoParamTestKey) {
	const nlohmann::json saved = SaveToJson(MakeSampleSettings());
	ASSERT_TRUE(saved.contains("stages"));
	ASSERT_FALSE(saved.contains("paramTest"));

	for (const nlohmann::json& stage : saved["stages"])
		ASSERT_FALSE(stage.contains("startsNewChain"));
}

TEST(ForgeSettings, StartsNewChainIsWrittenOnlyWhenTrueAndSurvivesARoundTrip) {
	ForgeSettings settings = MakeSampleSettings();
	settings.stages[1].startsNewChain = true;

	const nlohmann::json saved = SaveToJson(settings);
	ASSERT_FALSE(saved["stages"][0].contains("startsNewChain"));
	ASSERT_TRUE(saved["stages"][1]["startsNewChain"].get<bool>());

	ForgeSettings loaded;
	ASSERT_TRUE(RocketForge::JsonLoad(saved, loaded).empty());
	ASSERT_FALSE(loaded.stages[0].startsNewChain);
	ASSERT_TRUE(loaded.stages[1].startsNewChain);
}

TEST(ForgeSettings, ParamTestOriginIsNotSerialized) {
	ForgeSettings settings = MakeSampleSettings();
	settings.stages[0].paramTestOrigin = ParamTestOrigin{ 1, 2 };

	ForgeSettings loaded;
	ASSERT_TRUE(RocketForge::JsonLoad(SaveToJson(settings), loaded).empty());
	ASSERT_FALSE(loaded.stages[0].paramTestOrigin.has_value());
}

TEST(ForgeSettings, SavesTheCurrentSchemaVersionAndATransferRoundTrips) {
	ForgeSettings queue = MakeSampleSettings();
	ASSERT_EQ(SaveToJson(queue)["schemaVersion"].get<int>(), kForgeSettingsSchemaVersion);

	queue.stages[1].startsNewChain = true;
	queue.stages[0].transfer.emplace();
	queue.stages[0].transfer->teacherAgent = "example-agent";
	queue.stages[0].transfer->teacherCheckpoint = "saved/1000";
	queue.stages[0].transfer->actionMap = { 1, 0 };
	queue.stages[0].transfer->evaluationIntervalSteps = 80'000'000;
	queue.stages[0].transfer->evaluationGamesPerMode = 21;
	queue.stages[0].transfer->evaluationSeconds = 90;
	const nlohmann::json saved = SaveToJson(queue);
	ASSERT_EQ(saved["schemaVersion"].get<int>(), kForgeSettingsSchemaVersion);
	ForgeSettings restored;
	ASSERT_TRUE(RocketForge::JsonLoad(saved, restored).empty());
	ASSERT_EQ(restored.stages[0].transfer->actionMap, queue.stages[0].transfer->actionMap);
	EXPECT_EQ(restored.stages[0].transfer->evaluationIntervalSteps, 80'000'000);
	EXPECT_EQ(restored.stages[0].transfer->evaluationGamesPerMode, 21);
	EXPECT_EQ(restored.stages[0].transfer->evaluationSeconds, 90);
	ASSERT_EQ(restored.stages[0].EffectiveTarget(), queue.stages[0].targetTotalTimesteps);
	restored.stages[0].targetTotalTimesteps = 0;
	EXPECT_EQ(restored.stages[0].EffectiveTarget(), UINT64_MAX);

	const ForgeSettings paramTestFile = MakeParamTestFile();
	ASSERT_EQ(SaveToJson(paramTestFile)["schemaVersion"].get<int>(), kForgeSettingsSchemaVersion);
}

TEST(ForgeSettings, LoadsSupportedSchemas) {
	for (int version : { 1, 2, 3 }) {
		SCOPED_TRACE(version);
		const std::string text = R"({ "schemaVersion": )" + std::to_string(version) + R"(, "agentName": "x", "globals": {}, "stages": [] })";
		ForgeSettingsLoadResult result = LoadFromText("schema_range_" + std::to_string(version), text);
		ASSERT_TRUE(result.ok);
		ASSERT_EQ(result.value.schemaVersion, version);
	}
}

TEST(ForgeSettings, RejectsANewerSchema) {
	ForgeSettingsLoadResult result = LoadFromText("schema_four", R"({ "schemaVersion": 4, "agentName": "x", "globals": {}, "stages": [] })");
	ASSERT_FALSE(result.ok);
}

TEST(ForgeSettings, ValidationAcceptsEverySupportedSchemaVersion) {
	for (int version = kForgeSettingsMinSchemaVersion; version <= kForgeSettingsSchemaVersion; version++) {
		SCOPED_TRACE(version);
		ForgeSettings settings;
		settings.schemaVersion = version;
		settings.agentName = "example-agent";

		for (const std::string& error : ValidateForgeSettings(settings))
			ASSERT_TRUE(error.find("schemaVersion") == std::string::npos) << error;
	}

	ForgeSettings tooNew;
	tooNew.schemaVersion = kForgeSettingsSchemaVersion + 1;
	tooNew.agentName = "example-agent";

	bool reportedSchema = false;
	for (const std::string& error : ValidateForgeSettings(tooNew))
		reportedSchema = reportedSchema || error.find("schemaVersion") != std::string::npos;

	ASSERT_TRUE(reportedSchema);
}

TEST(ForgeSettings, ChainStageRejectsFieldsTheExpansionOwns) {
	const char* ownedKeys[] = { "branchName", "bootstrap", "versionIncrement", "versionOverride", "createdSegmentId", "startsNewChain" };

	for (const char* key : ownedKeys) {
		SCOPED_TRACE(key);
		nlohmann::json saved = SaveToJson(MakeParamTestFile());
		saved["paramTest"]["chain"][1][key] = nlohmann::json::object();

		ForgeSettings loaded;
		const std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(saved, loaded);

		bool namedKey = false;
		for (const RocketForge::JsonError& error : errors)
			namedKey = namedKey || error.ToString().find(key) != std::string::npos;

		ASSERT_TRUE(namedKey);
	}
}

namespace {
	constexpr const char* OVERRIDE_TEST_AGENT_NAME = "test-override-validation-agent";
	constexpr const char* OVERRIDE_TEST_STAGE_NAME = "test-override-validation-stage";
	constexpr const char* OVERRIDE_TEST_REWARD_NAME = "OverrideValidationTouch";

	class OverrideValidationReward : public RLGC::TouchBallReward {
	public:
		std::string GetName() override { return OVERRIDE_TEST_REWARD_NAME; }
	};

	class OverrideValidationStage : public RocketForge::TrainingStage {
	public:
		using TrainingStage::TrainingStage;

		std::vector<RLGC::WeightedReward> GetRewards() const override { return { { new OverrideValidationReward(), 1.f } }; }
	};

	class MissingOptimizerStage : public OverrideValidationStage {
	public:
		explicit MissingOptimizerStage(std::unique_ptr<Agent> agent) : OverrideValidationStage(std::move(agent)) {
			learnerConfig.training.policy.customOptimizer = RocketForge::CustomOptimizerConfig{"NoSuchOptimizer"};
		}
	};

	void RegisterOverrideValidationFixtures() {
		AgentRegistry::RegisterOrReplace(OVERRIDE_TEST_AGENT_NAME, [] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = OVERRIDE_TEST_AGENT_NAME;
			return agent;
		});
		RocketForge::StageRegistry::RegisterOrReplace(
			OVERRIDE_TEST_STAGE_NAME,
			[](std::unique_ptr<Agent> agent) { return std::make_unique<OverrideValidationStage>(std::move(agent)); },
			RocketForge::StageCompatInfo{}
		);
	}

	StageParameterOverride MakeOverride(
		StageParameterOverrideKind kind,
		const std::string& group,
		const std::string& name,
		const std::string& value) {
		StageParameterOverride override;
		override.kind = kind;
		override.group = group;
		override.name = name;
		override.value = value;
		return override;
	}

	StageParameterOverride HyperparameterOverride(const std::string& group, const std::string& name, const std::string& value) {
		return MakeOverride(StageParameterOverrideKind::Hyperparameter, group, name, value);
	}

	StageParameterOverride RewardWeightOverride(const std::string& name, const std::string& value) {
		return MakeOverride(StageParameterOverrideKind::RewardWeight, "Rewards", name, value);
	}

	/** Arms "a", "b", "c" over a two-stage chain of the override test stage, not yet expanded. */
	ForgeSettings MakeValidationParamTest() {
		RegisterOverrideValidationFixtures();

		ParamTestSettings paramTest;
		for (uint64_t target : { 100, 200 }) {
			ParamTestChainStage stage;
			stage.stageName = OVERRIDE_TEST_STAGE_NAME;
			stage.targetTotalTimesteps = target;
			paramTest.chain.push_back(stage);
		}

		for (const char* armName : { "a", "b", "c" }) {
			ParamTestArm arm;
			arm.name = armName;
			paramTest.arms.push_back(arm);
		}

		ForgeSettings settings;
		settings.agentName = OVERRIDE_TEST_AGENT_NAME;
		settings.buildName = "V2";
		settings.paramTest = paramTest;
		return settings;
	}

	std::vector<std::string> ExpandAndValidate(ForgeSettings settings) {
		ExpandParamTest(settings);
		return ValidateForgeSettings(settings);
	}

	std::vector<std::string> ErrorsContaining(const std::vector<std::string>& errors, const std::string& text) {
		std::vector<std::string> matches;
		std::copy_if(errors.begin(), errors.end(), std::back_inserter(matches), [&](const std::string& error) {
			return error.find(text) != std::string::npos;
		});
		return matches;
	}

	std::string ExpandedPrefix(const std::string& armName, int chainStage) {
		return "Arm '" + armName + "', stage " + std::to_string(chainStage) + " (" + OVERRIDE_TEST_STAGE_NAME + "): ";
	}
}

TEST(ForgeSettingsValidation, RejectsUnsupportedPpgSettingsBeforeStartingTheQueue) {
	auto settings = MakeValidationParamTest();
	auto& overrides = settings.paramTest->arms.front().parameterOverrides;

	const auto algorithm = HyperparameterOverride("Training", "Algorithm", "ppg");
	overrides = {algorithm, HyperparameterOverride("PPG", "Policy Epochs", "0")};
	EXPECT_TRUE(AnyErrorContains(ExpandAndValidate(settings), "policyEpochs"));

	overrides = {algorithm, HyperparameterOverride("PPG", "Policy Epochs", "4294967297")};
	EXPECT_TRUE(AnyErrorContains(ExpandAndValidate(settings), "must be at most"));

	overrides = {algorithm, HyperparameterOverride("PPG", "Aux Critic LR", "-0.01")};
	EXPECT_TRUE(AnyErrorContains(ExpandAndValidate(settings), "auxiliary learning rates"));

	overrides = {algorithm, HyperparameterOverride("Training", "Training Precision", "fp16")};
	EXPECT_FALSE(AnyErrorContains(ExpandAndValidate(settings), "FP16"));
}

TEST(ForgeSettingsValidation, RejectsAnUnregisteredOptimizerBeforeStartingTheQueue) {
	ForgeSettings settings = MakeValidationParamTest();
	RocketForge::StageRegistry::RegisterOrReplace(
		OVERRIDE_TEST_STAGE_NAME,
		[](std::unique_ptr<Agent> agent) { return std::make_unique<MissingOptimizerStage>(std::move(agent)); },
		RocketForge::StageCompatInfo{}
	);

	EXPECT_TRUE(AnyErrorContains(ExpandAndValidate(settings), "No optimizer is registered as \"NoSuchOptimizer\""));
}

TEST(ForgeSettingsValidation, RejectsPpoWithoutEpochsBeforeStartingTheQueue) {
	auto settings = MakeValidationParamTest();
	auto& overrides = settings.paramTest->arms.front().parameterOverrides;
	overrides = {HyperparameterOverride("Training", "Epochs", "1")};
	EXPECT_TRUE(ExpandAndValidate(settings).empty());
	overrides = {HyperparameterOverride("Training", "Epochs", "0")};
	EXPECT_TRUE(AnyErrorContains(ExpandAndValidate(settings), "PPO epochs must be at least 1"));
}

TEST(ForgeSettingsValidation, ValidatesControllerBoundsAfterCombiningOverrides) {
	auto settings = MakeValidationParamTest();
	auto& overrides = settings.paramTest->arms.front().parameterOverrides;
	overrides = {
		HyperparameterOverride("Training", "Fisher Min Grad Share", "0.2"),
		HyperparameterOverride("Training", "Fisher Max Grad Share", "0.3")
	};
	EXPECT_TRUE(ExpandAndValidate(settings).empty());
	overrides.pop_back();
	EXPECT_TRUE(AnyErrorContains(ExpandAndValidate(settings), "minimum gradient share"));
	overrides = {
		HyperparameterOverride("Training", "Entropy Controller", "adaptive"),
		HyperparameterOverride("Training", "Entropy Window Timesteps", "0")
	};
	EXPECT_TRUE(AnyErrorContains(ExpandAndValidate(settings), "Entropy Window Timesteps must be positive"));
}

TEST(ForgeSettingsValidation, RejectsAnEntropyWindowTooShortToHoldFourIterations) {
	auto settings = MakeValidationParamTest();
	auto& overrides = settings.paramTest->arms.front().parameterOverrides;
	const auto controller = HyperparameterOverride("Training", "Entropy Controller", "adaptive");
	const auto iteration = HyperparameterOverride("Training", "Timesteps / Iteration", "50000");
	const std::string error = "Entropy Window Timesteps must be at least four times Timesteps / Iteration";

	overrides = {controller, iteration, HyperparameterOverride("Training", "Entropy Window Timesteps", "200000")};
	EXPECT_FALSE(AnyErrorContains(ExpandAndValidate(settings), error));

	overrides = {controller, iteration, HyperparameterOverride("Training", "Entropy Window Timesteps", "199999")};
	EXPECT_TRUE(AnyErrorContains(ExpandAndValidate(settings), error));
}

TEST(ForgeSettingsValidation, BadOverrideInAnArmIsNamedBeforeAnythingRuns) {
	ForgeSettings settings = MakeValidationParamTest();
	ASSERT_TRUE(ExpandAndValidate(settings).empty());

	settings.paramTest->arms[2].parameterOverrides = { HyperparameterOverride("Training", "Epochz", "3") };
	const std::vector<std::string> errors = ExpandAndValidate(settings);

	ASSERT_EQ(errors.size(), 1u);
	ASSERT_EQ(errors[0].rfind(ExpandedPrefix("c", 1), 0), 0u);
	ASSERT_NE(errors[0].find("Epochz"), std::string::npos);
}

TEST(ForgeSettingsValidation, BadOverrideValueIsNamed) {
	ForgeSettings settings = MakeValidationParamTest();
	settings.paramTest->arms[0].parameterOverrides = { HyperparameterOverride("Training", "Epochs", "many") };

	const std::vector<std::string> errors = ExpandAndValidate(settings);
	ASSERT_EQ(errors.size(), 1u);
	ASSERT_EQ(errors[0].rfind(ExpandedPrefix("a", 1), 0), 0u);
	ASSERT_NE(errors[0].find("Training / Epochs"), std::string::npos);
	ASSERT_NE(errors[0].find("\"many\""), std::string::npos);
}

TEST(ForgeSettingsValidation, RewardOverrideMustNameAStageReward) {
	ForgeSettings settings = MakeValidationParamTest();
	settings.paramTest->chain[1].parameterOverrides = { RewardWeightOverride(OVERRIDE_TEST_REWARD_NAME, "2.5") };
	ASSERT_TRUE(ExpandAndValidate(settings).empty());

	settings.paramTest->arms[1].parameterOverrides = { RewardWeightOverride("NoSuchReward", "1") };
	const std::vector<std::string> unknown = ExpandAndValidate(settings);
	ASSERT_EQ(unknown.size(), 1u);
	ASSERT_EQ(unknown[0].rfind(ExpandedPrefix("b", 1), 0), 0u);
	ASSERT_NE(unknown[0].find("NoSuchReward"), std::string::npos);

	settings.paramTest->arms[1].parameterOverrides = { RewardWeightOverride(OVERRIDE_TEST_REWARD_NAME, "lots") };
	const std::vector<std::string> badValue = ExpandAndValidate(settings);
	ASSERT_EQ(badValue.size(), 1u);
	ASSERT_NE(badValue[0].find(OVERRIDE_TEST_REWARD_NAME), std::string::npos);
	ASSERT_NE(badValue[0].find("\"lots\""), std::string::npos);
}

TEST(ForgeSettingsValidation, BadChainOverrideIsReportedOnceForItsChainStage) {
	ForgeSettings settings = MakeValidationParamTest();
	settings.paramTest->chain[1].parameterOverrides = {
		HyperparameterOverride("Training", "Epochz", "3"),
		RewardWeightOverride("NoSuchReward", "1"),
	};

	const std::string prefix = "Chain stage 2 (" + std::string(OVERRIDE_TEST_STAGE_NAME) + "): ";
	const std::vector<std::string> errors = ExpandAndValidate(settings);
	ASSERT_EQ(errors.size(), 2u);
	ASSERT_EQ(errors[0].rfind(prefix, 0), 0u);
	ASSERT_NE(errors[0].find("Epochz"), std::string::npos);
	ASSERT_EQ(errors[1].rfind(prefix, 0), 0u);
	ASSERT_NE(errors[1].find("NoSuchReward"), std::string::npos);
}

TEST(ForgeSettingsValidation, RejectsInactiveHeadSettingsBeforeTheQueueStarts) {
	RegisterOverrideValidationFixtures();
	ForgeSettings settings;
	settings.agentName = OVERRIDE_TEST_AGENT_NAME;
	StageSettings stage;
	stage.stageName = OVERRIDE_TEST_STAGE_NAME;
	stage.targetTotalTimesteps = 100;
	stage.parameterOverrides = {
		HyperparameterOverride("Training", "HL-Gauss Bins", "32"),
		HyperparameterOverride("Training", "HL-Gauss", "false"),
	};
	settings.stages = {stage};
	const auto errors = ValidateForgeSettings(settings);
	ASSERT_EQ(errors.size(), 1u);
	EXPECT_NE(errors.front().find("HL-Gauss"), std::string::npos);
}

TEST(ForgeSettingsValidation, RejectsInvalidGoalCriticSettingsInTheAffectedArm) {
	ForgeSettings settings = MakeValidationParamTest();
	settings.paramTest->chain.resize(1);
	for (const auto& invalid :
		 {HyperparameterOverride("Training", "Goal Critic Beta", "-1"),
		  HyperparameterOverride("Training", "Goal Critic LR", "-0.1"),
		  HyperparameterOverride("Training", "Goal Gamma At Eight Ticks", "1.1")}) {
		SCOPED_TRACE(invalid.name);
		settings.paramTest->arms[1].parameterOverrides = {HyperparameterOverride("Training", "Goal Critic", "true"), invalid};
		const auto errors = ExpandAndValidate(settings);
		ASSERT_EQ(errors.size(), 1u);
		EXPECT_EQ(errors.front(), ExpandedPrefix("b", 1) + "Invalid goal critic beta, learning rate or discount");
	}
}

TEST(ForgeSettingsValidation, RewardLookupAllowsAnArmToSupplyRequiredHeadSettings) {
	class QueueRewardStage : public OverrideValidationStage {
	public:
		using OverrideValidationStage::OverrideValidationStage;

		std::vector<RLGC::WeightedReward> GetRewards() const override {
			if (learnerConfig.sendMetrics)
				return {};
			return OverrideValidationStage::GetRewards();
		}
	};

	ForgeSettings settings = MakeValidationParamTest();
	settings.globals.metricsEnabled = false;
	const std::string stageName = "reward-validation-with-invalid-reach";
	RocketForge::StageRegistry::RegisterOrReplace(
		stageName,
		[](std::unique_ptr<Agent> agent) {
			auto stage = std::make_unique<QueueRewardStage>(std::move(agent));
			stage->learnerConfig.PPO().useReachability.emplace().lossWeight = 0;
			return stage;
		},
		RocketForge::StageCompatInfo{}
	);

	settings.paramTest->chain.resize(1);
	settings.paramTest->arms.resize(1);

	auto& chainStage = settings.paramTest->chain.front();
	chainStage.stageName = stageName;
	chainStage.parameterOverrides = {RewardWeightOverride(OVERRIDE_TEST_REWARD_NAME, "2")};

	const auto errors = ExpandAndValidate(settings);
	ASSERT_EQ(errors.size(), 1u);
	EXPECT_NE(errors.front().find("Reach LR and loss weight"), std::string::npos);

	settings.paramTest->arms.front().parameterOverrides = {HyperparameterOverride("Training", "Reach Loss Weight", "0.5")};
	EXPECT_TRUE(ExpandAndValidate(settings).empty());
}

TEST(ForgeSettingsValidation, RefusesAStageWhoseRewardsAllWeighNothing) {
	RegisterOverrideValidationFixtures();
	ForgeSettings settings;
	settings.agentName = OVERRIDE_TEST_AGENT_NAME;
	settings.globals.metricsEnabled = false;
	StageSettings& entry = settings.stages.emplace_back();
	entry.stageName = OVERRIDE_TEST_STAGE_NAME;
	entry.targetTotalTimesteps = 100;
	EXPECT_TRUE(ValidateForgeSettings(settings).empty());

	entry.parameterOverrides = {RewardWeightOverride(OVERRIDE_TEST_REWARD_NAME, "0")};
	const std::vector<std::string> errors = ValidateForgeSettings(settings);
	ASSERT_EQ(errors.size(), 1u);
	EXPECT_NE(errors.front().find("every reward has a weight of 0"), std::string::npos);
}

TEST(ForgeSettingsValidation, ReportsInvalidSavedSimulatorWithAndWithoutHyperparameters) {
	RegisterOverrideValidationFixtures();
	ForgeSettings settings;
	settings.agentName = OVERRIDE_TEST_AGENT_NAME;
	StageSettings& entry = settings.stages.emplace_back();
	entry.stageName = OVERRIDE_TEST_STAGE_NAME;
	entry.targetTotalTimesteps = 100;
	entry.agentSetupOverride.emplace().trainingEngineVersion = 99;

	for (bool withOverrides : {false, true}) {
		SCOPED_TRACE(withOverrides);
		if (withOverrides)
			entry.parameterOverrides.push_back(HyperparameterOverride("Training", "Epochs", "1"));
		const auto errors = ValidateForgeSettings(settings);
		ASSERT_EQ(errors.size(), 1u);
		EXPECT_EQ(errors.front().find("Stage 1 (" + entry.stageName + "): "), 0u);
		EXPECT_NE(errors.front().find("unsupported simulator"), std::string::npos);
	}
}

TEST(ForgeSettingsValidation, QueueOverridesAreCheckedToo) {
	RegisterOverrideValidationFixtures();

	ForgeSettings settings;
	settings.agentName = OVERRIDE_TEST_AGENT_NAME;

	StageSettings stage;
	stage.stageName = OVERRIDE_TEST_STAGE_NAME;
	stage.targetTotalTimesteps = 100;
	stage.parameterOverrides = {
		HyperparameterOverride("Training", "Epochz", "3"),
		RewardWeightOverride("NoSuchReward", "1"),
	};
	settings.stages = { stage };

	const std::string prefix = "Stage 1 (" + std::string(OVERRIDE_TEST_STAGE_NAME) + "): ";
	const std::vector<std::string> errors = ValidateForgeSettings(settings);
	ASSERT_EQ(errors.size(), 2u);
	ASSERT_EQ(errors[0].rfind(prefix, 0), 0u);
	ASSERT_NE(errors[0].find("Epochz"), std::string::npos);
	ASSERT_EQ(errors[1].rfind(prefix, 0), 0u);
	ASSERT_NE(errors[1].find("NoSuchReward"), std::string::npos);
}

TEST(ForgeSettingsValidation, ArmNamesMustStayDistinctAsBranchNames) {
	ForgeSettings settings = MakeValidationParamTest();
	settings.paramTest->arms[0].name = "lr 1e-4";
	settings.paramTest->arms[1].name = "lr_1e-4";

	const std::vector<std::string> branchErrors = ExpandAndValidate(settings);
	ASSERT_EQ(branchErrors.size(), 1u);
	ASSERT_NE(branchErrors[0].find("'lr 1e-4'"), std::string::npos);
	ASSERT_NE(branchErrors[0].find("'lr_1e-4'"), std::string::npos);

	settings.paramTest->arms[1].name = "lr 1e-4";
	ASSERT_EQ(ErrorsContaining(ExpandAndValidate(settings), "more than once").size(), 1u);

	settings.paramTest->arms[1].name = "";
	ASSERT_EQ(ErrorsContaining(ExpandAndValidate(settings), "Arm 2: name must not be empty").size(), 1u);
}

TEST(ForgeSettingsValidation, StartIsReservedWhenArmsStartFromASegment) {
	ForgeSettings settings = MakeValidationParamTest();
	settings.paramTest->arms[0].name = "start";
	ASSERT_TRUE(ExpandAndValidate(settings).empty());

	settings.paramTest->start = { ParamTestStart::Mode::Segment, OVERRIDE_TEST_STAGE_NAME, "v1.00" };
	const std::vector<std::string> reserved = ExpandAndValidate(settings);
	ASSERT_EQ(reserved.size(), 1u);
	ASSERT_NE(reserved[0].find("reserved"), std::string::npos);

	settings.paramTest->arms[0].name = "a";
	ASSERT_TRUE(ExpandAndValidate(settings).empty());

	settings.paramTest->start.sourceSegmentId.clear();
	ASSERT_EQ(ErrorsContaining(ExpandAndValidate(settings), "requires sourceStage and sourceSegmentId").size(), 1u);
}

TEST(ForgeSettingsValidation, ParamTestNeedsAChainAndAnArm) {
	ForgeSettings allSkipped = MakeValidationParamTest();
	for (ParamTestArm& arm : allSkipped.paramTest->arms)
		arm.skipped = true;
	ASSERT_TRUE(ExpandAndValidate(allSkipped).empty());

	ForgeSettings noChain = MakeValidationParamTest();
	noChain.paramTest->chain.clear();
	const std::vector<std::string> chainErrors = ExpandAndValidate(noChain);
	ASSERT_EQ(chainErrors.size(), 1u);
	ASSERT_NE(chainErrors[0].find("at least one chain stage"), std::string::npos);

	ForgeSettings noArms = MakeValidationParamTest();
	noArms.paramTest->arms.clear();
	const std::vector<std::string> armErrors = ExpandAndValidate(noArms);
	ASSERT_EQ(armErrors.size(), 1u);
	ASSERT_NE(armErrors[0].find("at least one arm"), std::string::npos);
}

TEST(ForgeSettingsValidation, ParamTestCannotSitBesideQueueStages) {
	ForgeSettings settings = MakeValidationParamTest();
	ExpandParamTest(settings);

	StageSettings queueEntry;
	queueEntry.stageName = OVERRIDE_TEST_STAGE_NAME;
	queueEntry.targetTotalTimesteps = 100;
	settings.stages.push_back(queueEntry);

	const std::vector<std::string> errors = ValidateForgeSettings(settings);
	ASSERT_EQ(errors.size(), 1u);
	ASSERT_NE(errors[0].find("a preset holds either stages or paramTest, not both"), std::string::npos);
}

TEST(ForgeSettingsValidation, ChainTargetsMustAscend) {
	ForgeSettings settings = MakeValidationParamTest();
	settings.paramTest->chain[1].targetTotalTimesteps = 100;

	const std::vector<std::string> errors = ExpandAndValidate(settings);
	ASSERT_EQ(errors.size(), 1u);
	ASSERT_EQ(errors[0].rfind("Chain stage 2 (" + std::string(OVERRIDE_TEST_STAGE_NAME) + "): ", 0), 0u);
	ASSERT_NE(errors[0].find("must be greater than"), std::string::npos);

	settings.paramTest->chain[0].targetTotalTimesteps = 0;
	const std::string zeroTarget = "Chain stage 1 (" + std::string(OVERRIDE_TEST_STAGE_NAME) + "): targetTotalTimesteps must be > 0";
	ASSERT_EQ(ErrorsContaining(ExpandAndValidate(settings), zeroTarget).size(), 1u);
}

namespace {

	const char* const STATIC_ON_STAGE = "static-opponents-on-stage";
	const char* const STATIC_OFF_STAGE = "static-opponents-off-stage";
	const char* const STATIC_AGENT = "static-opponents-agent";

	class StaticOnStage : public RocketForge::TrainingStage {
	public:
		explicit StaticOnStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			learnerConfig.opponents.trainAgainstStaticOpponents = true;
		}
	};

	void RegisterStaticOpponentFixtures() {
		AgentRegistry::RegisterOrReplace(STATIC_AGENT, [] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = STATIC_AGENT;
			return agent;
		});
		RocketForge::StageRegistry::RegisterOrReplace(
			STATIC_ON_STAGE,
			[](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<StaticOnStage>(std::move(agent)); },
			RocketForge::StageCompatInfo{}
		);
		RocketForge::StageRegistry::RegisterOrReplace(
			STATIC_OFF_STAGE,
			[](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<RocketForge::TrainingStage>(std::move(agent)); },
			RocketForge::StageCompatInfo{}
		);
	}
}

TEST(ForgeSettings, StaticOpponentsSettingRoundTripsUnsetTrueAndFalse) {
	for (const std::optional<bool> value : {std::optional<bool>(), std::optional<bool>(true), std::optional<bool>(false)}) {
		ForgeSettings settings;
		StageSettings stage;
		stage.stageName = "example-ball-chase";
		stage.staticOpponentsEnabled = value;
		settings.stages.push_back(stage);

		nlohmann::json j;
		RocketForge::JsonSave(settings, j);
		ForgeSettings loaded;
		ASSERT_TRUE(RocketForge::JsonLoad(j, loaded).empty());

		ASSERT_EQ(loaded.stages[0].staticOpponentsEnabled, value);
	}
}

TEST(ForgeSettings, StaticOpponentsSettingAbsentFromFileLoadsAsUnset) {
	nlohmann::json j;
	{
		ForgeSettings settings;
		StageSettings stage;
		stage.stageName = "example-ball-chase";
		stage.staticOpponentsEnabled = true;
		settings.stages.push_back(stage);
		RocketForge::JsonSave(settings, j);
	}
	j["stages"][0].erase("staticOpponentsEnabled");

	ForgeSettings loaded;
	ASSERT_TRUE(RocketForge::JsonLoad(j, loaded).empty());

	ASSERT_FALSE(loaded.stages[0].staticOpponentsEnabled.has_value());
}

TEST(ForgeSettings, StageTrainsAgainstStaticOpponentsFollowsTheStageUnlessSet) {
	RegisterStaticOpponentFixtures();

	ASSERT_TRUE(StageTrainsAgainstStaticOpponents(STATIC_AGENT, STATIC_ON_STAGE, std::nullopt));
	ASSERT_FALSE(StageTrainsAgainstStaticOpponents(STATIC_AGENT, STATIC_OFF_STAGE, std::nullopt));
	ASSERT_FALSE(StageTrainsAgainstStaticOpponents(STATIC_AGENT, STATIC_ON_STAGE, false));
	ASSERT_TRUE(StageTrainsAgainstStaticOpponents(STATIC_AGENT, STATIC_OFF_STAGE, true));
	ASSERT_FALSE(StageTrainsAgainstStaticOpponents(STATIC_AGENT, "no-such-stage", std::nullopt));
	ASSERT_FALSE(StageTrainsAgainstStaticOpponents("no-such-agent", STATIC_ON_STAGE, std::nullopt));
}

TEST(ForgeSettings, CreatedStageKeepsItsOwnWarmStartUnlessTheEntrySetsIt) {
	class OwnWarmStartStage : public RocketForge::TrainingStage {
	public:
		explicit OwnWarmStartStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			learnerConfig.training.warmStart.enabled = false;
			learnerConfig.training.warmStart.iterations = 5;
		}
	};

	RegisterStaticOpponentFixtures();
	const char* const stageName = "forge-settings-own-warm-start";
	RocketForge::StageRegistry::RegisterOrReplace(
		stageName,
		[](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<OwnWarmStartStage>(std::move(agent)); },
		RocketForge::StageCompatInfo{}
	);

	StageSettings entry;
	entry.stageName = stageName;
	const auto unset = CreateTrainingStage(STATIC_AGENT, stageName, GlobalSettings{}, entry);
	entry.warmStartPolicy = true;
	entry.warmStartIterations = 7;
	const auto set = CreateTrainingStage(STATIC_AGENT, stageName, GlobalSettings{}, entry);

	ASSERT_TRUE(unset && set);
	EXPECT_FALSE(unset->learnerConfig.training.warmStart.enabled);
	EXPECT_EQ(unset->learnerConfig.training.warmStart.iterations, 5);
	EXPECT_TRUE(set->learnerConfig.training.warmStart.enabled);
	EXPECT_EQ(set->learnerConfig.training.warmStart.iterations, 7);

	EXPECT_EQ(StageWarmStart(STATIC_AGENT, stageName).iterations, 5);
	EXPECT_EQ(StageWarmStart(STATIC_AGENT, "no-such-stage").iterations, RocketForge::WarmStartConfig{}.iterations);
}

TEST(ForgeSettings, CreatedStageAppliesExecutionOverridesOverTheEntry) {
	RegisterStaticOpponentFixtures();
	StageSettings entry;
	entry.stageName = STATIC_ON_STAGE;
	entry.parameterOverrides = {{StageParameterOverrideKind::Hyperparameter, "Training", "Micro Batch Size", "25000"}};

	GlobalSettings globals;
	globals.executionOverrides = {{StageParameterOverrideKind::Hyperparameter, "Training", "Micro Batch Size", "50000"}};

	auto stage = CreateTrainingStage(STATIC_AGENT, STATIC_ON_STAGE, globals, entry);

	ASSERT_TRUE(stage);
	EXPECT_EQ(stage->learnerConfig.rollout.microBatchSize, 50000);
}

TEST(ForgeSettings, CreatedStageKeepsItsOwnStaticOpponentsUnlessTheEntrySetsThem) {
	RegisterStaticOpponentFixtures();
	StageSettings entry;
	entry.stageName = STATIC_ON_STAGE;

	auto unset = CreateTrainingStage(STATIC_AGENT, STATIC_ON_STAGE, GlobalSettings{}, entry);
	entry.staticOpponentsEnabled = false;
	auto off = CreateTrainingStage(STATIC_AGENT, STATIC_ON_STAGE, GlobalSettings{}, entry);

	ASSERT_TRUE(unset && off);
	ASSERT_TRUE(unset->learnerConfig.opponents.trainAgainstStaticOpponents);
	ASSERT_FALSE(off->learnerConfig.opponents.trainAgainstStaticOpponents);
}
