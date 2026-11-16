#include <gtest/gtest.h>

#include "TestSupport.h"

#include "ParamTesting/ParamTestExpansion.h"
#include "Settings/ForgeSettings.h"
#include "StageRegistry.h"
#include "TrainingStage.h"

#include <GigaLearnInfer/AgentRegistry.h>
#include <GigaLearnInfer/JsonArchive.h>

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
		s.globals.pruneSourceCheckpoints = true;
		s.globals.persistSegmentSnapshotsDuringTraining = true;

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

	ASSERT_TRUE(GGL::JsonSaveToFile(original, path));
	ForgeSettingsLoadResult loaded = LoadForgeSettings(path);
	ASSERT_TRUE(loaded.ok);

	ASSERT_EQ(loaded.value.agentName, original.agentName);
	ASSERT_EQ(loaded.value.buildName, original.buildName);
	ASSERT_EQ(loaded.value.globals.metricsEnabled, original.globals.metricsEnabled);
	ASSERT_EQ(loaded.value.globals.pruneSourceCheckpoints, original.globals.pruneSourceCheckpoints);
	ASSERT_EQ(
		loaded.value.globals.persistSegmentSnapshotsDuringTraining,
		original.globals.persistSegmentSnapshotsDuringTraining);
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
		ASSERT_TRUE(GGL::JsonSaveToFile(original, path));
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
	GGL::JsonSave(loaded.value, saved);
	EXPECT_FALSE(saved.at("globals").contains("engineVersion"));

	fs::remove(path);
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
	original.eloRangeConfidence = 0.99f;
	original.maxEloUncertaintyRange = 25.0f;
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
	ASSERT_TRUE(GGL::JsonSaveToFile(original, path));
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
	ASSERT_EQ(loaded.value.eloRangeConfidence, 0.99f);
	ASSERT_EQ(loaded.value.maxEloUncertaintyRange, 25.0f);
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
	StageSettings a; a.stageName = "example-ball-chase"; a.targetTotalTimesteps = 100;
	StageSettings b; b.stageName = "tactics";            b.targetTotalTimesteps = 50;
	s.stages = { a, b };
	auto errors = ValidateForgeSettings(s);
	ASSERT_FALSE(errors.empty());
}

TEST(ForgeSettings, ValidationAllowsDuplicateStageNames) {
	RocketForge::StageRegistry::Register(
		"test-duplicate-stage",
		nullptr,
		RocketForge::StageCompatInfo{});
	AgentRegistry::Register(
		"test-settings-agent",
		[]() { return std::make_unique<Agent>(); });

	ForgeSettings s;
	s.schemaVersion = kForgeSettingsSchemaVersion;
	s.agentName     = "test-settings-agent";
	StageSettings a; a.stageName = "test-duplicate-stage"; a.targetTotalTimesteps = 100;
	StageSettings b; b.stageName = "test-duplicate-stage"; b.targetTotalTimesteps = 200;
	s.stages = { a, b };
	auto errors = ValidateForgeSettings(s);
	ASSERT_TRUE(errors.empty());
}

namespace {
	ForgeSettings MakeChainValidationSettings(std::vector<uint64_t> targets) {
		ForgeSettings settings;
		settings.schemaVersion = kForgeSettingsSchemaVersion;
		settings.agentName = "example-agent";

		for (uint64_t target : targets) {
			StageSettings stage;
			stage.stageName = "example-ball-chase";
			stage.targetTotalTimesteps = target;
			settings.stages.push_back(stage);
		}
		return settings;
	}

	bool AnyErrorContains(const std::vector<std::string>& errors, const std::string& text) {
		return std::any_of(errors.begin(), errors.end(), [&](const std::string& error) { return error.find(text) != std::string::npos; });
	}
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
	stage.stageName = "example-ball-chase";
	stage.targetTotalTimesteps = 1000000;
	stage.branchName = "experiment";
	stage.versionIncrement = VersionIncrement::Major;
	stage.versionOverride = GGL::SegmentVersionNumber{ 3, 1 };
	stage.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
	stage.bootstrap.sourceStage = "other-stage";
	stage.parameterOverrides.push_back({ StageParameterOverrideKind::RewardWeight, "Rewards", "TouchBall", "2.5" });
	stage.createdSegmentId = "v3.1";
	settings.stages.push_back(stage);

	nlohmann::json j;
	GGL::JsonSave(settings, j);

	// Spot-check exact on-disk key names (backward compatibility).
	ASSERT_EQ(j["stages"][0]["stageName"].get<std::string>(), "example-ball-chase");
	ASSERT_EQ(j["stages"][0]["versionIncrement"].get<std::string>(), "major");
	ASSERT_EQ(j["stages"][0]["bootstrap"]["mode"].get<std::string>(), "loadFromOtherStage");
	ASSERT_EQ(j["stages"][0]["versionOverride"]["major"].get<int>(), 3);
	ASSERT_EQ(j["stages"][0]["parameterOverrides"][0]["kind"].get<std::string>(), "rewardWeight");
	ASSERT_TRUE(j["stages"][0]["bootstrap"]["sourceVersionId"].is_null());   // empty string -> null

	ForgeSettings loaded;
	std::vector<std::string> errors = GGL::JsonLoad(j, loaded);
	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(loaded.stages[0].branchName, "experiment");
	ASSERT_TRUE(loaded.stages[0].versionOverride.has_value());
	ASSERT_EQ(loaded.stages[0].versionOverride->minor, 1);
	ASSERT_EQ(loaded.stages[0].parameterOverrides.size(), size_t(1));
}

TEST(ForgeSettings, LegacyCreatedVersionIdWinsWhenPrimaryIsEmptyString) {
	using namespace RocketForgeTraining;

	// The old loader fell back to the legacy key whenever the resulting VALUE was empty,
	// not only when the primary key was absent — an explicit empty "createdSegmentId" must
	// still defer to "createdVersionId".
	nlohmann::json stageJson = { { "stageName", "s" }, { "createdSegmentId", "" }, { "createdVersionId", "v1.2" } };

	StageSettings stage;
	std::vector<std::string> errors = GGL::JsonLoad(stageJson, stage);
	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(stage.createdSegmentId, "v1.2");
}

TEST(ForgeSettings, PerformanceCoresOnlyRoundTripsAndDefaultsOff) {
	using namespace RocketForgeTraining;

	GlobalSettings defaults;
	ASSERT_FALSE(defaults.performanceCoresOnly);

	GlobalSettings enabled;
	enabled.performanceCoresOnly = true;

	nlohmann::json saved;
	GGL::JsonSave(enabled, saved);
	ASSERT_TRUE(saved["performanceCoresOnly"].get<bool>());

	GlobalSettings reloaded;
	ASSERT_TRUE(GGL::JsonLoad(saved, reloaded).empty());
	ASSERT_TRUE(reloaded.performanceCoresOnly);

	nlohmann::json withoutKey = { { "metricsEnabled", false } };
	GlobalSettings loadedWithoutKey;
	GGL::JsonLoad(withoutKey, loadedWithoutKey);
	ASSERT_FALSE(loadedWithoutKey.performanceCoresOnly);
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
		paramTest.start.sourceStage = "example-ball-chase";
		paramTest.start.sourceSegmentId = "v1.02";

		StageParameterOverride rewardOverride;
		rewardOverride.kind = StageParameterOverrideKind::RewardWeight;
		rewardOverride.group = "Rewards";
		rewardOverride.name = "VelocityPlayerToBall";
		rewardOverride.value = "0.5";

		ParamTestChainStage first;
		first.stageName = "example-ball-chase";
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
		GGL::JsonSave(settings, saved);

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
	const std::vector<std::string> errors = GGL::JsonLoad(SaveToJson(original), loaded);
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
	ASSERT_TRUE(GGL::JsonLoad(saved, loaded).empty());
	ASSERT_FALSE(loaded.stages[0].startsNewChain);
	ASSERT_TRUE(loaded.stages[1].startsNewChain);
}

TEST(ForgeSettings, ParamTestOriginIsNotSerialized) {
	ForgeSettings settings = MakeSampleSettings();
	settings.stages[0].paramTestOrigin = ParamTestOrigin{ 1, 2 };

	ForgeSettings loaded;
	ASSERT_TRUE(GGL::JsonLoad(SaveToJson(settings), loaded).empty());
	ASSERT_FALSE(loaded.stages[0].paramTestOrigin.has_value());
}

TEST(ForgeSettings, SchemaVersionFollowsTheFeaturesInUse) {
	ForgeSettings queue = MakeSampleSettings();
	ASSERT_EQ(RequiredSchemaVersion(queue), 1);
	ASSERT_EQ(SaveToJson(queue)["schemaVersion"].get<int>(), 1);

	queue.stages[1].startsNewChain = true;
	ASSERT_EQ(RequiredSchemaVersion(queue), 2);
	ASSERT_EQ(SaveToJson(queue)["schemaVersion"].get<int>(), 2);

	const ForgeSettings paramTestFile = MakeParamTestFile();
	ASSERT_EQ(RequiredSchemaVersion(paramTestFile), 2);
	ASSERT_EQ(SaveToJson(paramTestFile)["schemaVersion"].get<int>(), 2);
}

TEST(ForgeSettings, LoadsSchemaOneAndTwoFiles) {
	for (int version : { 1, 2 }) {
		SCOPED_TRACE(version);
		const std::string text = R"({ "schemaVersion": )" + std::to_string(version) + R"(, "agentName": "x", "globals": {}, "stages": [] })";
		ForgeSettingsLoadResult result = LoadFromText("schema_range_" + std::to_string(version), text);
		ASSERT_TRUE(result.ok);
		ASSERT_EQ(result.value.schemaVersion, version);
	}
}

TEST(ForgeSettings, RejectsANewerSchema) {
	ForgeSettingsLoadResult result = LoadFromText("schema_three", R"({ "schemaVersion": 3, "agentName": "x", "globals": {}, "stages": [] })");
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
		const std::vector<std::string> errors = GGL::JsonLoad(saved, loaded);

		bool namedKey = false;
		for (const std::string& error : errors)
			namedKey = namedKey || error.find(key) != std::string::npos;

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

	void RegisterOverrideValidationFixtures() {
		AgentRegistry::Register(OVERRIDE_TEST_AGENT_NAME, [] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = OVERRIDE_TEST_AGENT_NAME;
			return agent;
		});
		RocketForge::StageRegistry::Register(
			OVERRIDE_TEST_STAGE_NAME,
			[](std::unique_ptr<Agent> agent) { return std::make_unique<OverrideValidationStage>(std::move(agent)); },
			RocketForge::StageCompatInfo{});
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
