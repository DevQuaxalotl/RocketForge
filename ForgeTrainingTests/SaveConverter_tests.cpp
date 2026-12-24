#include <gtest/gtest.h>

#include "TestSupport.h"

#include "SaveConverter/SaveConverter.h"
#include "SaveConverter/SaveMigrationSteps.h"
#include "SaveConverter/SettingsMigrations.h"
#include "Storage/BuildStorage.h"
#include "ModelBenchmark/CheckpointFingerprint.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <RocketForgeLearner/Ratings/MmrScale.h>
#include <RocketForgeLearner/Versions/PolicyCompatibility.h>
#include <RocketForgeLearner/Ratings/SkillTrackerConfig.h>
#include <RocketForgeLearner/Optimizers/ModelOptimizerSettings.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RocketForgeLearner/Training/InputAffine.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	json SchemaOneRecord(const char* obsBuilderType, const char* actionParserType, const char* policyKey) {
		return {
			{"schema_version", 1},
			{"tick_skip", 8},
			{"obs_builder_type", obsBuilderType},
			{"action_parser_type", actionParserType},
			{"action_parser_policy_key", policyKey},
		};
	}

	void WriteJson(const fs::path& path, const json& value) {
		fs::create_directories(path.parent_path());
		std::ofstream(path) << value.dump(2);
	}

	json ReadJson(const fs::path& path) {
		std::ifstream file(path);
		return json::parse(file);
	}

	void Touch(const fs::path& path) {
		fs::create_directories(path.parent_path());
		std::ofstream(path) << "x";
	}

	/** A Models folder in format 1: a build registry, one checkpoint with twin critics and a recent version of each kind. */
	fs::path WriteFormatOneModels() {
		const fs::path models = RocketForgeTests::TestTempDir("format-one") / "Models";
		WriteJson(models / "builds.json", {{"schema_version", 1}, {"builds", json::array()}});

		const fs::path checkpoint = models / "Main" / "segments" / "v1.00_stage" / "checkpoints" / "1000";
		WriteJson(checkpoint / "RUNNING_STATS.json", {{"total_timesteps", 1000}, {"twin_critics", true}});
		Touch(checkpoint / "CRITIC.lt");
		Touch(checkpoint / "CRITIC2.lt");

		const fs::path versions = models / "Main" / "recent_policy_versions";
		WriteJson(
			versions / "v1.00_500" / "STATS.json",
			{{"timesteps", 500}, {"policy_compatibility", SchemaOneRecord("class A", "class B", "class B")}}
		);
		WriteJson(versions / "v1.00_600" / "STATS.json", {{"timesteps", 600}});
		return models;
	}
}

TEST(SaveConverter, WindowsAndLinuxRecordsMigrateToTheSameRecord) {
	json windows = SchemaOneRecord("class RLGC::DefaultObsPadded", "class RLGC::DefaultAction", "class RLGC::DefaultAction");
	json linuxRecord = SchemaOneRecord("N4RLGC16DefaultObsPaddedE", "N4RLGC13DefaultActionE", "N4RLGC13DefaultActionE");

	EXPECT_TRUE(RocketForge::MigratePolicyCompatibility(windows));
	EXPECT_TRUE(RocketForge::MigratePolicyCompatibility(linuxRecord));

	EXPECT_EQ(windows, linuxRecord);
	EXPECT_EQ(windows.at("schema_version"), RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION);
	EXPECT_EQ(windows.at("obs_builder_type"), "DefaultObsPadded");
	EXPECT_EQ(windows.at("action_parser_policy_key"), "DefaultAction");
	EXPECT_FALSE(windows.contains("action_parser_type"));
}

TEST(SaveConverter, KeepsAPolicyKeyTheParserChoseItself) {
	json record = SchemaOneRecord("class RLGC::DefaultObs", "class NectoAction", "RLBotPack.NectoAction.v1");

	RocketForge::MigratePolicyCompatibility(record);

	EXPECT_EQ(record.at("action_parser_policy_key"), "RLBotPack.NectoAction.v1");
}

TEST(SaveConverter, LeavesCurrentAndNewerCompatibilityRecordsUntouched) {
	json current = {{"schema_version", RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION}, {"obs_builder_type", "class Kept::AsIs"}};
	json newer = {{"schema_version", RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION + 1}, {"obs_builder_type", "class Kept::AsIs"}};
	const json currentBefore = current, newerBefore = newer;

	EXPECT_TRUE(RocketForge::MigratePolicyCompatibility(current));
	EXPECT_FALSE(RocketForge::MigratePolicyCompatibility(newer));
	EXPECT_EQ(current, currentBefore);
	EXPECT_EQ(newer, newerBefore);
}

TEST(SaveConverter, SchemaTwoModelsDropTheirOptimizerType) {
	json record = {
		{"schema_version", 2},
		{"tick_skip", 8},
		{"models",
		 json::array({
			 {{"name", "policy"}, {"num_inputs", 4}, {"optimizer_type", 5}},
			 {{"name", "shared_head"}, {"num_inputs", 4}, {"optimizer_type", 0}},
		 })},
	};

	EXPECT_TRUE(RocketForge::MigratePolicyCompatibility(record));

	EXPECT_EQ(record.at("schema_version"), RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION);
	for (const json& model : record.at("models")) {
		EXPECT_FALSE(model.contains("optimizer_type")) << model.dump();
		EXPECT_EQ(model.at("num_inputs"), 4);
	}
}

TEST(SaveConverter, SavedPoliciesMatchWhicheverClassTheirParserHad) {
	json original = {{"schema_version", 3}, {"action_parser_type", "DefaultAction"}, {"action_parser_policy_key", "DefaultAction"}};
	json renamed = original;
	renamed["action_parser_type"] = "DefaultActionV2";

	EXPECT_TRUE(RocketForge::MigratePolicyCompatibility(original));
	EXPECT_TRUE(RocketForge::MigratePolicyCompatibility(renamed));

	EXPECT_EQ(original, renamed);
	EXPECT_EQ(original.at("schema_version"), RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION);
	EXPECT_EQ(original.at("action_parser_policy_key"), "DefaultAction");
}

TEST(SaveConverter, TwinCriticsBecomeACount) {
	const json recorded = {{"critic_networks", 1}, {"goal_critic", false}};
	for (const auto& [before, networks] : std::vector<std::pair<json, int>>{
			 {{{"twin_critics", true}}, 2},
			 {{{"twin_critics", false}}, 1},
			 {{{"twin_critics", true}, {"critic_networks", 3}}, 3},
			 {{{"twin_critics", true}, {"critic_networks", 0}}, 2},
		 }) {
		json stats = before;
		RocketForge::MigrateRunningStats(stats, RocketForgeTests::TestTempDir("empty"));
		EXPECT_EQ(stats, json({{"critic_networks", networks}, {"goal_critic", false}})) << before.dump();

		RocketForge::MigrateRunningStats(stats, RocketForgeTests::TestTempDir("empty"));
		EXPECT_EQ(stats.at("critic_networks"), networks);
	}
}

TEST(SaveConverter, RunningStatsRecordTheLayoutTheirFilesShow) {
	const fs::path folder = RocketForgeTests::TestTempDir("layout");
	Touch(folder / "CRITIC.lt");
	Touch(folder / "CRITIC2_OPTIM.lt");
	Touch(folder / "CRITIC3.lt");
	Touch(folder / "GOAL_CRITIC.lt");

	json stats = json::object();
	RocketForge::MigrateRunningStats(stats, folder);

	EXPECT_EQ(stats.at("critic_networks"), 3);
	EXPECT_EQ(stats.at("goal_critic"), true);
}

TEST(SaveConverter, StatisticsKeysAreRewritten) {
	json stats = {
		{"critic_networks", 1},
		{"goal_critic", false},
		{"obs_stat", {{"mean", {1.0}}, {"var", {2.0}}, {"count", 3}}},
		{"return_stat", {{"mean", 4.0}, {"var", 5.0}, {"count", 6}}},
	};
	RocketForge::MigrateRunningStats(stats, RocketForgeTests::TestTempDir("empty"));

	EXPECT_EQ(stats.at("obs_stat"), json({{"means", {1.0}}, {"vars", {2.0}}, {"count", 3}}));
	EXPECT_EQ(stats.at("return_stat"), json({{"mean", 4.0}, {"var", 5.0}, {"count", 6}}));
}

TEST(SaveConverter, EntropyVersionOneSplitsItsIdentityAndWidensFloats) {
	const json settings =
		{{"min_coefficient", static_cast<double>(0.001f)}, {"max_coefficient", static_cast<double>(0.05f)}, {"window_updates", 48}};
	json stats = {
		{"entropy_controller",
		 {{"version", 1}, {"identity", R"(["stage",{"nested":1}])" + settings.dump()}, {"coefficient", static_cast<double>(0.05f)}}}
	};

	RocketForge::MigrateRunningStats(stats, RocketForgeTests::TestTempDir("empty"));

	const json& controller = stats.at("entropy_controller");
	EXPECT_EQ(controller.at("version"), 2);
	EXPECT_EQ(controller.at("identity"), R"(["stage",{"nested":1}])");
	EXPECT_EQ(controller.at("settings"), json({{"min_coefficient", 0.001}, {"max_coefficient", 0.05}, {"window_updates", 48}}));
	EXPECT_EQ(controller.at("coefficient"), 0.05);
}

TEST(SaveConverter, ControllerCalibrationsKeepOnlyTheirPolicyIdentity) {
	const std::string policy = R"([["shared_head",4],["policy",8,[256],"encoder"]])";
	json stats = {
		{"entropy_controller",
		 {{"version", 2},
		  {"identity", R"(["stage","v1.04",0.998,["reachability",false],["shared_head",4],["policy",8,[256],"encoder"]])"},
		  {"coefficient", 0.03},
		  {"settings", {{"mode", "adaptive"}, {"window_updates", 48}}}}},
		{"fisher_controller",
		 {{"version", 2},
		  {"identity", R"(["stage","v1.04",1.0,["shared_head",4],["policy",8,[256],"encoder"]])"},
		  {"coefficient", 0.0002},
		  {"settings", {{"control", "adaptive"}}}}},
	};

	RocketForge::MigrateControllerCalibrations(stats);

	const json& entropy = stats.at("entropy_controller");
	EXPECT_EQ(entropy.at("version"), 3);
	EXPECT_EQ(entropy.at("identity"), policy);
	EXPECT_EQ(entropy.at("calibrated"), true);
	EXPECT_FALSE(entropy.contains("settings"));
	EXPECT_EQ(entropy.at("coefficient"), 0.03);

	const json& fisher = stats.at("fisher_controller");
	EXPECT_EQ(fisher.at("version"), 3);
	EXPECT_EQ(fisher.at("identity"), policy);
	EXPECT_FALSE(fisher.contains("calibrated"));
	EXPECT_FALSE(fisher.contains("settings"));

	// A shadow run's coefficient was never calibrated, so no adaptive stage restores it.
	json shadow = {{"entropy_controller", {{"version", 2}, {"identity", policy}, {"settings", {{"mode", "shadow"}}}}}};
	RocketForge::MigrateControllerCalibrations(shadow);
	EXPECT_EQ(shadow.at("entropy_controller").at("calibrated"), false);

	// Converting again changes nothing.
	const json converted = stats;
	RocketForge::MigrateControllerCalibrations(stats);
	EXPECT_EQ(stats, converted);
}

TEST(SaveConverter, ImportedManifestsCountCriticFilesAndClearNulls) {
	json files = {{"critic", true}, {"critic_optim", true}, {"critic2", true}, {"critic2_optim", false}, {"twin_critics", true}};
	json manifest = {{"files", files}, {"name", "ExampleBot"}, {"source_path", nullptr}, {"imported_at", nullptr}};
	RocketForge::MigrateImportedModelManifest(manifest);

	const json expectedFiles =
		{{"critic", true}, {"critic_optim", true}, {"critic_networks", 2}, {"critic_network_files", 2}, {"critic_network_optim_files", 1}};
	EXPECT_EQ(manifest.at("files"), expectedFiles);
	EXPECT_EQ(manifest.at("source_path"), "");
	EXPECT_EQ(manifest.at("imported_at"), "");
	EXPECT_EQ(manifest.at("name"), "ExampleBot");

	RocketForge::MigrateImportedModelManifest(manifest);
	EXPECT_EQ(manifest.at("files"), expectedFiles);
}

namespace {
	/** A training_setup.json with an agent setup in the current form and these hyperparameters. */
	json TrainingSetupWith(const json& hyperparameters) {
		RocketForge::AgentSetupSnapshot setup;
		setup.obsBuilderName = "AdvancedObs";
		setup.actionParserName = "DefaultAction";
		setup.trainingEngineVersion = 3;
		return {
			{"agent", "example-agent"},
			{"engine_version", 3},
			{"agent_setup", RocketForge::AgentSetupSnapshotToJson(setup)},
			{"hyperparameters", hyperparameters}
		};
	}

	json Parameter(const std::string& name, const std::string& value) {
		return {{"group", "Training"}, {"name", name}, {"value", value}};
	}
}

TEST(SaveConverter, PrecisionFlagsBecomeOneSettingAndRetiredSettingsGo) {
	const auto precisionAfter = [](const json& hyperparameters) {
		json snapshot = TrainingSetupWith(hyperparameters);
		RocketForge::MigrateTrainingSetup(snapshot);
		std::vector<std::string> names;
		std::string precision;
		for (const json& parameter : snapshot.at("hyperparameters")) {
			names.push_back(parameter.at("name"));
			if (parameter.at("name") == "Training Precision")
				precision = parameter.at("value");
		}
		EXPECT_EQ(std::count(names.begin(), names.end(), "Training Precision"), 1);
		EXPECT_EQ(std::find(names.begin(), names.end(), "Use Half Precision"), names.end());
		return precision;
	};

	EXPECT_EQ(
		precisionAfter(json::array({Parameter("Use Half Precision", "true"), Parameter("Use Half Precision Training", "true")})),
		"BF16"
	);
	EXPECT_EQ(precisionAfter(json::array({Parameter("Auto BF16/FP16 Training", "true")})), "FP32");
	EXPECT_EQ(precisionAfter(json::array({Parameter("Auto BF16/FP16 Training", "true"), Parameter("Use FP16 Training", "true")})), "FP16");
	EXPECT_EQ(precisionAfter(json::array({Parameter("Use FP16 Training", "true"), Parameter("Auto BF16/FP16 Training", "true")})), "FP16");
	// A setup with no precision trained at the FP32 default, which the converter records.
	EXPECT_EQ(precisionAfter(json::array({Parameter("Use BF16 Inference", "true"), Parameter("Epochs", "2")})), "FP32");
}

TEST(SaveConverter, RatingDriftMovesToTheMmrScale) {
	json snapshot = TrainingSetupWith(json::array({{{"group", "Skill Test"}, {"name", "Rating Drift Per 100M"}, {"value", "50"}}}));
	RocketForge::MigrateTrainingSetup(snapshot);

	const json& drift = snapshot.at("hyperparameters").at(0);
	EXPECT_EQ(drift.at("name"), "MMR Drift Per 100M");
	EXPECT_NEAR(std::stod(drift.at("value").get<std::string>()), 50 * RocketForge::LEGACY_MMR_MULTIPLIER, 1e-3);

	std::vector<RocketForgeTraining::StageParameterOverride> overrides = {
		{.group = "Skill Test", .name = "Rating Drift Per 100M", .value = "50"}
	};
	RocketForge::MigrateHyperparameterOverrides(overrides);
	ASSERT_EQ(overrides.size(), size_t(1));
	EXPECT_EQ(overrides[0].name, "MMR Drift Per 100M");
	EXPECT_EQ(overrides[0].value, drift.at("value").get<std::string>());
}

TEST(SaveConverter, ARetiredRewardsWeightGoesToTheRewardThatReplacedIt) {
	using RocketForgeTraining::StageParameterOverrideKind;
	std::vector<RocketForgeTraining::StageParameterOverride> overrides = {
		{.kind = StageParameterOverrideKind::RewardWeight, .name = "TouchBallRewardV2", .value = "0.5"},
		{.kind = StageParameterOverrideKind::RewardWeight, .name = "MyTouchBallRewardV2", .value = "2"},
	};

	RocketForge::MigrateHyperparameterOverrides(overrides);

	ASSERT_EQ(overrides.size(), size_t(2));
	EXPECT_EQ(overrides[0].name, "TouchBallReward");
	EXPECT_EQ(overrides[0].value, "0.5");
	EXPECT_EQ(overrides[1].name, "MyTouchBallRewardV2");
}

TEST(SaveConverter, AgentWideSetupsRecordTheirAuxiliaryActivations) {
	json snapshot = TrainingSetupWith(json::array({Parameter("Reachability", "true"), Parameter("Self Imitation", "false")}));
	json& setup = snapshot.at("agent_setup");
	setup.erase("default_activation");
	setup["activation_type"] = 0;
	RocketForge::MigrateTrainingSetup(snapshot);

	const json expected = json::array({
		Parameter("Reachability", "true"),
		Parameter("Reach Activation", "LEAKY_RELU"),
		Parameter("Self Imitation", "false"),
		Parameter("Training Precision", "FP32"),
	});
	EXPECT_EQ(snapshot.at("hyperparameters"), expected);
	EXPECT_EQ(snapshot.at("agent_setup").at("default_activation"), "RELU");

	const json converted = snapshot;
	RocketForge::MigrateTrainingSetup(snapshot);
	EXPECT_EQ(snapshot, converted);
}

TEST(SaveConverter, UnrecordedSimulatorsBecomeV2AndMissingSetupsComeFromTheAgent) {
	json snapshot = TrainingSetupWith(json::array());
	snapshot.erase("engine_version");
	json& setup = snapshot.at("agent_setup");
	setup.erase("training_engine_version");
	setup.erase("action_delay");
	setup.erase("car_config");
	setup["tick_skip"] = 4;
	RocketForge::MigrateTrainingSetup(snapshot);
	EXPECT_EQ(snapshot.at("engine_version"), 2);
	EXPECT_EQ(snapshot.at("agent_setup").at("training_engine_version"), 2);
	EXPECT_EQ(snapshot.at("agent_setup").at("action_delay"), 3);
	EXPECT_TRUE(RocketForge::AgentSetupSnapshotFromJson(snapshot.at("agent_setup")));

	json missing = {{"agent", "no-such-agent"}, {"engine_version", 3}};
	EXPECT_THROW(RocketForge::MigrateTrainingSetup(missing), std::runtime_error);
}

TEST(SaveConverter, SegmentsRecordTheHashOfTheirConvertedSetup) {
	const fs::path segment = RocketForgeTests::TestTempDir("segment-hash") / "Models" / "Main" / "segments" / "v1.00_stage";
	json setup = TrainingSetupWith(json::array({Parameter("Use Half Precision Training", "true")}));
	WriteJson(segment / "training_setup.json", setup);
	WriteJson(segment / "segment.json", {{"segment_id", "v1.00"}, {"setup_hash", "0000000000000000"}});

	RocketForge::ConvertSaves(segment.parent_path().parent_path().parent_path());

	RocketForge::TrainingSetupSnapshot converted;
	ASSERT_TRUE(RocketForge::JsonLoad(ReadJson(segment / "training_setup.json"), converted).empty());
	EXPECT_EQ(ReadJson(segment / "segment.json").at("setup_hash"), RocketForgeTraining::BuildStorage::MakeSetupHash(converted));
}

TEST(SaveConverter, TheDecomposedCriticSwitchBecomesTheCriticValueHeads) {
	struct Case {
		const char* label;
		bool decomposed;
	};

	const Case cases[] = {
		{"decomposed", true},
		{"combined", false},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		json setup = TrainingSetupWith(json::array()).at("agent_setup");
		setup["decomposed_critic"] = testCase.decomposed;
		RocketForge::MigrateCriticSetup(setup);

		EXPECT_FALSE(setup.contains("decomposed_critic"));
		EXPECT_EQ(setup.contains("critic_value_heads"), testCase.decomposed);

		const std::optional<RocketForge::AgentSetupSnapshot> loaded = RocketForge::AgentSetupSnapshotFromJson(setup);
		ASSERT_TRUE(loaded.has_value());
		const auto expected = testCase.decomposed ? RocketForge::CriticValueHeads::PerReward : RocketForge::CriticValueHeads::Combined;
		EXPECT_EQ(loaded->criticValueHeads, expected);
	}

	json malformed = TrainingSetupWith(json::array()).at("agent_setup");
	malformed["decomposed_critic"] = "yes";
	EXPECT_THROW(RocketForge::MigrateCriticSetup(malformed), std::runtime_error);
}

TEST(SaveConverter, EveryHeadRecordsTheAgentLayerNorm) {
	json setup = TrainingSetupWith(json::array()).at("agent_setup");
	setup["add_layer_norm"] = false;
	setup.at("policy")["add_layer_norm"] = true;
	setup.at("critic").erase("add_layer_norm");
	RocketForge::MigrateCriticSetup(setup);

	for (const char* head : {"shared_head", "policy", "critic"}) {
		SCOPED_TRACE(head);
		EXPECT_EQ(setup.at(head).at("add_layer_norm"), false);
	}

	// The converted setup is what an agent with the same switch captures now.
	Agent agent;
	agent.obsBuilderName = "AdvancedObs";
	agent.addLayerNorm = false;
	const json captured = RocketForge::AgentSetupSnapshotToJson(RocketForge::CaptureAgentSetupSnapshot(agent));
	for (const char* head : {"shared_head", "policy", "critic"})
		EXPECT_EQ(captured.at(head).at("add_layer_norm"), false);
}

namespace {
	/** Writes a Models folder holding one segment with this training setup, marked as a build of save format version marked it. */
	fs::path WriteSegmentModels(const char* name, const json& setup, const RocketForge::SaveFormatVersion& version) {
		const fs::path models = RocketForgeTests::TestTempDir(name) / "Models";
		const fs::path segment = models / "Main" / "segments" / "v1.00_stage";
		WriteJson(segment / "training_setup.json", setup);
		WriteJson(segment / "segment.json", {{"segment_id", "v1.00"}, {"setup_hash", "0000000000000000"}});

		if (version != RocketForge::FIRST_RELEASE_SAVE_FORMAT)
			WriteJson(models / RocketForge::SAVE_FORMAT_FILE_NAME, {{"save_format_version", version.devRevision}});
		return segment;
	}

	/** Loads the segment's converted setup and checks its recorded hash matches it. */
	RocketForge::AgentSetupSnapshot ConvertedSegmentSetup(const fs::path& segment) {
		RocketForge::TrainingSetupSnapshot converted;
		EXPECT_TRUE(RocketForge::JsonLoad(ReadJson(segment / "training_setup.json"), converted).empty());
		EXPECT_EQ(ReadJson(segment / "segment.json").at("setup_hash"), RocketForgeTraining::BuildStorage::MakeSetupHash(converted));
		EXPECT_TRUE(converted.agentSetup.has_value());
		return converted.agentSetup.value_or(RocketForge::AgentSetupSnapshot{});
	}
}

TEST(SaveConverter, OlderSegmentsReachTheCriticValueHeadsAndRecordTheirHash) {
	const RocketForge::SaveFormatVersion refactorFormat = {.release = 2, .devRevision = 2};

	for (const RocketForge::SaveFormatVersion& version : {RocketForge::FIRST_RELEASE_SAVE_FORMAT, refactorFormat}) {
		SCOPED_TRACE(version.ToString());
		json setup = TrainingSetupWith(json::array());
		setup.at("agent_setup")["decomposed_critic"] = true;
		const std::string name = "decomposed-format-" + version.ToString();
		const fs::path segment = WriteSegmentModels(name.c_str(), setup, version);

		const RocketForge::SaveConversionReport report = RocketForge::ConvertSaves(segment.parent_path().parent_path().parent_path());
		EXPECT_EQ(report.fromVersion, version);
		EXPECT_EQ(report.toVersion, RocketForge::SAVE_FORMAT_VERSION);
		EXPECT_EQ(ConvertedSegmentSetup(segment).criticValueHeads, RocketForge::CriticValueHeads::PerReward);
	}
}

TEST(SaveConverter, ARefactorSegmentRecordsTheAgentLayerNormInEveryHead) {
	json setup = TrainingSetupWith(json::array());
	setup.at("agent_setup")["add_layer_norm"] = false;
	setup.at("agent_setup").at("policy")["add_layer_norm"] = true;
	const fs::path segment = WriteSegmentModels("layer-norm-refactor", setup, {.release = 2, .devRevision = 2});

	RocketForge::ConvertSaves(segment.parent_path().parent_path().parent_path());

	const json heads = ReadJson(segment / "training_setup.json").at("agent_setup");
	for (const char* head : {"shared_head", "policy", "critic"}) {
		SCOPED_TRACE(head);
		EXPECT_EQ(heads.at(head).at("add_layer_norm"), false);
	}
	EXPECT_FALSE(ConvertedSegmentSetup(segment).policy.addLayerNorm);
}

namespace {
	/** The value of the training setup's "Training" parameter with this name; empty when it has none. */
	std::optional<std::string> TrainingParameter(const json& snapshot, const std::string& name) {
		for (const json& parameter : snapshot.at("hyperparameters")) {
			if (parameter.at("group") == "Training" && parameter.at("name") == name)
				return parameter.at("value").get<std::string>();
		}

		return std::nullopt;
	}

	int OptimizerIndex(RocketForge::ModelOptimType type) {
		return static_cast<int>(type);
	}
}

TEST(SaveConverter, RecordedOptimizerIndexesBecomeTrainingSettings) {
	using RocketForge::ModelOptimType;
	const std::optional<std::string> none;

	struct Case {
		const char* label;
		json setupOptimizers;
		std::vector<json> parameters;
		bool sharedHeadLayers;
		std::optional<std::string> policy;
		std::optional<std::string> critic;
		std::optional<std::string> sharedHead;
	};

	const Case cases[] = {
		{"agent-wide Adam", {{"optim_type", OptimizerIndex(ModelOptimType::ADAM)}}, {}, false, "ADAM", "ADAM", none},
		{
			"each head's own index wins",
			{{"optim_type", OptimizerIndex(ModelOptimType::ADAM)},
			 {"policy", {{"optim_type", OptimizerIndex(ModelOptimType::MUON)}}},
			 {"critic", {{"optim_type", OptimizerIndex(ModelOptimType::RMSPROP)}}}},
			{},
			false,
			"MUON",
			"RMSPROP",
			none,
		},
		{
			"the Wiener switch wins for the policy",
			{{"optim_type", OptimizerIndex(ModelOptimType::ADAM)}},
			{Parameter("Wiener Policy Adam", "true")},
			false,
			"WIENER_ADAM",
			"ADAM",
			none,
		},
		{"a shared head with layers", {{"optim_type", OptimizerIndex(ModelOptimType::ADAMW)}}, {}, true, "ADAMW", "ADAMW", "ADAMW"},
		{
			"an explicit setting is kept",
			{{"optim_type", OptimizerIndex(ModelOptimType::ADAM)}},
			{Parameter("Policy Optimizer", "MUON")},
			false,
			"MUON",
			"ADAM",
			none,
		},
		{"nothing recorded", json::object(), {}, false, none, none, none},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		json snapshot = TrainingSetupWith(json(testCase.parameters));
		json& setup = snapshot.at("agent_setup");

		for (const auto& [key, value] : testCase.setupOptimizers.items()) {
			if (value.is_object())
				setup.at(key).update(value);
			else
				setup[key] = value;
		}

		if (testCase.sharedHeadLayers)
			setup.at("shared_head")["layer_sizes"] = {8};

		RocketForge::MigrateTrainingSetup(snapshot);

		EXPECT_EQ(TrainingParameter(snapshot, "Policy Optimizer"), testCase.policy);
		EXPECT_EQ(TrainingParameter(snapshot, "Critic Optimizer"), testCase.critic);
		EXPECT_EQ(TrainingParameter(snapshot, "Shared Head Optimizer"), testCase.sharedHead);
		EXPECT_FALSE(TrainingParameter(snapshot, "Wiener Policy Adam").has_value());
	}
}

TEST(SaveConverter, FirstReleaseSavesKeepBehaviorVersion1) {
	json setup = TrainingSetupWith(json::array({Parameter("Wiener Policy Adam", "true")}));
	setup.at("agent_setup").erase("behavior_version");
	setup.at("agent_setup")["optim_type"] = OptimizerIndex(RocketForge::ModelOptimType::ADAM);
	const fs::path segment = WriteSegmentModels("first-release-behavior", setup, RocketForge::FIRST_RELEASE_SAVE_FORMAT);
	const fs::path models = segment.parent_path().parent_path().parent_path();

	const RocketForge::SaveConversionReport report = RocketForge::ConvertSaves(models);

	EXPECT_EQ(report.fromVersion, RocketForge::FIRST_RELEASE_SAVE_FORMAT);
	EXPECT_EQ(RocketForge::ReadSaveFormatVersion(models), RocketForge::SAVE_FORMAT_VERSION);
	const json converted = ReadJson(segment / "training_setup.json");
	EXPECT_FALSE(converted.at("agent_setup").contains("behavior_version"));
	EXPECT_EQ(ConvertedSegmentSetup(segment).behaviorVersion, RocketForge::FIRST_BEHAVIOR_VERSION);
	EXPECT_EQ(TrainingParameter(converted, "Policy Optimizer"), "WIENER_ADAM");
	EXPECT_EQ(TrainingParameter(converted, "Critic Optimizer"), "ADAM");

	// Only the first release saved a training setup without an agent setup.
	const int trainedActionDelay = 7;
	json withoutSetup = {
		{"agent", "example-agent"},
		{"engine_version", 3},
		{"hyperparameters",
		 json::array({{{"group", "Environment"}, {"name", "Action Delay"}, {"value", std::to_string(trainedActionDelay)}}})}
	};
	RocketForge::MigrateTrainingSetup(withoutSetup);
	const std::optional<RocketForge::AgentSetupSnapshot> filledIn = RocketForge::AgentSetupSnapshotFromJson(withoutSetup.at("agent_setup"));
	ASSERT_TRUE(filledIn.has_value());
	EXPECT_EQ(filledIn->behaviorVersion, RocketForge::FIRST_BEHAVIOR_VERSION);
	EXPECT_EQ(filledIn->actionDelay, trainedActionDelay);
}

TEST(SaveConverter, ATransferInProgressFollowsItsRewrittenTeacher) {
	json setup = TrainingSetupWith(json::array());
	setup.at("agent_setup").erase("behavior_version");
	const fs::path segment = WriteSegmentModels("transfer-teacher", setup, {.release = 2, .devRevision = 4});
	const fs::path models = segment.parent_path().parent_path().parent_path();
	const fs::path teacher = segment / "checkpoints" / "100";
	Touch(teacher / "POLICY.lt");

	const fs::path setupPath = segment / "training_setup.json";
	const std::string before = RocketForgeTraining::FingerprintCheckpoint(teacher, setupPath);
	const fs::path stats = models / "Main" / "segments" / "v1.01_stage" / "checkpoints" / "200" / "RUNNING_STATS.json";
	WriteJson(stats, {{"transfer_teacher", "example-agent/" + before + "/statistics"}});

	RocketForge::ConvertSaves(models);

	const std::string after = RocketForgeTraining::FingerprintCheckpoint(teacher, setupPath);
	ASSERT_NE(after, before);
	EXPECT_EQ(ReadJson(stats).at("transfer_teacher"), "example-agent/" + after + "/statistics");
}

TEST(SaveConverter, RetiredRewardClassesTakeTheOriginalNames) {
	json setup = TrainingSetupWith(json::array({
		{{"group", "Reach Gated Rewards"}, {"name", "Max Team Size 2/VelocityPlayerToBallRewardV2"}, {"value", "true"}},
	}));
	setup["rewards"] = json::array({
		{{"name", "TouchBallRewardV2"}, {"weight", 0.5f}},
		{{"name", "VelocityPlayerToBallRewardV2"}, {"weight", 0.1f}},
		{{"name", "MyTouchBallRewardV2"}, {"weight", 1.f}},
	});

	const fs::path segment = WriteSegmentModels("renamed-rewards", setup, {.release = 2, .devRevision = 5});
	const fs::path models = segment.parent_path().parent_path().parent_path();
	const fs::path stats = segment / "checkpoints" / "100" / "RUNNING_STATS.json";
	json savedStats = {};
	savedStats["adaptive_reward_weights"] = json::array({{{"name", "TouchBallRewardV2"}, {"weight", 0.7f}}});
	savedStats["value_heads"] = json::array({{{"name", "VelocityPlayerToBallRewardV2"}, {"mean", 0.1f}}});
	WriteJson(stats, savedStats);

	RocketForge::ConvertSaves(models);

	const json converted = ReadJson(segment / "training_setup.json");
	EXPECT_EQ(converted.at("rewards").at(0).at("name"), "TouchBallReward");
	EXPECT_EQ(converted.at("rewards").at(1).at("name"), "VelocityPlayerToBallReward");
	EXPECT_EQ(converted.at("rewards").at(2).at("name"), "MyTouchBallRewardV2") << "a bot's own reward keeps its name";
	EXPECT_EQ(converted.at("hyperparameters").at(0).at("name"), "Max Team Size 2/VelocityPlayerToBallReward");
	EXPECT_EQ(ReadJson(stats).at("adaptive_reward_weights").at(0).at("name"), "TouchBallReward");
	EXPECT_EQ(ReadJson(stats).at("value_heads").at(0).at("name"), "VelocityPlayerToBallReward");
	ConvertedSegmentSetup(segment);
}

TEST(SaveConverter, LaterSavesWithoutABehaviorVersionAreVersion2) {
	for (const int devRevision : {2, 3, 4}) {
		SCOPED_TRACE(devRevision);
		const RocketForge::SaveFormatVersion format = {.release = 2, .devRevision = devRevision};
		json setup = TrainingSetupWith(json::array());
		json& unversioned = setup.at("agent_setup");
		unversioned.erase("behavior_version");
		json versioned = unversioned;
		versioned["behavior_version"] = RocketForge::FIRST_BEHAVIOR_VERSION;

		const std::string name = "unversioned-format-" + format.ToString();
		const fs::path segment = WriteSegmentModels(name.c_str(), setup, format);
		const fs::path models = segment.parent_path().parent_path().parent_path();
		const fs::path checkpoint = segment / "checkpoints" / "100";
		WriteJson(checkpoint / "agent_setup.json", unversioned);
		const json entries = json::array({
			{{"source_agent", "example-agent"}, {"agent_setup", unversioned}},
			{{"source_agent", "example-agent"}, {"agent_setup", versioned}},
		});
		WriteJson(models / "static_opponents.json", {{"static_opponents", entries}});

		const RocketForge::SaveConversionReport report = RocketForge::ConvertSaves(models);

		EXPECT_EQ(report.fromVersion, format);
		EXPECT_EQ(RocketForge::ReadSaveFormatVersion(models), RocketForge::SAVE_FORMAT_VERSION);
		EXPECT_EQ(ReadJson(checkpoint / "agent_setup.json").at("behavior_version"), RocketForge::BEHAVIOR_VERSION_2);
		EXPECT_EQ(ConvertedSegmentSetup(segment).behaviorVersion, RocketForge::BEHAVIOR_VERSION_2);

		const json converted = ReadJson(models / "static_opponents.json").at("static_opponents");
		EXPECT_EQ(converted.at(0).at("agent_setup").at("behavior_version"), RocketForge::BEHAVIOR_VERSION_2);
		EXPECT_EQ(converted.at(1).at("agent_setup"), versioned);
	}
}

TEST(SaveConverter, CopiedSavesTakeTheBehaviorVersionOfTheirSourceFormat) {
	struct Case {
		RocketForge::SaveFormatVersion sourceFormat;
		bool stamped;
	};

	const Case cases[] = {
		{RocketForge::FIRST_RELEASE_SAVE_FORMAT, false},
		{{.release = 2, .devRevision = 4}, true},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.sourceFormat.ToString());
		json setup = TrainingSetupWith(json::array()).at("agent_setup");
		setup.erase("behavior_version");
		const fs::path folder = RocketForgeTests::TestTempDir("copied-" + testCase.sourceFormat.ToString());
		WriteJson(folder / "agent_setup.json", setup);

		RocketForge::ConvertCopiedSaves(folder, testCase.sourceFormat);

		const json converted = ReadJson(folder / "agent_setup.json");
		EXPECT_EQ(converted.contains("behavior_version"), testCase.stamped);
	}
}

TEST(SaveConverter, GaussianRatingsMoveToTheMmrScaleOnce) {
	const double scale = RocketForge::LEGACY_MMR_MULTIPLIER;
	const RocketForge::SkillTrackerConfig defaults = {};

	json stats = {{"skill_ratings", {{"1v1", {{"mu", 100.0}, {"sigma", 50.0}}}, {"2v2", -30.0}, {"3v3", {{"sigma", 10.0}}}}}};
	RocketForge::MigrateSkillEstimates(stats);

	EXPECT_EQ(stats.at(RocketForge::MMR_SCALE_KEY), RocketForge::MMR_SCALE_VERSION);
	EXPECT_DOUBLE_EQ(stats.at("skill_ratings").at("1v1").at("mu").get<double>(), 100.0 * scale);
	EXPECT_DOUBLE_EQ(stats.at("skill_ratings").at("1v1").at("sigma").get<double>(), 50.0 * scale);
	EXPECT_DOUBLE_EQ(stats.at("skill_ratings").at("2v2").at("mu").get<double>(), -30.0 * scale);
	EXPECT_DOUBLE_EQ(stats.at("skill_ratings").at("2v2").at("sigma").get<double>(), defaults.initialSigma);
	EXPECT_FALSE(stats.at("skill_ratings").at("3v3").contains("mu"));

	const json converted = stats;
	RocketForge::MigrateSkillEstimates(stats);
	EXPECT_EQ(stats, converted);

	stats[RocketForge::MMR_SCALE_KEY] = RocketForge::MMR_SCALE_VERSION + 1;
	EXPECT_THROW(RocketForge::MigrateSkillEstimates(stats), std::runtime_error);
}

TEST(SaveConverter, SegmentBaselinesAndReferenceEntriesMoveToTheMmrScale) {
	const double scale = RocketForge::LEGACY_MMR_MULTIPLIER;
	const fs::path build = RocketForgeTests::TestTempDir("rating-scale") / "Models" / "Main";
	const fs::path segment = build / "segments" / "v1.00_stage" / "segment.json";
	WriteJson(segment, {{"segment_id", "v1.00"}, {"skill_start_ratings", {{"1v1", 200.0}, {"2v2", "invalid"}}}});

	const json current = {{RocketForge::MMR_SCALE_KEY, RocketForge::MMR_SCALE_VERSION}, {"skill_ratings", {{"1v1", 900.0}}}};
	WriteJson(
		build / "skill_references.json",
		{{"skill_references", json::array({{{"source_agent", "a"}, {"skill_ratings", {{"1v1", 1000.0}}}}, current})}}
	);

	RocketForge::ConvertSaves(build.parent_path());

	const json baseline = ReadJson(segment);
	EXPECT_EQ(baseline.at(RocketForge::MMR_SCALE_KEY), RocketForge::MMR_SCALE_VERSION);
	EXPECT_DOUBLE_EQ(baseline.at("skill_start_ratings").at("1v1").get<double>(), 200.0 * scale);
	EXPECT_EQ(baseline.at("skill_start_ratings").at("2v2"), "invalid");

	const json references = ReadJson(build / "skill_references.json").at("skill_references");
	EXPECT_EQ(references.at(0).at(RocketForge::MMR_SCALE_KEY), RocketForge::MMR_SCALE_VERSION);
	EXPECT_DOUBLE_EQ(references.at(0).at("skill_ratings").at("1v1").get<double>(), 1000.0 * scale);
	EXPECT_EQ(references.at(1), current);
}

TEST(SaveConverter, OldSegmentFieldsAreWrittenTheCurrentWay) {
	const fs::path build = RocketForgeTests::TestTempDir("segment-fields") / "Models" / "Main";
	const fs::path segment = build / "segments" / "v1.00_stage" / "segment.json";
	WriteJson(
		segment,
		{
			{"segment_revision", "v1.00"},
			{"updated_at", "2026-01-02T03:04:05Z"},
			{"branch_name", ""},
			{"start_timestep", 0},
			{"source_checkpoint_path", "segments/v0.99_stage/checkpoints/1500"},
		}
	);
	WriteJson(build / "rlbot_exports.json", {{"exports", json::array({{{"segment_id", "v1.00"}, {"segment_revision", "v1.00"}}})}});

	RocketForge::ConvertSaves(build.parent_path());

	const json converted = ReadJson(segment);
	EXPECT_EQ(converted.at("segment_id"), "v1.00");
	EXPECT_FALSE(converted.contains("segment_revision"));
	EXPECT_EQ(converted.at("last_trained_at"), "2026-01-02T03:04:05Z");
	EXPECT_EQ(converted.at("branch_name"), "main");
	EXPECT_EQ(converted.at("start_timestep"), 1500);
	EXPECT_EQ(ReadJson(build / "rlbot_exports.json").at("exports").at(0), json({{"segment_id", "v1.00"}}));
}

TEST(SaveConverter, NumberedSegmentsBecomeVersionsAfterTheNewest) {
	const fs::path models = RocketForgeTests::TestTempDir("numbered-segments") / "Models";
	const fs::path segments = models / "Main" / "segments";
	WriteJson(models / "Main" / "build.json", {{"build_name", "Main"}, {"active_segment_id", "S2"}});
	WriteJson(segments / "v1.02_a" / "segment.json", {{"segment_id", "v1.02"}, {"folder_name", "v1.02_a"}});
	// The oldest segments name their id only in segment_revision.
	WriteJson(segments / "S1_b" / "segment.json", {{"segment_revision", "S1"}, {"folder_name", "S1_b"}});
	WriteJson(
		segments / "S2_c" / "segment.json",
		{
			{"segment_id", "S2"},
			{"parent_segment_id", "S1"},
			{"folder_name", "S2_c"},
			{"source_checkpoint_path", "segments/S1_b/checkpoints/5"},
			{"checkpoints", json::array({{{"timesteps", 9}, {"path", "segments/S2_c/checkpoints/9"}}})},
		}
	);
	Touch(segments / "S2_c" / "checkpoints" / "9" / "POLICY.lt");

	const std::string checkpoint = (segments / "S2_c" / "checkpoints" / "9").string();
	const json opponents = {
		{"opponents",
		 json::array({
			 {{"source_build", "Main"}, {"source_version_id", "S2"}, {"checkpoint_path", checkpoint}},
			 {{"source_build", "Other"}, {"source_version_id", "S2"}},
		 })}
	};
	WriteJson(models / "static_opponents.json", opponents);

	RocketForge::ConvertSaves(models);

	EXPECT_FALSE(fs::exists(segments / "S1_b"));
	ASSERT_TRUE(fs::exists(segments / "v1.03_b" / "segment.json"));
	ASSERT_TRUE(fs::exists(segments / "v1.04_c" / "checkpoints" / "9" / "POLICY.lt"));

	EXPECT_EQ(ReadJson(segments / "v1.03_b" / "segment.json").at("segment_id"), "v1.03");
	const json renamed = ReadJson(segments / "v1.04_c" / "segment.json");
	EXPECT_EQ(renamed.at("segment_id"), "v1.04");
	EXPECT_EQ(renamed.at("parent_segment_id"), "v1.03");
	EXPECT_EQ(renamed.at("folder_name"), "v1.04_c");
	EXPECT_EQ(renamed.at("source_checkpoint_path"), "segments/v1.03_b/checkpoints/5");
	EXPECT_EQ(renamed.at("checkpoints").at(0).at("path"), "segments/v1.04_c/checkpoints/9");
	EXPECT_EQ(ReadJson(models / "Main" / "build.json").at("active_segment_id"), "v1.04");

	const json entries = ReadJson(models / "static_opponents.json").at("opponents");
	EXPECT_EQ(entries.at(0).at("source_version_id"), "v1.04");
	EXPECT_EQ(fs::path(entries.at(0).at("checkpoint_path").get<std::string>()), segments / "v1.04_c" / "checkpoints" / "9");
	EXPECT_EQ(entries.at(1).at("source_version_id"), "S2");
}

TEST(SaveConverter, ATakenSegmentNameStopsTheRenameBeforeAnyReferenceChanges) {
	const fs::path models = RocketForgeTests::TestTempDir("taken-segment-name") / "Models";
	const fs::path segments = models / "Main" / "segments";
	WriteJson(models / "Main" / "build.json", {{"build_name", "Main"}, {"active_segment_id", "S1"}});
	WriteJson(segments / "v1.00_a" / "segment.json", {{"segment_id", "v1.00"}, {"folder_name", "v1.00_a"}});
	WriteJson(segments / "S1_b" / "segment.json", {{"segment_id", "S1"}, {"folder_name", "S1_b"}});
	Touch(segments / "v1.01_b" / "notes.txt");

	EXPECT_THROW(RocketForge::ConvertSaves(models), std::runtime_error);
	EXPECT_EQ(ReadJson(models / "Main" / "build.json").at("active_segment_id"), "S1");
	EXPECT_EQ(ReadJson(segments / "S1_b" / "segment.json").at("segment_id"), "S1");
}

TEST(SaveConverter, BenchmarksRecordTheirIdsAndStrayOnesJoinTheirBuild) {
	const fs::path models = RocketForgeTests::TestTempDir("benchmark-layout") / "Models";
	const fs::path build = models / "Main";
	const json stats = {{"timesteps", 500}, {"policy_compatibility", SchemaOneRecord("A", "B", "B")}};
	WriteJson(build / "build.json", {{"build_name", "Main"}});
	WriteJson(build / "skill_benchmarks" / "benchmarks.json", {{"benchmarks", json::array()}});
	WriteJson(build / "skill_benchmarks" / "v1.01_500_stage" / "STATS.json", stats);
	WriteJson(build / "segments" / "v1.00_stage" / "Skill Benchmarks" / "v1.00_400_stage" / "STATS.json", stats);
	WriteJson(models / "Skill Benchmarks" / "v0.01_1_stage" / "STATS.json", stats);

	const RocketForge::SaveConversionReport report = RocketForge::ConvertSaves(models);

	const json current = ReadJson(build / "skill_benchmarks" / "v1.01_500_stage" / "STATS.json");
	EXPECT_EQ(current.at("benchmark_id"), "v1.01_500_stage");
	EXPECT_EQ(current.at("benchmark_folder_name"), "v1.01_500_stage");
	EXPECT_EQ(current.at("source_version_id"), "v1.01");

	EXPECT_FALSE(fs::exists(build / "segments" / "v1.00_stage" / "Skill Benchmarks" / "v1.00_400_stage"));
	EXPECT_EQ(ReadJson(build / "skill_benchmarks" / "v1.00_400_stage" / "STATS.json").at("source_version_id"), "v1.00");

	EXPECT_FALSE(fs::exists(models / "Skill Benchmarks" / "v0.01_1_stage"));
	ASSERT_EQ(report.movedAside.size(), size_t(1));
	EXPECT_TRUE(report.movedAside[0].starts_with("Skill Benchmarks/v0.01_1_stage")) << report.movedAside[0];

	const json registry = ReadJson(build / "skill_benchmarks" / "benchmarks.json");
	EXPECT_EQ(registry.at("schema_version"), 1);
	EXPECT_EQ(registry.at("agent"), "");
}

TEST(SaveConverter, RegistryEntriesGetTheSetupTheirCheckpointWasSavedWith) {
	const fs::path models = RocketForgeTests::TestTempDir("registry-setups") / "Models";
	const fs::path segment = models / "Main" / "segments" / "v1.00_stage";
	WriteJson(segment / "training_setup.json", TrainingSetupWith(json::array()));
	Touch(segment / "checkpoints" / "100" / "POLICY.lt");

	const json entries = json::array({
		{{"source_agent", "example-agent"}, {"runtime", "source_agent"}, {"checkpoint_path", "Main/segments/v1.00_stage/checkpoints/100"}},
		{{"source_agent", "example-agent"}, {"checkpoint_path", ""}},
	});
	WriteJson(models / "static_opponents.json", {{"static_opponents", entries}});

	RocketForge::ConvertSaves(models);

	const json converted = ReadJson(models / "static_opponents.json").at("static_opponents");
	EXPECT_FALSE(converted.at(0).contains("runtime"));
	EXPECT_EQ(converted.at(0).at("agent_setup"), ReadJson(segment / "training_setup.json").at("agent_setup"));
	EXPECT_FALSE(converted.at(1).contains("agent_setup"));
}

TEST(SaveConverter, AFailedConversionNamesTheFileAndLeavesTheFolderUnmarked) {
	const fs::path folder = RocketForgeTests::TestTempDir("malformed-manifest");
	WriteJson(folder / "imported" / "run" / "imported_model.json", {{"files", {{"critic", true}, {"critic2", "yes"}}}});

	try {
		RocketForge::ConvertSaves(folder);
		FAIL() << "Expected the malformed manifest to stop the conversion";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find("imported_model.json"), std::string::npos) << error.what();
	}

	EXPECT_EQ(RocketForge::SaveFormatOf(folder), RocketForge::FIRST_RELEASE_SAVE_FORMAT);
}

TEST(SaveConverter, ConvertsAModelsFolderAndKeepsTheOriginals) {
	const fs::path models = WriteFormatOneModels();
	const fs::path stats = models / "Main" / "segments" / "v1.00_stage" / "checkpoints" / "1000" / "RUNNING_STATS.json";
	const json originalStats = ReadJson(stats);
	EXPECT_THROW(RocketForge::RequireCurrentSaveFormat(stats), RocketForge::OldSaveFormatError);

	const RocketForge::SaveConversionReport report = RocketForge::ConvertSaves(models);

	EXPECT_EQ(report.fromVersion, RocketForge::FIRST_RELEASE_SAVE_FORMAT);
	EXPECT_EQ(report.toVersion, RocketForge::SAVE_FORMAT_VERSION);
	EXPECT_EQ(RocketForge::ReadSaveFormatVersion(models), RocketForge::SAVE_FORMAT_VERSION);
	EXPECT_NO_THROW(RocketForge::RequireCurrentSaveFormat(stats));

	EXPECT_EQ(ReadJson(stats).at("critic_networks"), 2);
	const fs::path backup = report.backupFolder;
	ASSERT_FALSE(backup.empty());
	EXPECT_EQ(backup.parent_path(), models.parent_path());
	EXPECT_EQ(ReadJson(backup / fs::relative(stats, models)), originalStats);

	const fs::path versions = models / "Main" / "recent_policy_versions";
	EXPECT_EQ(
		ReadJson(versions / "v1.00_500" / "STATS.json").at("policy_compatibility").at("schema_version"),
		RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION
	);
	EXPECT_FALSE(fs::exists(versions / "v1.00_600"));
	EXPECT_TRUE(fs::exists(backup / "Main" / "recent_policy_versions" / "v1.00_600" / "STATS.json"));
	ASSERT_EQ(report.movedAside.size(), size_t(1));
	EXPECT_TRUE(report.movedAside[0].starts_with("Main/recent_policy_versions/v1.00_600")) << report.movedAside[0];

	const RocketForge::SaveConversionReport again = RocketForge::ConvertSaves(models);
	EXPECT_TRUE(again.AlreadyCurrent());
	EXPECT_TRUE(again.changedFiles.empty());
	EXPECT_TRUE(again.backupFolder.empty());
}

TEST(SaveConverter, ASecondRunFinishesWhatTheFirstOneStarted) {
	const fs::path models = RocketForgeTests::TestTempDir("resumed-conversion") / "Models";
	const fs::path buildPath = models / "Main" / "build.json";
	const fs::path segments = models / "Main" / "segments";
	json setup = TrainingSetupWith(json::array());
	setup.at("agent_setup").erase("behavior_version");

	WriteJson(buildPath, {{"build_name", "Main"}, {"active_segment_id", "S2"}});
	WriteJson(segments / "v1.02_a" / "segment.json", {{"segment_id", "v1.02"}, {"folder_name", "v1.02_a"}});
	WriteJson(segments / "S1_b" / "segment.json", {{"segment_id", "S1"}, {"folder_name", "S1_b"}});
	WriteJson(segments / "S2_c" / "segment.json", {{"segment_id", "S2"}, {"parent_segment_id", "S1"}, {"folder_name", "S2_c"}});

	const fs::path setupPath = segments / "S1_b" / "training_setup.json";
	const fs::path teacher = segments / "S1_b" / "checkpoints" / "100";
	WriteJson(setupPath, setup);
	Touch(teacher / "POLICY.lt");
	const std::string teacherBefore = RocketForgeTraining::FingerprintCheckpoint(teacher, setupPath);
	const fs::path stats = segments / "v1.02_a" / "checkpoints" / "200" / "RUNNING_STATS.json";
	WriteJson(stats, {{"total_timesteps", 200}, {"transfer_teacher", "example-agent/" + teacherBefore}});

	const json originalBuild = ReadJson(buildPath);
	const json originalSegment = ReadJson(segments / "S1_b" / "segment.json");
	const json originalSetup = ReadJson(setupPath);

	// The step that reads this switch comes after the segments were renamed and the setups rewritten.
	const fs::path malformed = models / "imported" / "run" / "agent_setup.json";
	json malformedSetup = originalSetup.at("agent_setup");
	malformedSetup["decomposed_critic"] = "yes";
	WriteJson(malformed, malformedSetup);
	EXPECT_THROW(RocketForge::ConvertSaves(models), std::runtime_error);

	const fs::path renamedSetupPath = segments / "v1.03_b" / "training_setup.json";
	ASSERT_EQ(ReadJson(buildPath).at("active_segment_id"), "v1.04");
	ASSERT_NE(ReadJson(renamedSetupPath), originalSetup);

	// Put one renamed folder back, as if the run had stopped between the two moves.
	fs::rename(segments / "v1.04_c", segments / "S2_c");
	fs::remove(malformed);

	// An older build that trains before the second run adds a segment and writes files the first run converted.
	WriteJson(segments / "S3_d" / "segment.json", {{"segment_id", "S3"}, {"parent_segment_id", "v1.04"}, {"folder_name", "S3_d"}});
	WriteJson(buildPath, {{"build_name", "Main"}, {"active_segment_id", "S3"}, {"notes", "trained since"}});
	const json changedBuild = ReadJson(buildPath);
	const RocketForge::SaveConversionReport report = RocketForge::ConvertSaves(models);

	EXPECT_TRUE(fs::exists(segments / "v1.03_b" / "segment.json"));
	EXPECT_FALSE(fs::exists(segments / "S2_c"));
	const json resumed = ReadJson(segments / "v1.04_c" / "segment.json");
	EXPECT_EQ(resumed.at("segment_id"), "v1.04");
	EXPECT_EQ(resumed.at("parent_segment_id"), "v1.03");
	EXPECT_EQ(ReadJson(segments / "v1.05_d" / "segment.json").at("segment_id"), "v1.05");
	EXPECT_EQ(ReadJson(buildPath).at("active_segment_id"), "v1.05");

	const std::string teacherAfter =
		RocketForgeTraining::FingerprintCheckpoint(segments / "v1.03_b" / "checkpoints" / "100", renamedSetupPath);
	ASSERT_NE(teacherAfter, teacherBefore);
	EXPECT_EQ(ReadJson(stats).at("transfer_teacher"), "example-agent/" + teacherAfter);

	// Each run backs up what it found, so neither the originals nor the files written in between are lost.
	ASSERT_EQ(report.earlierBackupFolders.size(), size_t(1));
	const fs::path firstBackup = report.earlierBackupFolders.front();
	EXPECT_NE(firstBackup, report.backupFolder);
	EXPECT_EQ(ReadJson(firstBackup / "Main" / "build.json"), originalBuild);
	EXPECT_EQ(ReadJson(firstBackup / "Main" / "segments" / "S1_b" / "segment.json"), originalSegment);
	EXPECT_EQ(ReadJson(report.backupFolder / "Main" / "build.json"), changedBuild);

	EXPECT_FALSE(fs::exists(models / ".save_conversion.json"));
	EXPECT_EQ(RocketForge::ReadSaveFormatVersion(models), RocketForge::SAVE_FORMAT_VERSION);
}

TEST(SaveConverter, DenseNetworksGetTheScalingTheyTrainedBehind) {
	const fs::path models = RocketForgeTests::TestTempDir("dense-scaling") / "Models";
	const fs::path build = models / "Main";
	const fs::path segment = build / "segments" / "v1.00_stage";
	constexpr int OBS_SIZE = 3;

	const auto makePolicy = [](int inputs) {
		RocketForge::ModelConfig config{RocketForge::PartialModelConfig{}};
		config.numInputs = config.standardizedInputs = inputs;
		config.layerSizes = {4};
		config.numOutputs = 2;
		return std::make_unique<RocketForge::Model>(RocketForge::POLICY_MODEL_NAME, config, torch::kCPU);
	};
	const auto savePolicy = [&](const fs::path& folder, int inputs) {
		fs::create_directories(folder);
		makePolicy(inputs)->Save(folder);
	};
	const auto loadAffine = [&](const fs::path& folder, int inputs) {
		const std::unique_ptr<RocketForge::Model> model = makePolicy(inputs);
		const bool allowNotExist = false;
		model->Load(folder, allowNotExist);
		return model->GetInputAffine();
	};
	const auto statsFor = [](int64_t timesteps, double mean) {
		const json obsStat = {{"count", 11}, {"means", {mean, 0., 9.}}, {"vars", {40., 0.001, 10.}}};
		return json{{"total_timesteps", timesteps}, {"obs_stat", obsStat}};
	};

	WriteJson(build / "build.json", {{"build_name", "Main"}});
	WriteJson(segment / "segment.json", {{"segment_id", "v1.00"}, {"folder_name", "v1.00_stage"}});
	json setup = TrainingSetupWith(json::array());
	setup.at("hyperparameters").push_back({{"group", "Normalization"}, {"name", "Min Obs STD"}, {"value", "0.5"}});
	setup.at("hyperparameters").push_back({{"group", "Normalization"}, {"name", "Max Obs Mean Range"}, {"value", "4"}});
	WriteJson(segment / "training_setup.json", setup);

	const fs::path early = segment / "checkpoints" / "1000", late = segment / "checkpoints" / "9000";
	savePolicy(early, OBS_SIZE);
	savePolicy(late, OBS_SIZE);
	WriteJson(early / "RUNNING_STATS.json", statsFor(1000, 1.));
	WriteJson(late / "RUNNING_STATS.json", statsFor(9000, 2.));

	const json compatibility = SchemaOneRecord("A", "B", "B");
	const fs::path version = build / "recent_policy_versions" / "v1.00_8000";
	savePolicy(version, OBS_SIZE);
	WriteJson(version / "STATS.json", {{"timesteps", 8000}, {"policy_compatibility", compatibility}});

	// Another segment's version, a network of another width and a run without the setting all stay as they were.
	const fs::path otherSegment = build / "recent_policy_versions" / "v2.00_8000";
	savePolicy(otherSegment, OBS_SIZE);
	WriteJson(otherSegment / "STATS.json", {{"timesteps", 8000}, {"policy_compatibility", compatibility}});
	const fs::path otherWidth = segment / "checkpoints" / "9500";
	savePolicy(otherWidth, OBS_SIZE + 1);
	WriteJson(otherWidth / "RUNNING_STATS.json", statsFor(9500, 2.));
	const fs::path plain = segment / "checkpoints" / "9900";
	savePolicy(plain, OBS_SIZE);
	WriteJson(plain / "RUNNING_STATS.json", {{"total_timesteps", 9900}});

	const RocketForge::SaveConversionReport report = RocketForge::ConvertSaves(models);

	RocketForge::ObsStandardizerConfig limits;
	limits.minStd = 0.5f;
	limits.maxMeanRange = 4;

	// The saved variances are sums over the 11 rows, so the deviations are 2, 0.01 and 1.
	const auto expected = [&](double mean) { return RocketForge::MakeInputAffine({mean, 0., 9.}, {2., 0.01, 1.}, OBS_SIZE, limits); };
	EXPECT_TRUE(loadAffine(early, OBS_SIZE).allclose(expected(1.)));
	EXPECT_TRUE(loadAffine(late, OBS_SIZE).allclose(expected(2.)));
	EXPECT_TRUE(loadAffine(version, OBS_SIZE).allclose(expected(2.)));
	EXPECT_FALSE(loadAffine(otherSegment, OBS_SIZE).defined());
	EXPECT_FALSE(loadAffine(otherWidth, OBS_SIZE + 1).defined());
	EXPECT_FALSE(loadAffine(plain, OBS_SIZE).defined());

	EXPECT_TRUE(fs::exists(report.backupFolder / fs::relative(late / "POLICY.lt", models)));
	EXPECT_FALSE(fs::exists(report.backupFolder / fs::relative(plain / "POLICY.lt", models)));
}

TEST(SaveConverter, RefusesAFolderInsideAModelsFolder) {
	const fs::path models = WriteFormatOneModels();
	EXPECT_THROW(RocketForge::ConvertSaves(models / "Main"), std::invalid_argument);
	EXPECT_FALSE(fs::exists(models / "Main" / RocketForge::SAVE_FORMAT_FILE_NAME));
}

TEST(SaveConverter, RefusesSavesFromANewerBuild) {
	const fs::path models = RocketForgeTests::TestTempDir("newer") / "Models";
	WriteJson(
		models / RocketForge::SAVE_FORMAT_FILE_NAME,
		{{"save_format", RocketForge::SAVE_FORMAT_VERSION.release + 1}, {"dev_revision", 1}}
	);

	EXPECT_THROW(RocketForge::ConvertSaves(models), std::runtime_error);
	EXPECT_THROW(RocketForge::RequireCurrentSaveFormat(models), std::runtime_error);
}

TEST(SaveFormat, DevRevisionsLeadUpToTheirRelease) {
	using RocketForge::SaveFormatVersion;
	const SaveFormatVersion oldestFirst[] = {
		RocketForge::FIRST_RELEASE_SAVE_FORMAT,
		{.release = 2, .devRevision = 5},
		{.release = 2, .devRevision = 10},
		{.release = 2},
		{.release = 3, .devRevision = 1},
	};

	for (size_t i = 0; i + 1 < std::size(oldestFirst); i++) {
		EXPECT_LT(oldestFirst[i], oldestFirst[i + 1]) << oldestFirst[i].ToString();
		EXPECT_GT(oldestFirst[i + 1], oldestFirst[i]) << oldestFirst[i].ToString();
	}

	EXPECT_EQ(oldestFirst[0].ToString(), "1");
	EXPECT_EQ(oldestFirst[1].ToString(), "2-dev.5");
	EXPECT_EQ(oldestFirst[3].ToString(), "2");
}

TEST(SaveFormat, ReadsReleasedDevAndEarlierMarkers) {
	const fs::path folder = RocketForgeTests::TestTempDir("markers");
	const fs::path marker = folder / RocketForge::SAVE_FORMAT_FILE_NAME;
	const RocketForge::SaveFormatVersion released = {.release = 2};
	const RocketForge::SaveFormatVersion inDevelopment = {.release = 2, .devRevision = 5};

	WriteJson(marker, {{"save_format", 2}});
	EXPECT_EQ(RocketForge::ReadSaveFormatVersion(folder), released);

	WriteJson(marker, {{"save_format", 2}, {"dev_revision", 5}});
	EXPECT_EQ(RocketForge::ReadSaveFormatVersion(folder), inDevelopment);

	// Development builds once counted dev revisions as formats.
	WriteJson(marker, {{"save_format_version", 5}});
	EXPECT_EQ(RocketForge::ReadSaveFormatVersion(folder), inDevelopment);

	WriteJson(marker, {{"unrelated", 2}});
	EXPECT_FALSE(RocketForge::ReadSaveFormatVersion(folder).has_value());
}

TEST(SaveFormat, AnEmptyRootIsMarkedAndAnOldOneIsRefused) {
	const fs::path fresh = RocketForgeTests::TestTempDir("fresh") / "Models";
	EXPECT_NO_THROW(RocketForge::RequireCurrentSaveFormat(fresh));
	RocketForge::EnsureSaveFormatMarker(fresh);
	EXPECT_EQ(RocketForge::ReadSaveFormatVersion(fresh), RocketForge::SAVE_FORMAT_VERSION);

	const fs::path old = RocketForgeTests::TestTempDir("old") / "Models";
	WriteJson(old / "builds.json", json::object());
	try {
		RocketForge::EnsureSaveFormatMarker(old);
		FAIL() << "an unmarked Models folder with saves was accepted";
	} catch (const RocketForge::OldSaveFormatError& error) {
		EXPECT_NE(std::string(error.what()).find("upgrade-saves"), std::string::npos) << error.what();
	}
	EXPECT_FALSE(fs::exists(old / RocketForge::SAVE_FORMAT_FILE_NAME));
}

TEST(SaveFormat, AMissingModelsFolderIgnoresTheAgentsSourceFiles) {
	const fs::path agent = RocketForgeTests::TestTempDir("new-agent");
	Touch(agent / "CMakeLists.txt");
	const fs::path models = agent / "Models";

	EXPECT_EQ(RocketForge::SaveFormatRoot(models), fs::absolute(models));
	EXPECT_NO_THROW(RocketForge::RequireCurrentSaveFormat(models));
}

TEST(SaveFormat, EmptyBuildFoldersAndHiddenFilesAreNotSaves) {
	const fs::path models = RocketForgeTests::TestTempDir("locked") / "Models";
	fs::create_directories(models / "Main" / "segments");
	std::ofstream(models / "Main" / ".training-writer.lock").close();
	EXPECT_FALSE(RocketForge::HoldsSaves(models));
	EXPECT_NO_THROW(RocketForge::EnsureSaveFormatMarker(models));

	const fs::path old = RocketForgeTests::TestTempDir("nested") / "Models";
	WriteJson(old / "Main" / "build.json", json::object());
	EXPECT_TRUE(RocketForge::HoldsSaves(old));
}

TEST(SaveFormat, AModelFolderOutsideModelsIsItsOwnRoot) {
	const fs::path folder = RocketForgeTests::TestTempDir("portable") / "rlbot";
	Touch(folder / "POLICY.lt");

	EXPECT_EQ(RocketForge::SaveFormatRoot(folder / "POLICY.lt"), fs::absolute(folder));
	EXPECT_THROW(RocketForge::RequireCurrentSaveFormat(folder), RocketForge::OldSaveFormatError);

	RocketForge::ConvertSaves(folder);
	EXPECT_NO_THROW(RocketForge::RequireCurrentSaveFormat(folder));
}
