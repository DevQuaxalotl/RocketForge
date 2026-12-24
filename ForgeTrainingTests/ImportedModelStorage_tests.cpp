#include <gtest/gtest.h>

#include "TestSupport.h"

#include "Storage/ImportedModelStorage.h"

#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;
using namespace RocketForgeTraining;

namespace
{
	struct TempFolder
	{
		fs::path path;
		~TempFolder()
		{
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	};

	void Touch(const fs::path& p)
	{
		fs::create_directories(p.parent_path());
		std::ofstream(p, std::ios::binary) << "x";
	}

	fs::path TempImportedModelStorageRoot(const std::string& name)
	{
		return RocketForgeTests::TestTempDir(name);
	}
}

TEST(ImportedModelStorage, InferencePolicyCapability)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	const fs::path policyOnly = temp.path / "policy";
	Touch(policyOnly / "POLICY.lt");
	ASSERT_TRUE(InspectImportedModelTrainingFiles(policyOnly).hasInferencePolicy);

	const fs::path scriptedOnly = temp.path / "scripted";
	Touch(scriptedOnly / "INFERENCE_POLICY.json");
	ASSERT_TRUE(InspectImportedModelTrainingFiles(scriptedOnly).hasInferencePolicy);

	const fs::path criticOnly = temp.path / "critic";
	Touch(criticOnly / "CRITIC.lt");
	ASSERT_FALSE(InspectImportedModelTrainingFiles(criticOnly).hasInferencePolicy);

	const fs::path empty = temp.path / "empty";
	fs::create_directories(empty);
	ASSERT_FALSE(InspectImportedModelTrainingFiles(empty).hasInferencePolicy);
}

TEST(ImportedModelStorage, ScriptedModelIsInferenceCapable)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	const fs::path root = temp.path / "RLBotPack";
	Touch(root / "INFERENCE_POLICY.json");
	Touch(root / "nexto-model.pt");
	Touch(root / IMPORTED_MODEL_METADATA_FILE_NAME);
	std::ofstream(root / IMPORTED_MODEL_METADATA_FILE_NAME, std::ios::binary)
		<< R"({"schema_version":1,"folder_name":"RLBotPack","can_use_for_inference":true})";

	std::optional<ImportedModelMetadata> metadata = LoadImportedModelMetadata(root);
	ASSERT_TRUE(metadata.has_value());
	ASSERT_TRUE(metadata->canUseForInference);
	ASSERT_FALSE(metadata->canUseForTrainingResume);
}

TEST(ImportSourceInspection, CopiesOnlyKnownModelFiles)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	// A bot release folder: model files next to RLBot config and art.
	const fs::path source = temp.path / "rlbot";
	Touch(source / "POLICY.lt");
	Touch(source / "SHARED_HEAD.lt");
	Touch(source / "bot.toml");
	Touch(source / "logo.png");

	const ImportSourceInspection inspection = InspectImportSource(source);

	ASSERT_TRUE(inspection.IsLoadable());
	ASSERT_EQ(inspection.modelFolder, source);
	ASSERT_EQ(inspection.filesToCopy, (std::vector<std::string>{ "POLICY.lt", "SHARED_HEAD.lt" }));
	ASSERT_EQ(inspection.bytesToCopy, (uint64_t)2);
	ASSERT_TRUE(inspection.files.hasInferencePolicy);
	ASSERT_FALSE(inspection.segment.has_value());
}

TEST(ImportSourceInspection, RunFolderUsesNewestCheckpointWithTrainingState)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	const fs::path run = temp.path / "late-stage-run";
	Touch(run / "100" / "POLICY.lt");

	const char* trainingFileNames[] = {
		"POLICY.lt", "SHARED_HEAD.lt", "CRITIC.lt", "POLICY_OPTIM.lt", "SHARED_HEAD_OPTIM.lt", "CRITIC_OPTIM.lt",
	};
	for (const char* fileName : trainingFileNames)
		Touch(run / "200" / fileName);

	std::ofstream(run / "200" / "RUNNING_STATS.json") << R"({"total_timesteps": 0})";
	Touch(run / "policy_versions" / "150" / "POLICY.lt");

	const ImportSourceInspection inspection = InspectImportSource(run);

	ASSERT_EQ(inspection.modelFolder.filename().string(), std::string("200"));
	ASSERT_EQ(inspection.timesteps, (uint64_t)200);
	ASSERT_EQ(inspection.filesToCopy.size(), (size_t)7);
	ASSERT_TRUE(inspection.files.MissingTrainingFiles().empty());
}

TEST(ImportSourceInspection, TwinCheckpointRequiresBothWeightsAndOptimizersForFullResume)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };
	for (const char* name : { "POLICY.lt", "POLICY_OPTIM.lt", "CRITIC.lt", "CRITIC_OPTIM.lt" })
		Touch(temp.path / name);
	std::ofstream(temp.path / "RUNNING_STATS.json") << R"({"twin_critics":true})";

	ASSERT_EQ(InspectImportSource(temp.path).files.MissingTrainingFiles(), (std::vector<std::string>{ "CRITIC2.lt", "CRITIC2_OPTIM.lt" }));
	Touch(temp.path / "CRITIC2.lt");
	ASSERT_EQ(InspectImportSource(temp.path).files.MissingTrainingFiles(), (std::vector<std::string>{ "CRITIC2_OPTIM.lt" }));
	fs::create_directory(temp.path / "CRITIC2_OPTIM.lt");
	ASSERT_FALSE(InspectImportSource(temp.path).files.CanResumeTraining());
	fs::remove(temp.path / "CRITIC2_OPTIM.lt");
	Touch(temp.path / "CRITIC2_OPTIM.lt");
	auto inspection = InspectImportSource(temp.path);
	ASSERT_TRUE(inspection.files.MissingTrainingFiles().empty());
	ASSERT_TRUE(std::count(inspection.filesToCopy.begin(), inspection.filesToCopy.end(), "CRITIC2.lt"));
	ASSERT_TRUE(std::count(inspection.filesToCopy.begin(), inspection.filesToCopy.end(), "CRITIC2_OPTIM.lt"));
}

TEST(ImportSourceInspection, ACriticTrunkNeedsItsFilesWithOrWithoutAGoalCritic) {
	TempFolder temp{RocketForgeTests::TestTempDir()};
	for (const char* name : {"POLICY.lt", "POLICY_OPTIM.lt", "CRITIC.lt", "CRITIC_OPTIM.lt"})
		Touch(temp.path / name);
	const auto missing = [&](const char* stats) {
		std::ofstream(temp.path / "RUNNING_STATS.json") << stats;
		return InspectImportSource(temp.path).files.MissingTrainingFiles();
	};
	const std::vector<std::string> trunkFiles{"CRITIC_TRUNK.lt", "CRITIC_TRUNK_OPTIM.lt"};

	EXPECT_TRUE(missing(R"({"goal_critic":false})").empty());
	EXPECT_EQ(missing(R"({"goal_critic":false,"critic_trunk":true})"), trunkFiles);

	for (const std::string& name : trunkFiles)
		Touch(temp.path / name);
	EXPECT_TRUE(missing(R"({"goal_critic":false,"critic_trunk":true})").empty());

	// A goal critic's record from before the trunk had its own flag still needs the trunk's files.
	for (const std::string& name : trunkFiles)
		fs::remove(temp.path / name);
	EXPECT_EQ(
		missing(R"({"goal_critic":true})"),
		(std::vector<std::string>{"GOAL_CRITIC.lt", "CRITIC_TRUNK.lt", "GOAL_CRITIC_OPTIM.lt", "CRITIC_TRUNK_OPTIM.lt"})
	);
}

TEST(ImportSourceInspection, ThreeNetworkCheckpointNeedsEveryNetworksFiles)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };
	for (const char* name : { "POLICY.lt", "POLICY_OPTIM.lt", "CRITIC.lt", "CRITIC_OPTIM.lt", "CRITIC2.lt", "CRITIC2_OPTIM.lt" })
		Touch(temp.path / name);
	std::ofstream(temp.path / "RUNNING_STATS.json") << R"({"critic_networks":3,"twin_critics":true})";

	ASSERT_EQ(InspectImportSource(temp.path).files.MissingTrainingFiles(), (std::vector<std::string>{ "CRITIC3.lt", "CRITIC3_OPTIM.lt" }));
	Touch(temp.path / "CRITIC3.lt");
	Touch(temp.path / "CRITIC3_OPTIM.lt");
	const auto inspection = InspectImportSource(temp.path);
	ASSERT_TRUE(inspection.files.MissingTrainingFiles().empty());
	ASSERT_EQ(inspection.files.criticNetworks, 3);
	ASSERT_TRUE(std::count(inspection.filesToCopy.begin(), inspection.filesToCopy.end(), "CRITIC3.lt"));
	ASSERT_TRUE(std::count(inspection.filesToCopy.begin(), inspection.filesToCopy.end(), "CRITIC3_OPTIM.lt"));
}

TEST(ImportSourceInspection, TransferResumeUsesItsOwnOptimizerAndIgnoresInactiveTwinFiles)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };
	for (const char* name : { "POLICY.lt", "TRANSFER_ADAM.lt", "CRITIC.lt", "CRITIC2_OPTIM.lt" })
		Touch(temp.path / name);
	std::ofstream(temp.path / "RUNNING_STATS.json") << R"({"twin_critics":true})";
	ASSERT_FALSE(InspectImportSource(temp.path).files.CanResumeTraining());
	Touch(temp.path / "CRITIC2.lt");
	ASSERT_TRUE(InspectImportSource(temp.path).files.CanResumeTraining());

	std::ofstream(temp.path / "RUNNING_STATS.json") << R"({"twin_critics":false})";
	const auto inspection = InspectImportSource(temp.path);
	ASSERT_TRUE(inspection.files.CanResumeTraining());
	ASSERT_EQ(std::count(inspection.filesToCopy.begin(), inspection.filesToCopy.end(), "CRITIC2.lt"), 0);
	ASSERT_EQ(std::count(inspection.filesToCopy.begin(), inspection.filesToCopy.end(), "CRITIC2_OPTIM.lt"), 0);
}

TEST(ImportSourceInspection, SegmentFolderResolvesCheckpointAndReadsSegment)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	const fs::path segmentRoot = temp.path / "Models" / "V1" / "segments" / "v1.2_ball-chase";

	TrainingSegmentMetadata segment = {};
	segment.segmentId = "v1.2";
	segment.buildName = "V1";
	segment.stageName = "ball-chase";

	nlohmann::json segmentJson;
	RocketForge::JsonSave(segment, segmentJson);
	fs::create_directories(segmentRoot);
	std::ofstream(segmentRoot / "segment.json") << segmentJson.dump();
	Touch(segmentRoot / "checkpoints" / "500" / "POLICY.lt");

	const ImportSourceInspection inspection = InspectImportSource(segmentRoot);

	ASSERT_EQ(inspection.modelFolder.filename().string(), std::string("500"));
	ASSERT_TRUE(inspection.segment.has_value());
	ASSERT_EQ(inspection.segment->segmentId, std::string("v1.2"));
	ASSERT_EQ(inspection.segment->buildName, std::string("V1"));
	ASSERT_EQ(inspection.segment->stageName, std::string("ball-chase"));
}

TEST(ImportSourceInspection, ScriptedPolicyBringsOnlyArtifactsBesideIt)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	const fs::path source = temp.path / "scripted";
	fs::create_directories(source);
	std::ofstream(source / "INFERENCE_POLICY.json")
		<< R"({"engine":"torchscript","artifact":"model.pt","original_artifact":"../outside.pt"})";
	Touch(source / "model.pt");
	Touch(temp.path / "outside.pt");

	const ImportSourceInspection inspection = InspectImportSource(source);

	ASSERT_EQ(inspection.filesToCopy, (std::vector<std::string>{ "INFERENCE_POLICY.json", "model.pt" }));
}

TEST(ImportSourceInspection, FolderWithoutModelIsNotLoadable)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	Touch(temp.path / "notes.txt");

	const ImportSourceInspection inspection = InspectImportSource(temp.path);

	ASSERT_FALSE(inspection.IsLoadable());
	ASSERT_TRUE(inspection.filesToCopy.empty());
}

TEST(ImportedModelStorage, EnumerateImportedModelsInRoots)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	const fs::path nexto = temp.path / "RLBotPack";
	Touch(nexto / "INFERENCE_POLICY.json");
	Touch(nexto / "nexto-model.pt");

	Touch(temp.path / "__scratch" / "INFERENCE_POLICY.json");

	fs::create_directories(temp.path / "not-a-model");

	std::vector<DiscoveredImportedModel> found = EnumerateImportedModelsInRoots({ temp.path });

	ASSERT_EQ(found.size(), (size_t)1);
	ASSERT_EQ(found[0].folderName, std::string("RLBotPack"));
	ASSERT_TRUE(found[0].canUseForInference);
	ASSERT_EQ(found[0].resolvedModelFolder.filename().string(), std::string("RLBotPack"));
	ASSERT_EQ(found[0].importedRoot.filename().string(), std::string("RLBotPack"));
}

TEST(ImportedModelStorage, EnumerateSkipsMalformedMetadata)
{
	TempFolder temp{ RocketForgeTests::TestTempDir() };

	// Good scripted model.
	const fs::path good = temp.path / "Good";
	Touch(good / "INFERENCE_POLICY.json");

	// Resolvable folder whose imported_model.json has a type-incompatible field
	// (latest_timesteps as a string) that makes LoadImportedModelMetadata throw.
	const fs::path bad = temp.path / "Bad";
	Touch(bad / "INFERENCE_POLICY.json");
	std::ofstream(bad / IMPORTED_MODEL_METADATA_FILE_NAME, std::ios::binary)
		<< R"({"schema_version":1,"latest_timesteps":"not-a-number"})";

	std::vector<DiscoveredImportedModel> found = EnumerateImportedModelsInRoots({ temp.path });

	// The malformed folder is skipped; the good one still enumerates.
	ASSERT_EQ(found.size(), (size_t)1);
	ASSERT_EQ(found[0].folderName, std::string("Good"));
}

TEST(ImportedModelStorage, SaveLoadRoundTripsSourcePathAndImportedAt)
{
	fs::path root = TempImportedModelStorageRoot("round_trip");

	ImportedModelMetadata metadata = {};
	metadata.folderName = "example-import";
	metadata.displayName = "Example Import";
	metadata.targetAgentName = "example-agent";
	metadata.sourcePath = "C:/models/example";
	metadata.importedAt = "20260101-010101";

	SaveImportedModelMetadata(root, metadata);
	std::optional<ImportedModelMetadata> loaded = LoadImportedModelMetadata(root);

	ASSERT_TRUE(loaded.has_value());
	ASSERT_EQ(loaded->sourcePath, std::string("C:/models/example"));
	ASSERT_EQ(loaded->importedAt, std::string("20260101-010101"));

	fs::remove_all(root);
}

TEST(ImportedModelStorage, SaveAlwaysWritesPlainStringsNeverNull)
{
	fs::path root = TempImportedModelStorageRoot("save_never_null");

	// Save always writes plain (possibly empty) strings for source_path/imported_at -- unlike
	// FieldNullIfEmpty fields elsewhere -- this is the deliberate asymmetry documented on
	// ImportedModelMetadata::Serialize.
	ImportedModelMetadata metadata = {};
	metadata.folderName = "empty-fields";
	metadata.sourcePath = "";
	metadata.importedAt = "";

	SaveImportedModelMetadata(root, metadata);

	std::ifstream fIn(root / IMPORTED_MODEL_METADATA_FILE_NAME);
	nlohmann::json j = nlohmann::json::parse(fIn);
	fIn.close();

	ASSERT_TRUE(j.contains("source_path"));
	ASSERT_TRUE(j["source_path"].is_string());
	ASSERT_TRUE(j.contains("imported_at"));
	ASSERT_TRUE(j["imported_at"].is_string());

	fs::remove_all(root);
}

TEST(ImportedModelStorage, DefaultReferenceMmrRoundTripsAndIsLeftOutWhenEmpty) {
	fs::path root = TempImportedModelStorageRoot("default_reference_mmr");

	ImportedModelMetadata metadata = {};
	metadata.folderName = "reference";
	metadata.defaultReferenceMmr = {{"1v1", 827.f}, {"3v3", 1187.f}};
	SaveImportedModelMetadata(root, metadata);

	std::optional<ImportedModelMetadata> loaded = LoadImportedModelMetadata(root);
	ASSERT_TRUE(loaded.has_value());
	ASSERT_EQ(loaded->defaultReferenceMmr.size(), size_t(2));
	ASSERT_NEAR(loaded->defaultReferenceMmr.at("1v1"), 827.f, 1e-3f);
	ASSERT_NEAR(loaded->defaultReferenceMmr.at("3v3"), 1187.f, 1e-3f);

	metadata.defaultReferenceMmr.clear();
	SaveImportedModelMetadata(root, metadata);

	std::ifstream fIn(root / IMPORTED_MODEL_METADATA_FILE_NAME);
	nlohmann::json j = nlohmann::json::parse(fIn);
	fIn.close();

	ASSERT_FALSE(j.contains("default_reference_mmr"));

	fs::remove_all(root);
}

TEST(ImportedModelStorage, AnOlderSegmentCheckpointConvertsAsItArrives) {
	const fs::path root = RocketForgeTests::TestTempDir();
	const std::string agentName = "import-conversion-test-agent";
	const fs::path targetModels = root / "Target" / "Models";
	AgentRegistry::RegisterOrReplace(agentName, [agentName, targetModels]() {
		auto agent = std::make_unique<Agent>();
		agent->agentName = agentName;
		agent->modelPath = targetModels;
		return agent;
	});

	// A segment from before the converter: its setup sits only at the segment root, with an agent-wide activation.
	const fs::path oldModels = root / "Old" / "Models";
	fs::create_directories(oldModels);
	std::ofstream(oldModels / "builds.json") << R"({"builds": []})";
	const fs::path segment = oldModels / "Main" / "segments" / "v1.00_stage";
	Touch(segment / "checkpoints" / "100" / "POLICY.lt");
	std::ofstream(segment / "checkpoints" / "100" / "RUNNING_STATS.json") << R"({"total_timesteps": 100})";

	nlohmann::json agentSetup = RocketForge::AgentSetupSnapshotToJson(RocketForge::AgentSetupSnapshot{});
	agentSetup.erase("default_activation");
	agentSetup["obs_builder"] = "AdvancedObs";
	agentSetup["action_parser"] = "DefaultAction";
	const nlohmann::json trainingSetup =
		{{"agent", agentName}, {"engine_version", 2}, {"agent_setup", agentSetup}, {"hyperparameters", nlohmann::json::array()}};
	std::ofstream(segment / "training_setup.json") << trainingSetup.dump(2);

	ImportedModelImportConfig config = {};
	config.targetAgentName = agentName;
	config.sourceFolder = segment;
	config.folderName = "old-segment";
	const ImportedModelImportResult result = ImportExternalModel(config);

	EXPECT_FALSE(fs::exists(result.importedModelRoot / "training_setup.json"));
	const auto setup = RocketForge::LoadModelAgentSetup(result.importedModelRoot / "agent_setup.json");
	ASSERT_TRUE(setup.has_value());
	EXPECT_EQ(setup->activationType, RocketForge::ModelActivationType::RELU);
}

TEST(ImportSourceInspection, ExpectsTheActionEncodersThatReachCouplingSaved) {
	const auto folder = RocketForgeTests::TestTempDir("import-reach-coupling");
	const auto writeState = [&](bool coupled) {
		const nlohmann::json state = {{"schema_version", 1}, {"enabled", true}, {"car_state_head", false}, {"encoder_coupling", coupled}};
		std::ofstream(folder / "REACH_STATE.json") << state.dump();
	};
	const auto writeModel = [&](const std::string& name) { std::ofstream(folder / name) << "weights"; };

	for (const char* name : {"REACH_PSI_CAR", "REACH_PSI_BALL", "REACH_PHI_POLICY", "REACH_PHI_CRITIC"}) {
		writeModel(std::string(name) + ".lt");
		writeModel(std::string(name) + "_OPTIM.lt");
	}

	const bool transfer = false;
	writeState(true);
	EXPECT_TRUE(RocketForgeTraining::ImportedModelStorageInternal::MissingReachabilityFiles(folder, transfer).empty());

	writeState(false);
	const std::vector<std::string> uncoupledMissing = {"REACH_PHI.lt", "REACH_PHI_OPTIM.lt"};
	EXPECT_EQ(RocketForgeTraining::ImportedModelStorageInternal::MissingReachabilityFiles(folder, transfer), uncoupledMissing);
}
