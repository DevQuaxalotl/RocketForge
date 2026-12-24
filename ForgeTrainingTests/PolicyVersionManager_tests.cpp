#include <gtest/gtest.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include "TestSupport.h"

#include <RocketForgeLearner/Versions/PolicyVersionManager.h>
#include <RocketForgeLearner/Versions/PolicyCompatibility.h>
#include <RocketForgeLearner/Ratings/SkillBenchmarkRegistry.h>
#include <RocketForgeLearner/Ratings/SkillBenchmarks.h>
#include "SaveConverter/SaveConverter.h"
#include "SaveConverter/SaveMigrationSteps.h"
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/Ratings/SkillEstimation.h>
#include <RocketForgeLearner/Ratings/SkillTestRuntime.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/BallPrediction/ProfiledObsBuilder.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/TypeName.h>
#include <TrainingStage.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <set>
#include <numbers>
#include <nlohmann/json.hpp>
#include <string>

namespace fs = std::filesystem;

namespace {
	fs::path TempPolicyVersionManagerRoot(const std::string& name)
	{
		return RocketForgeTests::TestTempDir(name);
	}

	RocketForge::SkillRating MakeSkillRating(float mu) {
		RocketForge::SkillRating rating = {};
		for (const std::string& mode : RocketForge::SkillRating::ModeNames())
			rating.data[mode] = RocketForge::SkillEstimate{mu, 15.0f};
		return rating;
	}

	RocketForge::SkillBenchmark MakeBenchmark(
		const fs::path& benchmarkRoot,
		const std::string& id,
		const std::string& createdAt,
		float mu,
		uint64_t timesteps
	) {
		RocketForge::SkillBenchmark benchmark = {};
		benchmark.id = id;
		benchmark.folderName = id;
		benchmark.createdAt = createdAt;
		benchmark.timesteps = timesteps;
		benchmark.folder = benchmarkRoot / id;
		benchmark.ratings = MakeSkillRating(mu);
		fs::create_directories(benchmark.folder);
		return benchmark;
	}

	bool HasBenchmark(const std::vector<RocketForge::SkillBenchmark>& benchmarks, const std::string& id) {
		return std::find_if(benchmarks.begin(), benchmarks.end(), [&](const RocketForge::SkillBenchmark& benchmark) {
				   return benchmark.id == id;
			   }) != benchmarks.end();
	}

	bool HasBenchmarkIndex(
		const std::vector<RocketForge::SkillBenchmark>& benchmarks,
		const std::vector<int>& indices,
		const std::string& id
	) {
		for (int idx : indices)
			if (idx >= 0 && idx < (int)benchmarks.size() && benchmarks[idx].id == id)
				return true;
		return false;
	}

	/** The compatibility record a manager with no models and a default environment expects of its saves. */
	std::string DefaultPolicyCompatibilityJson() {
		const RLGC::EnvSetConfig envConfig = {};
		const nlohmann::json compatibility = {
			{"schema_version", RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION},
			{"tick_skip", envConfig.tickSkip},
			{"action_delay", envConfig.actionDelay},
			{"game_mode", (int)envConfig.envCreateCfg.mode},
			{"max_team_size", envConfig.envCreateCfg.maxTeamSize},
			{"models", nlohmann::json::array()},
		};
		return compatibility.dump();
	}

	void WriteSkillBenchmark(
		const fs::path& benchmarkRoot,
		const std::string& id,
		const std::string& sourceVersionId,
		uint64_t timesteps)
	{
		fs::path folder = benchmarkRoot / id;
		fs::create_directories(folder);

		std::ofstream fOut(folder / "STATS.json");
		fOut << "{\n"
			 << "    \"benchmark_id\": \"" << id << "\",\n"
			 << "    \"benchmark_folder_name\": \"" << id << "\",\n"
			 << "    \"created_at\": \"20260101-000000\",\n"
			 << "    \"source_stage_name\": \"stage\",\n"
			 << "    \"policy_compatibility\": " << DefaultPolicyCompatibilityJson() << ",\n";
		if (!sourceVersionId.empty())
			fOut << "    \"source_version_id\": \"" << sourceVersionId << "\",\n";
		fOut << "    \"timesteps\": " << timesteps << "\n"
			<< "}";
	}

	fs::path MakeRecentPolicyVersionFolder(
		const fs::path& root,
		const std::string& sourceVersionId,
		uint64_t timesteps)
	{
		return root / RocketForge::MakeRecentPolicyVersionFolderName(sourceVersionId, timesteps);
	}

	/** Records that segmentId went back to before the saved policy and kept it. */
	void MarkUnusedBy(const fs::path& folder, const std::string& segmentId) {
		const fs::path path = folder / RocketForge::SAVED_POLICY_STATS_FILE_NAME;
		std::ifstream input(path);
		nlohmann::json stats = nlohmann::json::parse(input);
		input.close();
		stats[RocketForge::UNUSED_BY_JSON_KEY] = {segmentId};
		std::ofstream(path) << stats.dump();
	}

	void WriteRecentPolicyVersion(
		const fs::path& root,
		const std::string& sourceVersionId,
		uint64_t timesteps,
		const std::string& policyCompatibilityJson = {})
	{
		fs::path folder = MakeRecentPolicyVersionFolder(root, sourceVersionId, timesteps);
		fs::create_directories(folder);

		std::ofstream fOut(folder / "STATS.json");
		fOut << "{\n"
			<< "    \"timesteps\": " << timesteps << ",\n"
			<< "    \"source_version_id\": \"" << sourceVersionId << "\"";
		if (!policyCompatibilityJson.empty())
			fOut << ",\n    \"policy_compatibility\": " << policyCompatibilityJson << "\n";
		else
			fOut << "\n";
		fOut
			<< "}";
	}

	bool HasRecentPolicyVersion(
		const fs::path& root,
		const std::string& sourceVersionId,
		uint64_t timesteps)
	{
		return fs::exists(MakeRecentPolicyVersionFolder(root, sourceVersionId, timesteps));
	}

	std::unique_ptr<Agent> CreateRegisteredAgent(const std::string& name)
	{
		return AgentRegistry::Create(name);
	}

	struct FixedSeriesTinyObsBuilder : RLGC::ObsBuilder {
		RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override
		{
			return { 0.0f, 1.0f };
		}
	};

	struct FixedSeriesIdleActionParser : RLGC::ActionParser {
		RLGC::Action ParseAction(int actionIdx, const RLGC::Player& player, const RLGC::GameState& state) override
		{
			return {};
		}

		int GetActionAmount() override
		{
			return 1;
		}
	};

	RLGC::EnvSetConfig MakeFixedSeriesEnvConfig(int tickSkip)
	{
		RLGC::EnvSetConfig config = {};
		config.numArenas = 1;
		config.tickSkip = tickSkip;
		config.actionDelay = 0;
		config.saveRewards = false;
		config.envCreateCfg = RLGC::EnvCreateConfig(1, (uint8_t)RocketSim::GameMode::SOCCAR);
		config.envCreateCfg.maxTeamSize = 1;
		config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
			const int teamSize = createConfig.teamSizeOverride > 0 ? createConfig.teamSizeOverride : 1;
			RLGC::EnvCreateResult result = {};
			result.arena = RocketSim::Arena::Create(createConfig.mode);
			for (int i = 0; i < teamSize; i++) {
				result.arena->AddCar(RocketSim::Team::BLUE);
				result.arena->AddCar(RocketSim::Team::ORANGE);
			}
			result.obsBuilder = new FixedSeriesTinyObsBuilder();
			result.actionParser = new FixedSeriesIdleActionParser();
			return result;
		};
		return config;
	}

	RocketForge::LearnerConfig MakeFixedSeriesPPOConfig()
	{
		RocketForge::LearnerConfig config = {};
		RocketForge::ApplyVersion1Defaults(config);
		config.rollout.batchSize = 12;
		config.rollout.microBatchSize = 4;
		config.networks.sharedHead.layerSizes = { 8 };
		config.networks.sharedHead.addOutputLayer = false;
		config.networks.policy.layerSizes = { 8 };
		config.networks.critic.layerSizes = { 8 };
		config.networks.inference.minActionProbability = 0;
		return config;
	}

	RocketForge::FixedSeriesOpponent MakeFixedSeriesOpponent(RocketForge::NetworkSet* models, const std::string& label, int tickSkip) {
		RocketForge::FixedSeriesOpponent opponent = {};
		opponent.label = label;
		opponent.runtime.models = models;
		opponent.runtime.obsSize = 2;
		opponent.runtime.numActions = 1;
		opponent.runtime.tickSkip = tickSkip;
		opponent.runtime.actionDelay = 0;
		opponent.runtime.makeRuntimeComponents = []() {
			return RocketForge::PolicyMatchRuntimeComponents{
				std::make_unique<FixedSeriesTinyObsBuilder>(),
				std::make_unique<FixedSeriesIdleActionParser>()
			};
		};
		return opponent;
	}
}

TEST(PolicyVersionManager, LoadStaticOpponentsUsesSourceAgentRuntime)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	fs::path root = TempPolicyVersionManagerRoot("public_static_opponent");
	fs::path registryPath = root / "static_opponents.json";
	std::unique_ptr<Agent> nexto = AgentRegistry::Create("Nexto");

	nlohmann::json registry = {
		{ "static_opponents", nlohmann::json::array({
			{
				{ "source_agent", "Nexto" },
				{ "source_stage", "Imported Models" },
				{ "source_version_id", "RLBotPack" },
				{ "display_name", "Nexto (RLBotPack)" },
				{ "checkpoint_path", nexto->modelPath.string() }
			}
		}) }
	};
	std::ofstream(registryPath) << registry.dump(2);

	RocketForge::PartialModelConfig policy = {};
	policy.layerSizes = { 8 };
	RocketForge::NetworkSet learnerModels({.policy = policy}, {4, 5}, torch::kCPU);

	RocketForge::SkillTrackerConfig skillConfig = {};
	RLGC::EnvSetConfig envConfig = {};
	envConfig.tickSkip = 8;
	envConfig.actionDelay = 7;
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 4, 1, skillConfig, envConfig, false);
	manager.registryPath = registryPath;
	manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);

	ASSERT_EQ(manager.versions.size(), size_t(1));
	RocketForge::PolicyVersion& loaded = manager.versions.front();
	ASSERT_TRUE(loaded.inferenceAgent != nullptr);
	ASSERT_EQ(loaded.inferenceAgent->agentName, std::string("Nexto"));
	ASSERT_EQ(loaded.inferenceObsSize, 1057);
	ASSERT_EQ(loaded.inferenceNumActions, 90);
	ASSERT_TRUE(loaded.inferenceDeterministic);
	ASSERT_EQ(loaded.staticSelectionKey, std::string("Nexto\nV1\nImported Models\nRLBotPack"));

	torch::Tensor logits = loaded.models.Policy().Forward(torch::zeros({1, 1057}));
	ASSERT_EQ(logits.size(1), int64_t(90));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadStaticOpponentsSkipsUnresolvedEntries)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	fs::path root = TempPolicyVersionManagerRoot("unresolved_static_opponent");
	fs::path registryPath = root / "static_opponents.json";
	std::unique_ptr<Agent> nexto = AgentRegistry::Create("Nexto");

	const nlohmann::json unresolved = { { "source_agent", "Nexto" }, { "source_build", "V1" }, { "source_version_id", "v9.9" } };
	const nlohmann::json resolved = {
		{ "source_agent", "Nexto" },
		{ "source_stage", "Imported Models" },
		{ "source_version_id", "RLBotPack" },
		{ "checkpoint_path", nexto->modelPath.string() }
	};

	RocketForge::PartialModelConfig policy = {};
	policy.layerSizes = { 8 };
	RocketForge::NetworkSet learnerModels({.policy = policy}, {4, 5}, torch::kCPU);

	RocketForge::SkillTrackerConfig skillConfig = {};
	RLGC::EnvSetConfig envConfig = {};
	envConfig.tickSkip = 8;
	envConfig.actionDelay = 7;
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 4, 1, skillConfig, envConfig, false);
	manager.registryPath = registryPath;

	std::ofstream(registryPath) << nlohmann::json({ { "static_opponents", { resolved, unresolved } } }).dump(2);
	manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);
	ASSERT_EQ(manager.versions.size(), size_t(1));
	ASSERT_EQ(manager.versions.front().sourceVersionId, std::string("RLBotPack"));

	std::ofstream(registryPath) << nlohmann::json({ { "static_opponents", { unresolved } } }).dump(2);
	ASSERT_THROW(manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent), std::runtime_error);

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadSkillReferencesReadsStoredRatings)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	fs::path root = TempPolicyVersionManagerRoot("skill_reference_ratings");
	fs::path registryPath = root / "skill_references.json";
	std::unique_ptr<Agent> nexto = AgentRegistry::Create("Nexto");

	nlohmann::json registry = {
		{ "skill_references", nlohmann::json::array({
			{
				{ "source_agent", "Nexto" },
				{ "source_stage", "Imported Models" },
				{ "source_version_id", "RLBotPack" },
				{ "display_name", "Nexto (RLBotPack)" },
				{ "checkpoint_path", nexto->modelPath.string() },
				{ "skill_ratings", { { "1v1", 1400.0 }, { "3v3", -10.0 }, { "2v2", "abc" } } }
			}
		}) }
	};
	std::ofstream(registryPath) << registry.dump(2);

	RocketForge::PartialModelConfig policy = {};
	policy.layerSizes = { 8 };
	RocketForge::NetworkSet learnerModels({.policy = policy}, {4, 5}, torch::kCPU);

	RocketForge::SkillTrackerConfig skillConfig = {};
	RLGC::EnvSetConfig envConfig = {};
	envConfig.tickSkip = 8;
	envConfig.actionDelay = 7;
	RocketForge::PolicyVersionManager manager(root, -1, 0, skillConfig, envConfig, false);
	manager.registryPath = registryPath;
	manager.registryListKey = "skill_references";
	manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);

	ASSERT_EQ(manager.versions.size(), size_t(1));
	const RocketForge::PolicyVersion& loaded = manager.versions.front();
	ASSERT_EQ(loaded.staticSelectionKey, std::string("Nexto\nV1\nImported Models\nRLBotPack"));
	ASSERT_TRUE(loaded.ratings.data.contains("1v1"));
	ASSERT_NEAR(loaded.ratings.data.at("1v1").mu, 1400.0f, 1e-3f);
	ASSERT_NEAR(loaded.ratings.data.at("1v1").sigma, 0.0f, 1e-6f);
	ASSERT_FALSE(loaded.ratings.data.contains("2v2"));
	ASSERT_TRUE(loaded.ratings.data.contains("3v3"));
	ASSERT_NEAR(loaded.ratings.data.at("3v3").mu, -10.0f, 1e-3f);

	fs::remove_all(root);
}

TEST(PolicyVersionManager, WriteSkillReferenceRatingPreservesOtherFields)
{
	fs::path root = TempPolicyVersionManagerRoot("skill_reference_write");
	fs::create_directories(root);
	fs::path registryPath = root / "skill_references.json";

	const nlohmann::json untouched = {
		{ "source_agent", "Nexto" },
		{ "source_build", "V1" },
		{ "source_stage", "Imported Models" },
		{ "source_version_id", "RLBotPack" },
		{ "display_name", "Nexto (RLBotPack)" },
		{ "skill_ratings", { { "1v1", 1400.0 } } }
	};
	const nlohmann::json malformed = {
		{ "source_agent", 5 },
		{ "source_stage", "ground" }
	};
	const nlohmann::json target = {
		{ "source_agent", "source-agent" },
		{ "source_build", "Main 6M" },
		{ "source_stage", "ground" },
		{ "source_version_id", "v1.04" },
		{ "display_name", "Main ground" },
		{ "checkpoint_path", "C:/models/source/checkpoints/6000000" },
		{ "skill_ratings", { { "1v1", 1100.0 } } }
	};
	nlohmann::json registry = {
		{ "schema_version", 1 },
		{ "target_agent", "example-agent" },
		{ "skill_references", nlohmann::json::array({ untouched, malformed, target }) }
	};
	std::ofstream(registryPath) << registry.dump(2);

	RocketForge::PolicyVersionManager::WriteSkillReferenceRating(registryPath, "source-agent\nMain 6M\nground\nv1.04", "2v2", 1350.0f);

	std::ifstream fIn(registryPath);
	const nlohmann::json written = nlohmann::json::parse(fIn);
	fIn.close();

	const nlohmann::json& references = written.at("skill_references");
	ASSERT_EQ(references.size(), size_t(3));
	ASSERT_EQ(references[0], untouched);
	ASSERT_EQ(references[1], malformed);
	ASSERT_EQ(written.value("target_agent", std::string()), std::string("example-agent"));
	ASSERT_FALSE(fs::exists(registryPath.string() + ".tmp"));

	const nlohmann::json& updated = references[2];
	ASSERT_EQ(updated.value("display_name", std::string()), std::string("Main ground"));
	ASSERT_EQ(updated.value("checkpoint_path", std::string()), std::string("C:/models/source/checkpoints/6000000"));
	ASSERT_NEAR(updated.at("skill_ratings").at("1v1").get<float>(), 1100.0f, 1e-3f);
	ASSERT_NEAR(updated.at("skill_ratings").at("2v2").get<double>(), 1350.0f, 1e-3f);

	RocketForge::PolicyVersionManager::WriteSkillReferenceRating(registryPath, "Missing\nV1\nground\nv9.00", "1v1", 1.0f);

	std::ifstream fInAfterMiss(registryPath);
	ASSERT_EQ(nlohmann::json::parse(fInAfterMiss), written);
	fInAfterMiss.close();

	fs::remove_all(root);
}

TEST(PolicyVersionManager, WriteSkillReferenceRatingLeavesAnUnknownScaleUntouched) {
	fs::path root = TempPolicyVersionManagerRoot("skill_reference_unknown_scale");
	fs::create_directories(root);
	fs::path registryPath = root / "skill_references.json";

	const nlohmann::json entry = {
		{"source_agent", "source-agent"},
		{"source_build", "V1"},
		{"source_stage", "ground"},
		{"source_version_id", "v1.04"},
		{RocketForge::MMR_SCALE_KEY, 3},
		{"skill_ratings", {{"1v1", 1100.0}}}
	};
	const nlohmann::json registry = {{"skill_references", nlohmann::json::array({entry})}};
	std::ofstream(registryPath) << registry.dump(2);

	RocketForge::PolicyVersionManager::WriteSkillReferenceRating(registryPath, "source-agent\nV1\nground\nv1.04", "2v2", 1350.0f);

	std::ifstream fIn(registryPath);
	ASSERT_EQ(nlohmann::json::parse(fIn), registry);
	fIn.close();

	fs::remove_all(root);
}

TEST(PolicyVersionManager, StaticOpponentBallPredictionEngineOverridesSavedPredictor)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);

	fs::path root = TempPolicyVersionManagerRoot("static_opponent_prediction_engine");
	fs::path registryPath = root / "static_opponents.json";
	std::unique_ptr<Agent> nexto = AgentRegistry::Create("Nexto");
	ASSERT_EQ(nexto->GetBallPredictionEngineVersion(), 2);

	nlohmann::json registry = {
		{ "static_opponents", nlohmann::json::array({
			{
				{ "source_agent", "Nexto" },
				{ "source_stage", "Imported Models" },
				{ "source_version_id", "RLBotPack" },
				{ "display_name", "Nexto (RLBotPack)" },
				{ "checkpoint_path", nexto->modelPath.string() }
			}
		}) }
	};
	std::ofstream(registryPath) << registry.dump(2);

	RocketForge::PartialModelConfig policy = {};
	policy.layerSizes = { 8 };
	RocketForge::NetworkSet learnerModels({.policy = policy}, {4, 5}, torch::kCPU);

	struct Case {
		std::string label;
		std::optional<RocketSim::EngineId> overrideEngine;
		int expectedEngine;
	};
	const Case cases[] = {
		{ "own predictor", std::nullopt, 2 },
		{ "learner predictor", RocketSim::EngineId::V3, 3 },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		RLGC::EnvSetConfig envConfig = {};
		envConfig.tickSkip = 8;
		envConfig.actionDelay = 7;
		RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 4, 1, {}, envConfig, false);
		manager.registryPath = registryPath;
		manager.staticOpponentBallPredictionEngine = testCase.overrideEngine;
		manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);

		ASSERT_EQ(manager.versions.size(), size_t(1));
		const RocketForge::PolicyVersion& loaded = manager.versions.front();
		EXPECT_EQ(loaded.inferenceAgent->GetBallPredictionEngineVersion(), testCase.expectedEngine);
		EXPECT_EQ(loaded.inferenceAgent->trainingEngineVersion, 2);
		EXPECT_EQ(loaded.inferenceObsSize, 1057);
	}

	fs::remove_all(root);
}

TEST(PolicyVersionManager, SavedSourceSetupOverridesCurrentAgentAndSupportsSlowerCadence)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::string agentName = "saved-static-runtime-test-agent";
	AgentRegistry::RegisterOrReplace(agentName, [agentName]() {
		auto agent = std::make_unique<Agent>();
		agent->agentName = agentName;
		agent->tickSkip = 4;
		agent->actionDelay = 3;
		agent->maxTeamSize = 3;
		agent->sharedHead.layerSizes = { 31 };
		agent->policy.layerSizes = { 29 };
		return agent;
	});

	Agent savedAgent;
	savedAgent.agentName = agentName;
	savedAgent.tickSkip = 8;
	savedAgent.actionDelay = 7;
	savedAgent.maxTeamSize = 2;
	savedAgent.sharedHead.layerSizes = { 13 };
	savedAgent.policy.layerSizes = { 17, 11 };
	const RocketForge::AgentSetupSnapshot savedSetup =
		RocketForge::CaptureAgentSetupSnapshot(savedAgent);

	fs::path root = TempPolicyVersionManagerRoot("saved_source_setup");
	fs::path modelFolder = root / "checkpoint";
	fs::path registryPath = root / "static_opponents.json";
	fs::create_directories(modelFolder);

	std::unique_ptr<RLGC::ActionParser> sourceActionParser(savedAgent.MakeActionParser());
	const int sourceObsSize = savedAgent.GetObsSize();
	const int sourceNumActions = sourceActionParser->GetActionAmount();
	auto sourceModels = savedAgent.MakeInferenceNetworks(sourceObsSize, sourceNumActions, torch::kCPU);
	sourceModels->Save(modelFolder);

	nlohmann::json registry = {
		{ "schema_version", 2 },
		{ "static_opponents", nlohmann::json::array({
			{
				{ "source_agent", agentName },
				{ "source_stage", "test-stage" },
				{ "source_version_id", "saved-setup" },
				{ "display_name", "Saved setup opponent" },
				{ "checkpoint_path", modelFolder.string() },
				{ "agent_setup", RocketForge::AgentSetupSnapshotToJson(savedSetup) }
			}
		}) }
	};
	std::ofstream(registryPath) << registry.dump(2);

	RocketForge::PartialModelConfig learnerPolicy = {};
	learnerPolicy.layerSizes = { 7 };
	RocketForge::NetworkSet learnerModels({.policy = learnerPolicy}, {4, 5}, torch::kCPU);

	RLGC::EnvSetConfig envConfig = {};
	envConfig.tickSkip = 4;
	envConfig.actionDelay = 3;
	envConfig.envCreateCfg.maxTeamSize = 3;
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 4, 1, {}, envConfig, false);
	manager.registryPath = registryPath;
	manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);

	ASSERT_EQ(manager.versions.size(), size_t(1));
	RocketForge::PolicyVersion& loaded = manager.versions.front();
	ASSERT_TRUE(loaded.inferenceAgent != nullptr);
	ASSERT_EQ(loaded.inferenceAgent->tickSkip, 8);
	ASSERT_EQ(loaded.inferenceAgent->actionDelay, 7);
	ASSERT_EQ(loaded.inferenceAgent->maxTeamSize, 2);
	ASSERT_EQ(loaded.inferenceObsSize, sourceObsSize);
	ASSERT_EQ(loaded.inferenceNumActions, sourceNumActions);
	ASSERT_EQ(loaded.models.Policy().config.layerSizes, std::vector<int>({17, 11}));
	ASSERT_EQ(loaded.inferenceCadenceRatio, 2);
	ASSERT_EQ(loaded.inferenceActionApplyStep, 1);
	ASSERT_EQ(loaded.inferenceActionApplyTick, 3);
	ASSERT_FALSE(loaded.inferenceRequiresEarlyAction);

	savedAgent.actionDelay = 0;
	registry["static_opponents"][0]["agent_setup"] =
		RocketForge::AgentSetupSnapshotToJson(RocketForge::CaptureAgentSetupSnapshot(savedAgent));
	std::ofstream(registryPath) << registry.dump(2);
	manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);

	ASSERT_EQ(manager.versions.size(), size_t(1));
	ASSERT_EQ(manager.versions.front().inferenceCadenceRatio, 2);
	ASSERT_EQ(manager.versions.front().inferenceActionApplyStep, 0);
	ASSERT_EQ(manager.versions.front().inferenceActionApplyTick, 0);
	ASSERT_TRUE(manager.versions.front().inferenceRequiresEarlyAction);

	// A native boundary after the learner's holds the opponent's previous action until its own tick.
	manager.baseEnvSetConfig.actionDelay = 2;
	savedAgent.actionDelay = 3;
	registry["static_opponents"][0]["agent_setup"] =
		RocketForge::AgentSetupSnapshotToJson(RocketForge::CaptureAgentSetupSnapshot(savedAgent));
	std::ofstream(registryPath) << registry.dump(2);
	manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);

	ASSERT_EQ(manager.versions.size(), size_t(1));
	ASSERT_EQ(manager.versions.front().inferenceActionApplyStep, 0);
	ASSERT_EQ(manager.versions.front().inferenceActionApplyTick, 3);
	ASSERT_FALSE(manager.versions.front().inferenceRequiresEarlyAction);
	ASSERT_TRUE(manager.versions.front().inferenceAppliesLate);

	manager.ClearVersions();
	fs::remove_all(root);
}

TEST(PolicyVersionManager, StaticOpponentRegistryFailsClosed)
{
	fs::path root = TempPolicyVersionManagerRoot("static_registry_fails_closed");
	fs::path modelFolder = root / "checkpoint";
	fs::path registryPath = root / "static_opponents.json";
	fs::create_directories(modelFolder);

	RocketForge::PartialModelConfig policy = {};
	policy.layerSizes = { 8 };
	RocketForge::NetworkSet learnerModels({.policy = policy}, {4, 5}, torch::kCPU);
	learnerModels.Save(modelFolder);

	nlohmann::json registry = {
		{"schema_version", 2},
		{"static_opponents",
		 nlohmann::json::array(
			 {{{"source_agent", "example-agent"},
			   {"source_stage", "legacy"},
			   {"source_version_id", "loadable"},
			   {"checkpoint_path", modelFolder.string()}},
			  {{"source_agent", "missing-source-agent"},
			   {"source_stage", "test"},
			   {"source_version_id", "broken"},
			   {"checkpoint_path", modelFolder.string()}}}
		 )}
	};
	std::ofstream(registryPath) << registry.dump(2);

	RLGC::EnvSetConfig envConfig = {};
	envConfig.tickSkip = 8;
	envConfig.actionDelay = 7;
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 4, 1, {}, envConfig, false);
	manager.registryPath = registryPath;

	bool threw = false;
	try {
		manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);
	} catch (const std::runtime_error& e) {
		threw = std::string(e.what()).find("missing-source-agent") != std::string::npos;
	}
	ASSERT_TRUE(threw);
	ASSERT_TRUE(manager.versions.empty());

	fs::remove_all(root);
}

TEST(PolicyVersionManager, StaticOpponentRegistryReportsMistypedEntries) {
	fs::path root = TempPolicyVersionManagerRoot("static_registry_mistyped_entry");
	fs::create_directories(root);
	fs::path registryPath = root / "static_opponents.json";
	std::ofstream(registryPath) << nlohmann::json({{"static_opponents", {{{"checkpoint_path", 5}}}}}).dump(2);

	RocketForge::NetworkSet learnerModels;
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", -1, 0, {}, {}, false);

	std::string message;
	try {
		manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);
	} catch (const std::runtime_error& e) {
		message = e.what();
	}

	ASSERT_NE(message.find("registry path is not set"), std::string::npos) << message;

	manager.registryPath = registryPath;
	message.clear();
	try {
		manager.LoadStaticOpponents(learnerModels, CreateRegisteredAgent);
	} catch (const std::runtime_error& e) {
		message = e.what();
	}

	ASSERT_NE(message.find("entry 1"), std::string::npos) << message;
	ASSERT_TRUE(manager.versions.empty());

	fs::remove_all(root);
}

TEST(PolicyVersionManager, StageValidationRejectsTimestepsPerVersionBelowOne) {
	struct Case {
		std::string label;
		bool savePolicyVersions;
		bool trainAgainstRecentVersions;
		int64_t tsPerVersion;
		bool valid;
	};

	const Case cases[] = {
		{"saving, zero", true, false, 0, false},
		{"self-play, negative", false, true, -5, false},
		{"saving, one", true, false, 1, true},
		{"not saving, zero", false, false, 0, true},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		RocketForge::LearnerConfig config = {};
		config.savePolicyVersions = testCase.savePolicyVersions;
		config.opponents.trainAgainstRecentVersions = testCase.trainAgainstRecentVersions;
		config.tsPerVersion = testCase.tsPerVersion;
		EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config) == nullptr, testCase.valid);
	}
}

TEST(PolicyVersionManager, StageValidationNeedsMoreVersionsThanTheCohortHolds) {
	struct Case {
		int maxRecentVersions;
		bool valid;
	};

	const Case cases[] = {{2, false}, {3, false}, {4, true}, {-1, true}};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.maxRecentVersions);
		RocketForge::LearnerConfig config;
		config.opponents.trainAgainstRecentVersions = true;
		config.opponents.recentOpponentCohortSize = 3;
		config.maxRecentVersions = testCase.maxRecentVersions;
		EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config) == nullptr, testCase.valid);

		config.opponents.trainAgainstRecentVersions = false;
		EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config), nullptr) << "nothing plays the saved versions";
	}
}

TEST(PolicyCompatibility, ComparesTheObsBuilderInsideThePredictor) {
	const std::string wrapper = RLGC::StableTypeName(typeid(RLGC::ProfiledObsBuilder));
	const nlohmann::json current = {{"obs_builder_type", "ExampleObs"}, {"tick_skip", 8}};

	struct Case {
		const char* name;
		nlohmann::json saved;
		bool matches;
	};

	const std::vector<Case> cases = {
		{"the same builder", current, true},
		{"another builder", {{"obs_builder_type", "OtherObs"}, {"tick_skip", 8}}, false},
		{"an old record, which names the wrapper", {{"obs_builder_type", wrapper}, {"tick_skip", 8}}, true},
		{"an old record that differs elsewhere", {{"obs_builder_type", wrapper}, {"tick_skip", 4}}, false},
	};

	for (const Case& test : cases) {
		SCOPED_TRACE(test.name);
		EXPECT_EQ(RocketForge::PolicyCompatibilityMatches(test.saved, current), test.matches);
	}
}

TEST(PolicyCompatibility, RecordsTheAgentsOwnObsBuilder) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	/** The least a stage needs to create an environment. */
	class KickoffStage : public RocketForge::TrainingStage {
	public:
		explicit KickoffStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {}

		std::vector<RocketForge::RewardSpec> GetRewardSpecs() const override { return {{new RLGC::AirReward(), 1.f}}; }

	protected:
		std::vector<RocketForge::WeightedStateSetter> GetStateSetters() const override { return {{new RLGC::KickoffState(), 1.f}}; }
	};

	const auto stage = RocketForge::TrainingStage::Create<KickoffStage>(std::make_unique<Agent>());
	const std::unique_ptr<RLGC::ObsBuilder> obsBuilder(stage->agent->MakeObsBuilder());

	RLGC::EnvSetConfig config = {};
	config.envCreateFn = stage->environmentCreateFunc;
	const nlohmann::json record = RocketForge::BuildPolicyCompatibilityJSON(RocketForge::NetworkSet(), config);
	EXPECT_EQ(record.at("obs_builder_type"), RLGC::StableTypeName(typeid(*obsBuilder)));
}

TEST(PolicyVersionManager, LoadVersions_IgnoresFolderNamesThatOverflow) {
	fs::path root = TempPolicyVersionManagerRoot("recent_policy_overflow");
	fs::path saveFolder = root / "Recent Policy Versions";
	fs::create_directories(saveFolder / "99999999999999999999999");
	fs::create_directories(saveFolder / "v1.00_99999999999999999999999");

	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 3, 1, config, envConfig, true);
	manager.versionId = "v1.00";

	RocketForge::NetworkSet models;
	ASSERT_NO_THROW(manager.LoadVersions(models, 100));
	ASSERT_TRUE(manager.versions.empty());

	fs::remove_all(root);
}

TEST(SkillRating, SeedForSkillTest_ResetsSigmaAndCarriesMu)
{
	RocketForge::SkillTrackerConfig config = {};
	config.initialMu = -50.0f;
	config.initialSigma = 400.0f;

	RocketForge::SkillRating previous = {};
	previous.data["1v1"] = RocketForge::SkillEstimate{2000.0f, 30.0f};
	previous.data["3v3"] = RocketForge::SkillEstimate{1500.0f, 15.0f};

	RocketForge::SkillRating seeded = {};
	seeded.SeedForSkillTest(previous, config);

	ASSERT_EQ(seeded.data["1v1"].mu, 2000.0f);
	ASSERT_EQ(seeded.data["1v1"].sigma, config.initialSigma);
	ASSERT_EQ(seeded.data["2v2"].mu, config.initialMu);
	ASSERT_EQ(seeded.data["2v2"].sigma, config.initialSigma);
	ASSERT_EQ(seeded.data["3v3"].mu, 1500.0f);
	ASSERT_EQ(seeded.data["3v3"].sigma, config.initialSigma);
}

TEST(SkillRating, SeedForSkillTestWithDriftGrowsSigmaWithElapsedTimesteps)
{
	RocketForge::SkillTrackerConfig config = {};
	config.initialSigma = 300.0f;
	config.ratingDriftSigmaPer100MTimesteps = 40.0f;

	RocketForge::SkillRating previous = {};
	previous.data["1v1"] = RocketForge::SkillEstimate{2000.0f, 30.0f};

	RocketForge::SkillRating seeded = {};
	seeded.SeedForSkillTestWithDrift(previous, 100'000'000, config);

	ASSERT_EQ(seeded.data["1v1"].mu, 2000.0f);
	ASSERT_NEAR(seeded.data["1v1"].sigma, 50.0f, 0.01f);
	ASSERT_EQ(seeded.data["2v2"].sigma, config.initialSigma);
}

TEST(SkillRating, SeedForSkillTestWithDriftKeepsSigmaWhenNoTimestepsElapsed)
{
	RocketForge::SkillTrackerConfig config = {};

	RocketForge::SkillRating previous = {};
	previous.data["1v1"] = RocketForge::SkillEstimate{2000.0f, 30.0f};

	RocketForge::SkillRating seeded = {};
	seeded.SeedForSkillTestWithDrift(previous, 0, config);

	ASSERT_EQ(seeded.data["1v1"].mu, 2000.0f);
	ASSERT_NEAR(seeded.data["1v1"].sigma, 30.0f, 0.001f);
}

TEST(PolicyVersionManager, GetTimestepsSinceLastSkillTest)
{
	ASSERT_EQ(RocketForge::PolicyVersionManager::GetTimestepsSinceLastSkillTest(500, 200), uint64_t(300));
	ASSERT_EQ(RocketForge::PolicyVersionManager::GetTimestepsSinceLastSkillTest(500, 0), uint64_t(0));
	ASSERT_EQ(RocketForge::PolicyVersionManager::GetTimestepsSinceLastSkillTest(100, 200), uint64_t(0));
	ASSERT_EQ(RocketForge::PolicyVersionManager::GetTimestepsSinceLastSkillTest(200, 200), uint64_t(0));
}

TEST(SkillRating, SeedForSkillTestWithDriftCapsAtInitialSigma)
{
	RocketForge::SkillTrackerConfig config = {};
	config.initialSigma = 300.0f;

	RocketForge::SkillRating previous = {};
	previous.data["1v1"] = RocketForge::SkillEstimate{0.0f, 290.0f};

	RocketForge::SkillRating seeded = {};
	seeded.SeedForSkillTestWithDrift(previous, 10'000'000'000ull, config);

	ASSERT_EQ(seeded.data["1v1"].sigma, 300.0f);
}

TEST(PolicyVersionManager, RunningStatsRoundTripLastRunTimestep)
{
	fs::path root = TempPolicyVersionManagerRoot("running_stats_last_run");
	fs::path saveFolder = root / "Recent Policy Versions";

	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	RLGC::EnvSetConfig envConfig = {};

	RocketForge::PolicyVersionManager saved(saveFolder, 1, 1, config, envConfig, false);
	saved.skill.lastRunTimestep = 123456;

	nlohmann::json json = {};
	saved.AddRunningStatsToJSON(json);

	RocketForge::PolicyVersionManager loaded(saveFolder, 1, 1, config, envConfig, false);
	loaded.LoadRunningStatsFromJSON(json);
	ASSERT_EQ(loaded.skill.lastRunTimestep, uint64_t(123456));

	RocketForge::PolicyVersionManager legacy(saveFolder, 1, 1, config, envConfig, false);
	legacy.skill.lastRunTimestep = 99;
	legacy.LoadRunningStatsFromJSON(nlohmann::json::object());
	ASSERT_EQ(legacy.skill.lastRunTimestep, uint64_t(0));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, ResumeRefusesRatingsOnAnUnknownScale) {
	fs::path root = TempPolicyVersionManagerRoot("running_stats_unknown_scale");
	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, false);

	const nlohmann::json stats = {{RocketForge::MMR_SCALE_KEY, 3}, {"skill_ratings", {{"1v1", {{"mu", 90.0}, {"sigma", 60.0}}}}}};
	ASSERT_THROW(manager.LoadRunningStatsFromJSON(stats), std::runtime_error);

	fs::remove_all(root);
}

TEST(SkillRating, ConvertedGaussianRatingsPreservePredictionsAndResumeUnchanged) {
	const RocketForge::SkillTrackerConfig config;
	RocketForge::SkillTrackerConfig legacy;
	legacy.beta = 150.0f;
	legacy.minSigma = 15.0f;

	nlohmann::json checkpoint = {{"skill_ratings", {{"1v1", {{"mu", 90.0}, {"sigma", 60.0}}}, {"2v2", -30.0}, {"3v3", {{"sigma", 10.0}}}}}};
	RocketForge::MigrateSkillEstimates(checkpoint);
	RocketForge::SkillRating ratings;
	ratings.ReadFromJSON(checkpoint, config);

	auto& current = ratings.data.at("1v1");
	auto& opponent = ratings.data.at("2v2");
	RocketForge::SkillEstimate oldCurrent = {90.0f, 60.0f};
	const RocketForge::SkillEstimate oldOpponent = {-30.0f, 300.0f};

	ASSERT_FLOAT_EQ(opponent.sigma, config.initialSigma);
	ASSERT_FLOAT_EQ(ratings.data.at("3v3").mu, config.initialMu);
	ASSERT_NEAR(
		RocketForge::GetExpectedWinProbability(current, opponent, config),
		RocketForge::GetExpectedWinProbability(oldCurrent, oldOpponent, legacy),
		1e-6
	);

	RocketForge::UpdateSkillEstimateAgainstFixedOpponent(current, opponent, true, config);
	RocketForge::UpdateSkillEstimateAgainstFixedOpponent(oldCurrent, oldOpponent, true, legacy);
	ASSERT_NEAR(current.mu, oldCurrent.mu * RocketForge::LEGACY_MMR_MULTIPLIER, 1e-4);
	ASSERT_NEAR(current.sigma, oldCurrent.sigma * RocketForge::LEGACY_MMR_MULTIPLIER, 1e-4);

	nlohmann::json saved;
	ratings.WriteToJSON(saved);
	RocketForge::SkillRating resumed;
	resumed.ReadFromJSON(saved, config);
	ASSERT_FLOAT_EQ(resumed.data.at("1v1").mu, current.mu);
	ASSERT_FLOAT_EQ(resumed.data.at("1v1").sigma, current.sigma);
}

TEST(SkillLikelihood, FixedOpponentUpsetFollowsTheExactUpdateIntoTheFarTail) {
	const RocketForge::SkillTrackerConfig config;
	const double currentVariance = double(config.initialSigma) * config.initialSigma;
	const double variance = currentVariance + RocketForge::MatchPerformanceVariance(config);
	const double scale = std::sqrt(variance);

	struct Case {
		double gap;
		double expectedMove;
	};

	// -6 uses the direct ratio and -20 the tail series; neither is clamped, so an upset this far out moves the rating thousands.
	const Case cases[] = {{-6.0, 1971.32}, {-20.0, 6417.90}};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.gap);
		RocketForge::SkillEstimate current = {0.0f, config.initialSigma};
		const RocketForge::SkillEstimate favourite = {static_cast<float>(-testCase.gap * scale), 0.0f};
		RocketForge::UpdateSkillEstimateAgainstFixedOpponent(current, favourite, true, config);

		// slope = φ(g) / Φ(g) for the standardized gap g; erfc stays accurate in double this far out.
		const double gap = -double(favourite.mu) / scale;
		const double density = std::exp(-0.5 * gap * gap) / std::sqrt(2.0 * std::numbers::pi);
		const double probability = 0.5 * std::erfc(-gap / std::sqrt(2.0));
		const double slope = density / probability;
		const double information = slope * (slope + gap);
		const double posteriorVariance = currentVariance * (1.0 - currentVariance * information / variance);

		ASSERT_NEAR(current.mu, currentVariance * slope / scale, 0.01);
		ASSERT_NEAR(current.mu, testCase.expectedMove, 0.01);
		ASSERT_NEAR(current.sigma, std::sqrt(std::max(double(config.minSigma) * config.minSigma, posteriorVariance)), 0.01);
	}
}

TEST(PolicyVersionManager, UpdateSkillEstimateAgainstFixedOpponent_MutatesOnlyCurrent)
{
	RocketForge::SkillTrackerConfig config = {};
	config.beta = 150.0f;
	config.minSigma = 15.0f;

	RocketForge::SkillEstimate current = {1000.0f, 300.0f};
	const RocketForge::SkillEstimate opponent = {900.0f, 15.0f};

	RocketForge::UpdateSkillEstimateAgainstFixedOpponent(current, opponent, false, config);

	ASSERT_TRUE(current.mu < 1000.0f);
	ASSERT_TRUE(current.sigma < 300.0f);
	ASSERT_EQ(opponent.mu, 900.0f);
	ASSERT_EQ(opponent.sigma, 15.0f);
}

TEST(PolicyVersionManager, BuildSkillBenchmarkPool_IncludesRatingCoverage)
{
	fs::path root = TempPolicyVersionManagerRoot("benchmark_pool_coverage");
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	RocketForge::SkillTrackerConfig config = {};
	config.benchmarkPruneMaxExpectedWinProb = 0.995f;
	RocketForge::SkillRating current = MakeSkillRating(1000.0f);

	std::vector<RocketForge::SkillBenchmark> benchmarks;
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "close_even", "20260101-000000", 1000.0f, 1000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "close_low", "20260101-000001", 980.0f, 2000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "close_high", "20260101-000002", 1020.0f, 3000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "lower_near", "20260101-000003", 900.0f, 4000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "lower_mid", "20260101-000004", 700.0f, 5000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "lower_extra", "20260101-000005", 600.0f, 6000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "lower_far", "20260101-000006", 500.0f, 7000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "higher_near", "20260101-000007", 1100.0f, 8000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "higher_mid", "20260101-000008", 1300.0f, 9000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "higher_extra", "20260101-000009", 1400.0f, 10000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "higher_far", "20260101-000010", 1500.0f, 11000));

	std::vector<int> selected = RocketForge::PolicyVersionManager::BuildSkillBenchmarkPool(current, "1v1", benchmarks, config, 8);

	ASSERT_EQ(selected.size(), size_t(8));
	ASSERT_TRUE(HasBenchmarkIndex(benchmarks, selected, "close_even"));
	ASSERT_TRUE(HasBenchmarkIndex(benchmarks, selected, "lower_far"));
	ASSERT_TRUE(HasBenchmarkIndex(benchmarks, selected, "higher_far"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadBenchmarks_IgnoresNonLineageBenchmarksForScratchSegment)
{
	fs::path root = TempPolicyVersionManagerRoot("scratch_benchmark_lineage");
	fs::path saveFolder = root / "Recent Policy Versions";
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	WriteSkillBenchmark(benchmarkRoot, "v10.05_100_stage", "v10.05", 100);
	WriteSkillBenchmark(benchmarkRoot, "v10.06_200_stage", "", 200);

	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.versionId = "v11.00";

	RocketForge::NetworkSet models;
	manager.LoadBenchmarks(models, 0);

	ASSERT_TRUE(manager.skill.benchmarks.empty());

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadBenchmarks_KeepsCurrentLineageBenchmarks)
{
	fs::path root = TempPolicyVersionManagerRoot("current_benchmark_lineage");
	fs::path saveFolder = root / "Recent Policy Versions";
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	WriteSkillBenchmark(benchmarkRoot, "v11.00_100_stage", "v11.00", 100);
	WriteSkillBenchmark(benchmarkRoot, "v11.01_200_stage", "v11.01", 200);
	WriteSkillBenchmark(benchmarkRoot, "v10.05_300_stage", "v10.05", 300);

	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.versionId = "v11.01";
	manager.recentPolicyVersionSourceIds = { "v11.00" };

	RocketForge::NetworkSet models;
	manager.LoadBenchmarks(models, 200);

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(2));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "v11.00_100_stage"));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "v11.01_200_stage"));
	ASSERT_FALSE(HasBenchmark(manager.skill.benchmarks, "v10.05_300_stage"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadBenchmarks_LeavesNewerBenchmarksOnDisk) {
	fs::path root = TempPolicyVersionManagerRoot("future_benchmark_lineage");
	fs::path saveFolder = root / "Recent Policy Versions";
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	WriteSkillBenchmark(benchmarkRoot, "v11.00_100_stage", "v11.00", 100);
	WriteSkillBenchmark(benchmarkRoot, "v11.00_300_stage", "v11.00", 300);

	const fs::path leftover = benchmarkRoot / "v11.00_150_stage";
	WriteSkillBenchmark(benchmarkRoot, leftover.filename().string(), "v11.00", 150);
	MarkUnusedBy(leftover, "v11.00");

	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.versionId = "v11.00";

	RocketForge::NetworkSet models;
	manager.LoadBenchmarks(models, 200);

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(1));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "v11.00_100_stage"));
	ASSERT_TRUE(fs::exists(benchmarkRoot / "v11.00_100_stage"));
	ASSERT_TRUE(fs::exists(benchmarkRoot / "v11.00_300_stage"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, EnsureInitialSkillBenchmark_AddsAnchorWhenNoLineageBenchmarkLoads) {
	fs::path root = TempPolicyVersionManagerRoot("startup_initial_anchor");
	fs::path saveFolder = root / "Recent Policy Versions";
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	WriteSkillBenchmark(benchmarkRoot, "v10.00_100_old_stage", "v10.00", 100);

	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	config.minTimeSteps = 123;
	config.maxTimeSteps = 456;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.versionId = "v11.00";
	manager.sourceStageName = "stage";

	RocketForge::NetworkSet models;
	manager.LoadBenchmarks(models, 0);
	bool addedInitialAnchor = manager.EnsureInitialSkillBenchmark(models, 0);

	ASSERT_TRUE(addedInitialAnchor);
	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(1));
	ASSERT_TRUE(fs::exists(manager.skill.benchmarks[0].folder / "STATS.json"));
	ASSERT_EQ(manager.skill.nextRunTimestep, uint64_t(123));

	// Another lineage's benchmark is skipped on load, not deleted.
	ASSERT_TRUE(fs::exists(benchmarkRoot / "v10.00_100_old_stage"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, SaveBenchmarks_KeepsBenchmarksItDidNotLoad) {
	fs::path root = TempPolicyVersionManagerRoot("other_lineage_benchmarks");
	fs::path saveFolder = root / "Recent Policy Versions";
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;
	const fs::path registryPath = RocketForge::SkillBenchmarkRegistry::RegistryPathIn(benchmarkRoot);

	WriteSkillBenchmark(benchmarkRoot, "v10.00_100_stage", "v10.00", 100);
	RocketForge::SkillBenchmarkRegistry(registryPath, benchmarkRoot.parent_path())
		.UpsertBenchmark({"v10.00_100_stage", "stage", "v10.00", "20260101-000000", (benchmarkRoot / "v10.00_100_stage").string(), 100});

	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.versionId = "v11.00";
	manager.sourceStageName = "stage";

	RocketForge::NetworkSet models;
	manager.LoadBenchmarks(models, 0);
	ASSERT_TRUE(manager.skill.benchmarks.empty());

	manager.AddBenchmark(models, 0);
	manager.SaveBenchmarks();

	ASSERT_TRUE(fs::exists(benchmarkRoot / "v10.00_100_stage" / "STATS.json"));
	const std::vector<RocketForge::SkillBenchmarkSummary> listed =
		RocketForge::SkillBenchmarkRegistry(registryPath, benchmarkRoot.parent_path()).ListBenchmarks();
	ASSERT_EQ(listed.size(), size_t(2));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadBenchmarks_SkipsUnreadableStats) {
	fs::path root = TempPolicyVersionManagerRoot("unreadable_benchmark_stats");
	fs::path saveFolder = root / "Recent Policy Versions";
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	WriteSkillBenchmark(benchmarkRoot, "v11.00_100_stage", "v11.00", 100);
	fs::create_directories(benchmarkRoot / "truncated");
	std::ofstream(benchmarkRoot / "truncated" / "STATS.json") << "{ \"benchmark_id\": \"trunc";
	fs::create_directories(benchmarkRoot / "not_an_object");
	std::ofstream(benchmarkRoot / "not_an_object" / "STATS.json") << "[1, 2]";
	fs::create_directories(benchmarkRoot / "text_timesteps");
	std::ofstream(benchmarkRoot / "text_timesteps" / "STATS.json") << "{ \"timesteps\": \"100\" }";

	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.versionId = "v11.00";

	RocketForge::NetworkSet models;
	manager.LoadBenchmarks(models, 200);

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(1));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "v11.00_100_stage"));
	ASSERT_TRUE(fs::exists(benchmarkRoot / "truncated"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, SaveBenchmarks_DoesNotRewriteLoadedBenchmarkStats)
{
	fs::path root = TempPolicyVersionManagerRoot("fixed_anchor_stats");
	fs::path saveFolder = root / "Recent Policy Versions";
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;
	fs::path benchmarkFolder = benchmarkRoot / "fixed_anchor";
	fs::create_directories(benchmarkFolder);

	const std::string originalStats = "{ \"sentinel\": \"keep\" }";
	{
		std::ofstream fOut(benchmarkFolder / "STATS.json");
		fOut << originalStats;
	}

	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;

	RocketForge::SkillBenchmark benchmark = MakeBenchmark(benchmarkRoot, "fixed_anchor", "20260101-000000", 1000.0f, 1000);
	benchmark.modelsSaved = true;
	manager.skill.benchmarks.push_back(std::move(benchmark));

	manager.SaveBenchmarks();

	{
		std::ifstream fIn(benchmarkFolder / "STATS.json");
		std::string savedStats((std::istreambuf_iterator<char>(fIn)), std::istreambuf_iterator<char>());
		ASSERT_EQ(savedStats, originalStats);
	}

	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneSavedVersions_KeepsTheNewestOfTheLineage) {
	fs::path root = TempPolicyVersionManagerRoot("shared_cache_limit");
	fs::path saveFolder = root / "Recent Policy Versions";

	const std::string compatibility = DefaultPolicyCompatibilityJson();
	WriteRecentPolicyVersion(saveFolder, "v1.00", 25, compatibility);
	WriteRecentPolicyVersion(saveFolder, "v1.01", 50, compatibility);
	WriteRecentPolicyVersion(saveFolder, "v1.02", 75, compatibility);
	WriteRecentPolicyVersion(saveFolder, "v1.03", 100, compatibility);
	WriteRecentPolicyVersion(saveFolder, "v2.00", 10, compatibility);

	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 3, 1, config, envConfig, true);

	manager.versionId = "v1.03";
	manager.recentPolicyVersionSourceIds = {"v1.00", "v1.01", "v1.02"};

	manager.PruneSavedVersions(1000, nlohmann::json::parse(compatibility));

	ASSERT_FALSE(HasRecentPolicyVersion(saveFolder, "v1.00", 25));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.01", 50));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.02", 75));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.03", 100));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v2.00", 10)) << "another lineage's opponents aren't this run's to delete";

	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneSavedVersions_LeavesVersionsThisRunCannotUse) {
	fs::path root = TempPolicyVersionManagerRoot("prune_unusable_first");
	fs::path saveFolder = root / "Recent Policy Versions";

	const std::string compatibility = DefaultPolicyCompatibilityJson();
	WriteRecentPolicyVersion(saveFolder, "v1.00", 25, compatibility);
	WriteRecentPolicyVersion(saveFolder, "v1.00", 50, compatibility);
	WriteRecentPolicyVersion(saveFolder, "v1.00", 60, R"({"schema_version": 2, "tick_skip": 999})");
	WriteRecentPolicyVersion(saveFolder, "v1.00", 150, compatibility);

	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 2, 1, config, envConfig, true);

	manager.versionId = "v1.00";

	manager.PruneSavedVersions(100, nlohmann::json::parse(compatibility));

	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.00", 25));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.00", 50));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.00", 60));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.00", 150));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadVersions_ClearsAnInterruptedSave) {
	const fs::path saveFolder = TempPolicyVersionManagerRoot("interrupted_recent_policy") / "Recent Policy Versions";
	const std::string compatibility = DefaultPolicyCompatibilityJson();
	WriteRecentPolicyVersion(saveFolder, "v1.00", 50, compatibility);
	const fs::path interrupted = saveFolder / "v1.00_75.saving";
	fs::create_directories(interrupted);

	RocketForge::PolicyVersionManager manager(saveFolder, 3, 1, RocketForge::SkillTrackerConfig{}, RLGC::EnvSetConfig{}, true);
	manager.versionId = "v1.00";
	manager.LoadVersions(RocketForge::NetworkSet{}, 100);

	EXPECT_FALSE(fs::exists(interrupted));
	EXPECT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.00", 50));
}

TEST(PolicyVersionManager, LoadVersions_SkipsRecentVersionsWithoutCompatibilityMetadata) {
	fs::path root = TempPolicyVersionManagerRoot("legacy_recent_policy");
	fs::path saveFolder = root / "Recent Policy Versions";

	WriteRecentPolicyVersion(saveFolder, "v1.00", 50);

	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 3, 1, config, envConfig, true);
	manager.versionId = "v1.00";

	RocketForge::NetworkSet models;
	manager.LoadVersions(models, 100);

	// The save converter moves these aside; training never deletes one.
	ASSERT_EQ(manager.versions.size(), size_t(0));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.00", 50));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadVersions_SkipsIncompatibleRecentVersions) {
	fs::path root = TempPolicyVersionManagerRoot("incompatible_recent_policy");
	fs::path saveFolder = root / "Recent Policy Versions";

	WriteRecentPolicyVersion(saveFolder, "v1.00", 50, "{ \"schema_version\": 2, \"tick_skip\": 999 }");

	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 3, 1, config, envConfig, true);
	manager.versionId = "v1.00";

	RocketForge::NetworkSet models;
	manager.LoadVersions(models, 100);

	ASSERT_EQ(manager.versions.size(), size_t(0));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.00", 50));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadVersions_KeepsRecentVersionsSavedByANewerBuild)
{
	fs::path root = TempPolicyVersionManagerRoot("newer_recent_policy");
	fs::path saveFolder = root / "Recent Policy Versions";

	WriteRecentPolicyVersion(saveFolder, "v1.00", 50, "{ \"schema_version\": 999 }");

	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 3, 1, config, envConfig, true);
	manager.versionId = "v1.00";

	RocketForge::NetworkSet models;
	manager.LoadVersions(models, 100);

	ASSERT_EQ(manager.versions.size(), size_t(0));
	ASSERT_TRUE(HasRecentPolicyVersion(saveFolder, "v1.00", 50));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, LoadVersions_LoadsSchemaOneRecentVersionsOnceConverted) {
	fs::path root = TempPolicyVersionManagerRoot("schema_one_recent_policy");
	fs::path saveFolder = root / "Recent Policy Versions";

	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 3, 1, config, envConfig, true);
	manager.versionId = "v1.00";

	RocketForge::NetworkSet models;
	RocketForge::PolicyVersion& saved = manager.AddVersion(models, 50);
	saved.sourceVersionId = "v1.00";
	saved.saveWithCurrentVersion = true;
	manager.SaveVersions(100);

	const fs::path statsPath = MakeRecentPolicyVersionFolder(saveFolder, "v1.00", 50) / "STATS.json";
	{
		std::ifstream fIn(statsPath);
		nlohmann::json stats = nlohmann::json::parse(fIn);
		stats["policy_compatibility"]["schema_version"] = 1;
		std::ofstream(statsPath) << stats.dump();
	}

	RocketForge::ConvertSaves(root);
	manager.ClearVersions();
	manager.LoadVersions(models, 100);

	ASSERT_EQ(manager.versions.size(), size_t(1));
	{
		std::ifstream fIn(statsPath);
		const nlohmann::json rewritten = nlohmann::json::parse(fIn);
		EXPECT_EQ(rewritten["policy_compatibility"]["schema_version"], RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION);
		EXPECT_EQ(rewritten["timesteps"], 50);
	}

	manager.ClearVersions();
	fs::remove_all(root);
}

TEST(PolicyVersionManager, LeftoversAreUnusedOnlyByTheLineageThatWentBack) {
	const fs::path saveFolder = RocketForgeTests::TestTempDir() / "Recent Policy Versions";
	const std::string compatibility = DefaultPolicyCompatibilityJson();
	const uint64_t leftoverTimesteps = 60;
	WriteRecentPolicyVersion(saveFolder, "v1.00", 40, compatibility);
	WriteRecentPolicyVersion(saveFolder, "v1.00", leftoverTimesteps, compatibility);
	MarkUnusedBy(MakeRecentPolicyVersionFolder(saveFolder, "v1.00", leftoverTimesteps), "v1.02");

	// v1.02 went back to before the leftover and v1.03 follows it; v1.01 branched after the leftover was saved.
	const std::vector<std::pair<std::vector<std::string>, size_t>> lineages = {
		{{"v1.02", "v1.00"}, 1},
		{{"v1.03", "v1.02", "v1.00"}, 1},
		{{"v1.01", "v1.00"}, 2},
	};

	for (const auto& [lineage, expected] : lineages) {
		SCOPED_TRACE(lineage.front());
		const int maxVersions = 3;
		const int versionsPerSave = 1;
		const bool managePolicyVersions = false;
		const uint64_t currentTimesteps = 100;
		RocketForge::PolicyVersionManager manager(saveFolder, maxVersions, versionsPerSave, {}, RLGC::EnvSetConfig(), managePolicyVersions);
		manager.versionId = lineage.front();
		manager.recentPolicyVersionSourceIds = {lineage.begin() + 1, lineage.end()};

		manager.LoadVersions(RocketForge::NetworkSet(), currentTimesteps);
		EXPECT_EQ(manager.versions.size(), expected);
		manager.ClearVersions();
	}
}

TEST(PolicyVersionManager, LoadVersions_KeepsOpponentsWhenTheLargestTeamSizeOrTheUseOfAMaskChanges) {
	const fs::path saveFolder = RocketForgeTests::TestTempDir() / "Recent Policy Versions";
	nlohmann::json compatibility = nlohmann::json::parse(DefaultPolicyCompatibilityJson());
	compatibility["max_team_size"] = compatibility.at("max_team_size").get<int>() + 1;
	compatibility["uses_action_mask"] = false;
	WriteRecentPolicyVersion(saveFolder, "v1.00", 50, compatibility.dump());

	const int maxVersions = 3;
	const int versionsPerSave = 1;
	const bool managePolicyVersions = true;
	RocketForge::PolicyVersionManager manager(saveFolder, maxVersions, versionsPerSave, {}, RLGC::EnvSetConfig(), managePolicyVersions);
	manager.versionId = "v1.00";

	const uint64_t currentTimesteps = 100;
	manager.LoadVersions(RocketForge::NetworkSet(), currentTimesteps);

	EXPECT_EQ(manager.versions.size(), 1u);
	manager.ClearVersions();
}

TEST(PolicyVersionManager, SaveVersions_WritesLoadableCompatibilityMetadata)
{
	fs::path root = TempPolicyVersionManagerRoot("loadable_recent_policy");
	fs::path saveFolder = root / "Recent Policy Versions";

	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(saveFolder, 3, 1, config, envConfig, true);
	manager.versionId = "v1.00";

	RocketForge::NetworkSet models;
	RocketForge::PolicyVersion& saved = manager.AddVersion(models, 50);
	saved.sourceVersionId = "v1.00";
	saved.saveWithCurrentVersion = true;
	manager.SaveVersions(100);

	{
		fs::path statsPath = MakeRecentPolicyVersionFolder(saveFolder, "v1.00", 50) / "STATS.json";
		std::ifstream fIn(statsPath);
		nlohmann::json stats = nlohmann::json::parse(fIn);
		ASSERT_TRUE(stats.contains("policy_compatibility"));
	}

	manager.ClearVersions();
	manager.LoadVersions(models, 100);

	ASSERT_EQ(manager.versions.size(), size_t(1));
	ASSERT_EQ(manager.versions[0].sourceVersionId, std::string("v1.00"));

	manager.ClearVersions();
	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneInMemoryVersions_PreservesActiveEpisodeVersion)
{
	fs::path root = TempPolicyVersionManagerRoot("protected_active_version");
	RocketForge::SkillTrackerConfig config = {};
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, true);
	RocketForge::NetworkSet models;

	RocketForge::PolicyVersion& active = manager.AddVersion(models, 100);
	active.sourceVersionId = "v1.00";
	manager.SetProtectedVersions({RocketForge::PolicyVersionKey{"v1.00", 100}});

	RocketForge::PolicyVersion& newest = manager.AddVersion(models, 200);
	newest.sourceVersionId = "v1.00";
	manager.PruneInMemoryVersions(RocketForge::PolicyVersionKey{"v1.00", 200});

	// The cap may be exceeded while both versions are protected by a live episode
	// or by the just-created snapshot.
	ASSERT_EQ(manager.versions.size(), size_t(2));
	ASSERT_TRUE(manager.FindVersion({ "v1.00", 100 }) != nullptr);
	ASSERT_TRUE(manager.FindVersion({ "v1.00", 200 }) != nullptr);

	manager.SetProtectedVersions({});
	ASSERT_EQ(manager.versions.size(), size_t(1));
	ASSERT_TRUE(manager.FindVersion({ "v1.00", 100 }) == nullptr);
	ASSERT_TRUE(manager.FindVersion({ "v1.00", 200 }) != nullptr);

	manager.ClearVersions();
	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneBenchmarks_RemovesOutOfRangeBenchmark)
{
	struct Case {
		const char* name;
		float rating;
	};

	const Case cases[] = {
		{ "too_strong", 800.0f },
		{ "too_weak", -800.0f },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.name);
		fs::path root = TempPolicyVersionManagerRoot(testCase.name);
		fs::path saveFolder = root / "Recent Policy Versions";
		fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

		RocketForge::SkillTrackerConfig config = {};
		config.maxSkillBenchmarks = 2;
		config.benchmarkPruneMaxExpectedWinProb = 0.995f;
		RLGC::EnvSetConfig envConfig = {};
		RocketForge::PolicyVersionManager manager(saveFolder, 1, 1, config, envConfig, false);
		manager.skillBenchmarkFolder = benchmarkRoot;
		manager.skill.curRatings = MakeSkillRating(0.0f);
		manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, testCase.name, "20260101-000000", testCase.rating, 1000));
		manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "near_current", "20260102-000000", 0.0f, 2000));
		manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "newest_near_current", "20260103-000000", 20.0f, 3000));

		manager.PruneBenchmarks();

		ASSERT_EQ(manager.skill.benchmarks.size(), size_t(2));
		ASSERT_FALSE(HasBenchmark(manager.skill.benchmarks, testCase.name));
		ASSERT_FALSE(fs::exists(benchmarkRoot / testCase.name));

		fs::remove_all(root);
	}
}

TEST(PolicyVersionManager, PruneBenchmarks_OverCapRemovesTheMostCrowdedBenchmark) {
	fs::path root = TempPolicyVersionManagerRoot("over_cap_most_crowded");
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	RocketForge::SkillTrackerConfig config = {};
	config.maxSkillBenchmarks = 4;
	config.benchmarkPruneMaxExpectedWinProb = 0.995f;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.skill.curRatings = MakeSkillRating(0.0f);

	// The lowest, highest and newest always stay; of the rest, the spaced one comes first and the crowded pair later.
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "lowest", "20260101-000000", -60.0f, 1000));
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "spaced", "20260102-000000", -40.0f, 2000));
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "crowded_older", "20260103-000000", 10.0f, 3000));
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "crowded_newer", "20260104-000000", 12.0f, 4000));
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "highest_newest", "20260105-000000", 60.0f, 5000));

	manager.PruneBenchmarks();

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(4));
	ASSERT_FALSE(HasBenchmark(manager.skill.benchmarks, "crowded_older"));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "spaced"));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "crowded_newer"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneBenchmarks_RemovesOneSidedBenchmarkUnderCap)
{
	fs::path root = TempPolicyVersionManagerRoot("one_sided_under_cap");
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	RocketForge::SkillTrackerConfig config = {};
	config.maxSkillBenchmarks = 10;
	config.benchmarkPruneMaxExpectedWinProb = 0.995f;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.skill.curRatings = MakeSkillRating(0.0f);
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "too_strong", "20260101-000000", 800.0f, 1000));
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "near_current", "20260102-000000", 0.0f, 2000));

	manager.PruneBenchmarks();

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(1));
	ASSERT_FALSE(HasBenchmark(manager.skill.benchmarks, "too_strong"));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "near_current"));
	ASSERT_FALSE(fs::exists(benchmarkRoot / "too_strong"));
	ASSERT_TRUE(fs::exists(benchmarkRoot / "near_current"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneBenchmarks_KeepsHighRatedCloseBenchmark)
{
	fs::path root = TempPolicyVersionManagerRoot("high_rated_close");
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	RocketForge::SkillTrackerConfig config = {};
	config.maxSkillBenchmarks = 10;
	config.benchmarkPruneMaxExpectedWinProb = 0.995f;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.skill.curRatings = MakeSkillRating(3550.0f);
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "close_high_rating", "20260101-000000", 3550.0f, 1000));

	manager.PruneBenchmarks();

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(1));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "close_high_rating"));
	ASSERT_TRUE(fs::exists(benchmarkRoot / "close_high_rating"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneBenchmarks_RemovesBenchmarkWhenAnyModeIsOneSided)
{
	fs::path root = TempPolicyVersionManagerRoot("one_sided_mode");
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	RocketForge::SkillTrackerConfig config = {};
	config.maxSkillBenchmarks = 10;
	config.benchmarkPruneMaxExpectedWinProb = 0.995f;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.skill.curRatings = MakeSkillRating(0.0f);

	RocketForge::SkillBenchmark mixed = MakeBenchmark(benchmarkRoot, "mixed_mode", "20260101-000000", 0.0f, 1000);
	mixed.ratings.data["1v1"] = RocketForge::SkillEstimate{800.0f, 15.0f};
	manager.skill.benchmarks.push_back(std::move(mixed));
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "near_current", "20260102-000000", 0.0f, 2000));

	manager.PruneBenchmarks();

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(1));
	ASSERT_FALSE(HasBenchmark(manager.skill.benchmarks, "mixed_mode"));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "near_current"));
	ASSERT_FALSE(fs::exists(benchmarkRoot / "mixed_mode"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, SkillTestArenasFollowTrainingUnlessSet) {
	struct Case {
		std::string label;
		int trainingArenas;
		std::optional<int> maxArenas;
		int expected;
	};

	const Case cases[] = {
		{"follows training", 300, std::nullopt, 300},
		{"small setups keep a useful number", 16, std::nullopt, 128},
		{"large setups stop at the cap", 4000, std::nullopt, 500},
		{"explicit value", 300, 1000, 1000},
		{"explicit value below the automatic minimum", 300, 4, 4},
		{"at least one", 300, 0, 1},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		RLGC::EnvSetConfig envSetConfig = {};
		envSetConfig.numArenas = testCase.trainingArenas;
		RocketForge::SkillTrackerConfig config = {};
		config.maxArenas = testCase.maxArenas;

		ASSERT_EQ(RocketForge::GetSkillMaxArenas(config, envSetConfig), testCase.expected);
	}
}

TEST(PolicyVersionManager, RunFixedSkillSeriesPlaysEveryScheduledGame)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct Case {
		std::string label;
		int opponentTickSkip;
		bool explicitSubject;
	};
	const Case cases[] = {
		{ "learner timing", 8, false },
		{ "independent opponent timing", 4, false },
		{ "explicit subject", 8, true },
	};

	const int learnerTickSkip = 8;
	const int teamSize = 1;
	const int gamesPerOpponent = 3;
	const int scheduledGamesPerOpponent = 4;

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 4 };
	RocketForge::NetworkSet opponentModels({.policy = policyConfig}, {2, 1}, torch::kCPU);
	auto learnerConfig = MakeFixedSeriesPPOConfig();
	RocketForge::PPOLearner learner(2, 1, learnerConfig, torch::kCPU);

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		RocketForge::SkillTrackerConfig skillConfig = {};
		skillConfig.maxArenas = 4;
		skillConfig.maxNoScoreGameSeconds = 1.0f;
		const bool managePolicyVersions = false;
		RocketForge::PolicyVersionManager manager(
			RocketForgeTests::TestTempDir("fixed_series") / "Recent Policy Versions",
			4,
			1,
			skillConfig,
			MakeFixedSeriesEnvConfig(learnerTickSkip),
			managePolicyVersions
		);

		const std::vector<RocketForge::FixedSeriesOpponent> opponents = {
			MakeFixedSeriesOpponent(&opponentModels, "first", testCase.opponentTickSkip),
			MakeFixedSeriesOpponent(&opponentModels, "second", testCase.opponentTickSkip),
		};
		const RocketForge::FixedSeriesOpponent subject = MakeFixedSeriesOpponent(&opponentModels, "subject", learnerTickSkip);

		const std::vector<RocketForge::FixedSeriesRecord> records =
			manager.RunFixedSkillSeries(&learner, opponents, teamSize, gamesPerOpponent, testCase.explicitSubject ? &subject : nullptr);

		ASSERT_EQ(records.size(), opponents.size());
		for (const RocketForge::FixedSeriesRecord& record : records)
			ASSERT_EQ(record.wins + record.losses + record.noScoreGames, scheduledGamesPerOpponent);
	}
}

TEST(PolicyVersionManager, DropshotRatesGoalsAndReusesOneSlotForSideSwappedReferences) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_DROPSHOT_MESHES();

	// Give idle policies a real goal on the orange half without waiting for them to learn to play.
	struct Kickoffs {
		std::mutex mutex;
		std::set<std::vector<uint8_t>> damagedFloors;
	} kickoffs;

	struct DropThroughFloor : FixedSeriesTinyObsBuilder {
		Kickoffs& kickoffs;

		explicit DropThroughFloor(Kickoffs& starts) : kickoffs(starts) {}

		void Reset(const RLGC::GameState& state) override {
			ASSERT_EQ(state.gameMode, RocketSim::GameMode::DROPSHOT);
			ASSERT_FALSE(state.dropshotTiles.empty());
			ASSERT_EQ(state.dropshotTiles, state.dropshotTilesInv);

			// Let fresh games time out, so stopping at the first scored game would bias the sample.
			if (std::count(state.dropshotTiles.begin(), state.dropshotTiles.end(), RocketSim::DropshotTileState::STATE_BROKEN) == 0)
				return;

			if (state.players.size() == 2) {
				std::lock_guard lock(kickoffs.mutex);
				kickoffs.damagedFloors.insert(state.dropshotTiles);
			}

			RocketSim::DropshotTilesState tiles;
			for (auto& tile : tiles.states[static_cast<int>(RocketSim::Team::ORANGE)])
				tile.damageState = RocketSim::DropshotTileState::STATE_BROKEN;

			state.lastArena->SetDropshotTilesState(tiles);
			RocketSim::BallState ball;
			ball.pos = RocketSim::Vec(0, 2500, 400);
			ball.vel = RocketSim::Vec(0, 0, -1000);
			state.lastArena->ball->SetState(ball);
		}
	};

	constexpr int TICK_SKIP = 8;
	constexpr int OBS_SIZE = 2;
	constexpr int ACTIONS = 1;
	constexpr int MAX_TEAM_SIZE = 3;
	auto env = MakeFixedSeriesEnvConfig(TICK_SKIP);
	env.envCreateCfg.mode = RocketSim::GameMode::DROPSHOT;
	env.envCreateCfg.maxTeamSize = MAX_TEAM_SIZE;
	env.envCreateFn = [&kickoffs](int, const RLGC::EnvCreateConfig& config) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(config.mode);

		for (int i = 0; i < config.teamSizeOverride; i++) {
			result.arena->AddCar(RocketSim::Team::BLUE);
			result.arena->AddCar(RocketSim::Team::ORANGE);
		}

		result.obsBuilder = new DropThroughFloor(kickoffs);
		result.actionParser = new FixedSeriesIdleActionParser();

		return result;
	};

	auto learnerConfig = MakeFixedSeriesPPOConfig();
	RocketForge::PPOLearner learner(OBS_SIZE, ACTIONS, learnerConfig, torch::kCPU);
	RocketForge::SkillTrackerConfig config;
	config.enabled = true;
	config.maxArenas = 1;
	config.minGames = 1;
	config.maxGames = 16;
	config.targetConfidence = 0;
	config.maxNoScoreGameSeconds = 2;
	config.referenceGamesPerOpponent = 8;

	const auto root = TempPolicyVersionManagerRoot("dropshot_skill");
	constexpr bool MANAGE_VERSIONS = false;
	constexpr int VERSIONS = 1;
	constexpr uint64_t INTERVAL = 1;
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", VERSIONS, INTERVAL, config, env, MANAGE_VERSIONS);
	manager.skillBenchmarkFolder = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	// Without a stage name, the benchmark folders repeat the test folder's name, which can pass Windows' 260-character path limit.
	manager.sourceStageName = "stage";

	RocketForge::Report initial;
	constexpr uint64_t FIRST_TEST = 1000;
	manager.RunSkillMatches(&learner, initial, FIRST_TEST);
	RocketForge::Report report;
	manager.RunSkillMatches(&learner, report, FIRST_TEST + config.maxTimeSteps);
	report.Finish();

	constexpr int TOTAL_GAMES = 48;
	ASSERT_GT(report["Timing/Skill Test Time"], 0);
	ASSERT_NEAR(report["Timing/Skill Test Seconds Per Game"], report["Timing/Skill Test Time"] / TOTAL_GAMES, 1e-6);

	for (int size = 1; size <= MAX_TEAM_SIZE; size++) {
		const std::string suffix = " " + RocketForge::TeamSizeLabel(2 * size);
		ASSERT_NEAR(report["Skill/Games" + suffix], 6, 1e-6);
		ASSERT_NEAR(report["Skill/Draws" + suffix], 2, 1e-6);
		ASSERT_NEAR(report["Debug/Skill Dropshot Fresh Games" + suffix], 4, 1e-6);
		ASSERT_NEAR(report["Debug/Skill Dropshot Fresh Timeout Share" + suffix], 1, 1e-6);
		ASSERT_NEAR(report["Debug/Skill Dropshot Fresh Game Seconds" + suffix], config.maxNoScoreGameSeconds, 1e-4);
		ASSERT_FALSE(report.Has("Debug/Skill Dropshot Fresh Win Share" + suffix));

		for (const std::string condition : {"Light", "Medium", "Heavy"}) {
			SCOPED_TRACE(condition);
			const std::string key = "Debug/Skill Dropshot " + condition;
			ASSERT_NEAR(report[key + " Games" + suffix], 4, 1e-6);
			ASSERT_NEAR(report[key + " Timeout Share" + suffix], 0, 1e-6);
			ASSERT_NEAR(report[key + " Win Share" + suffix], 0.5, 1e-6);
			ASSERT_GT(report[key + " Game Seconds" + suffix], 0);
			ASSERT_LT(report[key + " Game Seconds" + suffix], config.maxNoScoreGameSeconds);
		}

		ASSERT_LT(report["Skill/Rating Sigma" + suffix], initial["Skill/Rating Sigma" + suffix]);
	}

	constexpr int TEAM_SIZE = 1;
	constexpr int PAIRED_GAMES = 8;
	auto opponent = MakeFixedSeriesOpponent(&manager.skill.benchmarks.front().models, "reference", TICK_SKIP);
	const auto records = manager.RunFixedSkillSeries(&learner, {opponent}, TEAM_SIZE, PAIRED_GAMES);
	ASSERT_EQ(records.size(), 1u);
	ASSERT_EQ(records.front().wins, 3);
	ASSERT_EQ(records.front().losses, 3);
	ASSERT_EQ(records.front().noScoreGames, 2);

	// Go beyond 32 pairs to catch repeated floors and check that slow fresh games still count.
	kickoffs.damagedFloors.clear();
	manager.skill.config.maxGames = 72;
	manager.skill.config.maxArenas = 8;
	manager.skill.config.targetConfidence = 1;
	manager.skill.config.referenceGamesPerOpponent = 0;
	RocketForge::Report parallel;
	manager.RunSkillMatches(&learner, parallel, FIRST_TEST + 2 * config.maxTimeSteps);
	parallel.Finish();

	ASSERT_NEAR(parallel["Skill/Games 1v1"], 54, 1e-6);
	ASSERT_NEAR(parallel["Skill/Draws 1v1"], 18, 1e-6);
	ASSERT_NEAR(parallel["Debug/Skill Dropshot Fresh Games 1v1"], 18, 1e-6);
	ASSERT_NEAR(parallel["Debug/Skill Dropshot Heavy Games 1v1"], 18, 1e-6);
	ASSERT_GT(kickoffs.damagedFloors.size(), 24u);

	// The anchor chosen by the first test now plays alongside the rating games.
	manager.skill.config.maxGames = 8;
	manager.skill.config.referenceGamesPerOpponent = 8;
	const std::string firstAnchorId = manager.skill.anchorBenchmarkId;
	ASSERT_FALSE(firstAnchorId.empty());

	const auto gamesPlayed = [](RocketForge::Report& finished) {
		return std::lround(finished["Timing/Skill Test Time"] / finished["Timing/Skill Test Seconds Per Game"]);
	};
	RocketForge::Report withAnchor;
	manager.RunSkillMatches(&learner, withAnchor, FIRST_TEST + 3 * config.maxTimeSteps);
	withAnchor.Finish();

	ASSERT_EQ(manager.skill.anchorBenchmarkId, firstAnchorId);
	ASSERT_EQ(gamesPlayed(withAnchor), TOTAL_GAMES);
	ASSERT_NEAR(withAnchor["Skill/Games 1v1"], 6, 1e-6);
	ASSERT_NEAR(withAnchor["Debug/Skill Dropshot Fresh Games 1v1"], 4, 1e-6);
	ASSERT_TRUE(withAnchor.Has("Skill References/Anchor MMR 3v3"));

	// An anchor the test retires is replaced, and the new one plays its own games afterwards.
	// The gap is wide enough to retire the anchor, but not to prune it before it plays.
	manager.AddBenchmark(learner.Networks(), FIRST_TEST);
	constexpr float ANCHOR_GAP = 900;
	const int anchorIdx = manager.FindBenchmarkById(manager.skill.benchmarks, firstAnchorId);
	for (auto& [mode, estimate] : manager.skill.benchmarks[anchorIdx].ratings.data)
		estimate.mu -= ANCHOR_GAP;

	RocketForge::Report retired;
	manager.RunSkillMatches(&learner, retired, FIRST_TEST + 4 * config.maxTimeSteps);
	retired.Finish();

	constexpr int ANCHOR_GAMES = 24;
	ASSERT_NE(manager.skill.anchorBenchmarkId, firstAnchorId);
	ASSERT_EQ(gamesPlayed(retired), TOTAL_GAMES + ANCHOR_GAMES);
	ASSERT_TRUE(retired.Has("Skill References/Anchor MMR 1v1"));
}

TEST(PolicyVersionManager, SkillTestsGiveEachPairOfGamesItsOwnKickoff) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct Kickoffs {
		std::mutex mutex;

		/** Every player's position at each game's start, in the order the games began. */
		std::vector<std::vector<float>> starts;
	} kickoffs;

	/** Records the kickoff, then has blue score so that the game ends. */
	struct ScoreAtOnce : FixedSeriesTinyObsBuilder {
		Kickoffs& kickoffs;

		explicit ScoreAtOnce(Kickoffs& starts) : kickoffs(starts) {}

		void Reset(const RLGC::GameState& state) override {
			std::vector<float> positions;
			for (const RLGC::Player& player : state.players)
				positions.insert(positions.end(), {player.pos.x, player.pos.y, player.pos.z});

			RocketSim::BallState ball;
			ball.pos = RocketSim::Vec(0, 5000, 300);
			ball.vel = RocketSim::Vec(0, 2000, 0);
			state.lastArena->ball->SetState(ball);

			std::lock_guard lock(kickoffs.mutex);
			kickoffs.starts.push_back(std::move(positions));
		}
	};

	struct Case {
		const char* label;
		int maxTeamSize, maxArenas, minGames, games;
	};

	const Case cases[] = {
		{"every team size at once", 3, 6, 8, 32},
		{"fewer arenas than a group has games", 1, 19, 10, 40},
	};

	const int tickSkip = 8, obsSize = 2, actions = 1;
	auto learnerConfig = MakeFixedSeriesPPOConfig();
	RocketForge::PPOLearner learner(obsSize, actions, learnerConfig, torch::kCPU);

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		RLGC::EnvSetConfig env = MakeFixedSeriesEnvConfig(tickSkip);
		env.envCreateCfg.maxTeamSize = testCase.maxTeamSize;
		env.envCreateFn = [&kickoffs, makeEnv = env.envCreateFn](int index, const RLGC::EnvCreateConfig& config) {
			RLGC::EnvCreateResult result = makeEnv(index, config);
			delete result.obsBuilder;
			result.obsBuilder = new ScoreAtOnce(kickoffs);

			return result;
		};

		RocketForge::SkillTrackerConfig config;
		config.enabled = true;
		config.maxArenas = testCase.maxArenas;
		config.minGames = testCase.minGames;
		config.maxGames = testCase.games;
		config.targetConfidence = 1; // Never reached, so every team size plays all of its games
		config.referenceGamesPerOpponent = 0;

		const fs::path root = TempPolicyVersionManagerRoot("paired_kickoffs");
		const bool managePolicyVersions = false;
		const int versions = 1;
		const uint64_t interval = 1, firstTest = 1000;
		RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", versions, interval, config, env, managePolicyVersions);
		manager.skillBenchmarkFolder = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

		// Without a stage name, the benchmark folders repeat the test folder's name, which can pass Windows' 260-character path limit.
		manager.sourceStageName = "stage";

		// The first test only saves the benchmark that the second one plays.
		RocketForge::Report first, report;
		manager.RunSkillMatches(&learner, first, firstTest);
		kickoffs.starts.clear();
		manager.RunSkillMatches(&learner, report, firstTest + config.maxTimeSteps);
		report.Finish();

		std::set<int> measured;
		std::map<int, size_t> firstGame, lastGame;
		std::map<int, std::map<std::vector<float>, int>> timesPlayed;

		for (size_t i = 0; i < kickoffs.starts.size(); i++) {
			const int coordinates = 3;
			const int teamSize = (int)kickoffs.starts[i].size() / coordinates / 2;

			// Before the games, each team size resets one arena to measure its observations.
			if (measured.insert(teamSize).second)
				continue;

			firstGame.try_emplace(teamSize, i);
			lastGame[teamSize] = i;
			timesPlayed[teamSize][kickoffs.starts[i]]++;
		}

		ASSERT_EQ(timesPlayed.size(), size_t(testCase.maxTeamSize));

		for (const auto& [teamSize, starts] : timesPlayed) {
			SCOPED_TRACE(teamSize);
			EXPECT_NEAR(report["Skill/Games " + RocketForge::TeamSizeLabel(2 * teamSize)], testCase.games, 1e-6);
			EXPECT_EQ(starts.size(), size_t(testCase.games / 2));

			for (const auto& [positions, times] : starts)
				EXPECT_EQ(times, 2);
		}

		// The team sizes share the arenas instead of playing one after another.
		if (testCase.maxTeamSize > 1)
			EXPECT_LT(firstGame[testCase.maxTeamSize], lastGame[1]);

		fs::remove_all(root);
	}
}

TEST(PolicyVersionManager, FindBenchmarkByIdReturnsMinusOneOncePruned)
{
	std::vector<RocketForge::SkillBenchmark> benchmarks(2);
	benchmarks[0].id = "older";
	benchmarks[1].id = "previous";

	ASSERT_EQ(RocketForge::PolicyVersionManager::FindBenchmarkById(benchmarks, "previous"), 1);

	benchmarks.erase(benchmarks.begin() + 1);

	ASSERT_EQ(RocketForge::PolicyVersionManager::FindBenchmarkById(benchmarks, "previous"), -1);
}

TEST(PolicyVersionManager, SelectAnchorBenchmarkKeepsUsefulAnchor)
{
	fs::path benchmarkRoot = RocketForgeTests::TestTempDir("anchor_keep");
	RocketForge::SkillTrackerConfig config = {};
	std::vector<RocketForge::SkillBenchmark> benchmarks;
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "anchor", "20260101-000000", 1000.0f, 1000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "higher", "20260102-000000", 1040.0f, 2000));

	ASSERT_EQ(RocketForge::PolicyVersionManager::SelectAnchorBenchmark(benchmarks, "anchor", MakeSkillRating(1050.0f), config), 0);

	fs::remove_all(benchmarkRoot);
}

TEST(PolicyVersionManager, SelectAnchorBenchmarkRetiresLopsidedAnchorToHighestRated)
{
	fs::path benchmarkRoot = RocketForgeTests::TestTempDir("anchor_retire");
	RocketForge::SkillTrackerConfig config = {};
	config.anchorRetireExpectedWinProb = 0.90f;
	std::vector<RocketForge::SkillBenchmark> benchmarks;
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "a", "20260101-000000", 500.0f, 1000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "b", "20260102-000000", 900.0f, 2000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "c", "20260103-000000", 1000.0f, 3000));

	ASSERT_EQ(RocketForge::PolicyVersionManager::SelectAnchorBenchmark(benchmarks, "a", MakeSkillRating(1100.0f), config), 2);

	fs::remove_all(benchmarkRoot);
}

TEST(PolicyVersionManager, SelectAnchorBenchmarkPicksNewAnchorWhenMissing)
{
	fs::path benchmarkRoot = RocketForgeTests::TestTempDir("anchor_missing");
	RocketForge::SkillTrackerConfig config = {};
	config.anchorRetireExpectedWinProb = 0.90f;
	std::vector<RocketForge::SkillBenchmark> benchmarks;
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "low", "20260101-000000", 900.0f, 1000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "high", "20260102-000000", 1000.0f, 2000));
	benchmarks.push_back(MakeBenchmark(benchmarkRoot, "too_strong", "20260103-000000", 2000.0f, 3000));

	struct Case {
		std::string label;
		std::string currentAnchorId;
		float currentRating;
		int expectedIdx;
	};
	const Case cases[] = {
		{ "anchor not loaded", "gone", 1000.0f, 1 },
		{ "no anchor yet", "", 1000.0f, 1 },
		{ "every benchmark lopsided", "gone", 5000.0f, -1 },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		const int selectedIdx = RocketForge::PolicyVersionManager::SelectAnchorBenchmark(
			benchmarks,
			testCase.currentAnchorId,
			MakeSkillRating(testCase.currentRating),
			config
		);
		ASSERT_EQ(selectedIdx, testCase.expectedIdx);
	}

	fs::remove_all(benchmarkRoot);
}

TEST(PolicyVersionManager, PruneBenchmarksKeepsAnchorBenchmark)
{
	fs::path root = TempPolicyVersionManagerRoot("anchor_prune");
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	// The anchor sits outside the 0.995 prune window but inside the 0.9999 retire window.
	RocketForge::SkillTrackerConfig config = {};
	config.maxSkillBenchmarks = 10;
	config.benchmarkPruneMaxExpectedWinProb = 0.995f;
	config.anchorRetireExpectedWinProb = 0.9999f;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.skill.curRatings = MakeSkillRating(0.0f);
	manager.skill.anchorBenchmarkId = "strong_anchor";
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "strong_anchor", "20260101-000000", 850.0f, 1000));
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "near_current", "20260102-000000", 0.0f, 2000));

	const float favoriteWin = RocketForge::GetExpectedWinProbability(
		manager.skill.benchmarks.front().ratings.data.at("1v1"),
		manager.skill.curRatings.data.at("1v1"),
		config
	);
	ASSERT_GT(favoriteWin, config.benchmarkPruneMaxExpectedWinProb);
	ASSERT_LT(favoriteWin, config.anchorRetireExpectedWinProb);

	manager.PruneBenchmarks();

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(2));
	ASSERT_TRUE(HasBenchmark(manager.skill.benchmarks, "strong_anchor"));
	ASSERT_TRUE(fs::exists(benchmarkRoot / "strong_anchor"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneBenchmarksRemovesRetiredAnchorBenchmark)
{
	fs::path root = TempPolicyVersionManagerRoot("anchor_prune_retired");
	fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	RocketForge::SkillTrackerConfig config = {};
	config.maxSkillBenchmarks = 10;
	config.benchmarkPruneMaxExpectedWinProb = 0.995f;
	config.anchorRetireExpectedWinProb = 0.90f;
	RLGC::EnvSetConfig envConfig = {};
	RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, false);
	manager.skillBenchmarkFolder = benchmarkRoot;
	manager.skill.curRatings = MakeSkillRating(0.0f);
	manager.skill.anchorBenchmarkId = "too_strong";
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "too_strong", "20260101-000000", 800.0f, 1000));
	manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "near_current", "20260102-000000", 0.0f, 2000));

	manager.PruneBenchmarks();

	ASSERT_EQ(manager.skill.benchmarks.size(), size_t(1));
	ASSERT_FALSE(HasBenchmark(manager.skill.benchmarks, "too_strong"));
	ASSERT_FALSE(fs::exists(benchmarkRoot / "too_strong"));

	fs::remove_all(root);
}

TEST(PolicyVersionManager, PruneBenchmarksIgnoresAnchorWhileAnchorPhaseIsUnused)
{
	struct Case {
		std::string label;
		int referenceGamesPerOpponent;
		bool hasUserReferences;
	};
	const Case cases[] = {
		{ "reference games off", 0, false },
		{ "user references replace the anchor", 64, true },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		fs::path root = TempPolicyVersionManagerRoot(testCase.referenceGamesPerOpponent == 0 ? "games_off" : "user_references");
		fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

		// Same windows as PruneBenchmarksKeepsAnchorBenchmark, where the anchor would be kept.
		RocketForge::SkillTrackerConfig config = {};
		config.maxSkillBenchmarks = 10;
		config.benchmarkPruneMaxExpectedWinProb = 0.995f;
		config.anchorRetireExpectedWinProb = 0.9999f;
		config.referenceGamesPerOpponent = testCase.referenceGamesPerOpponent;
		RLGC::EnvSetConfig envConfig = {};
		RocketForge::PolicyVersionManager manager(root / "Recent Policy Versions", 1, 1, config, envConfig, false);
		manager.skillBenchmarkFolder = benchmarkRoot;
		manager.skill.curRatings = MakeSkillRating(0.0f);
		manager.skill.anchorBenchmarkId = "strong_anchor";
		manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "strong_anchor", "20260101-000000", 850.0f, 1000));
		manager.skill.benchmarks.push_back(MakeBenchmark(benchmarkRoot, "near_current", "20260102-000000", 0.0f, 2000));

		std::vector<RocketForge::PolicyVersion> userReferences(testCase.hasUserReferences ? 1 : 0);
		manager.skillReferences = &userReferences;

		manager.PruneBenchmarks();

		ASSERT_EQ(manager.skill.benchmarks.size(), size_t(1));
		ASSERT_FALSE(HasBenchmark(manager.skill.benchmarks, "strong_anchor"));

		fs::remove_all(root);
	}
}

TEST(PolicyVersionManager, ReportFixedOpponentMMRWritesKeysOnlyForScoredRecords)
{
	RocketForge::SkillTrackerConfig config = {};
	const std::string ratingKey = "Skill References/Anchor MMR 1v1";
	const std::string sigmaKey = "Debug/Skill Anchor MMR Sigma 1v1";
	const float baseRating = 1000.0f;

	RocketForge::Report unscoredReport = {};
	const RocketForge::FixedSeriesRecord unscored = {0, 0, 8};
	const bool reportedUnscored = RocketForge::PolicyVersionManager::ReportFixedOpponentMMR(
		unscoredReport,
		ratingKey,
		sigmaKey,
		"anchor",
		"1v1",
		baseRating,
		unscored,
		config
	);

	ASSERT_FALSE(reportedUnscored);
	ASSERT_TRUE(unscoredReport.data.empty());

	RocketForge::Report scoredReport = {};
	const RocketForge::FixedSeriesRecord scored = {20, 12, 2};
	const bool reportedScored = RocketForge::PolicyVersionManager::ReportFixedOpponentMMR(
		scoredReport,
		ratingKey,
		sigmaKey,
		"anchor",
		"1v1",
		baseRating,
		scored,
		config
	);

	ASSERT_TRUE(reportedScored);
	ASSERT_EQ(scoredReport.data.size(), size_t(2));
	ASSERT_TRUE(scoredReport.Has(ratingKey));
	ASSERT_TRUE(scoredReport.Has(sigmaKey));
	ASSERT_TRUE(std::isfinite(scoredReport[ratingKey]));
	ASSERT_TRUE(std::isfinite(scoredReport[sigmaKey]));
	ASSERT_GT(scoredReport[ratingKey], baseRating);
	ASSERT_GT(scoredReport[sigmaKey], 0.0);
}

TEST(PolicyVersionManager, RunSkillMatchesSchedulesFromEveryPhaseAndPlaysPendingReferencesWithoutMMR) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	// Idle cars never score, so the first main-phase pair ends the test as inconclusive and the fixed phases still run.
	// The same goes for calibration, so the reference stays pending, but it still plays the current policy for a win share.
	const int mainPhaseGames = 2;
	const int anchorGames = 2;
	const int referenceGames = anchorGames;
	const int calibrationGames = 4;

	struct Case {
		std::string label;
		bool pendingReference;
		int expectedGames;
	};

	const Case cases[] = {
		{"auto anchor", false, mainPhaseGames + anchorGames},
		{"pending reference", true, mainPhaseGames + calibrationGames + referenceGames},
	};

	const int learnerTickSkip = 8;
	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 4 };
	auto learnerConfig = MakeFixedSeriesPPOConfig();
	RocketForge::PPOLearner learner(2, 1, learnerConfig, torch::kCPU);

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		fs::path root = TempPolicyVersionManagerRoot(testCase.pendingReference ? "pending_reference" : "auto_anchor");
		fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

		// The interval grows 1000 timesteps per game past minGames, so it reads back as the game count.
		RocketForge::SkillTrackerConfig config = {};
		config.enabled = true;
		config.maxArenas = 1;
		config.maxNoScoreGameSeconds = 1.0f;
		config.minGames = 1;
		config.maxGames = 1001;
		config.minTimeSteps = 1'000;
		config.maxTimeSteps = 1'001'000;
		config.referenceGamesPerOpponent = anchorGames;
		config.referenceCalibrationGames = calibrationGames;

		const bool managePolicyVersions = false;
		RocketForge::PolicyVersionManager
			manager(root / "Recent Policy Versions", 1, 1, config, MakeFixedSeriesEnvConfig(learnerTickSkip), managePolicyVersions);
		manager.skillBenchmarkFolder = benchmarkRoot;

		RocketForge::SkillBenchmark previous = MakeBenchmark(benchmarkRoot, "previous", "20260101-000000", 0.0f, 1000);
		previous.models = RocketForge::NetworkSet({.policy = policyConfig}, {2, 1}, torch::kCPU);
		manager.skill.benchmarks.push_back(std::move(previous));

		std::vector<RocketForge::PolicyVersion> references(testCase.pendingReference ? 1 : 0);
		for (RocketForge::PolicyVersion& reference : references) {
			reference.label = "pending reference";
			reference.models = RocketForge::NetworkSet({.policy = policyConfig}, {2, 1}, torch::kCPU);
		}
		manager.skillReferences = &references;

		const uint64_t totalTimesteps = 5000;
		RocketForge::Report report = {};
		manager.RunSkillMatches(&learner, report, totalTimesteps);

		const uint64_t expectedInterval = config.minTimeSteps + 1000 * (uint64_t)(testCase.expectedGames - config.minGames);
		ASSERT_EQ(manager.skill.nextRunTimestep, totalTimesteps + expectedInterval);
		for (const auto& [key, value] : report.data) {
			ASSERT_FALSE(key.starts_with("Skill References/") && key.find(" MMR ") != std::string::npos) << key;
			ASSERT_FALSE(key.starts_with("Debug/Skill Reference ")) << key;
			ASSERT_FALSE(key.starts_with("Debug/Skill Dropshot ")) << key;
		}

		fs::remove_all(root);
	}
}

TEST(PolicyVersionManager, InconclusiveSkillTestsKeepTheRatingButNotItsCertainty) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const fs::path root = TempPolicyVersionManagerRoot("inconclusive_drift");
	const fs::path benchmarkRoot = root / RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = {4};
	RocketForge::LearnerConfig learnerConfig = MakeFixedSeriesPPOConfig();
	RocketForge::PPOLearner learner(2, 1, learnerConfig, torch::kCPU);

	// Idle cars never score, so every test is inconclusive.
	RocketForge::SkillTrackerConfig config = {};
	config.enabled = true;
	config.maxArenas = 1;
	config.maxNoScoreGameSeconds = 1.0f;
	config.minGames = 1;
	config.referenceGamesPerOpponent = 0;

	const int learnerTickSkip = 8;
	const bool managePolicyVersions = false;
	RocketForge::PolicyVersionManager
		manager(root / "Recent Policy Versions", 1, 1, config, MakeFixedSeriesEnvConfig(learnerTickSkip), managePolicyVersions);
	manager.skillBenchmarkFolder = benchmarkRoot;

	RocketForge::SkillBenchmark benchmark = MakeBenchmark(benchmarkRoot, "previous", "20260101-000000", 0.0f, 1000);
	benchmark.models = RocketForge::NetworkSet({.policy = policyConfig}, {2, 1}, torch::kCPU);
	manager.skill.benchmarks.push_back(std::move(benchmark));

	const uint64_t interval = 100'000'000;
	const float rating = 10, sigma = 20;
	manager.skill.lastRunTimestep = interval;
	manager.skill.curRatings.data["1v1"] = {rating, sigma};

	for (int test = 1; test <= 2; test++) {
		SCOPED_TRACE(test);
		manager.skill.nextRunTimestep = 0;
		RocketForge::Report report = {};
		manager.RunSkillMatches(&learner, report, interval * (test + 1));
		ASSERT_TRUE(report.Has("Skill/Inconclusive"));

		// The uncertainty covers all the training since the last test that measured something.
		RocketForge::SkillRating expected;
		RocketForge::SkillRating measured;
		measured.data["1v1"] = {rating, sigma};
		expected.SeedForSkillTestWithDrift(measured, interval * test, config);

		const RocketForge::SkillEstimate actual = manager.skill.curRatings.data.at("1v1");
		EXPECT_FLOAT_EQ(actual.mu, rating);
		EXPECT_NEAR(actual.sigma, expected.data.at("1v1").sigma, 0.01f);
		EXPECT_GT(actual.sigma, sigma);
	}

	fs::remove_all(root);
}

TEST(PolicyVersionManager, ReportFixedOpponentWinShareCountsScoredGamesOnly) {
	RocketForge::Report report = {};
	const std::string key = "Skill References/Nexto Win Share 1v1";

	const RocketForge::FixedSeriesRecord noScoreOnly = {.wins = 0, .losses = 0, .noScoreGames = 3};
	ASSERT_FALSE(RocketForge::PolicyVersionManager::ReportFixedOpponentWinShare(report, key, noScoreOnly));
	ASSERT_FALSE(report.Has(key));

	const RocketForge::FixedSeriesRecord record = {.wins = 3, .losses = 1, .noScoreGames = 4};
	ASSERT_TRUE(RocketForge::PolicyVersionManager::ReportFixedOpponentWinShare(report, key, record));
	ASSERT_DOUBLE_EQ(report[key], 0.75);
}

TEST(PolicyVersionManager, MakeReferenceMetricLabelsUseFirstPartUnlessShared) {
	using RocketForge::PolicyVersionManager;

	const std::vector<std::string> distinct =
		PolicyVersionManager::MakeReferenceMetricLabels({"Nexto / V1 / Imported Models / RLBotPack", "Necto / Imported Models / RLBotPack"}
		);
	ASSERT_EQ(distinct, (std::vector<std::string>{"Nexto", "Necto"}));

	const std::vector<std::string> shared =
		PolicyVersionManager::MakeReferenceMetricLabels({"Nexto / V1 / Imported Models", "Nexto / V2 / Imported Models"});
	ASSERT_EQ(shared, (std::vector<std::string>{"Nexto-V1-Imported-Models", "Nexto-V2-Imported-Models"}));
}

TEST(PolicyVersionManager, MakeSkillReferenceOpponentPlaysWithSourceAgentTiming)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	fs::path root = TempPolicyVersionManagerRoot("skill_reference_runtime");
	fs::path registryPath = root / "skill_references.json";
	std::unique_ptr<Agent> nexto = AgentRegistry::Create("Nexto");

	nlohmann::json registry = {
		{ "skill_references", nlohmann::json::array({
			{
				{ "source_agent", "Nexto" },
				{ "source_stage", "Imported Models" },
				{ "source_version_id", "RLBotPack" },
				{ "display_name", "Nexto (RLBotPack)" },
				{ "checkpoint_path", nexto->modelPath.string() }
			}
		}) }
	};
	std::ofstream(registryPath) << registry.dump(2);

	// Nexto plays at 8/7, a whole multiple of this learner's 4-tick step.
	const int learnerTickSkip = 4;
	RLGC::EnvSetConfig envConfig = MakeFixedSeriesEnvConfig(learnerTickSkip);
	envConfig.actionDelay = 3;

	RocketForge::SkillTrackerConfig skillConfig = {};
	skillConfig.maxArenas = 4;
	skillConfig.maxNoScoreGameSeconds = 1.0f;
	const bool managePolicyVersions = false;
	RocketForge::PolicyVersionManager manager(root, -1, 0, skillConfig, envConfig, managePolicyVersions);
	manager.registryPath = registryPath;
	manager.registryListKey = "skill_references";

	auto learnerConfig = MakeFixedSeriesPPOConfig();
	RocketForge::PPOLearner learner(2, 1, learnerConfig, torch::kCPU);
	manager.LoadStaticOpponents(learner.Networks(), CreateRegisteredAgent);
	ASSERT_EQ(manager.versions.size(), size_t(1));

	const int teamSize = 1;
	const RocketForge::FixedSeriesOpponent opponent = manager.MakeSkillReferenceOpponent(&learner, manager.versions.front(), teamSize);
	ASSERT_EQ(opponent.runtime.tickSkip, 8);
	ASSERT_EQ(opponent.runtime.actionDelay, 7);
	ASSERT_EQ(opponent.runtime.obsSize, 1057);
	ASSERT_EQ(opponent.runtime.numActions, 90);
	ASSERT_TRUE(opponent.runtime.makeRuntimeComponents != nullptr);

	const int gamesPerOpponent = 2;
	const std::vector<RocketForge::FixedSeriesRecord> records =
		manager.RunFixedSkillSeries(&learner, {opponent}, teamSize, gamesPerOpponent);

	ASSERT_EQ(records.size(), size_t(1));
	ASSERT_EQ(records[0].wins + records[0].losses + records[0].noScoreGames, gamesPerOpponent);

	manager.ClearVersions();
	fs::remove_all(root);
}

TEST(PolicyVersionManager, RecentPolicyVersionFolderNamePrefixesSegmentId) {
	ASSERT_EQ(RocketForge::MakeRecentPolicyVersionFolderName("v1.00", 1200), std::string("v1.00_1200"));
	ASSERT_EQ(RocketForge::MakeRecentPolicyVersionFolderName("", 1200), std::string("1200"));
}

TEST(SkillBenchmarks, MakeBenchmarkStorageLocationPrefixesSegmentAndStage) {
	std::filesystem::path root = std::filesystem::path("C:/Agents/TestAgent/Models/V1/skill_benchmarks");
	RocketForge::BenchmarkStorageLocation location = RocketForge::MakeBenchmarkStorageLocation(root, "kickoff", 1200, "v1.00");

	ASSERT_EQ(location.id, std::string("v1.00_1200_kickoff"));
	ASSERT_EQ(location.folderName, std::string("v1.00_1200_kickoff"));
	ASSERT_EQ(location.folder, (root / "v1.00_1200_kickoff").make_preferred());
}
