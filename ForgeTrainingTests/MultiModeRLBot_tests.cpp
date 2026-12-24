#include <gtest/gtest.h>

#include "TestSupport.h"

#include "ForgeTraining.h"
#include "StageRegistry.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/MultiModeExportConfig.h"
#include "TrainingSetup/SubmittalExport/SubmittalExport.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingSetup/VersionManagement.h"
#include "TrainingStage.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentComponentRegistry.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include <RocketForgeInference/Networks/ModelNames.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace RocketForge;
using namespace RocketForgeTraining;

namespace {

	void WriteTextFile(const fs::path& path, const std::string& contents) {
		fs::create_directories(path.parent_path());
		std::ofstream output(path, std::ios::binary);
		output << contents;
	}

	std::string ReadTextFile(const fs::path& path) {
		std::ifstream input(path, std::ios::binary);
		std::ostringstream contents;
		contents << input.rdbuf();
		return contents.str();
	}

	class ModeAwareTestAgent final : public Agent {
	public:
		int configureCalls = 0;
		RocketSim::GameMode lastConfiguredMode = RocketSim::GameMode::SOCCAR;
		int lastConfiguredMaxTeamSize = 0;

		ModeAwareTestAgent() {
			agentName = "test-mode-aware-agent";
			trainingEngineVersion = 2;
			maxTeamSize = 3;
			obsBuilderName = "EntityObs";
			actionParserName = "DefaultAction";
			policy.layerSizes = { 256 };
			critic.layerSizes = { 256 };
		}

		std::unique_ptr<Agent> Clone() const override { return std::make_unique<ModeAwareTestAgent>(*this); }

		void ConfigureForMode(RocketSim::GameMode targetMode, int targetMaxTeamSize) override {
			++configureCalls;
			lastConfiguredMode = targetMode;
			lastConfiguredMaxTeamSize = targetMaxTeamSize;

			if (targetMode == RocketSim::GameMode::HOOPS) {
				obsBuilderName = "AdvancedObsPadded";
				useBallPrediction = true;
			}

			if (targetMaxTeamSize == 1)
				policy.layerSizes = { 128 };
		}
	};

	class ModeAwareTestStage final : public TrainingStage {
	public:
		int stageConfigureCalls = 0;
		RocketSim::GameMode lastStageMode = RocketSim::GameMode::SOCCAR;
		int lastStageMaxTeamSize = 0;

		explicit ModeAwareTestStage(std::unique_ptr<Agent> inAgent, std::string inStageName = "mode-aware-stage")
				: TrainingStage(std::move(inAgent)) {
			stageName = std::move(inStageName);
			weightedTeamSizes = { { 1, 1.f }, { 2, 1.f }, { 3, 1.f } };
		}

		void ConfigureForMode(
			RocketSim::GameMode targetMode,
			int targetMaxTeamSize,
			const std::vector<WeightedTeamSize>& /*targetTeamSizes*/
		) override {
			++stageConfigureCalls;
			lastStageMode = targetMode;
			lastStageMaxTeamSize = targetMaxTeamSize;

			if (targetMode == RocketSim::GameMode::HOOPS)
				learnerConfig.advantages.gamma = 0.985f;
		}
	};

	struct MultiModeFixtureBot {
		fs::path tempDir;
		std::string agentName;
		fs::path botRoot;
		fs::path modelsRoot;

		explicit MultiModeFixtureBot(const std::string& label)
				: tempDir(RocketForgeTests::TestTempDir(label))
				, agentName("multi-mode-test-" + label)
				, botRoot(tempDir / "TestBot")
				, modelsRoot(botRoot / "Models") {
			fs::create_directories(modelsRoot);
			WriteSaveFormatMarker(modelsRoot);

			// Minimal source project registering the test agent so Bob submittal source resolution finds it.
			WriteTextFile(botRoot / "CMakeLists.txt", "project(TestBot)\n");
			WriteTextFile(
				botRoot / "src" / "TestAgent.cpp",
				"#include <RocketForgeInference/Agents/Agent.h>\n"
				"#include <RocketForgeInference/Agents/AgentRegistry.h>\n"
				"REGISTER_AGENT(\"" + agentName + "\", Agent)\n"
			);

			// Minimal local RLBot template files.
			WriteTextFile(botRoot / "rlbot" / "RLBot.exe", "stub-exe");
			WriteTextFile(
				botRoot / "rlbot" / "bot.toml",
				"[settings]\n"
				"hivemind = true\n"
				"agent_id = \"Test/Bot\"\n"
				"name = \"TestBot\"\n"
			);
			WriteTextFile(botRoot / "rlbot" / "device.txt", "cpu\n");

			const fs::path capturedModelsRoot = modelsRoot;
			const std::string capturedAgentName = agentName;
			AgentRegistry::RegisterOrReplace(agentName, [capturedModelsRoot, capturedAgentName]() {
				auto agent = std::make_unique<Agent>();
				agent->agentName = capturedAgentName;
				agent->modelPath = capturedModelsRoot;
				agent->trainingEngineVersion = 2;
				agent->maxTeamSize = 3;
				agent->obsBuilderName = "EntityObs";
				agent->actionParserName = "DefaultAction";
				agent->sharedHead = {};
				agent->policy.layerSizes = { 64 };
				agent->critic.layerSizes = { 64 };
				return agent;
			});
		}

		std::string CreateSegment(
			const std::string& buildName,
			const std::string& stageName,
			RocketSim::GameMode mode,
			int maxTeamSize,
			const std::string& obsBuilderName,
			uint64_t timesteps,
			bool autosaveOnly = false
		) {
			BuildStorage storage(modelsRoot, buildName);
			storage.EnsureBuildExists();

			TrainingSegmentMetadata segment = {};
			segment.segmentId = storage.AllocateSegmentId();
			segment.folderName = storage.MakeSegmentFolderName(segment.segmentId, stageName);
			segment.buildName = buildName;
			segment.branchName = "main";
			segment.status = "active";
			segment.stageName = stageName;
			segment.createdAt = BuildStorage::MakeTimestamp();
			segment.updatedAt = segment.createdAt;
			storage.SaveSegment(segment);

			const fs::path checkpointDir = autosaveOnly
				? (storage.SegmentTempCheckpointsRoot(segment.folderName) / std::to_string(timesteps))
				: (storage.SegmentCheckpointsRoot(segment.folderName) / std::to_string(timesteps));
			RocketForgeTests::MakeCheckpointFolder(checkpointDir);
			WriteTextFile(checkpointDir / POLICY_FILE_NAME, "policy-" + buildName + "-" + segment.segmentId);
			WriteTextFile(checkpointDir / "CRITIC.lt", "critic-ignored");
			if (!autosaveOnly)
				storage.RecordSavedCheckpoint(segment.segmentId, segment.folderName, timesteps, checkpointDir);

			Agent configured = {};
			configured.agentName = agentName;
			configured.trainingEngineVersion = 2;
			configured.gameMode = mode;
			configured.maxTeamSize = maxTeamSize;
			configured.obsBuilderName = obsBuilderName;
			configured.actionParserName = "DefaultAction";
			configured.sharedHead = {};
			configured.policy.layerSizes = { 64 };
			configured.critic.layerSizes = { 64 };

			TrainingSetupSnapshot setup = {};
			setup.agentName = agentName;
			setup.stageName = stageName;
			setup.versionId = segment.segmentId;
			setup.engineVersion = 2;
			setup.agentSetup = CaptureAgentSetupSnapshot(configured);
			std::string error;
			const bool saved = JsonSaveToFile(setup, storage.SegmentRoot(segment.folderName) / TrainingSetupSnapshot::FILE_NAME, &error);
			EXPECT_TRUE(saved) << error;

			return segment.segmentId;
		}
	};

}

TEST(RLBotModelRouting, TeamSizePatternParsingAndMatching) {
	struct Case {
		const char* text;
		bool valid;
		int own;
		int other;
		const char* formatted;
	};

	const Case cases[] = {
		{ "1v1", true, 1, 1, "1v1" },
		{ "2v2", true, 2, 2, "2v2" },
		{ "1v3", true, 1, 3, "1v3" },
		{ "3v1", true, 3, 1, "3v1" },
		{ "1vX", true, 1, 0, "1vX" },
		{ "1v*", true, 1, 0, "1vX" },
		{ "Xv2", true, 0, 2, "Xv2" },
		{ "*v*", true, 0, 0, "Any" },
		{ "Any", true, 0, 0, "Any" },
		{ "", false, 0, 0, "" },
		{ "0v1", false, 0, 0, "" },
		{ "1v2v3", false, 0, 0, "" },
		{ "abc", false, 0, 0, "" },
	};

	for (const Case& c : cases) {
		SCOPED_TRACE(c.text);
		RLBotTeamSizePattern pattern = {};
		std::string error;
		ASSERT_EQ(RLBotTeamSizePattern::TryParse(c.text, pattern, &error), c.valid) << error;

		if (c.valid) {
			EXPECT_EQ(pattern.ownTeamSize, c.own);
			EXPECT_EQ(pattern.otherTeamSize, c.other);
			EXPECT_EQ(pattern.Format(), c.formatted);
		}
	}

	const RLBotTeamSizePattern oneVsAny{ 1, 0 };
	EXPECT_TRUE(oneVsAny.Matches(1, 1));
	EXPECT_TRUE(oneVsAny.Matches(1, 3));
	EXPECT_FALSE(oneVsAny.Matches(2, 1));
	EXPECT_FALSE(oneVsAny.Matches(1, 0));

	const RLBotTeamSizePattern anySize{ 0, 0 };
	EXPECT_FALSE(anySize.Matches(0, 0));
	EXPECT_FALSE(anySize.Matches(-1, 1));
	EXPECT_FALSE(anySize.Matches(1, -1));
	EXPECT_TRUE(anySize.Matches(1, 1));
}

TEST(RLBotModelRouting, SpecificityResolutionAndRoundTrip) {
	const fs::path temp = RocketForgeTests::TestTempDir("routing-roundtrip");

	RLBotModelRoutingConfig config = {};
	config.defaultModelId = "fallback";
	config.models = {
		{ "fallback", "Fallback 3v3", "example-agent", "models/fallback", "models/fallback/agent_setup.json" },
		{ "soccar_1v1", "Soccar 1v1", "example-agent", "models/1v1", "models/1v1/agent_setup.json" },
		{ "soccar_1v3", "Soccar 1v3", "example-agent", "models/1v3", "models/1v3/agent_setup.json" },
		{ "soccar_1vx", "Soccar 1vX", "example-agent", "models/1vx", "models/1vx/agent_setup.json" },
		{ "hoops_any", "Hoops Any", "example-agent", "models/hoops", "models/hoops/agent_setup.json" },
	};
	config.routes = {
		{ RocketSim::GameMode::SOCCAR, 1, 0, "soccar_1vx" },
		{ RocketSim::GameMode::SOCCAR, 1, 1, "soccar_1v1" },
		{ RocketSim::GameMode::SOCCAR, 1, 3, "soccar_1v3" },
		{ RocketSim::GameMode::HOOPS, 0, 0, "hoops_any" },
	};

	const fs::path manifestPath = temp / RLBOT_MODEL_ROUTING_FILE_NAME;
	ASSERT_NO_THROW(SaveRLBotModelRouting(config, manifestPath));

	const RLBotModelRoutingConfig loaded = LoadRLBotModelRouting(manifestPath);
	ASSERT_EQ(loaded.Validate(), "");

	// Exact route beats wildcard regardless of order in routes.
	EXPECT_EQ(loaded.Resolve(RocketSim::GameMode::SOCCAR, 1, 1)->id, "soccar_1v1");
	EXPECT_EQ(loaded.Resolve(RocketSim::GameMode::SOCCAR, 1, 3)->id, "soccar_1v3");

	// Wildcard catches other 1vN matchups (e.g., player joins mid-game turning 1v1 into 1v2).
	EXPECT_EQ(loaded.Resolve(RocketSim::GameMode::SOCCAR, 1, 2)->id, "soccar_1vx");

	// Asymmetric 3v1 does not match 1v3 or 1vX, so it falls back to defaultModelId.
	EXPECT_EQ(loaded.Resolve(RocketSim::GameMode::SOCCAR, 3, 1)->id, "fallback");
	EXPECT_EQ(loaded.Resolve(RocketSim::GameMode::HOOPS, 2, 2)->id, "hoops_any");
	EXPECT_EQ(loaded.Resolve(RocketSim::GameMode::SNOWDAY, 3, 3)->id, "fallback");

	// Missing/zero live player counts fall back to defaultModelId instead of matching wildcard routes.
	EXPECT_EQ(loaded.Resolve(RocketSim::GameMode::HOOPS, 0, 0)->id, "fallback");
}

TEST(RLBotModelRouting, ValidationRejectsBrokenManifests) {
	RLBotModelRoutingConfig empty = {};
	EXPECT_FALSE(empty.Validate().empty());

	RLBotModelRoutingConfig missingDefault = {};
	missingDefault.models = { { "m1", "M1", "", "models/m1", "" } };
	missingDefault.defaultModelId = "does-not-exist";
	EXPECT_FALSE(missingDefault.Validate().empty());

	RLBotModelRoutingConfig badRoute = {};
	badRoute.models = { { "m1", "M1", "", "models/m1", "" } };
	badRoute.defaultModelId = "m1";
	badRoute.routes = { { RocketSim::GameMode::SOCCAR, 1, 1, "missing" } };
	EXPECT_FALSE(badRoute.Validate().empty());
}

TEST(ModeTrainingOverrides, WeightedTeamSizesParser) {
	struct Case {
		const char* text;
		bool valid;
		size_t expectedCount;
		int lastTeamA;
		int lastTeamB;
		float lastWeight;
	};

	const Case cases[] = {
		{ "1v1", true, 1, 1, 1, 1.f },
		{ "1v1 x1, 2v2 x1.5, 1v3 x0.25", true, 3, 1, 3, 0.25f },
		{ "", false, 0, 0, 0, 0.f },
		{ "0v1", false, 0, 0, 0, 0.f },
		{ "1v1 x0", false, 0, 0, 0, 0.f },
		{ "1vX", false, 0, 0, 0, 0.f },
		{ "1v1 xnan", false, 0, 0, 0, 0.f },
		{ "1v1 xinf", false, 0, 0, 0, 0.f },
		{ "65v1", false, 0, 0, 0, 0.f },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.text);
		std::vector<WeightedTeamSize> parsed;
		std::string error;
		ASSERT_EQ(TryParseWeightedTeamSizes(testCase.text, parsed, &error), testCase.valid) << error;

		if (testCase.valid) {
			ASSERT_EQ(parsed.size(), testCase.expectedCount);
			EXPECT_EQ(parsed.back().teamSizeA, testCase.lastTeamA);
			EXPECT_EQ(parsed.back().teamSizeB, testCase.lastTeamB);
			EXPECT_NEAR(parsed.back().weight, testCase.lastWeight, 1e-6f);
		}
	}
}

TEST(ModeTrainingOverrides, OverridesInvokeOptInHooksAndExplicitComponentOverridesWin) {
	auto agent = std::make_unique<ModeAwareTestAgent>();
	auto* rawAgent = agent.get();
	auto stage = TrainingStage::Create<ModeAwareTestStage>(std::move(agent));

	// Without mode overrides, hooks are never invoked so existing bots stay untouched.
	EXPECT_EQ(rawAgent->configureCalls, 0);
	EXPECT_EQ(stage->stageConfigureCalls, 0);

	const std::vector<StageParameterOverride> overrides = {
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Game Mode", "Hoops" },
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Max Team Size", "1" },
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Team Sizes", "1v1" },
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Obs Builder", "DefaultObsPadded" },
	};
	stage->SetParameterOverrides(overrides);

	EXPECT_EQ(rawAgent->configureCalls, 1);
	EXPECT_EQ(stage->stageConfigureCalls, 1);
	EXPECT_EQ(rawAgent->gameMode, RocketSim::GameMode::HOOPS);
	EXPECT_EQ(rawAgent->maxTeamSize, 1);
	EXPECT_EQ(stage->learnerConfig.gameMode, static_cast<uint8_t>(RocketSim::GameMode::HOOPS));
	EXPECT_TRUE(rawAgent->useBallPrediction);
	EXPECT_EQ(rawAgent->policy.layerSizes, std::vector<int>({ 128 }));
	EXPECT_EQ(stage->learnerConfig.networks.policy.layerSizes, std::vector<int>({ 128 }));
	EXPECT_NEAR(stage->learnerConfig.advantages.gamma, 0.985f, 1e-6f);

	// Explicit Obs Builder override runs after ConfigureForMode, so it wins over AdvancedObsPadded.
	EXPECT_EQ(rawAgent->obsBuilderName, "DefaultObsPadded");
}

TEST(ModeTrainingOverrides, RepeatedOverrideApplicationIsIdempotentAndPreservesRuntimePaths) {
	auto agent = std::make_unique<ModeAwareTestAgent>();
	auto* rawAgent = agent.get();
	auto stage = TrainingStage::Create<ModeAwareTestStage>(std::move(agent));

	const std::vector<StageParameterOverride> overrides = {
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Game Mode", "Hoops" },
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Max Team Size", "2" },
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Team Sizes", "2v2" },
	};
	stage->SetParameterOverrides(overrides);

	// Simulate StageQueueRunner configuring segment-specific runtime paths before Start() re-applies overrides.
	stage->learnerConfig.runtime.checkpointFolder = "D:/fake/v1.00/checkpoints";
	stage->learnerConfig.runtime.checkpointLoadFolder = "D:/fake/v1.00/checkpoints/1000";
	stage->learnerConfig.metricsRunName = "segment-v1.00-run";

	stage->ApplyParameterOverrides();

	EXPECT_EQ(rawAgent->configureCalls, 1);
	EXPECT_EQ(stage->stageConfigureCalls, 1);
	EXPECT_EQ(stage->learnerConfig.runtime.checkpointFolder, fs::path("D:/fake/v1.00/checkpoints"));
	EXPECT_EQ(stage->learnerConfig.runtime.checkpointLoadFolder, fs::path("D:/fake/v1.00/checkpoints/1000"));
	EXPECT_EQ(stage->learnerConfig.metricsRunName, "segment-v1.00-run");
	EXPECT_NEAR(stage->learnerConfig.advantages.gamma, 0.985f, 1e-6f);
}

TEST(ModeTrainingOverrides, RejectsTeamSizesExceedingMaxTeamSize) {
	auto stage = TrainingStage::Create<ModeAwareTestStage>(std::make_unique<ModeAwareTestAgent>());
	const std::vector<StageParameterOverride> overrides = {
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Max Team Size", "1" },
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Team Sizes", "2v2" },
	};
	EXPECT_THROW(stage->SetParameterOverrides(overrides), OverrideTargetError);
}

TEST(ModeTrainingOverrides, PreservedRestoredAgentSetupSkipsAgentHook) {
	auto agent = std::make_unique<ModeAwareTestAgent>();
	auto* rawAgent = agent.get();
	auto stage = TrainingStage::Create<ModeAwareTestStage>(std::move(agent));
	const bool preserveRestored = true;
	stage->SetPreserveRestoredAgentSetup(preserveRestored);
	stage->ApplyModeProfile(RocketSim::GameMode::HOOPS, 3);

	EXPECT_EQ(rawAgent->configureCalls, 0);
	EXPECT_EQ(stage->stageConfigureCalls, 1);
	EXPECT_EQ(rawAgent->policy.layerSizes, std::vector<int>({ 256 }));
}

TEST(ModeTrainingOverrides, FreshRunWithAgentSetupOverrideStillRunsModeHook) {
	const fs::path tempRoot = RocketForgeTests::TestTempDir("fresh-mode-hook");
	const std::string agentName = "fresh-mode-hook-agent";
	const std::string stageName = "fresh-mode-hook-stage";

	AgentRegistry::RegisterOrReplace(agentName, [tempRoot, agentName]() {
		auto agent = std::make_unique<ModeAwareTestAgent>();
		agent->agentName = agentName;
		agent->modelPath = tempRoot / "Models";
		return agent;
	});
	StageRegistry::RegisterOrReplace(
		stageName,
		[stageName](std::unique_ptr<Agent> agent) {
			return TrainingStage::Create<ModeAwareTestStage>(std::move(agent), stageName);
		},
		StageCompatInfo{ 1 }
	);

	StageSettings stageSettings = {};
	stageSettings.stageName = stageName;
	stageSettings.parameterOverrides = {
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Game Mode", "Hoops" },
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Max Team Size", "1" },
		{ StageParameterOverrideKind::Hyperparameter, "Environment", "Team Sizes", "1v1" },
	};

	// Fresh runs populate agentSetupOverride (e.g. engine resolution) without setting preserveRestoredAgentSetup.
	ModeAwareTestAgent baseAgent;
	baseAgent.agentName = agentName;
	stageSettings.agentSetupOverride = CaptureAgentSetupSnapshot(baseAgent);
	stageSettings.preserveRestoredAgentSetup = false;

	std::shared_ptr<TrainingStage> freshStage = CreateTrainingStage(agentName, stageName, GlobalSettings{}, stageSettings);
	ASSERT_NE(freshStage, nullptr);
	auto* typedAgent = dynamic_cast<ModeAwareTestAgent*>(freshStage->agent.get());
	ASSERT_NE(typedAgent, nullptr);
	EXPECT_EQ(typedAgent->configureCalls, 1);
	EXPECT_EQ(typedAgent->policy.layerSizes, std::vector<int>({ 128 }));
	EXPECT_TRUE(typedAgent->useBallPrediction);

	// Restored runs set preserveRestoredAgentSetup = true so saved network geometry is never mutated by hooks.
	stageSettings.preserveRestoredAgentSetup = true;
	std::shared_ptr<TrainingStage> restoredStage = CreateTrainingStage(agentName, stageName, GlobalSettings{}, stageSettings);
	ASSERT_NE(restoredStage, nullptr);
	auto* restoredAgent = dynamic_cast<ModeAwareTestAgent*>(restoredStage->agent.get());
	ASSERT_NE(restoredAgent, nullptr);
	EXPECT_EQ(restoredAgent->configureCalls, 0);
	EXPECT_EQ(restoredAgent->policy.layerSizes, std::vector<int>({ 256 }));
}

TEST(MultiModeExport, LocalRLBotExportListAndRemove) {
	MultiModeFixtureBot bot("local");
	const bool autosaveOnly = true;
	const std::string seg1v1 = bot.CreateSegment("Build1v1", "stage-1v1", RocketSim::GameMode::SOCCAR, 1, "EntityObs", 1000);
	const std::string seg2v2 =
		bot.CreateSegment("Build2v2", "stage-2v2", RocketSim::GameMode::HOOPS, 2, "DefaultObsPadded", 2000, autosaveOnly);

	MultiModeExportSpec spec = {};
	spec.defaultSegment = { "Build2v2", seg2v2 };
	spec.routes = {
		{ RocketSim::GameMode::SOCCAR, 1, 1, { "Build1v1", seg1v1 } },
		{ RocketSim::GameMode::HOOPS, 2, 2, { "Build2v2", seg2v2 } },
	};

	const LocalMultiModeRLBotExportInfo info = ExportMultiModeToRLBot(bot.agentName, "ComboBot", spec);
	ASSERT_TRUE(fs::exists(info.exportRoot / RLBOT_MODEL_ROUTING_FILE_NAME));
	ASSERT_TRUE(fs::exists(info.exportRoot / "run.bat"));
	ASSERT_TRUE(fs::exists(info.discoveryBotToml));

	const std::string runBat = ReadTextFile(info.exportRoot / "run.bat");
	EXPECT_NE(runBat.find("--model-routing"), std::string::npos);

	const std::string exportMeta = ReadTextFile(info.exportRoot / "export_meta.json");
	EXPECT_EQ(exportMeta.find("\"model_id\""), std::string::npos);

	const RLBotModelRoutingConfig routing = LoadRLBotModelRouting(info.exportRoot / RLBOT_MODEL_ROUTING_FILE_NAME);
	EXPECT_EQ(routing.models.size(), 2u);
	EXPECT_EQ(routing.routes.size(), 2u);
	EXPECT_EQ(routing.Resolve(RocketSim::GameMode::SOCCAR, 1, 1)->agentName, bot.agentName);

	// Autosave segment was snapshotted inside the export directory.
	const RLBotModelEntry* hoopsEntry = routing.Resolve(RocketSim::GameMode::HOOPS, 2, 2);
	ASSERT_NE(hoopsEntry, nullptr);
	EXPECT_TRUE(fs::exists(info.exportRoot / hoopsEntry->modelDir / POLICY_FILE_NAME));

	const std::vector<LocalMultiModeRLBotExportInfo> listed = ListMultiModeRLBotExports(bot.agentName);
	ASSERT_EQ(listed.size(), 1u);
	EXPECT_EQ(listed[0].exportName, "ComboBot");
	EXPECT_EQ(listed[0].spec, spec);

	// Reject mapping 3v3 to a maxTeamSize=1 segment.
	MultiModeExportSpec badSpec = spec;
	badSpec.routes.push_back({ RocketSim::GameMode::SOCCAR, 3, 3, { "Build1v1", seg1v1 } });
	EXPECT_THROW(ExportMultiModeToRLBot(bot.agentName, "BadBot", badSpec), std::runtime_error);

	EXPECT_TRUE(RemoveMultiModeRLBotExport(bot.agentName, "ComboBot"));
	EXPECT_FALSE(RemoveMultiModeRLBotExport(bot.agentName, "ComboBot"));
	EXPECT_FALSE(fs::exists(info.exportRoot));
	EXPECT_FALSE(fs::exists(info.discoveryBotToml));
	EXPECT_TRUE(ListMultiModeRLBotExports(bot.agentName).empty());
}

TEST(MultiModeExport, SubmittalBundlesMultiMode) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	const fs::path interfaceRoot = fs::path(FORGE_SOURCE_DIR) / "RLBot/inc/cpp-interface";
	if (!fs::exists(interfaceRoot / "CMakeLists.txt"))
		GTEST_SKIP() << "The RLBot cpp-interface submodule is missing.";

	MultiModeFixtureBot bot("sub");
	const std::string seg1v1 = bot.CreateSegment("Build1v1", "stage-1v1", RocketSim::GameMode::SOCCAR, 1, "EntityObs", 1000);
	const std::string segHoops = bot.CreateSegment("BuildHoops", "stage-hoops", RocketSim::GameMode::HOOPS, 2, "DefaultObsPadded", 2500);

	MultiModeExportSpec spec = {};
	spec.defaultSegment = { "BuildHoops", segHoops };
	spec.routes = {
		{ RocketSim::GameMode::SOCCAR, 1, 1, { "Build1v1", seg1v1 } },
		{ RocketSim::GameMode::HOOPS, 2, 2, { "BuildHoops", segHoops } },
	};

	SubmittalBotMetadata metadata = GetDefaultMultiModeSubmittalBotMetadata(bot.agentName, spec);
	metadata.name = "MultiModeBot";
	metadata.agentId = "Test/MultiModeBot";
	metadata.useGPU = false;

	const fs::path outputParent = bot.tempDir / "out";
	const bool overwrite = true;
	const SubmittalExportResult result = ExportMultiModeForSubmittal(bot.agentName, spec, outputParent, metadata, overwrite);

	ASSERT_TRUE(fs::exists(result.packageRoot / "rlbot" / RLBOT_MODEL_ROUTING_FILE_NAME));
	ASSERT_TRUE(fs::exists(result.packageRoot / "rlbot" / "save_format.json"));
	EXPECT_EQ(result.latestTimesteps, 2500u);

	const RLBotModelRoutingConfig routing = LoadRLBotModelRouting(result.packageRoot / "rlbot" / RLBOT_MODEL_ROUTING_FILE_NAME);
	ASSERT_EQ(routing.models.size(), 2u);

	for (const RLBotModelEntry& entry : routing.models) {
		const fs::path modelDir = result.packageRoot / "rlbot" / entry.modelDir;
		EXPECT_TRUE(fs::exists(modelDir / POLICY_FILE_NAME));
		EXPECT_TRUE(fs::exists(modelDir / "agent_setup.json"));
		EXPECT_TRUE(fs::exists(modelDir / "save_format.json"));
		const std::string setupText = ReadTextFile(modelDir / "agent_setup.json");
		EXPECT_EQ(setupText.find("\"critic\""), std::string::npos);
	}

	const std::string registration = ReadTextFile(result.packageRoot / "Bots" / "ExportedRuntimeRegistration.cpp");
	EXPECT_NE(registration.find("EntityObs"), std::string::npos);
	EXPECT_NE(registration.find("DefaultObsPadded"), std::string::npos);

	const std::string dockerfile = ReadTextFile(result.packageRoot / "cpp.Dockerfile");
	EXPECT_NE(dockerfile.find("model_routing.json"), std::string::npos);

	const std::string dockerignore = ReadTextFile(result.packageRoot / ".dockerignore");
	EXPECT_NE(dockerignore.find("!rlbot/models"), std::string::npos);
	EXPECT_NE(dockerignore.find("!rlbot/models/**"), std::string::npos);
}
