#include <gtest/gtest.h>

#include "CustomSimEngine/FlatFieldBackend.h"
#include "TestSupport.h"

#include "ModelBenchmark/ModelBenchmarkCompatibility.h"
#include "ModelBenchmark/ModelBenchmarkEngine.h"
#include "ModelBenchmark/StartLibrary.h"
#include "TrainingSetup/SubmittalExport/SubmittalExportInternal.h"

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketSim/BallPredTracker.h>

#include <ATen/Parallel.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

using namespace RocketSim;

using ForgeTests::FlatFieldBackend;

namespace {
	const EngineId FLAT_FIELD = static_cast<EngineId>(FlatFieldBackend::ENGINE_ID);

	// In the range for added engines, and registered by nothing.
	constexpr int MISSING_ENGINE_ID = 999;

	std::unique_ptr<Arena> MakeFlatFieldArena() {
		ArenaConfig config = {};
		config.engine = FLAT_FIELD;

		return std::unique_ptr<Arena>(Arena::Create(GameMode::SOCCAR, config));
	}

	// Puts a car on the floor at (x, y), facing up the field towards the orange goal, at `speed`.
	void PlaceCar(Car* car, float x, float y, float speed) {
		CarState state;
		state.pos = Vec(x, y, RLConst::CAR_SPAWN_REST_Z);
		state.rotMat = Angle(static_cast<float>(M_PI_2)).ToRotMat();
		state.vel = Vec(0, speed, 0);
		car->SetState(state);
	}

	struct TorchThreadRestorer {
		int previous = at::get_num_threads();

		~TorchThreadRestorer() { at::set_num_threads(previous); }
	};

	struct PositionObsBuilder : RLGC::ObsBuilder {
		RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override {
			return {player.pos.x, player.pos.y, state.ball.pos.x, state.ball.pos.y, state.ball.pos.z};
		}
	};

	struct FullThrottleActionParser : RLGC::ActionParser {
		RLGC::Action ParseAction(int, const RLGC::Player&, const RLGC::GameState&) override {
			RLGC::Action action = {};
			action.throttle = 1;

			return action;
		}

		int GetActionAmount() override { return 1; }
	};
}

// The example engine reads no collision meshes, so these tests run without RocketSim's.
TEST(CustomSimEngine, IsListedAfterTheStockEngines) {
	const std::vector<EngineInfo>& engines = Engines();
	ASSERT_GE(engines.size(), 3u);
	EXPECT_EQ(engines[0].id, EngineId::V2);
	EXPECT_EQ(engines[1].id, EngineId::V3);

	const EngineInfo& info = GetEngineInfo(FLAT_FIELD);
	EXPECT_EQ(info.displayName, FlatFieldBackend::DISPLAY_NAME);
	EXPECT_TRUE(info.available);
	EXPECT_EQ(EngineFromVersion(FlatFieldBackend::ENGINE_ID), FLAT_FIELD);
	EXPECT_EQ(EngineDisplayName(FlatFieldBackend::ENGINE_ID), FlatFieldBackend::DISPLAY_NAME);
	EXPECT_TRUE(HasCollisionMeshes(FLAT_FIELD, GameMode::SOCCAR));
}

TEST(CustomSimEngine, ArenaStepsACarFromKickoff) {
	const std::unique_ptr<Arena> arena = MakeFlatFieldArena();
	Car* blue = arena->AddCar(Team::BLUE);
	arena->AddCar(Team::ORANGE);
	EXPECT_EQ(arena->GetEngine(), FLAT_FIELD);
	EXPECT_EQ(arena->_boostPads.size(), 34u);

	const int seed = 3;
	arena->ResetToRandomKickoff(seed);
	const Vec spawn = blue->GetState().pos;

	const int ticks = 120;
	blue->controls.throttle = 1;
	arena->Step(ticks);

	EXPECT_EQ(arena->tickCount, static_cast<uint64_t>(ticks));
	EXPECT_GT(blue->GetState().pos.Dist(spawn), 100.f);
	EXPECT_EQ(blue->GetState().tickCountSinceUpdate, static_cast<uint64_t>(ticks));
}

TEST(CustomSimEngine, CarTouchIsRecordedInTheArenaTicks) {
	const std::unique_ptr<Arena> arena = MakeFlatFieldArena();
	Car* car = arena->AddCar(Team::BLUE);
	const float speed = 1000;
	PlaceCar(car, 0, -400, speed);

	// An arena tick far from zero tells a touch numbered in the arena's ticks from one numbered in a count the backend keeps.
	const uint64_t startTick = 5000;
	arena->tickCount = startTick;
	car->controls.throttle = 1;

	const int ticks = 120;
	arena->Step(ticks);

	const BallHitInfo hit = car->GetState().ballHitInfo;
	ASSERT_TRUE(hit.isValid);
	EXPECT_GE(hit.tickCountWhenHit, startTick);
	EXPECT_LT(hit.tickCountWhenHit, startTick + ticks);
	EXPECT_GT(arena->ball->GetState().vel.y, 0.f);
}

TEST(CustomSimEngine, BallScoresThroughTheGoalMouthOnly) {
	struct Case {
		const char* label;
		float x;
		bool scores;
	};

	const Case cases[] = {
		{"at the goal mouth", 0, true},
		{"at the back wall", 3000, false},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		const std::unique_ptr<Arena> arena = MakeFlatFieldArena();
		BallState ball;
		ball.pos = Vec(testCase.x, 4800, 200);
		ball.vel = Vec(0, 3000, 0);
		arena->ball->SetState(ball);

		const int ticks = 60;
		arena->Step(ticks);

		EXPECT_EQ(arena->IsBallScored(), testCase.scores);
	}
}

TEST(CustomSimEngine, BumpReachesTheArenaCallback) {
	const std::unique_ptr<Arena> arena = MakeFlatFieldArena();
	Car* blue = arena->AddCar(Team::BLUE);
	Car* orange = arena->AddCar(Team::ORANGE);
	const float bumpSpeed = 1500;
	PlaceCar(blue, 3000, -400, bumpSpeed);
	PlaceCar(orange, 3000, 0, 0);

	struct Bump {
		Car* bumper;
		Car* victim;
		bool isDemo;
	};

	std::vector<Bump> bumps;
	arena->SetCarBumpCallback([&bumps](Arena*, Car* bumper, Car* victim, bool isDemo, void*) { bumps.push_back({bumper, victim, isDemo}); }
	);

	const int ticks = 60;
	arena->Step(ticks);

	ASSERT_FALSE(bumps.empty());
	EXPECT_EQ(bumps[0].bumper, blue);
	EXPECT_EQ(bumps[0].victim, orange);
	EXPECT_FALSE(bumps[0].isDemo);
	EXPECT_EQ(blue->GetState().carContact.otherCarID, orange->id);
}

TEST(CustomSimEngine, RefusesAModeItCannotRun) {
	ArenaConfig config = {};
	config.engine = FLAT_FIELD;

	EXPECT_THROW(Arena::Create(GameMode::HOOPS, config), std::invalid_argument);
}

// The path an added engine takes in training, run on the example engine and on every added engine that asked for the engine tests.
class AddedEngineTraining : public ::testing::TestWithParam<EngineId> {
protected:
	void SetUp() override {
		ROCKETFORGE_REQUIRE_ROCKETSIM();
		ROCKETFORGE_REQUIRE_ENGINE(GetParam());
	}
};

TEST_P(AddedEngineTraining, EnvSetCollectsOnIt) {
	RLGC::EnvSetConfig config = {};
	config.numArenas = 3;
	config.tickSkip = 8;
	config.actionDelay = 7;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, static_cast<uint8_t>(GameMode::SOCCAR));
	config.envCreateCfg.engine = GetParam();
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		ArenaConfig arenaConfig = {};
		arenaConfig.engine = createConfig.engine;

		RLGC::EnvCreateResult result = {};
		result.arena = Arena::Create(createConfig.mode, arenaConfig);
		result.arena->AddCar(Team::BLUE);
		result.arena->AddCar(Team::ORANGE);
		result.obsBuilder = new PositionObsBuilder();
		result.actionParser = new FullThrottleActionParser();
		result.stateSetter = new RLGC::KickoffState();

		return result;
	};

	RLGC::EnvSet envSet(config);
	const Vec firstCarStart = envSet.state.gameStates[0].players[0].pos;

	const RLGC::IList actions(envSet.state.numPlayers, 0);
	const bool async = false;
	const int steps = 12;
	for (int step = 0; step < steps; step++) {
		envSet.StepFirstHalf(async);
		envSet.StepSecondHalf(actions, async);
	}

	for (const RLGC::GameState& state : envSet.state.gameStates) {
		EXPECT_EQ(state.lastArena->GetEngine(), GetParam());
		EXPECT_EQ(state.boostPads.size(), 34u);
	}

	EXPECT_GT(envSet.state.gameStates[0].players[0].pos.Dist(firstCarStart), 100.f);
}

// The learner makes its arenas on the engine, collects on them and updates the policy.
TEST_P(AddedEngineTraining, LearnerTrainsOnIt) {
	const auto makeEnv = [](int, const RLGC::EnvCreateConfig& createConfig) {
		ArenaConfig arenaConfig = {};
		arenaConfig.engine = createConfig.engine;

		RLGC::EnvCreateResult env = {};
		env.arena = Arena::Create(createConfig.mode, arenaConfig);
		env.arena->AddCar(Team::BLUE);
		env.arena->AddCar(Team::ORANGE);
		env.obsBuilder = new PositionObsBuilder();
		env.actionParser = new RLGC::DefaultAction();
		env.stateSetter = new RLGC::KickoffState();
		env.rewards = {{new RLGC::VelocityPlayerToBallReward(), 1.f}};

		return env;
	};

	Agent agent;
	agent.sharedHead.layerSizes = agent.policy.layerSizes = agent.critic.layerSizes = {16};

	RocketForge::LearnerConfig config;
	config.engine = GetParam();
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	config.numGames = 2;
	config.networks.policy = RocketForge::ResolveModelConfig(agent, agent.policy);
	config.networks.critic = RocketForge::ResolveModelConfig(agent, agent.critic);
	config.networks.sharedHead = RocketForge::ResolveModelConfig(agent, agent.sharedHead);
	config.networks.addLayerNorm = agent.addLayerNorm;
	config.rollout.batchSize = config.rollout.timestepsPerIteration = 24;
	config.rollout.microBatchSize = 8;
	config.PPO().epochs = 1;
	config.PPO().useEntropyController.reset();
	config.PPO().useReachability.emplace();
	config.sendMetrics = config.skillTracker.enabled = false;
	config.runtime.checkpointFolder = RocketForgeTests::TestTempDir();
	config.runtime.stopAfterIterations = 2;

	int reports = 0;
	config.runtime.onIterationReport = [&reports](const RocketForge::Report&) { ++reports; };

	// The learner's constructor sets torch's thread count; these tiny batches run on one worker after it.
	const TorchThreadRestorer restoreThreads;
	RocketForge::Learner learner(makeEnv, config);
	at::set_num_threads(1);

	const torch::Tensor before = learner.TrainingAlgorithm().Networks().Policy().CopyParams().clone();
	learner.Start();

	EXPECT_EQ(reports, 2);
	EXPECT_GT(learner.TotalTimesteps(), 0u);
	EXPECT_FALSE(learner.TrainingAlgorithm().Networks().Policy().CopyParams().equal(before)) << "training left the policy as it started";
}

namespace {
	std::string AddedEngineTestName(const ::testing::TestParamInfo<EngineId>& info) {
		return info.param == FLAT_FIELD ? "FlatField" : "Engine" + std::to_string(static_cast<int>(info.param));
	}

	std::vector<EngineId> EnginesToTrainOn() {
		std::vector<EngineId> engines = {FLAT_FIELD};
#ifdef ROCKETFORGE_CONFORMANCE_ENGINE_IDS
		for (int id : {ROCKETFORGE_CONFORMANCE_ENGINE_IDS})
			engines.push_back(static_cast<EngineId>(id));
#endif

		return engines;
	}
}

INSTANTIATE_TEST_SUITE_P(Engines, AddedEngineTraining, ::testing::ValuesIn(EnginesToTrainOn()), AddedEngineTestName);

TEST(CustomSimEngine, BallPredictionRunsOnIt) {
	const std::unique_ptr<Arena> arena = MakeFlatFieldArena();
	BallState ball;
	ball.pos = Vec(0, 0, 1000);
	arena->ball->SetState(ball);

	const size_t numPredTicks = 60;
	const BallPredTracker tracker(arena.get(), numPredTicks);

	ASSERT_EQ(tracker.predData.size(), numPredTicks);
	EXPECT_EQ(tracker.ballPredArena->GetEngine(), FLAT_FIELD);
	EXPECT_LT(tracker.predData.back().pos.z, ball.pos.z - 50);
	EXPECT_NEAR(arena->ball->GetState().pos.z, ball.pos.z, 1e-3f) << "predicting moved the arena's own ball";
}

TEST(CustomSimEngine, AgentTrainsOnItByItsId) {
	Agent agent;
	agent.trainingEngineVersion = FlatFieldBackend::ENGINE_ID;
	EXPECT_EQ(agent.GetBallPredictionEngineVersion(), FlatFieldBackend::ENGINE_ID);

	const RocketForge::AgentSetupSnapshot setup = RocketForge::CaptureAgentSetupSnapshot(agent);
	EXPECT_EQ(RocketForge::RequiredEngines(setup), std::vector<EngineId>{FLAT_FIELD});

	agent.ballPredictionEngineVersion = 2;
	const RocketForge::AgentSetupSnapshot mixed = RocketForge::CaptureAgentSetupSnapshot(agent);
	EXPECT_EQ(RocketForge::RequiredEngines(mixed), (std::vector<EngineId>{FLAT_FIELD, EngineId::V2}));
}

TEST(CustomSimEngine, AnEngineThisProgramLacksFailsAsUnavailableWithTheFix) {
	Agent agent;
	agent.trainingEngineVersion = MISSING_ENGINE_ID;
	const RocketForge::AgentSetupSnapshot setup = RocketForge::CaptureAgentSetupSnapshot(agent);

	try {
		RocketForge::RequiredEngines(setup);
		FAIL() << "an engine nothing registered was accepted";
	} catch (const EngineUnavailableError& error) {
		const std::string reason = error.what();
		EXPECT_NE(reason.find(std::to_string(MISSING_ENGINE_ID)), std::string::npos) << reason;
		EXPECT_NE(reason.find("Sims/"), std::string::npos) << reason;
		EXPECT_NE(reason.find("RocketSim v2"), std::string::npos) << reason;
	}

	EXPECT_EQ(EngineDisplayName(MISSING_ENGINE_ID), "simulation engine " + std::to_string(MISSING_ENGINE_ID));
}

TEST(CustomSimEngine, GoalReplayIsRefusedBecauseItDoesNotDeclareExactRestores) {
	RocketForge::LearnerConfig config;
	config.engine = FLAT_FIELD;
	EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config), nullptr);

	config.rollout.useGoalReplay = true;
	const char* error = RocketForge::StageAlgorithmValidationError(config);
	ASSERT_NE(error, nullptr);
	EXPECT_NE(std::string(error).find("snapshot and restore an arena exactly"), std::string::npos) << error;
}

TEST(CustomSimEngine, BenchmarkResultsRecordItAsItsOwnPhysics) {
	EXPECT_EQ(RocketForgeTraining::ModelBenchmarkEngineFamily(FLAT_FIELD), "Flat-field-(test-engine)");
	EXPECT_STREQ(RocketForgeTraining::ModelBenchmarkEngineCarOrder(FLAT_FIELD), "engine-defined");
	EXPECT_EQ(RocketForgeTraining::CurrentModelBenchmarkCompatibilityVersion(FlatFieldBackend::ENGINE_ID), 1);

	RocketForgeTraining::StartLibrary library;
	library.engineVersion = static_cast<int>(EngineId::V2);

	try {
		RocketForgeTraining::RequireStartLibraryFits(library, FLAT_FIELD, library.teamSize);
		FAIL() << "a v2 start library started games on another engine";
	} catch (const std::runtime_error& error) {
		const std::string message = error.what();
		EXPECT_NE(message.find("RocketSim v2"), std::string::npos) << message;
		EXPECT_NE(message.find(FlatFieldBackend::DISPLAY_NAME), std::string::npos) << message;
	}
}

TEST(CustomSimEngine, SourcePackageRefusesIt) {
	Agent agent;
	agent.trainingEngineVersion = FlatFieldBackend::ENGINE_ID;

	try {
		RocketForgeTraining::RequirePackagedEngines(agent);
		FAIL() << "an added engine was packaged";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find(FlatFieldBackend::DISPLAY_NAME), std::string::npos) << error.what();
	}
}
