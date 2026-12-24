#include "TestSupport.h"
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeLearner/AddOns/Reachability/Reachability.h>
#include <RocketForgeLearner/AddOns/Reachability/ReachGoals.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Algorithms/PPG/PPGLearner.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/_foreach_norm.h>

using namespace RocketForge;
using torch::Tensor;

TEST(ReachGoals, UsesCarBasisAndAttackingTeamFrame) {
	RLGC::GameState state{};
	RLGC::Player player{};

	player.team = RocketSim::Team::ORANGE;
	player.pos = {10, 20, 30};
	player.vel = {100, 200, 300};
	player.rotMat.forward = {0, 1, 0};
	player.rotMat.right = {-1, 0, 0};
	player.rotMat.up = {0, 0, 1};

	state.ball.pos = {240, 480, 720};
	state.ball.vel = {330, 660, 990};

	const AchievedGoals goals = AchievedGoals::FromPlayer(player, state, true);
	const ReachGoal local = {.2f, -.1f, .3f, .2f, -.1f, .3f};
	ASSERT_EQ(goals.carBall, local);
	ASSERT_NEAR(goals.ball[0], -240.f / 4096, 1e-7);
	ASSERT_NEAR(goals.ball[1], -480.f / 6000, 1e-7);
	ASSERT_NEAR(goals.ball[2], 720.f / 2044, 1e-7);
	ASSERT_NEAR(goals.carState[4], -200.f / 6000, 1e-7);

	player.team = RocketSim::Team::BLUE;
	const AchievedGoals blue = AchievedGoals::FromPlayer(player, state, true);
	ASSERT_EQ(goals.carBall, blue.carBall);
	ASSERT_EQ(goals.ball[0], -blue.ball[0]);
	ASSERT_EQ(goals.carState[5], blue.carState[5]);
}

TEST(ReachGoals, DrawsStrictlyFutureRowsAndIncludesFinalBallMovement) {
	std::mt19937_64 random(92);

	for (const int tickSkip : {4, 8}) {
		for (const int count : {1, 119}) {
			std::vector<AchievedGoals> achieved(count + 1);

			for (int i = 0; i <= count; ++i) {
				achieved[i].carBall[0] = achieved[i].ball[1] = achieved[i].carState[2] = static_cast<float>(i);
			}

			for (bool moving : {false, true}) {
				achieved.back().ball[3] = moving ? 300.f / 6000 : 0.f;
				std::vector<float> goals(count * 18);
				std::vector<uint8_t> moved(count);
				WriteReachTargets(achieved, tickSkip, true, random, goals, moved);
				ASSERT_EQ(goals.size(), 18 * count);
				ASSERT_EQ(moved, std::vector<uint8_t>(count, moving));

				for (int i = 0; i < count; ++i) {
					const float* row = goals.data() + i * 18;
					ASSERT_GT(row[0], i);
					ASSERT_LE(row[0], std::min(count, i + ReachWindow(10, tickSkip)));
					ASSERT_GT(row[7], i);
					ASSERT_LE(row[7], std::min(count, i + ReachWindow(45, tickSkip)));
					ASSERT_GT(row[14], i);
					ASSERT_LE(row[14], std::min(count, i + 45));
				}
			}
		}
	}
}

namespace {
	/** A small PPO config with reachability on, adding the car-state head when carStateHead is set. */
	RocketForge::LearnerConfig HeadConfig(bool carStateHead) {
		RocketForge::LearnerConfig cfg;
		cfg.PPO().useEntropyController.reset();
		cfg.PPO().useGoalCritic.reset();
		cfg.critic.useHlGauss.reset();
		cfg.training.policy.optimizer = ModelOptimType::ADAM;
		cfg.PPO().useSelfImitation.reset();

		cfg.networks.sharedHead.layerSizes = {16};
		cfg.networks.sharedHead.addOutputLayer = false;
		cfg.networks.policy.layerSizes = cfg.networks.critic.layerSizes = {12};

		cfg.PPO().useReachability.emplace();
		cfg.PPO().useReachability->carStateHead = carStateHead;

		return cfg;
	}
}

TEST(Reachability, CarStateLossDoesNotChangeSharedOrCoreGradients) {
	torch::manual_seed(29);
	auto twoConfig = HeadConfig(false);
	PPOLearner two(7, 3, twoConfig, torch::kCPU);
	auto threeConfig = HeadConfig(true);
	PPOLearner three(7, 3, threeConfig, torch::kCPU);
	for (Model* model : two.Models())
		three.FindModel(model->modelName)->CopyWeightsFrom(*model);

	ExperienceTensors batch;
	batch.states = torch::randn({13, 7});
	batch.actions = torch::arange(13, torch::kLong) % 3;
	batch.reachGoals = torch::randn({13, 3, 6});
	batch.reachBallMoved = torch::ones({13}, torch::kUInt8);

	for (PPOLearner* learner : {&two, &three}) {
		learner->reach->SampleBatch(13, 13, torch::kCPU);
		learner->reach->StageChunk(0);
		learner->reach->Loss(learner->Networks().SharedHead(), batch, 0).backward();
	}

	for (const char* name : {"shared_head", "reach_phi", "reach_psi_car", "reach_psi_ball"}) {
		SCOPED_TRACE(name);
		auto left = two.FindModel(name)->parameters();
		auto right = three.FindModel(name)->parameters();

		for (size_t i = 0; i < left.size(); ++i) {
			ASSERT_TRUE(left[i].grad().defined());
			ASSERT_TRUE(torch::equal(left[i].grad(), right[i].grad()));
		}
	}

	ASSERT_GT(three.FindModel(RocketForge::REACH_PSI_CARSTATE_MODEL_NAME)->parameters().front().grad().norm().item<float>(), 0);
	ASSERT_EQ(three.ClonePolicy().Models().size(), 2u);
}

TEST(ReachGoals, NonFiniteFinalStateKeepsRowsAlignedAndOutOfTheLoss) {
	std::vector<AchievedGoals> segment(5);
	segment.back().ball[2] = std::numeric_limits<float>::quiet_NaN();

	std::mt19937_64 random(8);
	std::vector<float> goals((segment.size() - 1) * 12, 1.f);
	std::vector<uint8_t> moved(segment.size() - 1);

	WriteReachTargets(segment, 8, false, random, goals, moved);
	ASSERT_EQ(goals, std::vector<float>(48, 0.f));
	ASSERT_EQ(moved, std::vector<uint8_t>(4, INVALID_REACH_SEGMENT));

	auto learnerConfig = HeadConfig(false);
	PPOLearner learner(7, 3, learnerConfig, torch::kCPU);
	ExperienceTensors batch;
	batch.states = torch::zeros({4, 7});
	batch.actions = torch::zeros({4}, torch::kLong);
	batch.reachGoals = torch::zeros({4, 2, 6});
	batch.reachBallMoved = torch::full({4}, INVALID_REACH_SEGMENT, torch::kUInt8);
	batch.reachValid = batch.reachBallMoved.ne(INVALID_REACH_SEGMENT);

	learner.reach->SampleBatch(4, 4, torch::kCPU);
	learner.reach->StageChunk(0);
	EXPECT_EQ(learner.reach->Loss(learner.Networks().SharedHead(), batch, 0).item<float>(), 0.f);

	Report report;
	learner.reach->FinishUpdate(report);
	EXPECT_FALSE(report.Has("Reach/Aux Loss"));
}

TEST(Reachability, ParameterRolesFollowSharedFeaturesAndRawGoalInputs) {
	using namespace RocketForge;

	for (bool shared : {false, true}) {
		auto config = HeadConfig(true);
		if (!shared)
			config.networks.sharedHead.layerSizes.clear();

		PPOLearner learner(7, 3, config, torch::kCPU);
		EXPECT_EQ(
			learner.FindModel(RocketForge::REACH_PHI_MODEL_NAME)->Parameters().front().role,
			shared ? ParameterRole::Hidden : ParameterRole::Input
		);

		for (const char* name : {REACH_PSI_CAR_MODEL_NAME, REACH_PSI_BALL_MODEL_NAME, REACH_PSI_CARSTATE_MODEL_NAME})
			EXPECT_EQ(learner.FindModel(name)->Parameters().front().role, ParameterRole::Input);
	}
}

TEST(Reachability, FixedQueriesUseOnlyValidActionsAcrossChunks) {
	auto cfg = HeadConfig(false);
	cfg.networks.sharedHead.layerSizes.clear();
	PPOLearner learner(7, 3, cfg, torch::kCPU);

	const Tensor states = torch::randn({1027, 7});
	const Tensor actions = torch::arange(states.size(0), torch::kLong) % 3;
	const Tensor masks = torch::one_hot(actions, 3).to(torch::kUInt8);

	auto& reach = *learner.reach;
	const Tensor scores = reach.FixedScores(nullptr, states, masks, true, 42);
	const Tensor contact = reach.EncodeGoals(*learner.FindModel(RocketForge::REACH_PSI_CAR_MODEL_NAME), torch::zeros({1, 6}));

	const Tensor expected = (reach.EncodeActions(states, actions) * contact).sum(1) / 0.02f;
	ASSERT_LT((expected - scores.select(1, 0)).abs().max().item<float>(), 2e-5f);

	ASSERT_FALSE(scores.requires_grad());
	ASSERT_EQ(scores.size(1), 2);
	ASSERT_THROW(reach.FixedScores(nullptr, states.slice(0, 0, 1), torch::zeros({1, 3}), false, 42), c10::Error);
}

TEST(Reachability, FixedQueriesTargetHoopsGoalInHoopsMode) {
	torch::manual_seed(17);
	auto cfg = HeadConfig(false);
	cfg.networks.sharedHead.layerSizes.clear();
	cfg.gameMode = static_cast<uint8_t>(RocketSim::GameMode::HOOPS);
	PPOLearner learner(7, 3, cfg, torch::kCPU);

	const Tensor states = torch::randn({8, 7});
	const Tensor actions = torch::arange(states.size(0), torch::kLong) % 3;
	const Tensor masks = torch::one_hot(actions, 3).to(torch::kUInt8);

	auto& reach = *learner.reach;
	const Tensor scores = reach.FixedScores(nullptr, states, masks, true, 42);
	const Tensor hoopsGoal =
		torch::tensor(
			{0.f, RLGC::CommonValues::GOAL_Y_OFFSET_HOOPS / 6000.f, RLGC::CommonValues::GOAL_HEIGHT_HOOPS / 2044.f, 0.f, 0.15f, -0.2f},
			torch::kFloat
		)
			.reshape({1, 6});
	const Tensor embeddedGoal = reach.EncodeGoals(*learner.FindModel(RocketForge::REACH_PSI_BALL_MODEL_NAME), hoopsGoal);
	const Tensor expected = (reach.EncodeActions(states, actions) * embeddedGoal).sum(1) / 0.02f;

	ASSERT_LT((expected - scores.select(1, 1)).abs().max().item<float>(), 2e-5f);
}

TEST(Reachability, FixedQueriesDrawEachChunkFromOneSeededGenerator) {
	std::vector<torch::Device> devices = {torch::kCPU};
	if (torch::cuda::is_available())
		devices.emplace_back(torch::kCUDA);

	for (const torch::Device& device : devices) {
		SCOPED_TRACE(device.str());
		auto cfg = HeadConfig(false);
		cfg.networks.sharedHead.layerSizes.clear();
		PPOLearner learner(7, 3, cfg, device);

		// Rows past one chunk, some with several valid actions, and a row subset in shuffled order.
		auto data = at::detail::createCPUGenerator(5);
		const int64_t total = 2100;
		const Tensor states = torch::randn({total, 7}, data).to(device);
		Tensor masks = torch::rand({total, 3}, data).lt(0.6).to(torch::kUInt8);
		masks.select(1, 0).fill_(1);
		masks = masks.to(device);
		const Tensor rows = torch::randperm(total, data, torch::kLong).slice(0, 0, total - 50).to(device);

		const uint64_t seed = 42;
		const bool scoring = false;
		auto& reach = *learner.reach;
		const Tensor scores = reach.FixedScores(nullptr, states, masks, scoring, seed, rows);

		// The reference draws and scores each 1024-row chunk in turn, as the sampler always has.
		const Tensor contact = reach.EncodeGoals(*learner.FindModel(REACH_PSI_CAR_MODEL_NAME), torch::zeros({1, 6}, device));
		auto generator = at::detail::createCPUGenerator(seed);
		const int64_t chunk = 1024, samples = 16;
		const bool withReplacement = true;
		std::vector<Tensor> expected;

		for (int64_t begin = 0; begin < rows.numel(); begin += chunk) {
			const Tensor indices = rows.slice(0, begin, std::min(begin + chunk, rows.numel()));
			const Tensor weights = masks.index_select(0, indices).to(torch::kCPU, torch::kFloat);
			const Tensor actions = torch::multinomial(weights, samples, withReplacement, generator).reshape({-1}).to(device);
			const Tensor sa = reach.EncodeActions(states.index_select(0, indices).repeat_interleave(samples, 0), actions);
			expected.push_back((sa * contact).sum(1).view({-1, samples}).mean(1) / 0.02f);
		}

		ASSERT_EQ(scores.size(0), rows.numel());
		ASSERT_LT((torch::cat(expected).cpu() - scores.select(1, 0)).abs().max().item<float>(), 2e-5f);

		// Queries drawn together on separate threads score exactly as each does alone.
		const Reachability::FixedQuery queries[] = {{rows, scoring, seed}, {Tensor(), !scoring, seed + 1}};
		const std::vector<Tensor> together = reach.FixedScores(nullptr, states, masks, queries);
		ASSERT_TRUE(torch::equal(together[0], scores));
		ASSERT_TRUE(torch::equal(together[1], reach.FixedScores(nullptr, states, masks, !scoring, seed + 1)));
	}
}

TEST(Reachability, BinaryAndWeightedMasksMatchMultinomialAcrossChunkBoundaries) {
	auto cfg = HeadConfig(false);
	cfg.networks.sharedHead.layerSizes.clear();
	constexpr int actions = 75, rows = 1025;
	PPOLearner learner(7, actions, cfg, torch::kCPU);
	auto& reach = *learner.reach;
	const Tensor states = torch::randn({rows, 7});
	Tensor masks = torch::ones({rows, actions}, torch::kUInt8);
	masks.select(1, 0).zero_();
	masks.select(1, actions - 1).zero_();

	// With 73 legal actions, draw 4 of row 699 falls between an exact CDF boundary and its FP32 rounding.
	constexpr uint64_t seed = 32;

	for (uint8_t middleWeight : {1, 3}) {
		SCOPED_TRACE(static_cast<int>(middleWeight));
		masks.select(1, actions / 2).fill_(middleWeight);
		const auto scores = reach.FixedScores(nullptr, states, masks, true, seed);
		const auto expected = reach.FixedScores(nullptr, states, masks.to(torch::kFloat), true, seed);
		ASSERT_TRUE(torch::equal(scores, expected));
	}

	masks.select(1, actions / 2).fill_(1);
	masks[rows - 1].zero_();
	ASSERT_THROW(reach.FixedScores(nullptr, states, masks, true, seed), c10::Error);
}

TEST(Reachability, SkipsBallOnlyWhenItsEligibleSubsetIsDegenerate) {
	auto learnerConfig = HeadConfig(false);
	PPOLearner learner(7, 3, learnerConfig, torch::kCPU);

	ExperienceTensors batch;
	batch.states = torch::randn({8, 7});
	batch.actions = torch::zeros({8}, torch::kLong);
	batch.reachGoals = torch::randn({8, 2, 6});
	batch.reachBallMoved = torch::zeros({8}, torch::kUInt8);
	batch.reachBallMoved[0] = 1;

	auto& reach = *learner.reach;

	// A single row is too few to contrast, so the chunk adds nothing.
	reach.SampleBatch(1, 1, torch::kCPU);
	reach.StageChunk(0);
	EXPECT_EQ(reach.Loss(learner.Networks().SharedHead(), batch, 0).item<float>(), 0.f);

	// The ball head stays in the graph with a zero gradient, so a recorded loss keeps one shape.
	reach.SampleBatch(8, 8, torch::kCPU);
	reach.StageChunk(0);
	reach.Loss(learner.Networks().SharedHead(), batch, 0).backward();
	const Tensor ballGradient = learner.FindModel(RocketForge::REACH_PSI_BALL_MODEL_NAME)->parameters().front().grad();
	ASSERT_TRUE(ballGradient.defined());
	EXPECT_EQ(ballGradient.abs().sum().item<float>(), 0.f);
	EXPECT_GT(learner.FindModel(RocketForge::REACH_PSI_CAR_MODEL_NAME)->parameters().front().grad().abs().sum().item<float>(), 0.f);

	Report report;
	reach.FinishUpdate(report);
	ASSERT_EQ(report["Reach/Moving Ball Rows"], 1);
	ASSERT_FALSE(report.Has("Reach/Ball Accuracy"));
}

TEST(ReachGate, AppliesFlooredProgressOnlyInsideEachPlayerSegment) {
	constexpr int rows = 1307;
	const Tensor own = torch::zeros({rows, 2});
	const Tensor opponent = torch::zeros({rows, 1});

	std::vector<ReachTouch> touches(rows, {false, false, true});
	std::vector<int8_t> terminals(rows, 0);
	terminals[15] = 1;
	terminals.back() = 2;

	touches[14].opponent = true;
	touches[15].self = true;
	touches[16].self = true;
	touches[25] = {true, true, true};
	touches.back().hasOpponent = false;
	ReachGateState state;
	Report report;

	auto cold = ReachMultipliers(own, opponent, touches, terminals, 8, state, report);
	ASSERT_TRUE(torch::equal(cold, torch::ones_like(cold)));
	ASSERT_EQ(report["Reach/Touch Labels"], 7);
	ASSERT_NEAR(report["Reach/Touch Pred Agreement"], 6.0 / 7, 1e-6);

	state.accuracyEMA = state.agreementEMA = 1.f;
	auto warm = ReachMultipliers(own, opponent, touches, terminals, 8, state, report);
	ASSERT_EQ(report["Reach/Beta"], 1);
	ASSERT_NEAR(warm[16].item<float>(), 0.6f, 1e-6);
	ASSERT_NEAR(warm[1024].item<float>(), 0.6f, 1e-6);
	ASSERT_EQ(warm[-1].item<float>(), 1.f);

	// Rising contact and net scores yield full credit. Falling scores reduce it toward the floor.
	own.slice(0, 24, 28).fill_(20.f);
	auto changing = ReachMultipliers(own, opponent, touches, terminals, 8, state, report);
	ASSERT_NEAR(changing[27].item<float>(), 1.f, 1e-6);
	ASSERT_NEAR(changing[35].item<float>(), 0.2f, 1e-6);
}

TEST(ReachGate, RejectsDeviceScoresBeforeReadingTheirStorage) {
	ROCKETFORGE_REQUIRE_CUDA();
	const std::array<ReachTouch, 1> touches{};
	const std::array<int8_t, 1> terminals{1};
	ReachGateState state;
	Report report;

	const Tensor own = torch::zeros({1, 2});
	const Tensor opponent = torch::zeros({1, 1});
	EXPECT_THROW(ReachMultipliers(own.cuda(), opponent, touches, terminals, 8, state, report), c10::Error);
	EXPECT_THROW(ReachMultipliers(own, opponent.cuda(), touches, terminals, 8, state, report), c10::Error);
}

TEST(ReachGate, DecomposedHeadsUseTheSignOfTheWeightedComponent) {
	const auto raw = torch::tensor({{2.f, -4.f, -6.f, 5.f, 9.f}, {-3.f, 5.f, 1.f, 2.f, 8.f}});
	const auto weights = torch::tensor({{2.f, 1.f, -1.f, 2.f, 0.f}, {2.f, 1.f, -1.f, 2.f, 0.f}});
	const auto selected = torch::tensor({{1, 1, 1, 0, 1}, {1, 1, 1, 0, 1}});
	const auto factors = torch::tensor({0.25f, 0.5f});

	const auto effective = GateHeadRewards(raw, weights, selected, factors);
	const auto expected = torch::tensor({{0.5f, -4.f, -1.5f, 5.f, 9.f}, {-3.f, 2.5f, 1.f, 2.f, 8.f}});

	ASSERT_TRUE(torch::equal(effective, expected));
	const auto scalar = (raw * weights).sum(1) + (factors - 1) * torch::tensor({10.f, 5.f});
	ASSERT_TRUE(torch::equal((effective * weights).sum(1), scalar));
	ASSERT_TRUE(torch::equal(GateHeadRewards(raw, weights, selected, torch::ones_like(factors)), raw));
}

TEST(Reachability, RejectsInvalidSettings) {
	auto cfg = HeadConfig(false);
	cfg.PPO().useReachability->lossWeight = 0;
	EXPECT_THROW(PPOLearner(7, 3, cfg, torch::kCPU), c10::Error);
}

TEST(Reachability, EntityRolloutKeepsFocusRowsAndExportsOnlyTheActingNetworks) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct FocusKickoff : RLGC::KickoffState {
		bool UsesFocusCar() const override { return true; }
	};

	auto make = [](int arena, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
		env.stateSetter = arena == 1 ? new FocusKickoff : new RLGC::KickoffState;

		// Solo, uneven, and full arenas share the padded observations. Only the first blue car trains in the uneven arena.
		for (int i = 0; i <= arena; ++i) {
			auto* blue = env.arena->AddCar(RocketSim::Team::BLUE);
			if (arena == 1 && i == 0)
				env.stateSetter->trainingFocusCarId = blue->id;
			if (arena == 2 || (arena == 1 && i == 0))
				env.arena->AddCar(RocketSim::Team::ORANGE);
		}

		env.obsBuilder = new RocketForge::EntityObs(3);
		env.actionParser = new RLGC::DefaultAction;
		env.rewards = {{new RLGC::VelocityPlayerToBallReward, 1.f}};
		env.rewards.front().reachGated = true;
		return env;
	};

	Agent agent;
	{
		using namespace RocketForge::Entity;
		agent.ConfigureEntityEncoder({.width = 32, .layers = {CrossAttention{Tokens::Self, Tokens::Field, 2}}}, {24});
	}
	auto cfg = HeadConfig(true);
	cfg.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	cfg.numGames = 3;
	cfg.tickSkip = 4;
	cfg.actionDelay = 0;
	cfg.obsStandardization.enabled = true;
	cfg.sendMetrics = cfg.skillTracker.enabled = false;

	cfg.networks.sharedHead = RocketForge::ResolveModelConfig(agent, agent.sharedHead);
	cfg.networks.policy = RocketForge::ResolveModelConfig(agent, agent.policy);
	cfg.networks.critic = RocketForge::ResolveModelConfig(agent, agent.critic);
	cfg.networks.policy.layerSizes = cfg.networks.critic.layerSizes = {16};
	cfg.PPO().useGoalCritic.emplace();
	cfg.PPO().useSelfImitation.emplace();
	cfg.critic.networkCount = 2;
	cfg.PPO().useReachability->gateEnabled = true;

	cfg.policyUpdate.useFisherPenalty->coefficient = 0.05f;
	cfg.policyUpdate.useFisherPenalty->rowsPerBatch = 4;
	cfg.PPO().epochs = 1;
	cfg.rollout.batchSize = cfg.rollout.timestepsPerIteration = 32;
	cfg.rollout.microBatchSize = 8;

	cfg.runtime.checkpointFolder = RocketForgeTests::TestTempDir("reach-export");
	cfg.runtime.stopAfterIterations = 2;

	int reports = 0;
	cfg.runtime.onIterationReport = [&](const Report& report) {
		EXPECT_EQ(report["Reach/Scored Rows"], 32);
		EXPECT_EQ(report["Reach/Training Rows"], 32);
		EXPECT_EQ(report["Debug/Fisher Rows"], 4);
		EXPECT_GT(report["Optimizer/Fisher Penalty"], 0);
		EXPECT_EQ(report["Reach/Beta"], 0);
		EXPECT_TRUE(std::isfinite(report["Reach/Aux Loss"]));
		++reports;
	};
	Learner learner(make, cfg);
	learner.Start();

	ASSERT_EQ(reports, 2);
	learner.Save();
	const auto path = cfg.runtime.checkpointFolder / std::to_string(learner.TotalTimesteps());

	auto& live = learner.TrainingAlgorithm().Networks();
	const auto obs = DIMLIST2_TO_TENSOR(learner.Envs().state.obs);
	const auto masks = DIMLIST2_TO_TENSOR(learner.Envs().state.actionMasks);
	auto expected = ModelManager::InferPolicyProbsFromModels(live, obs, masks, 1.f, false);

	std::unique_ptr<RocketForge::NetworkSet> exported;
	agent.policy = cfg.networks.policy;
	exported = agent.MakeInferenceNetworks(learner.ObsSize(), learner.NumActions(), torch::kCPU);
	exported->Load(path);
	ASSERT_EQ(exported->Models().size(), 2u);
	EXPECT_TRUE(torch::equal(expected, ModelManager::InferPolicyProbsFromModels(*exported, obs, masks, 1.f, false)));
}

TEST(Reachability, AddsTheDetachedHeadAndKeepsAuxiliaryWeightsOutsideSupervisedTransfer) {
	const auto coreFolder = RocketForgeTests::TestTempDir("reach-core");
	const auto transferFolder = RocketForgeTests::TestTempDir("reach-transfer");

	auto coreConfig = HeadConfig(false);
	PPOLearner core(7, 3, coreConfig, torch::kCPU);
	core.SaveTo(coreFolder);
	auto studentConfig = HeadConfig(true);
	PPOLearner student(7, 3, studentConfig, torch::kCPU);
	student.LoadFrom(coreFolder);

	for (Model* head : core.reach->Models())
		ASSERT_TRUE(torch::equal(head->CopyParams(), student.FindModel(head->modelName)->CopyParams()));
	ASSERT_TRUE(student.reach->state.carStateHead);

	const Tensor previous = student.FindModel(RocketForge::REACH_PHI_MODEL_NAME)->CopyParams().clone();
	auto teacherConfig = HeadConfig(false);
	PPOLearner teacher(7, 3, teacherConfig, torch::kCPU);
	auto& policy = teacher.Networks();
	const Tensor obs = torch::randn({16, 7}), masks = torch::ones({16, 3}, torch::kBool);
	Report report;
	TransferLearnConfig cfg;
	student.TransferLearn(policy, obs, obs, masks, masks, {}, report, cfg);

	ASSERT_TRUE(torch::equal(previous, student.FindModel(RocketForge::REACH_PHI_MODEL_NAME)->CopyParams()));
	student.SaveTo(transferFolder);
	ASSERT_FALSE(std::filesystem::exists(transferFolder / "REACH_PHI_OPTIM.lt"));

	auto resumedConfig = HeadConfig(true);
	PPOLearner resumed(7, 3, resumedConfig, torch::kCPU);
	resumed.LoadFrom(transferFolder);
	resumed.BeginTransfer(cfg.lr, transferFolder);
	resumed.EndTransfer();

	for (Model* head : resumed.reach->Models()) {
		ASSERT_TRUE(resumed.Training().GroupFor(*head).HasOptimizer());
		ASSERT_TRUE(torch::equal(head->CopyParams(), student.FindModel(head->modelName)->CopyParams()));
	}
}

TEST(Reachability, LoadsLegacyAndResumesTheNextOptimizerUpdate) {
	torch::manual_seed(12);
	auto cfg = HeadConfig(true);

	// The enclosing Learner, not this checkpoint, saves the adaptive Fisher controller, so a fixed one keeps the resume exact.
	cfg.policyUpdate.useFisherPenalty->control = FisherControlMode::Fixed;
	cfg.rollout.batchSize = cfg.rollout.microBatchSize = 40;
	cfg.PPO().epochs = 1;

	auto legacyCfg = cfg;
	legacyCfg.PPO().useReachability.reset();
	const auto legacyDir = RocketForgeTests::TestTempDir("reach-legacy");
	const auto trainedDir = RocketForgeTests::TestTempDir("reach-trained");

	PPOLearner legacy(7, 3, legacyCfg, torch::kCPU);
	legacy.SaveTo(legacyDir);

	PPOLearner original(7, 3, cfg, torch::kCPU);
	original.LoadFrom(legacyDir);
	original.BeginTransfer(1e-4f);
	original.SaveTo(trainedDir);
	ASSERT_TRUE(std::filesystem::is_regular_file(trainedDir / "TRANSFER_ADAM.lt"));

	original.EndTransfer();
	ASSERT_TRUE(torch::equal(original.Networks().Policy().CopyParams(), legacy.Networks().Policy().CopyParams()));

	ExperienceBuffer experience(17, torch::kCPU);
	auto& b = experience.data;

	b.states = torch::randn({40, 7});
	b.actionMasks = torch::ones({40, 3}, torch::kUInt8);
	b.actions = torch::arange(40, torch::kLong) % 3;
	b.logProbs = torch::full({40}, -std::log(3.f));

	b.advantages = torch::randn({40});
	b.targetValues = torch::randn({40});
	b.goalTargets = torch::linspace(-1, 1, 40);
	b.reachBallMoved = torch::ones({40}, torch::kUInt8);
	b.reachGoals = torch::randn({40, 3, 6});
	Report report;

	original.Learn(experience, report, false);
	ASSERT_TRUE(report.Has("Reach/Ball Accuracy"));

	original.SaveTo(trainedDir);
	ASSERT_FALSE(std::filesystem::exists(trainedDir / "TRANSFER_ADAM.lt"));

	PPOLearner resumed(7, 3, cfg, torch::kCPU);
	resumed.LoadFrom(trainedDir);

	auto sameBatch = experience;

	// Fisher samples actions from the global Torch generator independently of the reachability sampler.
	torch::manual_seed(91);
	original.Learn(experience, report, false);
	torch::manual_seed(91);
	resumed.Learn(sameBatch, report, false);
	for (Model* model : original.Models())
		ASSERT_TRUE(torch::equal(model->CopyParams(), resumed.FindModel(model->modelName)->CopyParams())) << model->modelName;

	const auto ballOptimizer = trainedDir / "REACH_PSI_BALL_OPTIM.lt";
	std::filesystem::copy_file(trainedDir / Reachability::STATE_FILE, ballOptimizer, std::filesystem::copy_options::overwrite_existing);
	ASSERT_THROW(resumed.LoadFrom(trainedDir), c10::Error);

	original.SaveTo(trainedDir);
	std::filesystem::rename(trainedDir / "REACH_PSI_BALL.lt", trainedDir / "held.lt");
	ASSERT_THROW(resumed.LoadFrom(trainedDir), c10::Error);

	legacy.SaveTo(trainedDir);
	resumed.LoadFrom(trainedDir);

	ASSERT_EQ(resumed.reach->state.batches, 0u);
	ASSERT_TRUE(torch::equal(resumed.Networks().Policy().CopyParams(), legacy.Networks().Policy().CopyParams()));
}

namespace {
	/** Reachability coupled into three-layer networks, warming up for 100 timesteps and ramping over 50. */
	RocketForge::LearnerConfig CoupledConfig(bool goalCritic) {
		auto cfg = HeadConfig(false);
		cfg.networks.sharedHead.layerSizes.clear();
		cfg.networks.policy.layerSizes = cfg.networks.critic.layerSizes = {12, 10, 8};
		cfg.PPO().useReachability->encoderCoupling = RocketForge::ReachEncoderCoupling{100, 50};

		if (goalCritic)
			cfg.PPO().useGoalCritic.emplace();

		return cfg;
	}

	ExperienceTensors ReachBatch(int64_t rows) {
		ExperienceTensors batch;
		batch.states = torch::randn({rows, 7});
		batch.actions = torch::arange(rows, torch::kLong) % 3;
		batch.reachGoals = torch::randn({rows, 2, 6});
		batch.reachBallMoved = torch::ones({rows}, torch::kUInt8);
		batch.validRows = batch.chunkRows = rows;
		return batch;
	}

	/**
	 * The loss of one chunk holding the whole batch, from the first sampled batch,
	 * at the coupling the learner's trained timesteps give, with fresh gradients.
	 */
	Tensor CoupledLoss(PPOLearner& learner, const ExperienceTensors& batch, uint64_t trainedTimesteps) {
		for (Model* model : learner.Models())
			model->zero_grad();

		// Every call draws the same negatives, so losses at different couplings compare exactly.
		learner.reach->state.batches = 0;
		learner.reach->state.trainedTimesteps = trainedTimesteps;
		learner.reach->SampleBatch(batch.validRows, batch.chunkRows, torch::kCPU);
		learner.reach->StageChunk(0);
		const Tensor loss = learner.reach->Loss(nullptr, batch, 0);
		loss.backward();
		return loss.detach();
	}

	/** Every gradient of the model's parameters, an undefined one as zeros. */
	std::vector<Tensor> Gradients(const Model& model) {
		std::vector<Tensor> gradients;
		for (const Tensor& parameter : model.parameters())
			gradients.push_back(parameter.grad().defined() ? parameter.grad().clone() : torch::zeros_like(parameter));
		return gradients;
	}

	bool AllZero(const std::vector<Tensor>& gradients) {
		return std::all_of(gradients.begin(), gradients.end(), [](const Tensor& gradient) {
			return gradient.abs().max().item<float>() == 0;
		});
	}

	/** The coupled trunk of a three-layer network holds its first two hidden layers, so its head is the third and the output. */
	std::vector<Tensor> HeadGradients(const Model& model) {
		const int headDepth = model.DenseLayerCount() - 2;
		std::vector<Tensor> gradients;
		for (const Tensor& parameter : model.HeadParameters(headDepth))
			gradients.push_back(parameter.grad().defined() ? parameter.grad().clone() : torch::zeros_like(parameter));
		return gradients;
	}
}

TEST(Reachability, CouplingWarmsUpThenRampsLinearly) {
	const RocketForge::ReachEncoderCoupling coupling{100, 50};
	EXPECT_EQ(coupling.Scale(0), 0);
	EXPECT_EQ(coupling.Scale(100), 0);
	EXPECT_DOUBLE_EQ(coupling.Scale(125), 0.5);
	EXPECT_EQ(coupling.Scale(150), 1);
	EXPECT_EQ(coupling.Scale(1'000'000), 1);

	const RocketForge::ReachEncoderCoupling immediate{100, 0};
	EXPECT_EQ(immediate.Scale(99), 0);
	EXPECT_EQ(immediate.Scale(100), 1);
}

TEST(Reachability, CoupledLossTrainsOnlyTheReachabilityHeads) {
	for (bool goalCritic : {false, true}) {
		SCOPED_TRACE(goalCritic ? "goal critic" : "plain critic");
		torch::manual_seed(31);
		LearnerConfig config = CoupledConfig(goalCritic);
		PPOLearner learner(7, 3, config, torch::kCPU);
		const ExperienceTensors batch = ReachBatch(13);
		EXPECT_EQ(learner.FindModel(RocketForge::REACH_PHI_MODEL_NAME), nullptr);

		// Fully ramped in, the recorded loss still leaves the networks to AddEncoderGradients.
		CoupledLoss(learner, batch, 150);
		EXPECT_TRUE(AllZero(Gradients(learner.Networks().Policy())));
		EXPECT_TRUE(AllZero(Gradients(goalCritic ? *learner.Networks().ValueTrunk() : *learner.Networks().Critic(0))));
		EXPECT_FALSE(AllZero(Gradients(*learner.FindModel(RocketForge::REACH_PHI_POLICY_MODEL_NAME))));
		EXPECT_FALSE(AllZero(Gradients(*learner.FindModel(RocketForge::REACH_PHI_CRITIC_MODEL_NAME))));
	}
}

namespace {
	/** The trunk's gradients after AddEncoderGradients, at the coupling these trained timesteps give, on top of another loss. */
	struct CoupledStep {
		std::vector<Tensor> before, after;
		Report report;
	};

	CoupledStep AddEncoderGradientsAt(PPOLearner& learner, const ExperienceTensors& batch, uint64_t trainedTimesteps, Model& trunk) {
		CoupledLoss(learner, batch, trainedTimesteps);

		// A small stand-in for PPO's gradient, so reachability's whole gradient is far above the target share.
		constexpr float OTHER_LOSS_SCALE = 1e-3f;
		Model& policy = learner.Networks().Policy();
		Model& critic = *learner.Networks().Critic(0);
		(policy.Forward(batch.states).square().sum() + critic.Forward(batch.states).square().sum()).mul(OTHER_LOSS_SCALE).backward();

		CoupledStep step;
		step.before = Gradients(trunk);
		learner.reach->AddEncoderGradients(batch);
		step.after = Gradients(trunk);
		learner.reach->FinishUpdate(step.report);
		return step;
	}

	double Norm(const std::vector<Tensor>& tensors, size_t count) {
		const std::vector<Tensor> first(tensors.begin(), tensors.begin() + static_cast<ptrdiff_t>(count));
		return torch::stack(at::_foreach_norm(first)).norm().item<double>();
	}

	std::vector<Tensor> Difference(const CoupledStep& step) {
		std::vector<Tensor> added;
		for (size_t i = 0; i < step.after.size(); ++i)
			added.push_back(step.after[i] - step.before[i]);
		return added;
	}
}

TEST(Reachability, EncoderGradientsAddTheRampedShareOfEachTrunksGradient) {
	torch::manual_seed(37);
	LearnerConfig config = CoupledConfig(false);
	PPOLearner learner(7, 3, config, torch::kCPU);
	const ExperienceTensors batch = ReachBatch(13);
	const float target = learner.Config().PPO().useReachability->encoderCoupling->gradShare;
	Model& policy = learner.Networks().Policy();
	const size_t trunkParameters = policy.parameters().size() - HeadGradients(policy).size();

	// Before the ramp it only measures.
	const CoupledStep detached = AddEncoderGradientsAt(learner, batch, 0, policy);
	for (size_t i = 0; i < detached.after.size(); ++i)
		ASSERT_TRUE(torch::equal(detached.before[i], detached.after[i])) << "parameter " << i;
	EXPECT_EQ(detached.report["Reach/Policy Grad Share"], 0);
	ASSERT_GT(detached.report["Reach/Policy Full Grad Share"], target);
	EXPECT_GT(detached.report["Reach/Critic Full Grad Share"], 0);

	const CoupledStep half = AddEncoderGradientsAt(learner, batch, 125, policy);
	const CoupledStep full = AddEncoderGradientsAt(learner, batch, 150, policy);
	const std::vector<Tensor> halfAdded = Difference(half), fullAdded = Difference(full);

	// The added gradient is the target share of the trunk's other gradient, and half that halfway up the ramp.
	const double rest = Norm(full.before, trunkParameters);
	EXPECT_NEAR(Norm(fullAdded, trunkParameters) / rest, target, target * 1e-3);
	EXPECT_NEAR(full.report["Reach/Policy Grad Share"], target, target * 1e-3);
	EXPECT_NEAR(half.report["Reach/Policy Grad Share"], target * 0.5, target * 1e-3);
	EXPECT_NEAR(full.report["Reach/Critic Grad Share"], target, target * 1e-3);
	EXPECT_DOUBLE_EQ(half.report["Reach/Coupling"], 0.5);

	constexpr double RELATIVE = 1e-4, ABSOLUTE = 1e-7;
	for (size_t i = 0; i < trunkParameters; ++i)
		EXPECT_TRUE(torch::allclose(halfAdded[i] * 2, fullAdded[i], RELATIVE, ABSOLUTE)) << "parameter " << i;

	// The layers after the middle get none of it.
	for (size_t i = trunkParameters; i < fullAdded.size(); ++i)
		EXPECT_EQ(fullAdded[i].abs().max().item<float>(), 0) << "head parameter " << i;
}

TEST(Reachability, SwitchingCouplingStartsFreshEncodersAndRestartsTheWarmup) {
	torch::manual_seed(41);
	const auto uncoupledDir = RocketForgeTests::TestTempDir("reach-uncoupled");
	const auto coupledDir = RocketForgeTests::TestTempDir("reach-coupled");

	auto uncoupledConfig = CoupledConfig(false);
	uncoupledConfig.PPO().useReachability->encoderCoupling.reset();
	PPOLearner uncoupled(7, 3, uncoupledConfig, torch::kCPU);
	uncoupled.reach->state.trainedTimesteps = 500;
	uncoupled.SaveTo(uncoupledDir);

	LearnerConfig coupledConfig = CoupledConfig(false);
	PPOLearner coupled(7, 3, coupledConfig, torch::kCPU);
	coupled.LoadFrom(uncoupledDir);
	EXPECT_EQ(coupled.reach->state.trainedTimesteps, 0u);
	EXPECT_TRUE(coupled.reach->state.encoderCoupling);

	coupled.reach->state.trainedTimesteps = 120;
	coupled.SaveTo(coupledDir);
	LearnerConfig resumedConfig = CoupledConfig(false);
	PPOLearner resumed(7, 3, resumedConfig, torch::kCPU);
	resumed.LoadFrom(coupledDir);
	EXPECT_EQ(resumed.reach->state.trainedTimesteps, 120u);
	EXPECT_DOUBLE_EQ(resumed.reach->CouplingScale(), 0.4);

	for (const char* name : {RocketForge::REACH_PHI_POLICY_MODEL_NAME, RocketForge::REACH_PHI_CRITIC_MODEL_NAME})
		EXPECT_TRUE(torch::equal(coupled.FindModel(name)->CopyParams(), resumed.FindModel(name)->CopyParams())) << name;

	PPOLearner back(7, 3, uncoupledConfig, torch::kCPU);
	back.LoadFrom(coupledDir);
	EXPECT_EQ(back.reach->state.trainedTimesteps, 0u);
	EXPECT_FALSE(back.reach->state.encoderCoupling);
}

TEST(Reachability, CouplingUsesTheOnlyHiddenLayerWhenItBelongsToTheCriticTrunk) {
	constexpr int OBS_WIDTH = 7, ACTIONS = 3, ROWS = 13, HIDDEN_WIDTH = 12;
	constexpr uint64_t FULLY_COUPLED = 150;

	for (bool goalCritic : {false, true}) {
		SCOPED_TRACE(goalCritic ? "goal critic" : "standalone trunk");
		LearnerConfig config = CoupledConfig(goalCritic);
		config.networks.critic.layerSizes = {HIDDEN_WIDTH};
		config.PPO().shareCriticTrunk = !goalCritic;
		ASSERT_EQ(config.PPOHeadValidationError(), nullptr);

		PPOLearner learner(OBS_WIDTH, ACTIONS, config, torch::kCPU);
		ASSERT_NE(learner.Networks().ValueTrunk(), nullptr);
		ASSERT_TRUE(learner.Networks().Critic()->config.layerSizes.empty());

		const Tensor loss = CoupledLoss(learner, ReachBatch(ROWS), FULLY_COUPLED);
		EXPECT_TRUE(torch::isfinite(loss).item<bool>());
		EXPECT_FALSE(AllZero(Gradients(*learner.FindModel(REACH_PHI_CRITIC_MODEL_NAME))));
	}
}

TEST(Reachability, CouplingNeedsHiddenLayersInBothNetworks) {
	auto config = CoupledConfig(false);
	config.networks.critic.layerSizes.clear();
	EXPECT_NE(config.PPOHeadValidationError(), nullptr);
}
