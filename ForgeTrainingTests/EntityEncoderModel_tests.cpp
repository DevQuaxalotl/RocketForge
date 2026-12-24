#include <gtest/gtest.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RLGymCPP/TypeName.h>
#include "TestSupport.h"
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Gamestates/StateUtil.h>
#include <RocketSim/Arena.h>
#include <RocketForgeInference/Networks/Layers/ModelActivation.h>
#include <RocketForgeInference/Networks/Layers/ProjectionBias.h>
#include <RocketForgeInference/Networks/Layers/SingleQueryAttention.h>
#include <torch/cuda.h>
#include <limits>
#include <memory>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAContext.h>
#endif

using namespace RocketForge;
using namespace RocketForge::Entity;
namespace Layout = RocketForge::EntityObsLayout;

namespace {
	constexpr int PADS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT;

	// Where each record's features measured from the controlled car begin: before the pads in its own record, last in the others.
	constexpr int SELF_MEASURED = Layout::SELF - PADS - 4, BALL_MEASURED = Layout::SELF + Layout::BALL - 2, CAR_MEASURED = Layout::CAR - 7;

	void ExpectVec(const RLGC::FList& row, int column, const RocketSim::Vec& expected, const char* label) {
		for (int axis = 0; axis < 3; ++axis)
			EXPECT_NEAR(row[column + axis], expected[axis], 1e-5) << label << " axis " << axis;
	}

	/** A 192-wide entity encoder read by the controlled car, followed by the stock dense layers. */
	ModelConfig EncoderConfig(Block layers, int teamSize = 3) {
		Agent agent;
		agent.ConfigureEntityEncoder({.width = 192, .layers = std::move(layers), .readout = {SelfToken{}}});
		ModelConfig config(agent.policy);
		config.numInputs = Layout::Width(teamSize);
		config.numOutputs = 90;
		return config;
	}

	Block FieldReads(int reads, int heads = 6) {
		return Repeat(reads, {CrossAttention{Tokens::Self, Tokens::Field, heads}});
	}

	torch::Tensor FieldRows(int rows, int teamSize = 3) {
		const int width = Layout::Width(teamSize);
		auto field = torch::randn({rows, width});
		field.narrow(1, width - Layout::CarSlots(width), Layout::CarSlots(width)).fill_(1);
		return field;
	}
}

TEST(EntityObs, StableTypeNameIsUnchanged) {
	RocketForge::EntityObs obs(1);
	EXPECT_EQ(RLGC::StableTypeName(typeid(obs)), "EntityObs");
}

TEST(EntityObs, PacksBothPerspectivesAndMarksOnlyPresentCars) {
	RLGC::GameState state;
	state.players.resize(2);
	state.players[0].team = RocketSim::Team::BLUE;
	state.players[1].team = RocketSim::Team::ORANGE;
	state.players[0].carId = 12;
	state.players[1].carId = 19;
	state.players[1].isDemoed = true;
	state.players[1].demoRespawnTimer = 1.5f;
	state.ball.pos = {300, 200, 100};
	state.players[1].pos = {800, 600, 20};
	state.boostPadsInv[4] = false;
	state.boostPadTimersInv[4] = 3;

	for (int side = 0; side < 2; ++side) {
		const auto& self = state.players[side];
		const auto compact = RocketForge::EntityObs(1).BuildObs(self, state);
		const auto padded = RocketForge::EntityObs(3).BuildObs(self, state);
		ASSERT_EQ(compact.size(), Layout::Width(1));
		ASSERT_EQ(padded.size(), Layout::Width(3));
		EXPECT_TRUE(std::equal(compact.begin(), compact.begin() + Layout::CARS_BEGIN, padded.begin()));
		EXPECT_FLOAT_EQ(padded[Layout::SELF - PADS + 4], side == 0 ? 1.f : 0.25f);
		EXPECT_FLOAT_EQ(padded[Layout::SELF], (side == 0 ? 300.f : -300.f) * RLGC::AdvancedObs::POS_COEF);

		// The opponent, demolished but present, lands in one of the three shuffled opponent slots.
		const RLGC::FList presence(padded.end() - 5, padded.end());
		EXPECT_EQ(RLGC::FList(presence.begin(), presence.begin() + 2), (RLGC::FList{0, 0}));
		const auto opponentPresence = std::find(presence.begin() + 2, presence.end(), 1.f);
		ASSERT_NE(opponentPresence, presence.end());
		EXPECT_EQ(std::count(presence.begin(), presence.end(), 1.f), 1);
		const int slot = static_cast<int>(opponentPresence - presence.begin());
		EXPECT_TRUE(
			std::equal(compact.begin() + Layout::CARS_BEGIN, compact.end() - 1, padded.begin() + Layout::CARS_BEGIN + slot * Layout::CAR)
		);
	}
}

TEST(EntityObs, MeasuresTheBallAndOtherCarsFromTheControlledCar) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR));
	std::vector<RocketSim::Car*> cars;
	for (RocketSim::Team team : {RocketSim::Team::BLUE, RocketSim::Team::BLUE, RocketSim::Team::ORANGE, RocketSim::Team::ORANGE})
		cars.push_back(arena->AddCar(team));
	arena->ResetToRandomKickoff(4);

	RocketSim::CarState airborne = cars[0]->GetState();
	airborne.pos = {-900, 1500, 700};
	airborne.vel = {600, -300, 250};
	airborne.rotMat = RocketSim::RotMat::LookAt({-0.3f, 0.8f, 0.5f}, {0.4f, 0.1f, 1});
	cars[0]->SetState(airborne);
	cars[2]->controls.throttle = 1;
	cars[2]->controls.steer = -0.7f;

	// Physics sets the rotations, so the test reads the simulator's own basis.
	arena->Step(20);
	RLGC::GameState state(arena.get());
	const int demolished = 3, carSlots = 3;
	state.players[demolished].isDemoed = true;
	RocketForge::EntityObs obs(2);

	for (const RLGC::Player& player : state.players) {
		SCOPED_TRACE(player.carId);
		const bool invert = player.team == RocketSim::Team::ORANGE;
		const RocketSim::PhysState self = RLGC::InvertPhys(player, invert);
		const RLGC::FList row = obs.BuildObs(player, state);
		ASSERT_EQ(row.size(), Layout::Width(2));

		// A demolished car has no velocity to measure.
		const RocketSim::Vec velocity = player.isDemoed ? RocketSim::Vec() : self.vel * RLGC::AdvancedObs::VEL_COEF;
		ExpectVec(row, SELF_MEASURED, self.rotMat.Dot(velocity), "own-frame velocity");
		EXPECT_NEAR(row[SELF_MEASURED + 3], velocity.Length(), 1e-5);

		const RocketSim::PhysState ball = RLGC::InvertPhys(state.ball, invert);
		EXPECT_NEAR(row[BALL_MEASURED], (self.rotMat.Dot(ball.pos - self.pos) * RLGC::AdvancedObs::POS_COEF).Length(), 1e-5);
		EXPECT_NEAR(row[BALL_MEASURED + 1], (self.rotMat.Dot(ball.vel - self.vel) * RLGC::AdvancedObs::VEL_COEF).Length(), 1e-5);

		// Slots are shuffled, so each slot is matched to its car by the position it holds; a demolished car's is zeroed.
		int matched = 0;

		for (int slot = 0; slot < carSlots; ++slot) {
			const int record = Layout::CARS_BEGIN + slot * Layout::CAR;

			for (const RLGC::Player& other : state.players) {
				const RocketSim::PhysState car = RLGC::InvertPhys(other, invert);
				const RocketSim::Vec position = other.isDemoed ? RocketSim::Vec() : car.pos * RLGC::AdvancedObs::POS_COEF;
				if (other.carId == player.carId || std::abs(row[record] - position.x) > 1e-5 ||
					std::abs(row[record + 1] - position.y) > 1e-5)
					continue;

				SCOPED_TRACE(other.carId);
				const bool facing = !player.isDemoed && !other.isDemoed;
				const RocketSim::Vec offset = self.rotMat.Dot(car.pos - self.pos) * RLGC::AdvancedObs::POS_COEF;
				ExpectVec(row, record + CAR_MEASURED, facing ? self.rotMat.Dot(car.rotMat.forward) : RocketSim::Vec(), "forward");
				ExpectVec(row, record + CAR_MEASURED + 3, facing ? self.rotMat.Dot(car.rotMat.up) : RocketSim::Vec(), "up");
				EXPECT_NEAR(row[record + CAR_MEASURED + 6], other.isDemoed ? 0.f : offset.Length(), 1e-5);
				++matched;
			}
		}

		EXPECT_EQ(matched, carSlots);
	}
}

TEST(Model, DenseSharedCheckpointRestoresThroughItsSetupSnapshot) {
	Agent saved;
	saved.sharedHead.layerSizes = {256, 256};
	saved.policy.layerSizes = {256, 256, 256};
	auto oldModels = saved.MakeInferenceNetworks(109, 90, torch::kCPU);
	const auto folder = RocketForgeTests::TestTempDir("dense_shared");
	oldModels->Save(folder);
	Agent agent;
	agent.ConfigureDenseNetwork();
	auto dense = agent.MakeInferenceNetworks(109, 90, torch::kCPU);
	auto rows = torch::randn({2, 109});
	EXPECT_EQ(dense->Policy().Forward(rows).size(1), 90);
	EXPECT_ANY_THROW(dense->Load(folder, false));
	RocketForge::ApplyAgentSetupSnapshot(agent, RocketForge::CaptureAgentSetupSnapshot(saved));
	auto restored = agent.MakeInferenceNetworks(109, 90, torch::kCPU);
	restored->Load(folder);
	const auto expected = oldModels->Policy().Forward(oldModels->SharedHead()->Forward(rows));
	EXPECT_TRUE(expected.equal(restored->Policy().Forward(restored->SharedHead()->Forward(rows))));
}

TEST(AgentSetupSnapshot, RejectsSetupsFromTheRemovedAttentionEncoder) {
	Agent agent;
	agent.ConfigureDenseNetwork();
	auto json = RocketForge::AgentSetupSnapshotToJson(RocketForge::CaptureAgentSetupSnapshot(agent));

	json["policy"]["attention_passes"] = 0;
	EXPECT_TRUE(RocketForge::AgentSetupSnapshotFromJson(json));

	json["policy"]["attention_passes"] = 3;
	EXPECT_FALSE(RocketForge::AgentSetupSnapshotFromJson(json));
}

TEST(Model, IncompatibleDenseCheckpointsLeaveTheSelectedPolicyUsable) {
	torch::NoGradGuard guard;
	ModelConfig config(PartialModelConfig{});
	config.layerSizes = {8, 8, 8};
	config.addLayerNorm = false;
	config.numInputs = config.numOutputs = 8;
	const auto folder = RocketForgeTests::TestTempDir();
	Model saved(RocketForge::POLICY_MODEL_NAME, config, torch::kCPU);
	saved.Save(folder);
	const auto rows = torch::randn({3, 8});

	for (const std::vector<int>& layers : {std::vector<int>{8, 8}, std::vector<int>{8, 8, 12}}) {
		config.layerSizes = layers;
		Model selected(RocketForge::POLICY_MODEL_NAME, config, torch::kCPU);
		const auto expected = selected.Forward(rows);
		EXPECT_ANY_THROW(selected.Load(folder, false));
		EXPECT_TRUE(expected.equal(selected.Forward(rows)));
	}
}

TEST(EntityEncoder, EveryReadReceivesGradientsAndCarSlotsAreInterchangeable) {
	struct Case {
		const char* label;
		Block layers;
		int reads;
	};

	const Case cases[] = {
		{"one read", FieldReads(1), 1},
		{"three reads", FieldReads(3), 3},
		{"reads with feed-forward", Repeat(2, {CrossAttention{Tokens::Self, Tokens::Field, 6}, FeedForward{Tokens::Self, 256}}), 2},
		{"self-attention then read", {SelfAttention{Tokens::All, 6}, CrossAttention{Tokens::Self, Tokens::Field, 6}}, 2},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		Model model(RocketForge::POLICY_MODEL_NAME, EncoderConfig(testCase.layers), torch::kCPU);
		auto rows = FieldRows(3);
		rows.select(1, rows.size(1) - 1).zero_();
		auto output = model.Forward(rows);
		output.square().mean().backward();
		int queries = 0;

		for (const auto& entry : model.named_parameters()) {
			if (entry.key().ends_with("_q.weight") && entry.key().find("layer_") != std::string::npos) {
				ASSERT_TRUE(entry.value().grad().defined());
				EXPECT_GT(entry.value().grad().abs().sum().item<float>(), 0.f);
				++queries;
			}
		}

		EXPECT_EQ(queries, testCase.reads);

		// Swapping two present cars changes nothing, and an absent slot's contents never reach the output.
		auto permuted = rows.clone();
		auto cars = permuted.narrow(1, Layout::CARS_BEGIN, 5 * Layout::CAR).reshape({3, 5, Layout::CAR});
		cars.select(1, 0).copy_(rows.narrow(1, Layout::CARS_BEGIN + Layout::CAR, Layout::CAR));
		cars.select(1, 1).copy_(rows.narrow(1, Layout::CARS_BEGIN, Layout::CAR));
		cars.select(1, 4).fill_(std::numeric_limits<float>::quiet_NaN());
		EXPECT_TRUE(torch::allclose(output, model.Forward(permuted), 1e-5, 1e-5));
		permuted.narrow(1, permuted.size(1) - 5, 5).zero_();
		const auto ballOnly = model.Forward(permuted);
		EXPECT_TRUE(ballOnly.isfinite().all().item<bool>());
		permuted.narrow(1, Layout::SELF, Layout::BALL).add_(1.f);
		EXPECT_FALSE(ballOnly.equal(model.Forward(permuted)));
	}
}

TEST(EntityEncoder, RecentOpponentSlotsRunTheirOwnFrozenEncoder) {
	torch::NoGradGuard guard;
	const auto makePolicy = [](const ModelConfig& config) {
		return RocketForge::NetworkSet(nullptr, std::make_unique<Model>(RocketForge::POLICY_MODEL_NAME, config, torch::kCPU));
	};
	auto first = makePolicy(EncoderConfig(FieldReads(1)));
	auto second = makePolicy(EncoderConfig(FieldReads(1)));
	const auto affine = torch::stack({torch::full({Layout::CARS_BEGIN}, 0.35f), torch::full({Layout::CARS_BEGIN}, 1.25f)});
	first.SetInputAffine(affine);
	RecentPolicyEnsemble ensemble(2);
	ensemble.SetSlot(0, first);
	EXPECT_THROW(
		ensemble.InferPolicyProbs(torch::stack({FieldRows(2), FieldRows(2)}), torch::ones({2, 2, 90}), 1.f),
		std::invalid_argument
	);
	ensemble.SetSlot(1, second);
	const auto rows = torch::stack({FieldRows(4), FieldRows(4)});
	const auto masks = torch::ones({2, 4, 90}, torch::kBool);
	const auto before = ensemble.InferPolicyProbs(rows, masks, 1.f);
	EXPECT_TRUE(torch::allclose(before[0], first.Policy().Forward(rows[0]).softmax(-1), 1e-5, 1e-6));
	EXPECT_TRUE(torch::allclose(before[1], second.Policy().Forward(rows[1]).softmax(-1), 1e-5, 1e-6));
	ensemble.SetSlot(0, second);
	const auto after = ensemble.InferPolicyProbs(rows, masks, 1.f);
	EXPECT_TRUE(torch::allclose(after[0], second.Policy().Forward(rows[0]).softmax(-1), 1e-5, 1e-6));
	EXPECT_TRUE(before[1].equal(after[1]));

	for (const Block& other : {FieldReads(2), FieldReads(1, 3), Block{SelfAttention{Tokens::All, 6}}}) {
		auto policy = makePolicy(EncoderConfig(other));
		EXPECT_FALSE(ensemble.IsCompatible(policy));
	}
}

TEST(EntityEncoder, FeaturesClonesAndCheckpointLayoutAgree) {
	torch::NoGradGuard guard;
	Model policy(RocketForge::POLICY_MODEL_NAME, EncoderConfig(FieldReads(2)), torch::kCPU);
	auto rows = FieldRows(3);
	EXPECT_THROW(policy.Forward(torch::zeros({3, Layout::Width(3) + 1})), c10::Error);
	const auto affine = torch::stack({torch::linspace(-0.4f, 0.4f, Layout::CARS_BEGIN), torch::linspace(0.7f, 1.3f, Layout::CARS_BEGIN)});
	auto normalized = rows.clone();
	normalized.narrow(1, 0, Layout::CARS_BEGIN).mul_(affine[1]).add_(affine[0]);
	const auto expected = policy.Forward(normalized);
	policy.SetInputAffine(affine);
	const auto logits = policy.Forward(rows);
	EXPECT_TRUE(torch::allclose(logits, expected, 1e-5, 1e-6));
	const auto features = policy.ForwardTrunk(rows);
	ASSERT_EQ(features.size(1), policy.TrunkWidth());
	EXPECT_TRUE(policy.seq->ptr<torch::nn::LinearImpl>(policy.seq->size() - 1)->forward(features).equal(logits));
	std::unique_ptr<Model> frozen(policy.MakeClone());
	EXPECT_TRUE(frozen->Forward(rows).equal(logits));
	const auto folder = RocketForgeTests::TestTempDir("entity_policy");
	policy.Save(folder);
	Model wrongCapacity(RocketForge::POLICY_MODEL_NAME, EncoderConfig(FieldReads(2), 1), torch::kCPU);
	Model wrongReads(RocketForge::POLICY_MODEL_NAME, EncoderConfig(FieldReads(1)), torch::kCPU);
	EXPECT_ANY_THROW(wrongCapacity.Load(folder, false));
	EXPECT_ANY_THROW(wrongReads.Load(folder, false));
}

static void CheckStandardizedRollout(const Agent& agent) {
	auto makeEnv = [](int, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
		env.arena->AddCar(RocketSim::Team::BLUE);
		env.arena->AddCar(RocketSim::Team::ORANGE);
		env.obsBuilder = new RocketForge::EntityObs(1);
		env.actionParser = new RLGC::DefaultAction;
		env.stateSetter = new RLGC::KickoffState;
		env.rewards = {{new RLGC::VelocityPlayerToBallReward, 1.f}};
		return env;
	};

	RocketForge::LearnerConfig config;
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	config.networks.sharedHead = RocketForge::ResolveModelConfig(agent, agent.sharedHead);
	config.networks.policy = RocketForge::ResolveModelConfig(agent, agent.policy);
	config.networks.critic = RocketForge::ResolveModelConfig(agent, agent.critic);
	config.rollout.batchSize = config.rollout.timestepsPerIteration = 16;
	config.rollout.microBatchSize = 4;
	config.PPO().epochs = 1;
	config.PPO().useSelfImitation.reset();
	config.PPO().useReachability.emplace();
	config.numGames = 1;
	config.PPO().useEntropyController.reset();
	config.obsStandardization.enabled = true;
	config.sendMetrics = false;
	config.skillTracker.enabled = false;
	config.runtime.checkpointFolder = RocketForgeTests::TestTempDir();
	config.runtime.stopAtTotalTimesteps = 48;

	Learner learner(makeEnv, config);
	learner.Start();
	const auto& policy = *&learner.TrainingAlgorithm().Networks().Policy();
	const auto& affine = policy.GetInputAffine();
	ASSERT_TRUE(affine.defined());
	EXPECT_TRUE(affine[0].abs().max().item<float>() > 0.f);
	ASSERT_NE(learner.TrainingAlgorithm().Networks().ValueTrunk(), nullptr);
	EXPECT_TRUE(affine.equal(learner.TrainingAlgorithm().Networks().ValueTrunk()->GetInputAffine()));

	const auto rows = FieldRows(3, 1);
	auto exported = agent.MakeInferenceNetworks(Layout::Width(1), policy.config.numOutputs, torch::kCPU);
	exported->Load(config.runtime.checkpointFolder / std::to_string(learner.TotalTimesteps()));
	EXPECT_TRUE(exported->Policy().Forward(rows).equal(learner.TrainingAlgorithm().Networks().Policy().Forward(rows)));
}

TEST(ModularEncoder, StandardizedRolloutsSaveRawObservationPolicies) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	using namespace RocketForge::Entity;
	Agent agent;
	agent.ConfigureEntityEncoder({.width = 16, .readout = {AttentionPool{Tokens::All, 4}}});
	agent.policy.layerSizes = agent.critic.layerSizes = {16, 16, 16, 16};
	CheckStandardizedRollout(agent);
}

// Inference without autograd adds the projections' biases inside the kernels that read them,
// while a pass that records gradients runs a bias add on its own outside the fused layers; both must give the same bits.
TEST(EntityEncoder, CudaInferenceFoldsBiasesWithoutChangingResults) {
	ROCKETFORGE_REQUIRE_CUDA();

	struct Case {
		const char* label;
		Block layers;
		int teamSize;
		bool boostPadTokens = false;
	};

	const Case cases[] = {
		{"reads with feed-forward", Repeat(3, {CrossAttention{Tokens::Self, Tokens::InputEntities, 6}, FeedForward{Tokens::Self, 1024}}), 1
		},
		{"field reads", FieldReads(2), 3},
		{"field and boost pad reads", CrossAttention{Tokens::Self, Tokens::InputEntitiesAndPads, 6}, 3, true},
		{"self-attention blocks", Repeat(2, {SelfAttention{Tokens::All, 4}, FeedForward{Tokens::All, 224}}), 1},
		{"post-norm without residuals",
		 {CrossAttention{Tokens::Self, Tokens::Field, 6, KeyNorm::None, Gate::None, {.norm = Norm::Post, .residual = false}},
		  FeedForward{Tokens::Self, 384, ModelActivationType::SWIGLU, {.norm = Norm::Post, .residual = false}}},
		 3},
	};

	const torch::Device device("cuda");
	std::vector<torch::ScalarType> types{torch::kFloat, torch::kHalf};
#ifdef RG_CUDA_SUPPORT
	if (at::cuda::getCurrentDeviceProperties()->major >= 8)
		types.push_back(torch::kBFloat16);
#endif

	for (const Case& testCase : cases) {
		for (const auto type : types) {
			for (const int count : {1, 256, 300}) {
				SCOPED_TRACE(testCase.label + std::string(", ") + c10::toString(type) + ", rows " + std::to_string(count));
				auto config = EncoderConfig(testCase.layers, testCase.teamSize);
				config.encoder->input.boostPadTokens = testCase.boostPadTokens;
				Model model(RocketForge::POLICY_MODEL_NAME, config, device);

				// Biases start at zero, which would make every order of the adds agree.
				{
					torch::NoGradGuard guard;
					for (auto& parameter : model.named_parameters())
						if (parameter.key().find("bias") != std::string::npos)
							parameter.value().normal_();
				}

				model.to(type);
				auto rows = FieldRows(count, testCase.teamSize).to(device, type);
				rows.select(1, rows.size(1) - 1).slice(0, 0, count, 2).zero_();

				torch::Tensor folded;
				{
					torch::NoGradGuard guard;
					folded = model.Forward(rows);
				}

				const auto recorded = model.Forward(rows);
				ASSERT_TRUE(recorded.requires_grad());
				EXPECT_TRUE(torch::equal(folded, recorded.detach()));
			}
		}
	}
}

TEST(EntityEncoder, CudaProjectLinearMatchesLinearExactly) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device("cuda");

	struct Case {
		at::ScalarType autocast;
		bool enabled;
	};

	std::vector<Case> cases{{at::kHalf, true}, {at::kFloat, false}};
#ifdef RG_CUDA_SUPPORT
	if (at::cuda::getCurrentDeviceProperties()->major >= 8)
		cases.push_back({at::kBFloat16, true});
#endif

	// Widths that fill whole vectors take the vectorized kernel; the others take its element-wise loop.
	for (const int64_t width : {2048, 320, 160, 90, 7}) {
		for (const Case& testCase : cases) {
			for (const bool grad : {true, false}) {
				SCOPED_TRACE(
					"width " + std::to_string(width) + ", " + c10::toString(testCase.autocast) + (grad ? ", with grad" : ", no grad")
				);
				torch::manual_seed(int(width));
				torch::nn::Linear layer(torch::nn::LinearOptions(48, width));
				layer->to(device);
				{
					torch::NoGradGuard guard;
					layer->bias.normal_();
				}

				const torch::Tensor input = torch::randn({37, 3, 48}, torch::TensorOptions().device(device)).requires_grad_(grad);
				const auto run = [&](bool project) {
					torch::AutoGradMode mode(grad);
					AutocastGuard autocast(testCase.enabled, testCase.autocast);
					return project ? ProjectLinear(layer, input) : layer(input);
				};

				const torch::Tensor expected = run(false);
				const torch::Tensor actual = run(true);
				ASSERT_EQ(actual.scalar_type(), expected.scalar_type());
				EXPECT_TRUE(torch::equal(actual, expected));

				if (!grad)
					continue;

				const torch::Tensor upstream = torch::randn_like(expected);
				const std::vector<torch::Tensor> inputs{input, layer->weight, layer->bias};
				const std::vector<torch::Tensor> expectedGrads = torch::autograd::grad({expected}, inputs, {upstream});
				const std::vector<torch::Tensor> actualGrads = torch::autograd::grad({actual}, inputs, {upstream});

				EXPECT_TRUE(torch::equal(actualGrads[0], expectedGrads[0]));
				EXPECT_TRUE(torch::equal(actualGrads[1], expectedGrads[1]));

				// The bias gradient is summed in FP32, which is closer to the exact sum than LibTorch's sum in the compute type.
				const torch::Tensor exact = upstream.to(at::kDouble).sum({0, 1});
				EXPECT_EQ(actualGrads[2].scalar_type(), layer->bias.scalar_type());
				EXPECT_LT((actualGrads[2].to(at::kDouble) - exact).norm().item<double>(), 1e-5 * exact.norm().item<double>());
			}
		}
	}

	// Two-dimensional inputs keep the fused addmm that Linear uses for them.
	torch::nn::Linear layer(torch::nn::LinearOptions(48, 160));
	layer->to(device);
	const torch::Tensor rows = torch::randn({37, 48}, torch::TensorOptions().device(device));
	EXPECT_TRUE(torch::equal(ProjectLinear(layer, rows), layer(rows)));
}

TEST(EntityEncoder, CudaProjectionBiasPreservesGradientsAndPrecision) {
	ROCKETFORGE_REQUIRE_CUDA();
	const auto options = torch::TensorOptions().device(torch::Device("cuda"));
	const auto projected = torch::randn({2, 3, 8}, options);
	const auto bias = torch::randn({8}, options).requires_grad_(true);
	const auto halves = (projected + bias).chunk(2, -1);
	const auto gate = ApplySwiGLU(projected, bias);

	ASSERT_TRUE(gate.requires_grad());
	const auto expected = torch::silu(halves[0]) * halves[1];
	EXPECT_TRUE(torch::allclose(torch::autograd::grad({gate.sum()}, {bias})[0], torch::autograd::grad({expected.sum()}, {bias})[0]));

	const auto residual = torch::randn_like(projected);
	const auto result = AddBiasAndResidual(residual, projected, bias);
	ASSERT_TRUE(result.requires_grad());
	EXPECT_TRUE(torch::autograd::grad({result.sum()}, {bias})[0].equal(torch::full_like(bias, 6)));

	torch::NoGradGuard noGrad;
	const auto wide = torch::randn({2, 3, 8}, options.dtype(torch::kDouble));
	const auto wideBias = torch::randn({8}, wide.options());
	EXPECT_TRUE(AddBiasAndResidual(wide, wide, wideBias).equal(wide + (wide + wideBias)));
}

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
TEST(EntityEncoder, CudaAttentionDefersToAutogradForTrainableBiases) {
	ROCKETFORGE_REQUIRE_CUDA();
	const auto options = torch::TensorOptions().device(torch::Device("cuda"));
	const auto query = torch::zeros({2, 1, 32}, options);
	const auto keyValue = torch::zeros({2, 4, 64}, options);
	const auto present = torch::ones({2, 4}, options.dtype(torch::kBool));
	const auto bias = torch::ones({64}, options).requires_grad_(true);
	constexpr int heads = 1;
	EXPECT_FALSE(TrySingleQueryAttention(query, keyValue, present, heads, {}, bias).defined());
}
#endif

TEST(EntityEncoder, CudaAgreesWithCpu) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard guard;
	auto rows = FieldRows(4, 1);

	struct Case {
		const char* label;
		Block layers;
	};

	const Case cases[] = {
		{"one read", FieldReads(1)},
		{"self-attention blocks", Repeat(2, {SelfAttention{Tokens::All, 4}, FeedForward{Tokens::All, 224}})},
		{"reads with feed-forward", Repeat(2, {CrossAttention{Tokens::Self, Tokens::InputEntities, 6}, FeedForward{Tokens::Self, 384}})},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		const auto config = EncoderConfig(testCase.layers, 1);
		Model cpu(RocketForge::POLICY_MODEL_NAME, config, torch::kCPU);
		const auto folder = RocketForgeTests::TestTempDir("entity_cuda");
		cpu.SetInputAffine(torch::stack({torch::full({Layout::CARS_BEGIN}, -0.25f), torch::full({Layout::CARS_BEGIN}, 1.5f)}));
		cpu.Save(folder);
		RocketForge::NetworkSet gpu(nullptr, std::make_unique<Model>(RocketForge::POLICY_MODEL_NAME, config, torch::Device("cuda")));
		gpu.Load(folder);
		const auto expected = cpu.Forward(rows);
		const auto deviceRows = rows.to(gpu.Policy().device);
		EXPECT_TRUE(torch::allclose(expected, gpu.Policy().Forward(deviceRows).cpu(), 1e-4, 1e-4));

		RecentPolicyEnsemble recent(1);
		recent.SetSlot(0, gpu);
		const auto masks = torch::ones({1, rows.size(0), 90}, deviceRows.options().dtype(torch::kBool));
		auto recentProbs = recent.InferPolicyProbs(deviceRows.unsqueeze(0), masks, 1.f, 0.f, true);
		EXPECT_TRUE(torch::allclose(expected.softmax(-1), recentProbs[0].cpu(), 1e-4, 1e-5));
	}
}
