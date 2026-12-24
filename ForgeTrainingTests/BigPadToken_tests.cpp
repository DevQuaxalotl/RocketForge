// The big-pad token: one token of the six big pads, computed from the controlled car's pose.
#include "TestSupport.h"
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>
#include <RocketForgeInference/Networks/Encoders/BigPadToken.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/Gamestates/StateUtil.h>
#include <RLGymCPP/ObsBuilders/AdvancedObs.h>
#include <RocketSim/Arena.h>
#include <gtest/gtest.h>
#include <torch/autograd.h>
#include <torch/cuda.h>
#include <torch/optim/adam.h>
#include <memory>
#include <stdexcept>

using namespace RocketForge;
using namespace RocketForge::Entity;
using enum Tokens;

namespace {
	constexpr int PADS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT, BIG_PADS = 6, PAD_FEATURES = 5;

	// Big pads sit at 73 and small ones at 70.
	constexpr float BIG_PAD_HEIGHT = 72.f;
	const std::string ENCODER = "seq.entity_encoder.";

	// The big pads read only by the first block.
	EncoderPlan BigPadPlan() {
		return EncoderPlan{
			.input = {.bigPadTokens = true},
			.width = 16,
			.layers =
				{CrossAttention{Self, InputEntitiesAndPads, 4},
				 FeedForward{Self, 32},
				 CrossAttention{Self, InputEntities, 4},
				 FeedForward{Self, 32},
				 Normalize{Self}},
			.readout = {SelfToken{}},
		};
	}

	// Random EntityObs v1 rows with unit forward and up columns for every car, so each is a pose, and every car present.
	torch::Tensor PoseRows(int count, int width, int carSlots) {
		auto rows = torch::randn({count, width});
		std::vector<int> records = {0};
		for (int slot = 0; slot < carSlots; ++slot)
			records.push_back(EntityObsLayout::CARS_BEGIN + slot * EntityObsLayout::CAR);

		for (const int record : records) {
			for (const int column : {3, 6}) {
				auto direction = rows.narrow(1, record + column, 3);
				direction.div_(direction.norm(2, 1, true));
			}
		}

		rows.slice(1, width - carSlots).fill_(1);
		return rows;
	}
}

TEST(BigPadToken, FeaturesMatchEachCarsViewOfTheBigPads) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR));
	RocketSim::Car* blue = arena->AddCar(RocketSim::Team::BLUE);
	RocketSim::Car* orange = arena->AddCar(RocketSim::Team::ORANGE);
	arena->ResetToRandomKickoff(3);

	RocketSim::CarState airborne = blue->GetState();
	airborne.pos = {1200, -2100, 600};
	airborne.rotMat = RocketSim::RotMat::LookAt({0.6f, 0.7f, 0.3f}, {0.2f, -0.4f, 1});
	airborne.angVel = {1.5f, -2, 0.7f};
	blue->SetState(airborne);
	orange->controls.throttle = 1;
	orange->controls.steer = 0.6f;

	// Pads 3 and 18 are big, and 2 and 20 small.
	for (int pad : {2, 3, 18, 20})
		arena->GetBoostPads()[pad]->SetState({.isActive = false, .cooldown = 1.5f + pad / 10.f});

	// Physics sets the rotations, so the test reads the simulator's own basis.
	arena->Step(15);
	RLGC::GameState state(arena.get());
	RocketForge::EntityObs obs(1);
	torch::nn::Module owner;
	const BigPadToken token(owner);
	const TokenGroup group = BigPadToken::Group();
	EXPECT_EQ(group.kind, GroupKind::Pads);
	EXPECT_EQ(group.count, 1);
	EXPECT_EQ(group.features, BIG_PADS * PAD_FEATURES);

	for (const RLGC::Player& player : state.players) {
		SCOPED_TRACE(player.team == RocketSim::Team::BLUE ? "blue" : "orange");
		const bool invert = player.team == RocketSim::Team::ORANGE;
		const RocketSim::PhysState self = RLGC::InvertPhys(player, invert);
		const auto& active = state.GetBoostPads(invert);
		const auto& timers = state.GetBoostPadTimers(invert);
		ASSERT_NEAR((self.rotMat.up.Cross(self.rotMat.forward) - self.rotMat.right).Length(), 0, 1e-5);

		const RLGC::FList row = obs.BuildObs(player, state);
		const auto rows = torch::tensor(std::vector<float>(row.begin(), row.end())).unsqueeze(0);
		const auto features = token.Features(rows);
		ASSERT_EQ(features.sizes().vec(), (std::vector<int64_t>{1, 1, BIG_PADS * PAD_FEATURES}));
		int big = 0;

		for (int pad = 0; pad < PADS; ++pad) {
			const RocketSim::Vec location = RLGC::CommonValues::BOOST_LOCATIONS[pad];
			if (location.z < BIG_PAD_HEIGHT)
				continue;

			SCOPED_TRACE(pad);
			const RocketSim::Vec relative = self.rotMat.Dot(location - self.pos) * RLGC::AdvancedObs::POS_COEF;
			const float value = active[pad] ? 1.f : 1.f / (1.f + timers[pad]);
			const std::vector<float> expected = {value, relative.x, relative.y, relative.z, relative.Length()};
			const torch::Tensor actual = features[0][0].narrow(0, big++ * PAD_FEATURES, PAD_FEATURES);

			for (size_t i = 0; i < expected.size(); ++i)
				ASSERT_NEAR(actual[static_cast<int64_t>(i)].item<float>(), expected[i], 1e-5) << "feature " << i;
		}

		EXPECT_EQ(big, BIG_PADS);
	}
}

TEST(EncoderPlan, PlansWithoutBigPadTokensKeepTheirSavedForm) {
	const EncoderPlan plan{
		.input = {.boostPadTokens = true},
		.width = 8,
		.layers = {CrossAttention{Self, InputEntitiesAndPads, 2, KeyNorm::PerHead, Gate::DoubleSigmoid}, FeedForward{Self, 16}},
		.readout = {SelfToken{}},
	};

	// Setup hashes of existing segments depend on this exact form.
	const std::string saved =
		R"({"input":{"boost_pad_tokens":true,"embedding_hidden":0,"groups":[]},"layers":[)"
		R"({"affine":true,"gate":"DoubleSigmoid","heads":2,"key_norm":"PerHead","memory":"InputEntitiesAndPads",)"
		R"("norm":"Pre","op":"CrossAttention","residual":true,"target":"Self"},)"
		R"({"activation":"SWIGLU","affine":true,"hidden":16,"norm":"Pre","op":"FeedForward","residual":true,"target":"Self"}],)"
		R"("readout":[{"op":"Self"}],"version":1,"width":8})";
	EXPECT_EQ(plan.Identity(), saved);

	EncoderPlan loaded;
	ASSERT_TRUE(JsonLoad(nlohmann::json::parse(saved), loaded).empty());
	EXPECT_EQ(loaded, plan);
}

TEST(EncoderPlan, BigPadTokensRoundTripAndNameThemselvesInSetupDiffs) {
	const EncoderPlan plan = BigPadPlan();
	const std::string identity = plan.Identity();
	EXPECT_NE(identity.find("\"big_pad_tokens\":true"), std::string::npos);

	EncoderPlan loaded;
	ASSERT_TRUE(JsonLoad(nlohmann::json::parse(identity), loaded).empty());
	EXPECT_EQ(loaded, plan);

	Agent agent;
	agent.ConfigureEntityEncoder(plan);
	const AgentSetupSnapshot saved = CaptureAgentSetupSnapshot(agent);
	const auto restored = AgentSetupSnapshotFromJson(AgentSetupSnapshotToJson(saved));
	ASSERT_TRUE(restored);
	EXPECT_TRUE(SameAgentSetupSnapshot(saved, *restored));

	agent.policy.encoder->input.bigPadTokens = false;
	const auto diffs = DiffAgentSetupSnapshots(saved, CaptureAgentSetupSnapshot(agent));
	ASSERT_EQ(diffs.size(), 1u);
	EXPECT_NE(diffs[0].savedValue.find("big_pad_tokens"), std::string::npos);
	EXPECT_EQ(diffs[0].currentValue.find("big_pad_tokens"), std::string::npos);
}

TEST(EncoderPlan, BigPadTokensRefuseObservationStandardizationBeforeTraining) {
	LearnerConfig config;
	config.networks.critic.encoder = BigPadPlan();
	EXPECT_EQ(StageAlgorithmValidationError(config), nullptr);

	config.obsStandardization.enabled = true;
	const char* error = StageAlgorithmValidationError(config);
	ASSERT_NE(error, nullptr);
	EXPECT_NE(std::string(error).find("bigPadTokens"), std::string::npos) << error;

	config.networks.critic.encoder->input.bigPadTokens = false;
	EXPECT_EQ(StageAlgorithmValidationError(config), nullptr);
}

TEST(EncoderPlan, ValidateChecksBigPadTokens) {
	struct Case {
		const char* label;
		TokenInput input;
	};

	const std::vector<TokenGroup> packed = {{GroupKind::Self, 1, 2}, {GroupKind::Ball, 1, 2}};
	const Case valid[] = {
		{"big pads", {.bigPadTokens = true}},
		{"a token per pad", {.boostPadTokens = true}},
	};
	const Case invalid[] = {
		{"both pad layouts", {.boostPadTokens = true, .bigPadTokens = true}},
		{"big pads with packed groups", {.groups = packed, .bigPadTokens = true}},
	};
	auto plan = [](const TokenInput& input) {
		return EncoderPlan{.input = input, .width = 8, .layers = {CrossAttention{Self, InputEntities, 2}}};
	};

	for (const Case& testCase : valid) {
		SCOPED_TRACE(testCase.label);
		EXPECT_NO_THROW(plan(testCase.input).Validate());
	}

	for (const Case& testCase : invalid) {
		SCOPED_TRACE(testCase.label);
		EXPECT_THROW(plan(testCase.input).Validate(), std::invalid_argument);
	}
}

TEST(ModularEncoder, BigPadTokensTrainSaveAndLoad) {
	torch::manual_seed(9);
	Agent agent;
	agent.ConfigureEntityEncoder(BigPadPlan());
	agent.policy.layerSizes = {12};
	const int width = EntityObsLayout::Width(2), actions = 5, carSlots = 3;
	auto networks = agent.MakeInferenceNetworks(width, actions, torch::kCPU);
	Model& policy = networks->Policy();
	auto params = policy.named_parameters();

	// The car without its pad values, the ball and the other cars, then the six big pads.
	const int64_t expectedInputs[] = {EntityObsLayout::SELF - PADS, EntityObsLayout::BALL, EntityObsLayout::CAR, BIG_PADS * PAD_FEATURES};
	for (int group = 0; group < 4; ++group)
		EXPECT_EQ(params[ENCODER + "embed_" + std::to_string(group) + ".weight"].size(1), expectedInputs[group]) << group;

	// Checkpoints store the pad constants under these names.
	for (const char* name : {"grouped_pad_order", "grouped_pad_positions"})
		EXPECT_TRUE(policy.named_buffers().contains(ENCODER + name)) << name;

	// One step of the policy, with the second derivative Fisher takes through the activations.
	const auto rows = PoseRows(8, width, carSlots);
	torch::optim::Adam optimizer(policy.parameters(), torch::optim::AdamOptions(1e-2));
	std::vector<torch::Tensor> hidden;
	const auto logits = policy.ForwardWithActivations(rows, hidden);
	const bool retainGraph = true, createGraph = true;
	const auto grad = torch::autograd::grad({logits.square().sum()}, hidden, {}, retainGraph, createGraph);
	const auto loss = logits.log_softmax(-1).select(1, 0).mean().neg() + grad[0].square().mean();
	optimizer.zero_grad();
	loss.backward();

	for (int group = 0; group < 4; ++group) {
		const auto& gradient = params[ENCODER + "embed_" + std::to_string(group) + ".weight"].grad();
		ASSERT_TRUE(gradient.defined()) << group;
		EXPECT_TRUE(gradient.isfinite().all().item<bool>()) << group;
		EXPECT_GT(gradient.abs().sum().item<float>(), 0.f) << group;
	}

	optimizer.step();
	const auto after = policy.Forward(rows).detach();
	const auto folder = RocketForgeTests::TestTempDir();
	networks->Save(folder);
	auto restored = agent.MakeInferenceNetworks(width, actions, torch::kCPU);
	restored->Load(folder);
	EXPECT_TRUE(restored->Policy().Forward(rows).equal(after));
}

TEST(ModularEncoder, BigPadTokensAgreeAcrossDevices) {
	ROCKETFORGE_REQUIRE_CUDA();
	const int width = EntityObsLayout::Width(2), actions = 5, carSlots = 3;
	Agent agent;
	agent.ConfigureEntityEncoder(BigPadPlan());
	agent.policy.layerSizes = {12};
	auto cpu = agent.MakeInferenceNetworks(width, actions, torch::kCPU);
	auto gpu = agent.MakeInferenceNetworks(width, actions, torch::Device("cuda"));
	const auto folder = RocketForgeTests::TestTempDir();
	cpu->Save(folder);
	gpu->Load(folder);

	const auto rows = PoseRows(64, width, carSlots);
	torch::NoGradGuard guard;
	const auto expected = cpu->Policy().Forward(rows);
	EXPECT_TRUE(torch::allclose(expected, gpu->Policy().Forward(rows.to(gpu->Policy().device)).cpu(), 1e-4, 1e-5));
}

TEST(BigPadToken, HoopsFeaturesMatchEachCarsViewOfTheSixBigPads) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_HOOPS_MESHES();

	constexpr int HOOPS_PADS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT_HOOPS;
	constexpr float HOOPS_BIG_HEIGHT = 71.f;

	std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::HOOPS));
	RocketSim::Car* blue = arena->AddCar(RocketSim::Team::BLUE);
	RocketSim::Car* orange = arena->AddCar(RocketSim::Team::ORANGE);
	arena->ResetToRandomKickoff(3);

	RocketSim::CarState airborne = blue->GetState();
	airborne.pos = {900, -1400, 500};
	airborne.rotMat = RocketSim::RotMat::LookAt({0.6f, 0.7f, 0.3f}, {0.2f, -0.4f, 1});
	airborne.angVel = {1.5f, -2, 0.7f};
	blue->SetState(airborne);
	orange->controls.throttle = 1;
	orange->controls.steer = 0.6f;

	for (int pad : {0, 2, 9, 19})
		arena->GetBoostPads()[pad]->SetState({.isActive = false, .cooldown = 1.2f + pad / 10.f});

	arena->Step(15);
	RLGC::GameState state(arena.get());
	RocketForge::EntityObs obs(1);
	torch::nn::Module owner;
	const BigPadToken token(owner, RocketSim::GameMode::HOOPS);
	const TokenGroup group = BigPadToken::Group(RocketSim::GameMode::HOOPS);
	EXPECT_EQ(group.kind, GroupKind::Pads);
	EXPECT_EQ(group.count, 1);
	EXPECT_EQ(group.features, BIG_PADS * PAD_FEATURES);

	for (const RLGC::Player& player : state.players) {
		SCOPED_TRACE(player.team == RocketSim::Team::BLUE ? "blue" : "orange");
		const bool invert = player.team == RocketSim::Team::ORANGE;
		const RocketSim::PhysState self = RLGC::InvertPhys(player, invert);
		const auto& active = state.GetBoostPads(invert);
		const auto& timers = state.GetBoostPadTimers(invert);

		const RLGC::FList row = obs.BuildObs(player, state);
		const auto rows = torch::tensor(std::vector<float>(row.begin(), row.end())).unsqueeze(0);
		const auto features = token.Features(rows);
		ASSERT_EQ(features.sizes().vec(), (std::vector<int64_t>{1, 1, BIG_PADS * PAD_FEATURES}));
		int big = 0;

		for (int pad = 0; pad < HOOPS_PADS; ++pad) {
			const RocketSim::Vec location = RLGC::CommonValues::BOOST_LOCATIONS_HOOPS[pad];
			if (location.z < HOOPS_BIG_HEIGHT)
				continue;

			SCOPED_TRACE(pad);
			const RocketSim::Vec relative = self.rotMat.Dot(location - self.pos) * RLGC::AdvancedObs::POS_COEF;
			const float value = active[pad] ? 1.f : 1.f / (1.f + timers[pad]);
			const std::vector<float> expected = {value, relative.x, relative.y, relative.z, relative.Length()};
			const torch::Tensor actual = features[0][0].narrow(0, big++ * PAD_FEATURES, PAD_FEATURES);

			for (size_t i = 0; i < expected.size(); ++i)
				ASSERT_NEAR(actual[static_cast<int64_t>(i)].item<float>(), expected[i], 1e-5) << "feature " << i;
		}

		EXPECT_EQ(big, BIG_PADS);
	}
}

TEST(ModularEncoder, HoopsPadTokensSaveLoadAndRejectSoccarMismatch) {
	torch::manual_seed(11);
	const int width = EntityObsLayout::Width(2), actions = 5, carSlots = 3;
	const auto rows = PoseRows(16, width, carSlots);

	// Big-pad token on Hoops: same tensor shapes as Soccar, distinct pad layout identity.
	Agent hoopsBig;
	hoopsBig.gameMode = RocketSim::GameMode::HOOPS;
	hoopsBig.ConfigureEntityEncoder(BigPadPlan());
	hoopsBig.policy.layerSizes = {12};
	auto networks = hoopsBig.MakeInferenceNetworks(width, actions, torch::kCPU);
	const auto expected = networks->Policy().Forward(rows).detach();
	const auto folder = RocketForgeTests::TestTempDir("hoops-big-pads");
	networks->Save(folder);

	auto restored = hoopsBig.MakeInferenceNetworks(width, actions, torch::kCPU);
	restored->Load(folder);
	EXPECT_TRUE(restored->Policy().Forward(rows).equal(expected));

	Agent soccarBig;
	soccarBig.gameMode = RocketSim::GameMode::SOCCAR;
	soccarBig.ConfigureEntityEncoder(BigPadPlan());
	soccarBig.policy.layerSizes = {12};
	auto mismatched = soccarBig.MakeInferenceNetworks(width, actions, torch::kCPU);
	EXPECT_THROW(mismatched->Load(folder), std::runtime_error);

	RecentPolicyEnsemble ensemble(2);
	ensemble.SetSlot(0, *networks);
	EXPECT_TRUE(ensemble.IsCompatible(*restored));
	EXPECT_FALSE(ensemble.IsCompatible(*mismatched));

	// Modes that share Soccar's 34-pad layout keep the Soccar checkpoint layout identity.
	const auto soccarFolder = RocketForgeTests::TestTempDir("soccar-big-pads");
	mismatched->Save(soccarFolder);
	for (RocketSim::GameMode mode : {RocketSim::GameMode::HEATSEEKER, RocketSim::GameMode::SNOWDAY}) {
		Agent sharedPads;
		sharedPads.gameMode = mode;
		sharedPads.ConfigureEntityEncoder(BigPadPlan());
		sharedPads.policy.layerSizes = {12};
		auto loaded = sharedPads.MakeInferenceNetworks(width, actions, torch::kCPU);
		EXPECT_NO_THROW(loaded->Load(soccarFolder));
	}

	// Per-pad tokens on Hoops: 20 pads instead of Soccar's 34, reading the first 20 of the 34 pad slots.
	EncoderPlan perPadPlan = BigPadPlan();
	perPadPlan.input.bigPadTokens = false;
	perPadPlan.input.boostPadTokens = true;
	perPadPlan.width = 64;
	perPadPlan.layers = {
		CrossAttention{Self, InputEntitiesAndPads, 4},
		FeedForward{Self, 128},
		CrossAttention{Self, InputEntities, 4},
		FeedForward{Self, 128},
		Normalize{Self},
	};
	Agent hoopsPerPad;
	hoopsPerPad.gameMode = RocketSim::GameMode::HOOPS;
	hoopsPerPad.ConfigureEntityEncoder(perPadPlan);
	hoopsPerPad.policy.layerSizes = {12};

	auto perPad = hoopsPerPad.MakeInferenceNetworks(width, actions, torch::kCPU);
	const auto buffers = perPad->Policy().named_buffers();
	ASSERT_TRUE(buffers.contains(ENCODER + "pad_positions"));
	EXPECT_EQ(
		buffers[ENCODER + "pad_positions"].sizes().vec(),
		(std::vector<int64_t>{1, RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT_HOOPS, 3})
	);

	const auto perPadOut = perPad->Policy().Forward(rows).detach();
	const auto perPadFolder = RocketForgeTests::TestTempDir("hoops-per-pad");
	perPad->Save(perPadFolder);
	auto perPadRestored = hoopsPerPad.MakeInferenceNetworks(width, actions, torch::kCPU);
	perPadRestored->Load(perPadFolder);
	EXPECT_TRUE(perPadRestored->Policy().Forward(rows).equal(perPadOut));

	Agent soccarPerPad;
	soccarPerPad.gameMode = RocketSim::GameMode::SOCCAR;
	soccarPerPad.ConfigureEntityEncoder(perPadPlan);
	soccarPerPad.policy.layerSizes = {12};
	auto soccarPerPadNet = soccarPerPad.MakeInferenceNetworks(width, actions, torch::kCPU);
	EXPECT_THROW(soccarPerPadNet->Load(perPadFolder), std::runtime_error);

	if (torch::cuda::is_available()) {
		auto perPadGpu = hoopsPerPad.MakeInferenceNetworks(width, actions, torch::Device("cuda"));
		perPadGpu->Load(perPadFolder);
		torch::NoGradGuard guard;
		const torch::Tensor gpuRows = rows.to(perPadGpu->Policy().device);
		EXPECT_TRUE(torch::allclose(perPadOut, perPadGpu->Policy().Forward(gpuRows).cpu(), 1e-4, 1e-5));

		// Under 16-bit autocast, the fused token-input kernel embeds Hoops' 20-pad slice directly.
		const bool enableAutocast = true;
		AutocastGuard autocast(enableAutocast, at::kHalf);
		EXPECT_TRUE(torch::allclose(perPadOut, perPadGpu->Policy().Forward(gpuRows).to(at::kFloat).cpu(), 2e-2, 2e-2));
	}
}
