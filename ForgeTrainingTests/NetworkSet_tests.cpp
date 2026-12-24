#include "TestSupport.h"
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <set>

using namespace RocketForge;
using RocketForge::Model;
using torch::Tensor;

namespace {
	/** Dense policy and critic, behind a dense shared head when shared is set. */
	NetworkSetConfig DenseConfig(bool shared) {
		NetworkSetConfig config;
		config.policy.layerSizes = {7, 5};
		config.critic.layerSizes = {9, 6};

		if (shared) {
			config.sharedHead.layerSizes = {8};
			config.sharedHead.addOutputLayer = false;
		}

		return config;
	}
}

TEST(NetworkSet, SavesAndRestoresTheNetworksItOwns) {
	torch::NoGradGuard guard;
	const NetworkShape
		shape{.obsSize = 10, .numActions = 4, .criticOutputs = 1, .criticNetworks = 2, .valueTrunk = true, .histogramBins = 7};

	const auto config = DenseConfig(true);
	NetworkSet source(config, shape, torch::kCPU);

	ASSERT_EQ(source.CriticNetworkCount(), 2);
	ASSERT_NE(source.Critic(0), source.Critic(1));
	EXPECT_FALSE(source.Critic(0)->CopyParams().equal(source.Critic(1)->CopyParams()));
	EXPECT_EQ(source.ValueTrunk()->config.numInputs, 8);
	EXPECT_EQ(source.Critic()->config.numInputs, 9);
	EXPECT_EQ(source.Critic(2), nullptr);

	const auto folder = RocketForgeTests::TestTempDir("network_set_roundtrip");
	source.Save(folder);
	std::set<std::string> files;
	for (const auto& entry : std::filesystem::directory_iterator(folder))
		files.insert(entry.path().filename().string());
	EXPECT_EQ(files, (std::set<std::string>{"SHARED_HEAD.lt", "POLICY.lt", "CRITIC_TRUNK.lt", "CRITIC.lt", "CRITIC2.lt", "HLG.lt"}));

	NetworkSet restored(config, shape, torch::kCPU);
	const Tensor originalCritic = restored.Critic()->CopyParams();
	const bool includeCritic = false;
	restored.Load(folder, includeCritic);
	EXPECT_TRUE(restored.Policy().CopyParams().equal(source.Policy().CopyParams()));
	EXPECT_TRUE(restored.Critic()->CopyParams().equal(originalCritic));

	restored.Load(folder);
	for (Model* model : source.Models())
		EXPECT_TRUE(model->CopyParams().equal(restored.Find(model->modelName)->CopyParams()));

	NetworkSet incompatible(DenseConfig(false), shape, torch::kCPU);
	EXPECT_THROW(incompatible.Load(folder), std::runtime_error);
}

TEST(NetworkSet, ReusingAnActorFolderReplacesItsSharedHeadLayout) {
	const auto folder = RocketForgeTests::TestTempDir("reused-actor");
	NetworkSet shared(DenseConfig(true), {10, 4}, torch::kCPU);
	shared.Save(folder);

	const auto config = DenseConfig(false);
	NetworkSet independent(config, {10, 4}, torch::kCPU);
	independent.Save(folder);
	NetworkSet restored(config, {10, 4}, torch::kCPU);
	restored.Load(folder);
	EXPECT_TRUE(torch::equal(restored.Policy().CopyParams(), independent.Policy().CopyParams()));
}

TEST(NetworkSet, ActorSnapshotHasIndependentWeightsAndOnlyPolicyInputs) {
	torch::NoGradGuard guard;
	auto config = DenseConfig(true);
	config.inference.temperature = 0.75f;
	config.inference.minActionProbability = 0.02f;

	const NetworkShape
		shape{.obsSize = 10, .numActions = 4, .criticOutputs = 1, .criticNetworks = 2, .valueTrunk = true, .histogramBins = 7};
	NetworkSet source(config, shape, torch::kCPU);

	auto copy = source.ClonePolicy();
	EXPECT_EQ(copy.CriticNetworkCount(), 0);
	EXPECT_EQ(copy.Models().size(), 2);

	const Tensor rows = torch::randn({5, 10});
	Tensor masks = torch::ones({5, 4}, torch::kBool);
	masks.select(1, 1).fill_(false);
	const Tensor probs = copy.PolicyProbs(copy.SharedFeatures(rows), masks);
	EXPECT_TRUE(probs.equal(RocketForge::ModelManager::InferPolicyProbsFromModels(source, rows, masks, 0.75f, 0.02f)));

	auto taps = copy.PolicyWithActivations(rows);
	std::vector<Tensor> reference;
	auto features = source.SharedHead()->ForwardWithActivations(rows, reference);
	auto logits = source.Policy().ForwardWithActivations(features, reference);
	EXPECT_TRUE(taps.logits.equal(logits));
	ASSERT_EQ(taps.hidden.size(), reference.size());
	for (size_t i = 0; i < reference.size(); ++i)
		EXPECT_TRUE(taps.hidden[i].equal(reference[i]));

	source.Policy().parameters().back().add_(1);
	EXPECT_FALSE(copy.Policy().CopyParams().equal(source.Policy().CopyParams()));
	EXPECT_FALSE(copy.Policy().parameters().front().requires_grad());
}

TEST(NetworkSet, EntityAffineReachesOnlyRawObservationReaders) {
	const int width = EntityObsLayout::Width(1);
	const Tensor affine = torch::stack({torch::ones({EntityObsLayout::CARS_BEGIN}), torch::full({EntityObsLayout::CARS_BEGIN}, 2.f)});

	for (bool shared : {false, true}) {
		for (bool trunk : {false, true}) {
			auto config = DenseConfig(shared);
			auto& encoder = shared ? config.sharedHead : config.policy;
			encoder.encoder = RocketForge::Entity::EncoderPlan{
				.width = 8,
				.layers = {RocketForge::Entity::CrossAttention{RocketForge::Entity::Tokens::Self, RocketForge::Entity::Tokens::Field, 2}}
			};
			const NetworkShape
				shape{.obsSize = width, .numActions = 4, .criticOutputs = 1, .criticNetworks = 2, .valueTrunk = trunk, .histogramBins = 5};
			NetworkSet networks(config, shape, torch::kCPU);
			networks.SetInputAffine(affine);

			// The shared head reads the raw observation when there is one.
			// Otherwise the policy does, and so does the value trunk or, without one, every critic.
			for (Model* model : networks.Models()) {
				const bool raw = model == networks.SharedHead() ||
					(!shared && (model == &networks.Policy() || model == networks.ValueTrunk() || !trunk));
				EXPECT_EQ(model->GetInputAffine().defined(), raw) << model->modelName;
				if (raw)
					EXPECT_TRUE(model->GetInputAffine().equal(affine));
			}
		}
	}
}

TEST(PerSlotOpponentInference, UsesOnlyThePolicyPathAndCanForceDenseSlots) {
	auto config = DenseConfig(false);
	config.critic.encoder = RocketForge::Entity::EncoderPlan{
		.width = 8,
		.layers = {RocketForge::Entity::CrossAttention{RocketForge::Entity::Tokens::Self, RocketForge::Entity::Tokens::Field, 2}}
	};
	EXPECT_FALSE(ResolvePerSlotOpponentInference(config));
	config.policy.encoder = RocketForge::Entity::EncoderPlan{
		.width = 8,
		.layers = {RocketForge::Entity::CrossAttention{RocketForge::Entity::Tokens::Self, RocketForge::Entity::Tokens::Field, 2}}
	};
	EXPECT_TRUE(ResolvePerSlotOpponentInference(config));
	config.inference.perSlotOpponentInference = false;
	EXPECT_THROW(ResolvePerSlotOpponentInference(config), std::invalid_argument);

	config = DenseConfig(true);
	config.inference.perSlotOpponentInference = true;
	EXPECT_TRUE(ResolvePerSlotOpponentInference(config));

	torch::NoGradGuard guard;
	const bool perSlotInference = true;
	RocketForge::RecentPolicyEnsemble stacked(2, !perSlotInference), separate(2, perSlotInference);

	for (int slot = 0; slot < 2; ++slot) {
		NetworkSet actor(config, {10, 4}, torch::kCPU);
		stacked.SetSlot(slot, actor);
		separate.SetSlot(slot, actor);
	}

	EXPECT_FALSE(stacked.UsesPerSlotInference());
	EXPECT_TRUE(separate.UsesPerSlotInference());

	const Tensor rows = torch::randn({2, 3, 10});
	const Tensor masks = torch::ones({2, 3, 4}, torch::kBool);
	EXPECT_TRUE(torch::allclose(stacked.InferPolicyProbs(rows, masks, 1.f), separate.InferPolicyProbs(rows, masks, 1.f), 1e-6, 1e-6));
}

TEST(PerSlotOpponentInference, DenseSlotCopiesPreserveTheTrainingRandomStream) {
	for (bool sharedAttention : {false, true}) {
		auto config = DenseConfig(true);
		if (sharedAttention)
			config.sharedHead.encoder = RocketForge::Entity::EncoderPlan{
				.width = 8,
				.layers = {RocketForge::Entity::CrossAttention{RocketForge::Entity::Tokens::Self, RocketForge::Entity::Tokens::Field, 2}}
			};
		const NetworkSet actor(config, {EntityObsLayout::Width(1), 4}, torch::kCPU);
		const bool perSlotInference = true;
		RocketForge::RecentPolicyEnsemble ensemble(1, perSlotInference);

		// A dense slot is copied without drawing from the global generator.
		// An attention shared head draws only what its empty clone does.
		torch::manual_seed(482);
		if (sharedAttention)
			actor.SharedHead()->MakeEmptyClone();
		const auto expected = torch::rand({16});
		torch::manual_seed(482);
		ensemble.SetSlot(0, actor);
		EXPECT_TRUE(torch::equal(torch::rand({16}), expected));
	}
}
