#include <gtest/gtest.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include "TestSupport.h"

#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>

#include <torch/cuda.h>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#endif

namespace {
	RocketForge::NetworkSet MakePolicy(const torch::Device& device, int obsSize, int numActions, float parameterOffset, bool sharedHead) {
		RocketForge::PartialModelConfig sharedConfig = {};
		if (sharedHead) {
			sharedConfig.layerSizes = { 7 };
			sharedConfig.addOutputLayer = false;
		}

		RocketForge::PartialModelConfig policyConfig = {};
		policyConfig.layerSizes = { 11, 9 };
		policyConfig.activationType = RocketForge::ModelActivationType::LEAKY_RELU;

		RocketForge::NetworkSet models({.policy = policyConfig, .sharedHead = sharedConfig}, {obsSize, numActions}, device);
		for (torch::Tensor& parameter : models.Policy().parameters())
			parameter.add_(parameterOffset);

		if (models.SharedHead()) {
			for (torch::Tensor& parameter : models.SharedHead()->parameters())
				parameter.add_(parameterOffset * 0.5f);
		}
		return models;
	}

	torch::Tensor IndependentLogits(RocketForge::NetworkSet& models, const torch::Tensor& obs) {
		return models.Policy().Forward(models.SharedHead() ? models.SharedHead()->Forward(obs) : obs);
	}
}

TEST(RecentPolicyEnsemble, MatchesIndependentPoliciesOnCpu)
{
	torch::NoGradGuard noGrad;
	torch::manual_seed(42);
	const torch::Device device(torch::kCPU);
	const int slots = 4;
	const int rows = 6;
	const int obsSize = 5;
	const int numActions = 8;

	std::vector<RocketForge::NetworkSet> models;
	RocketForge::RecentPolicyEnsemble ensemble(slots);
	for (int slot = 0; slot < slots; slot++) {
		models.push_back(MakePolicy(device, obsSize, numActions, slot * 0.01f, true));
		ensemble.SetSlot(slot, models.back());
	}

	torch::Tensor obs = torch::randn({ slots, rows, obsSize }, device);
	torch::Tensor masks = torch::rand({ slots, rows, numActions }, device).gt(0.25).to(torch::kUInt8);
	masks.select(2, 0).fill_(1);
	torch::Tensor ensembleProbs = ensemble.InferPolicyProbs(obs, masks, 0.9f, 0.001f, false);

	for (int slot = 0; slot < slots; slot++) {
		torch::Tensor expected =
			RocketForge::ModelManager::InferPolicyProbsFromModels(models[slot], obs[slot], masks[slot], 0.9f, 0.001f, false);
		ASSERT_TRUE(torch::allclose(ensembleProbs[slot], expected, 2e-5, 2e-5));
	}

	// The fourth weight slot stays allocated while the normal non-draining graph
	// executes only the three slots that currently have arena rows.
	torch::Tensor compactProbs = ensemble.InferPolicyProbs(
		obs.narrow(0, 0, 3), masks.narrow(0, 0, 3), 0.9f, 0.001f, false);
	ASSERT_TRUE(torch::allclose(compactProbs, ensembleProbs.narrow(0, 0, 3), 2e-5, 2e-5));
}

TEST(RecentPolicyEnsemble, CudaGraphReusesCaptureAfterWeightRefresh)
{
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(17);
	const torch::Device device(torch::kCUDA);
	const int slots = 4;
	const int rows = 13;
	const int obsSize = 5;
	const int numActions = 8;

	std::vector<RocketForge::NetworkSet> models;
	RocketForge::RecentPolicyEnsemble ensemble(slots);
	for (int slot = 0; slot < slots; slot++) {
		models.push_back(MakePolicy(device, obsSize, numActions, slot * 0.01f, true));
		ensemble.SetSlot(slot, models.back());
	}

	torch::Tensor obs = torch::randn({ slots, rows, obsSize }, device);
	torch::Tensor masks = torch::ones(
		{ slots, rows, numActions }, torch::TensorOptions().dtype(torch::kUInt8).device(device));
	masks.select(2, 0).zero_();
	torch::Tensor first = ensemble.InferPolicyProbs(obs, masks, 1.0f, 0.0f, true).cpu();
	torch::Tensor eagerFirst = ensemble.InferPolicyProbs(obs, masks, 1.0f, 0.0f, false).cpu();
	ASSERT_TRUE(torch::allclose(first, eagerFirst, 2e-5, 2e-5));

	RocketForge::NetworkSet replacement = MakePolicy(device, obsSize, numActions, 0.25f, true);
	ensemble.SetSlot(2, replacement);

	// Change a different action in each row so replay must read the new mask contents.
	masks.fill_(1);
	masks.scatter_(
		2,
		torch::arange(masks.size(1), masks.options().dtype(torch::kLong))
			.remainder(numActions)
			.view({1, -1, 1})
			.expand({masks.size(0), -1, 1}),
		0

	);
	torch::Tensor refreshed = ensemble.InferPolicyProbs(obs, masks, 1.0f, 0.0f, true).cpu();
	torch::Tensor expected = RocketForge::ModelManager::InferPolicyProbsFromModels(

								 replacement,
								 obs[2],
								 masks[2],
								 1.0f,
								 0.0f,
								 false
	)
								 .cpu();
	EXPECT_TRUE(refreshed.masked_select(masks.cpu().eq(0)).eq(0).all().item<bool>());
	ASSERT_TRUE(torch::allclose(refreshed[2], expected, 2e-5, 2e-5));
	ASSERT_FALSE(torch::allclose(first[2], refreshed[2], 1e-5, 1e-5));

	const RocketForge::RecentPolicyEnsembleStats stats = ensemble.GetStats();
	ASSERT_EQ(stats.captures, (uint64_t)1);
	ASSERT_TRUE(stats.replays >= 2);
	ASSERT_EQ(stats.captureFailures, (uint64_t)0);
	ASSERT_EQ(stats.graphEntries, (uint64_t)1);

	// Sampling captures a graph of its own, and the actions it returns must survive the next replay.
	const bool deterministic = false;
	const bool useCudaGraph = true;
	torch::Tensor sampled, next;

	ensemble.InferActions(obs, masks, deterministic, 1.f, &sampled, 0.f, useCudaGraph);
	const torch::Tensor original = sampled.clone();
	ensemble.InferActions(obs, masks, deterministic, 1.f, &next, 0.f, useCudaGraph);

	EXPECT_TRUE(torch::equal(sampled, original));
	EXPECT_FALSE(torch::equal(sampled, next));
	EXPECT_TRUE(masks.gather(2, next.unsqueeze(2)).all().item<bool>());
	EXPECT_EQ(ensemble.GetStats().captures, stats.captures + 1);
	EXPECT_EQ(ensemble.GetStats().captureFailures, stats.captureFailures);
#endif
}

TEST(RecentPolicyEnsemble, CudaGraphGreedyActionsMatchEagerUnderRealMasks) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(23);
	const torch::Device device(torch::kCUDA);
	const int slots = 3;
	const int rows = 21;
	const int obsSize = 5;
	const int numActions = 8;

	std::vector<RocketForge::NetworkSet> models;
	RocketForge::RecentPolicyEnsemble ensemble(slots);

	for (int slot = 0; slot < slots; slot++) {
		models.push_back(MakePolicy(device, obsSize, numActions, slot * 0.3f, true));
		ensemble.SetSlot(slot, models.back());
	}

	torch::Tensor obs = torch::randn({slots, rows, obsSize}, device);
	torch::Tensor masks = torch::rand({slots, rows, numActions}, device).gt(0.4).to(torch::kUInt8);
	masks.select(2, 1).fill_(1);

	const bool deterministic = true;
	const bool eager = false;
	const bool useCudaGraph = true;
	torch::Tensor eagerActions, graphActions;
	ensemble.InferActions(obs, masks, deterministic, 1.f, &eagerActions, 0.f, eager);
	ensemble.InferActions(obs, masks, deterministic, 1.f, &graphActions, 0.f, useCudaGraph);

	EXPECT_TRUE(torch::equal(eagerActions.cpu(), graphActions.cpu()));
	EXPECT_TRUE(masks.gather(2, graphActions.unsqueeze(2)).all().item<bool>());
	EXPECT_GE(ensemble.GetStats().captures, (uint64_t)1);
	EXPECT_EQ(ensemble.GetStats().captureFailures, (uint64_t)0);
#endif
}

TEST(RecentPolicyEnsemble, CudaGraphRunsPerSlotPoliciesSideBySideWithoutChangingResults) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(31);
	const torch::Device device(torch::kCUDA);
	const int slots = 3;
	const int rows = 37;
	const int obsSize = 5;
	const int numActions = 8;
	const bool perSlotInference = true;

	std::vector<RocketForge::NetworkSet> models;
	RocketForge::RecentPolicyEnsemble ensemble(slots, perSlotInference);

	for (int slot = 0; slot < slots; slot++) {
		models.push_back(MakePolicy(device, obsSize, numActions, slot * 0.3f, true));
		ensemble.SetSlot(slot, models.back());
	}

	ASSERT_TRUE(ensemble.UsesPerSlotInference());

	torch::Tensor obs = torch::randn({slots, rows, obsSize}, device);
	torch::Tensor masks = torch::rand({slots, rows, numActions}, device).gt(0.4).to(torch::kUInt8);
	masks.select(2, 1).fill_(1);

	const float temperature = 0.9f;
	const float minActionProbability = 0.001f;
	const bool eager = false;
	const bool useCudaGraph = true;
	const torch::Tensor eagerProbs = ensemble.InferPolicyProbs(obs, masks, temperature, minActionProbability, eager);

	// The second replay reads inputs copied into the captured buffers rather than the capture's own.
	for (int replay = 0; replay < 2; replay++) {
		const torch::Tensor graphProbs = ensemble.InferPolicyProbs(obs, masks, temperature, minActionProbability, useCudaGraph);
		EXPECT_TRUE(torch::equal(eagerProbs.cpu(), graphProbs.cpu())) << "replay " << replay;
	}

	EXPECT_EQ(ensemble.GetStats().captures, (uint64_t)1);
	EXPECT_EQ(ensemble.GetStats().captureFailures, (uint64_t)0);
#endif
}

TEST(RecentPolicyEnsemble, CudaGraphEvictsColdVariantsAfterActiveSlotChange)
{
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(23);
	const torch::Device device(torch::kCUDA);
	const int slots = 3;
	const int obsSize = 5;
	const int numActions = 8;

	std::vector<RocketForge::NetworkSet> models;
	RocketForge::RecentPolicyEnsemble ensemble(slots);
	for (int slot = 0; slot < slots; slot++) {
		models.push_back(MakePolicy(device, obsSize, numActions, slot * 0.01f, true));
		ensemble.SetSlot(slot, models.back());
	}

	// Fill every cache entry with one-slot row buckets, matching the topology
	// growth that previously made two- and three-version training permanently eager.
	for (int rows : { 1, 17, 33, 65, 129 }) {
		torch::Tensor obs = torch::randn({ 1, rows, obsSize }, device);
		torch::Tensor masks = torch::ones(
			{ 1, rows, numActions },
			torch::TensorOptions().dtype(torch::kUInt8).device(device));
		torch::Tensor graphProbs = ensemble.InferPolicyProbs(obs, masks, 1.0f, 0.0f, true).cpu();
		torch::Tensor eagerProbs = ensemble.InferPolicyProbs(obs, masks, 1.0f, 0.0f, false).cpu();
		ASSERT_TRUE(torch::allclose(graphProbs, eagerProbs, 2e-5, 2e-5));
	}

	torch::Tensor twoSlotObs = torch::randn({ 2, 13, obsSize }, device);
	torch::Tensor twoSlotMasks = torch::ones(
		{ 2, 13, numActions },
		torch::TensorOptions().dtype(torch::kUInt8).device(device));
	torch::Tensor graphProbs = ensemble.InferPolicyProbs(
		twoSlotObs, twoSlotMasks, 1.0f, 0.0f, true).cpu();
	torch::Tensor eagerProbs = ensemble.InferPolicyProbs(
		twoSlotObs, twoSlotMasks, 1.0f, 0.0f, false).cpu();
	ASSERT_TRUE(torch::allclose(graphProbs, eagerProbs, 2e-5, 2e-5));

	const RocketForge::RecentPolicyEnsembleStats stats = ensemble.GetStats();
	ASSERT_EQ(stats.captures, (uint64_t)6);
	ASSERT_EQ(stats.replays, (uint64_t)6);
	ASSERT_EQ(stats.fallbacks, (uint64_t)0);
	ASSERT_EQ(stats.captureFailures, (uint64_t)0);
	ASSERT_EQ(stats.graphEntries, (uint64_t)5);
	ASSERT_EQ(stats.graphEvictions, (uint64_t)1);
#endif
}

TEST(RecentPolicyEnsemble, PackedSlotLogitsMatchUnderCapture) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(37);
	const torch::Device device(torch::kCUDA);
	const int slots = 3;
	const int rows = 29;
	const int obsSize = 5;
	const int numActions = 8;
	const bool perSlotInference = true;

	std::vector<RocketForge::NetworkSet> models;
	RocketForge::RecentPolicyEnsemble ensemble(slots, perSlotInference);

	for (int slot = 0; slot < slots; slot++) {
		models.push_back(MakePolicy(device, obsSize, numActions, slot * 0.3f, true));
		ensemble.SetSlot(slot, models.back());
	}

	const uint32_t firstAndLast = 0b101;
	const int setSlots = 2;
	const torch::Tensor obs = torch::randn({setSlots, rows, obsSize}, device);
	const torch::Tensor eager = ensemble.PackedSlotLogits(obs, firstAndLast);
	ASSERT_EQ(eager.sizes(), torch::IntArrayRef({setSlots, rows, numActions}));

	// Captured, the set slots run on separate streams and must give the same logits.
	const c10::cuda::CUDAStream stream = c10::cuda::getStreamFromPool();
	torch::Tensor captured;
	at::cuda::CUDAGraph graph;
	{
		const c10::cuda::CUDAStreamGuard guard(stream);
		ensemble.PackedSlotLogits(obs, firstAndLast);
		graph.capture_begin();
		captured = ensemble.PackedSlotLogits(obs, firstAndLast);
		graph.capture_end();
		graph.replay();
	}

	torch::cuda::synchronize();
	EXPECT_TRUE(torch::equal(eager.cpu(), captured.cpu()));
#endif
}

TEST(RecentPolicyEnsemble, PackedSlotLogitsMatchesIndependentPoliciesForDenseAndPerSlot) {
	torch::NoGradGuard noGrad;
	torch::manual_seed(53);
	const torch::Device cpu(torch::kCPU);
	constexpr int slots = 4, rows = 9, features = 5, actions = 8;

	constexpr bool withSharedHead = true;
	std::vector<RocketForge::NetworkSet> models;

	for (int slot = 0; slot < slots; ++slot)
		models.push_back(MakePolicy(cpu, features, actions, slot * 0.2f, withSharedHead));

	const torch::Tensor packedObs = torch::randn({2, rows, features}, cpu);
	constexpr uint32_t secondAndFourth = 0b1010;

	for (bool perSlot : {false, true}) {
		SCOPED_TRACE(perSlot ? "perSlot" : "dense");
		RocketForge::RecentPolicyEnsemble ensemble(slots, perSlot);
		for (int slot = 0; slot < slots; ++slot)
			ensemble.SetSlot(slot, models[slot]);

		const torch::Tensor packed = ensemble.PackedSlotLogits(packedObs, secondAndFourth);
		ASSERT_EQ(packed.sizes(), torch::IntArrayRef({2, rows, actions}));

		const int second = 1, fourth = 3;
		EXPECT_TRUE(torch::allclose(packed[0], IndependentLogits(models[second], packedObs[0]), 2e-5, 2e-5));
		EXPECT_TRUE(torch::allclose(packed[1], IndependentLogits(models[fourth], packedObs[1]), 2e-5, 2e-5));

		// Input count mismatch or invalid masks throw.
		EXPECT_THROW(ensemble.PackedSlotLogits(packedObs, 0b0010), std::invalid_argument);
		EXPECT_THROW(ensemble.PackedSlotLogits(packedObs, 0), std::invalid_argument);
		EXPECT_THROW(ensemble.PackedSlotLogits(packedObs, 0b10000), std::invalid_argument);
	}
}
