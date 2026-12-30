#include <gtest/gtest.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include "TestSupport.h"

#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/Networks/Encoders/EncoderRegistry.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>

#include <ATen/ops/index_select.h>
#include <torch/cuda.h>
#include <chrono>
#include <future>
#include <latch>
#include <limits>
#include <vector>
#ifdef RG_CUDA_SUPPORT
#include <RocketForgeInference/Inference/CudaCapture.h>
#include <RocketForgeInference/Inference/ExclusiveCudaStream.h>
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <cuda_runtime_api.h>
#endif

namespace {
	/** Reads a value back to the host in every pass, which works on its own but not while a graph is captured. */
	class HostReadingEncoderImpl : public torch::nn::Module, public RocketForge::Encoder {
	public:
		static constexpr const char* NAME = "TestHostReading";
		static constexpr int WIDTH = 4;

		static RocketForge::EncoderShape Describe(const nlohmann::json&) { return {.outputWidth = WIDTH, .normalizedPrefix = WIDTH}; }

		explicit HostReadingEncoderImpl(const RocketForge::EncoderBuild&) {}

		torch::Tensor forward(torch::Tensor rows) { return rows.narrow(1, 0, WIDTH) * (rows.abs().max().item<float>() + 1); }

		torch::Tensor ForwardWithActivations(torch::Tensor rows, std::vector<torch::Tensor>&) override { return forward(std::move(rows)); }
	};

	TORCH_MODULE(HostReadingEncoder);
}

REGISTER_ENCODER(HostReadingEncoderImpl::NAME, HostReadingEncoder)

TEST(ModelManager, CudaGraphBatchCapacityMatchesRuntimeBuckets)
{
	ASSERT_EQ(RocketForge::ModelManager::GetCudaGraphBatchCapacity(0, RocketForge::CudaGraphBatchPolicy::PowerOfTwo), (int64_t)0);
	ASSERT_EQ(RocketForge::ModelManager::GetCudaGraphBatchCapacity(1, RocketForge::CudaGraphBatchPolicy::PowerOfTwo), (int64_t)16);
	ASSERT_EQ(RocketForge::ModelManager::GetCudaGraphBatchCapacity(17, RocketForge::CudaGraphBatchPolicy::PowerOfTwo), (int64_t)32);
	ASSERT_EQ(RocketForge::ModelManager::GetCudaGraphBatchCapacity(17, RocketForge::CudaGraphBatchPolicy::Exact), (int64_t)17);
}

TEST(ModelManager, CudaGraphDeterministicPolicyMatchesEager) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(123);

	const int obsSize = 4;
	const int numActions = 5;
	const bool noGraph = false;
	const bool useGraph = true;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 16 };

	RocketForge::NetworkSet models({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);

	torch::Tensor obs = torch::randn({ 16, obsSize }, device);
	torch::Tensor actionMasks = torch::ones({ 16, numActions }, torch::TensorOptions().dtype(torch::kUInt8).device(device));

	torch::Tensor eagerProbs = RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, noGraph).cpu();

	RocketForge::ModelManager::ResetCudaGraphStats();
	torch::Tensor graphProbs = RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, useGraph).cpu();

	torch::Tensor eagerActions;
	torch::Tensor graphActions;
	torch::Tensor eagerLogProbs, graphLogProbs;
	const bool deterministic = true;
	RocketForge::ModelManager::InferActionsFromModels(
		models,
		obs,
		actionMasks,
		deterministic,
		1.0f,
		&eagerActions,
		&eagerLogProbs,
		0.0f,
		noGraph
	);
	RocketForge::ModelManager::InferActionsFromModels(
		models,
		obs,
		actionMasks,
		deterministic,
		1.0f,
		&graphActions,
		&graphLogProbs,
		0.0f,
		useGraph
	);

	RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();

	ASSERT_TRUE(torch::allclose(eagerProbs, graphProbs, 1e-5, 1e-5));
	ASSERT_TRUE(torch::equal(eagerActions.cpu(), graphActions.cpu()));
	ASSERT_TRUE(eagerLogProbs.defined());
	ASSERT_TRUE(graphLogProbs.defined());
	EXPECT_TRUE(torch::allclose(eagerLogProbs.cpu(), eagerProbs.gather(1, eagerActions.cpu().unsqueeze(1)).flatten().log()));
	EXPECT_TRUE(torch::allclose(graphLogProbs.cpu(), graphProbs.gather(1, graphActions.cpu().unsqueeze(1)).flatten().log()));
	ASSERT_TRUE(stats.captures >= 1);
	ASSERT_TRUE(stats.replays >= 2);
	ASSERT_EQ(stats.captureFailures, (uint64_t)0);
#endif
}

TEST(ModelManager, ConcurrentReplaysKeepEachCallersInputsAndResults) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;

	const torch::Device device(torch::kCUDA);
	RocketForge::PartialModelConfig policy;
	policy.layerSizes = {16};
	RocketForge::NetworkSet models({.policy = policy}, {4, 5}, device);

	const auto obs = torch::randn({16, 4}, device);
	const auto otherObs = -obs;

	const auto left = torch::ones({16, 5}, obs.options().dtype(torch::kUInt8));
	const auto right = torch::ones_like(left);
	left.select(1, 0).zero_();
	right.select(1, 4).zero_();

	auto infer = [&](const torch::Tensor& states, const torch::Tensor& mask, bool capture) {
		return RocketForge::ModelManager::InferPolicyProbsFromModels(models, states, mask, 1.f, 0.f, capture);
	};

	const bool eager = false, captured = true;
	const auto expectedLeft = infer(obs, left, eager).cpu();
	const auto expectedRight = infer(otherObs, right, eager).cpu();
	infer(obs, left, captured).cpu();

	const auto before = RocketForge::ModelManager::GetCudaGraphStats();

	std::latch ready(2);
	auto run = [&](torch::Tensor states, torch::Tensor masks) {
		ready.arrive_and_wait();

		torch::NoGradGuard workerGuard;
		const auto workerStream = c10::cuda::getStreamFromPool();
		c10::cuda::CUDAStreamGuard stream(workerStream);

		std::vector<torch::Tensor> results;

		for (int i = 0; i < 8; ++i)
			results.push_back(infer(states, masks, captured));

		workerStream.synchronize();
		return results;
	};
	auto first = std::async(std::launch::async, run, obs, left);
	auto secondResults = run(otherObs, right);
	auto firstResults = first.get();

	for (const auto& rows : firstResults)
		EXPECT_TRUE(torch::allclose(rows.cpu(), expectedLeft, 1e-5, 1e-6));

	for (const auto& rows : secondResults)
		EXPECT_TRUE(torch::allclose(rows.cpu(), expectedRight, 1e-5, 1e-6));

	const auto after = RocketForge::ModelManager::GetCudaGraphStats();
	EXPECT_EQ(after.captures, before.captures);
	EXPECT_EQ(after.captureFailures, before.captureFailures);
	EXPECT_EQ(after.replays - before.replays, 16u);
#endif
}

TEST(ModelManager, CudaGraphRecapturesAfterModelSetReuse) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;

	const int obsSize = 4;
	const int numActions = 5;
	const bool noGraph = false;
	const bool useGraph = true;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 16 };

	torch::Tensor obs = torch::randn({ 16, obsSize }, device);
	torch::Tensor actionMasks = torch::ones({ 16, numActions }, torch::TensorOptions().dtype(torch::kUInt8).device(device));

	// Capture a graph for the first set of weights, then free the models.
	torch::manual_seed(123);
	RocketForge::NetworkSet models({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);

	torch::Tensor firstEagerProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, noGraph).cpu();
	RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, useGraph);

	models = {};

	// Reusing the same NetworkSet object must capture the replacement weights.
	torch::manual_seed(456);
	models = RocketForge::NetworkSet({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);

	torch::Tensor secondEagerProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, noGraph).cpu();
	torch::Tensor secondGraphProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, useGraph).cpu();

	ASSERT_TRUE(torch::allclose(secondGraphProbs, secondEagerProbs, 1e-5, 1e-5));
	ASSERT_FALSE(torch::allclose(firstEagerProbs, secondEagerProbs, 1e-5, 1e-5));
#endif
}

TEST(ModelManager, CudaGraphCacheEvictsFreedModels) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(123);

	const int obsSize = 4;
	const int numActions = 5;
	const bool useGraph = true;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 16 };

	RocketForge::NetworkSet models({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);

	torch::Tensor obs = torch::randn({ 16, obsSize }, device);
	torch::Tensor actionMasks = torch::ones({ 16, numActions }, torch::TensorOptions().dtype(torch::kUInt8).device(device));

	const uint64_t entriesBefore = RocketForge::ModelManager::GetCudaGraphStats().cacheEntries;
	RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, useGraph);
	ASSERT_TRUE(RocketForge::ModelManager::GetCudaGraphStats().cacheEntries > entriesBefore);

	models = {};
	ASSERT_EQ(RocketForge::ModelManager::GetCudaGraphStats().cacheEntries, entriesBefore);
#endif
}

TEST(ModelManager, CudaGraphTwoModelSetsKeepSeparateGraphs) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;

	const int obsSize = 4;
	const int numActions = 5;
	const bool noGraph = false;
	const bool useGraph = true;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 16 };

	torch::Tensor obs = torch::randn({ 16, obsSize }, device);
	torch::Tensor actionMasks = torch::ones({ 16, numActions }, torch::TensorOptions().dtype(torch::kUInt8).device(device));

	// Two live model sets with different weights, mirroring the learner-vs-opponent
	// inference pattern during trainAgainstRecentVersions iterations.
	torch::manual_seed(123);
	RocketForge::NetworkSet learnerModels({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);

	torch::manual_seed(456);
	RocketForge::NetworkSet opponentModels({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);

	torch::Tensor learnerEagerProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(learnerModels, obs, actionMasks, 1.0f, 0.0f, noGraph).cpu();
	torch::Tensor opponentEagerProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(opponentModels, obs, actionMasks, 1.0f, 0.0f, noGraph).cpu();

	torch::Tensor learnerGraphProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(learnerModels, obs, actionMasks, 1.0f, 0.0f, useGraph).cpu();
	torch::Tensor opponentGraphProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(opponentModels, obs, actionMasks, 1.0f, 0.0f, useGraph).cpu();

	ASSERT_TRUE(torch::allclose(learnerGraphProbs, learnerEagerProbs, 1e-5, 1e-5));
	ASSERT_TRUE(torch::allclose(opponentGraphProbs, opponentEagerProbs, 1e-5, 1e-5));
	ASSERT_FALSE(torch::allclose(learnerEagerProbs, opponentEagerProbs, 1e-5, 1e-5));
#endif
}

TEST(ModelManager, CudaGraphStochasticPolicySamplesOnCuda) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(123);

	const int obsSize = 4;
	const int numActions = 5;
	const bool deterministic = false;
	const bool useGraph = true;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 16 };

	RocketForge::NetworkSet models({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);

	torch::Tensor obs = torch::randn({ 32, obsSize }, device);
	torch::Tensor actionMasks = torch::ones({ 32, numActions }, torch::TensorOptions().dtype(torch::kUInt8).device(device));
	actionMasks.index_put_({ torch::indexing::Slice(), 0 }, 0);

	torch::Tensor actions;
	torch::Tensor logProbs;
	RocketForge::ModelManager::ResetCudaGraphStats();
	RocketForge::ModelManager::InferActionsFromModels(models, obs, actionMasks, deterministic, 1.0f, &actions, &logProbs, 0.0f, useGraph);
	const torch::Tensor firstActions = actions;
	const torch::Tensor saved = actions.clone();
	RocketForge::ModelManager::InferActionsFromModels(models, obs, actionMasks, deterministic, 1.0f, &actions, &logProbs, 0.0f, useGraph);
	torch::cuda::synchronize();

	torch::Tensor chosenMask = actionMasks.gather(1, actions.view({ -1, 1 })).flatten();
	RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();

	EXPECT_TRUE(torch::equal(firstActions, saved));
	EXPECT_FALSE(torch::equal(actions, saved));

	const bool eager = false;
	const auto probs = RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.f, 0.f, eager);
	EXPECT_TRUE(torch::allclose(logProbs, probs.gather(1, actions.unsqueeze(1)).flatten().log()));

	ASSERT_TRUE(actions.is_cuda());
	ASSERT_TRUE(logProbs.is_cuda());
	ASSERT_TRUE(torch::all(chosenMask.cpu().to(torch::kBool)).item<bool>());
	ASSERT_TRUE(torch::all(torch::isfinite(logProbs.cpu())).item<bool>());
	ASSERT_TRUE(stats.captures >= 1);

	ASSERT_TRUE(stats.replays >= 2);
	ASSERT_EQ(stats.fallbacks, (uint64_t)0);
	ASSERT_EQ(stats.captureFailures, (uint64_t)0);
#endif
}

TEST(ModelManager, CudaGraphPowerOfTwoBucketsMatchEager) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(123);

	const int obsSize = 4;
	const int numActions = 5;
	const torch::Device device = torch::Device(torch::kCUDA);

	for (bool addLayerNorm : { false, true }) {
		RocketForge::PartialModelConfig policyConfig = {};
		policyConfig.layerSizes = { 16, 16 };

		RocketForge::NetworkSet models({.policy = policyConfig, .addLayerNorm = addLayerNorm}, {obsSize, numActions}, device);
		RocketForge::ModelManager::ClearCudaGraphCache();
		RocketForge::ModelManager::ResetCudaGraphStats();

		// Seventeen and thirty-two rows share the thirty-two-row graph bucket. This exercises both the
		// padded prefix and the full bucket without capturing a second graph.
		for (int64_t batchSize : { 17, 32 }) {
			torch::Tensor obs = torch::randn({ batchSize, obsSize }, device);
			torch::Tensor actionMasks = torch::ones(
				{ batchSize, numActions },
				torch::TensorOptions().dtype(torch::kUInt8).device(device)
			);
			actionMasks.index_put_({ torch::indexing::Slice(), 0 }, 0);

			torch::Tensor eagerProbs =
				RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, false).cpu();
			torch::Tensor graphProbs =
				RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, true).cpu();

			ASSERT_EQ(graphProbs.size(0), batchSize);
			ASSERT_TRUE(torch::allclose(eagerProbs, graphProbs, 1e-5, 1e-5));
		}

		RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();
		ASSERT_EQ(stats.captures, (uint64_t)1);
		ASSERT_EQ(stats.replays, (uint64_t)2);
		ASSERT_EQ(stats.cacheEntries, (uint64_t)1);
		ASSERT_EQ(stats.fallbacks, (uint64_t)0);
		ASSERT_EQ(stats.captureFailures, (uint64_t)0);
	}
#endif
}

TEST(ModelManager, CudaGraphExactBatchesCaptureSeparately) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(123);

	const int obsSize = 4;
	const int numActions = 5;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 16, 16 };

	RocketForge::NetworkSet models({.policy = policyConfig}, {obsSize, numActions}, device);
	RocketForge::ModelManager::ClearCudaGraphCache();
	RocketForge::ModelManager::ResetCudaGraphStats();

	for (int64_t batchSize : { 17, 32 }) {
		torch::Tensor obs = torch::randn({ batchSize, obsSize }, device);
		torch::Tensor actionMasks = torch::ones(
			{ batchSize, numActions },
			torch::TensorOptions().dtype(torch::kUInt8).device(device)
		);
		actionMasks.index_put_({ torch::indexing::Slice(), 0 }, 0);

		torch::Tensor eagerProbs = RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, false).cpu();
		torch::Tensor graphProbs = RocketForge::ModelManager::InferPolicyProbsFromModels(
									   models,
									   obs,
									   actionMasks,
									   1.0f,
									   0.0f,
									   true,
									   RocketForge::CudaGraphBatchPolicy::Exact
		)
									   .cpu();

		ASSERT_TRUE(torch::allclose(eagerProbs, graphProbs, 1e-5, 1e-5));
	}

	RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();
	ASSERT_EQ(stats.captures, (uint64_t)2);
	ASSERT_EQ(stats.replays, (uint64_t)2);
	ASSERT_EQ(stats.cacheEntries, (uint64_t)2);
	ASSERT_EQ(stats.fallbacks, (uint64_t)0);
	ASSERT_EQ(stats.captureFailures, (uint64_t)0);
#endif
}

TEST(ModelManager, CudaGraphPersistentInputsReplayWithoutStagingCopy) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(123);

	const int obsSize = 4;
	const int numActions = 5;
	const int64_t batchSize = 32;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 16, 16 };

	RocketForge::NetworkSet models({.policy = policyConfig}, {obsSize, numActions}, device);
	RocketForge::ModelManager::ClearCudaGraphCache();
	RocketForge::ModelManager::ResetCudaGraphStats();

	torch::Tensor persistentObs = torch::empty({ batchSize, obsSize }, device);
	torch::Tensor persistentMasks = torch::empty(
		{ batchSize, numActions },
		torch::TensorOptions().dtype(torch::kUInt8).device(device));

	for (int replay = 0; replay < 2; replay++) {
		persistentObs.copy_(torch::randn_like(persistentObs));
		persistentMasks.fill_(1);
		persistentMasks.index_put_({ torch::indexing::Slice(), replay }, 0);

		torch::Tensor eagerProbs =
			RocketForge::ModelManager::InferPolicyProbsFromModels(models, persistentObs, persistentMasks, 1.0f, 0.0f, false).cpu();
		torch::Tensor graphProbs = RocketForge::ModelManager::InferPolicyProbsFromModels(
									   models,
									   persistentObs,
									   persistentMasks,
									   1.0f,
									   0.0f,
									   true,
									   RocketForge::CudaGraphBatchPolicy::Exact,
									   true
		)
									   .cpu();

		ASSERT_TRUE(torch::allclose(eagerProbs, graphProbs, 1e-5, 1e-5));
	}

	RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();
	ASSERT_EQ(stats.captures, (uint64_t)1);
	ASSERT_EQ(stats.replays, (uint64_t)2);
	ASSERT_EQ(stats.persistentInputReplays, (uint64_t)2);
	ASSERT_EQ(stats.fallbacks, (uint64_t)0);
	ASSERT_EQ(stats.captureFailures, (uint64_t)0);
#endif
}

TEST(ModelManager, CapturedActionsRespectPersistentMaskViewStrides) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;

	const torch::Device device(torch::kCUDA);
	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = {8};
	RocketForge::NetworkSet models({.policy = policyConfig}, {4, 4}, device);
	torch::Tensor obs = torch::zeros({4, 4}, device);
	torch::Tensor masks = torch::eye(4, device).roll(1, 1).to(torch::kUInt8);

	// Both views have the same address and shape, but permit different actions for each row.
	const bool deterministic = true, useGraph = true, persistent = true;
	RocketForge::ModelManager::ResetCudaGraphStats();

	for (const auto& view : {masks, masks.t(), masks}) {
		torch::Tensor actions;

		RocketForge::ModelManager::InferActionsFromModels(
			models,
			obs,

			view,
			deterministic,
			1.f,
			&actions,
			nullptr,

			0.f,
			useGraph,
			RocketForge::CudaGraphBatchPolicy::Exact,
			persistent
		);

		EXPECT_TRUE(torch::equal(actions, view.argmax(1)));
	}

	const auto stats = RocketForge::ModelManager::GetCudaGraphStats();
	EXPECT_EQ(stats.captures, 2u);
	EXPECT_EQ(stats.replays, 3u);
	EXPECT_EQ(stats.fallbacks, 0u);
#endif
}

TEST(ModelManager, CudaGraphPersistentBucketAcceptsGatheredSubsets) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(321);

	const int obsSize = 4;
	const int numActions = 5;
	const int64_t sourceRows = 48;
	const int64_t bucketSize = 32;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 16, 16 };

	RocketForge::NetworkSet models({.policy = policyConfig}, {obsSize, numActions}, device);
	RocketForge::ModelManager::ClearCudaGraphCache();
	RocketForge::ModelManager::ResetCudaGraphStats();

	torch::Tensor sourceObs = torch::randn({ sourceRows, obsSize }, device);
	torch::Tensor sourceMasks = torch::ones(
		{ sourceRows, numActions },
		torch::TensorOptions().dtype(torch::kUInt8).device(device));
	torch::Tensor persistentObs = torch::zeros({ bucketSize, obsSize }, device);
	torch::Tensor persistentMasks = torch::ones(
		{ bucketSize, numActions },
		torch::TensorOptions().dtype(torch::kUInt8).device(device));

	for (int replay = 0; replay < 2; replay++) {
		torch::Tensor indices = replay == 0
			? torch::arange(0, 23, torch::TensorOptions().dtype(torch::kInt64).device(device))
			: torch::arange(17, 40, torch::TensorOptions().dtype(torch::kInt64).device(device));
		const int64_t activeRows = indices.size(0);
		torch::Tensor activeObs = persistentObs.narrow(0, 0, activeRows);
		torch::Tensor activeMasks = persistentMasks.narrow(0, 0, activeRows);
		at::index_select_out(activeObs, sourceObs, 0, indices);
		at::index_select_out(activeMasks, sourceMasks, 0, indices);

		torch::Tensor eagerProbs = RocketForge::ModelManager::InferPolicyProbsFromModels(
									   models,
									   sourceObs.index_select(0, indices),
									   sourceMasks.index_select(0, indices),
									   1.0f,
									   0.0f,
									   false
		)
									   .cpu();
		torch::Tensor graphProbs = RocketForge::ModelManager::InferPolicyProbsFromModels(
									   models,
									   persistentObs,
									   persistentMasks,
									   1.0f,
									   0.0f,
									   true,
									   RocketForge::CudaGraphBatchPolicy::Exact,
									   true
		)
									   .narrow(0, 0, activeRows)
									   .cpu();

		ASSERT_TRUE(torch::allclose(eagerProbs, graphProbs, 1e-5, 1e-5));
	}

	RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();
	ASSERT_EQ(stats.captures, (uint64_t)1);
	ASSERT_EQ(stats.replays, (uint64_t)2);
	ASSERT_EQ(stats.persistentInputReplays, (uint64_t)2);
	ASSERT_EQ(stats.fallbacks, (uint64_t)0);
	ASSERT_EQ(stats.captureFailures, (uint64_t)0);
#endif
}

TEST(ModelManager, CudaGraphSmallBatchesShareMinimumBucketAndLargeBatchStaysGraphed) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;

	const int obsSize = 4;
	const int numActions = 5;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 8 };

	RocketForge::NetworkSet models({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);
	RocketForge::ModelManager::ClearCudaGraphCache();
	RocketForge::ModelManager::ResetCudaGraphStats();

	for (int64_t batchSize : { 1, 8, 16, 2049 }) {
		torch::Tensor obs = torch::randn({ batchSize, obsSize }, device);
		torch::Tensor actionMasks = torch::ones(
			{ batchSize, numActions },
			torch::TensorOptions().dtype(torch::kUInt8).device(device)
		);
		torch::Tensor eagerProbs = RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, false).cpu();
		torch::Tensor fallbackProbs =
			RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, 1.0f, 0.0f, true).cpu();

		ASSERT_TRUE(torch::allclose(eagerProbs, fallbackProbs, 1e-5, 1e-5));
	}

	RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();
	ASSERT_EQ(stats.cacheEntries, (uint64_t)2);
	ASSERT_EQ(stats.captures, (uint64_t)2);
	ASSERT_EQ(stats.replays, (uint64_t)4);
	ASSERT_EQ(stats.fallbacks, (uint64_t)0);
#endif
}

TEST(ModelManager, CudaGraphVariantLimitFallsBackWithoutGrowingCache) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	torch::manual_seed(123);

	const int obsSize = 4;
	const int numActions = 5;
	const int maxVariantsPerPolicy = 8;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 8 };

	RocketForge::NetworkSet models({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);
	RocketForge::ModelManager::ClearCudaGraphCache();
	RocketForge::ModelManager::ResetCudaGraphStats();

	const int64_t batchSize = 16;
	torch::Tensor obs = torch::randn({ batchSize, obsSize }, device);
	torch::Tensor actionMasks = torch::ones(
		{ batchSize, numActions },
		torch::TensorOptions().dtype(torch::kUInt8).device(device)
	);
	for (int variant = 0; variant < maxVariantsPerPolicy; variant++) {
		const float temperature = 0.5f + 0.1f * variant;
		torch::Tensor probs = RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, temperature, 0.0f, true);
		ASSERT_EQ(probs.size(0), batchSize);
	}

	RocketForge::CudaGraphStats atLimit = RocketForge::ModelManager::GetCudaGraphStats();
	ASSERT_EQ(atLimit.captures, (uint64_t)maxVariantsPerPolicy);
	ASSERT_EQ(atLimit.cacheEntries, (uint64_t)maxVariantsPerPolicy);
	ASSERT_EQ(atLimit.variantLimitFallbacks, (uint64_t)0);

	const float overflowTemperature = 0.5f + 0.1f * maxVariantsPerPolicy;
	torch::Tensor eagerProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, overflowTemperature, 0.0f, false).cpu();
	torch::Tensor fallbackProbs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, actionMasks, overflowTemperature, 0.0f, true).cpu();

	RocketForge::CudaGraphStats afterFallback = RocketForge::ModelManager::GetCudaGraphStats();
	ASSERT_TRUE(torch::allclose(eagerProbs, fallbackProbs, 1e-5, 1e-5));
	ASSERT_EQ(afterFallback.captures, (uint64_t)maxVariantsPerPolicy);
	ASSERT_EQ(afterFallback.cacheEntries, (uint64_t)maxVariantsPerPolicy);
	ASSERT_EQ(afterFallback.variantLimitFallbacks, (uint64_t)1);
	ASSERT_EQ(afterFallback.fallbacks, (uint64_t)1);
#endif
}

TEST(ModelManager, ANetworkThatCannotBeCapturedIsTriedOnce) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;

	const int obsSize = 6, numActions = 5, rows = 16, calls = 3;
	const torch::Device device(torch::kCUDA);
	RocketForge::PartialModelConfig policy;
	policy.customEncoder = RocketForge::CustomEncoderConfig{HostReadingEncoderImpl::NAME};
	policy.layerSizes = {8};
	RocketForge::NetworkSet models({.policy = policy}, {obsSize, numActions}, device);

	const torch::Tensor obs = torch::randn({rows, obsSize}, device);
	const torch::Tensor masks = torch::ones({rows, numActions}, obs.options().dtype(torch::kUInt8));
	const float minActionProbability = 0;
	const auto infer = [&](bool useGraph, float temperature) {
		return RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, masks, temperature, minActionProbability, useGraph).cpu();
	};
	const bool eager = false, captured = true;

	RocketForge::ModelManager::ClearCudaGraphCache();
	RocketForge::ModelManager::ResetCudaGraphStats();
	testing::internal::CaptureStdout();

	// Each temperature would need a graph of its own.
	for (float temperature : {1.f, 2.f, 1.f})
		EXPECT_TRUE(torch::allclose(infer(captured, temperature), infer(eager, temperature)));

	const std::string log = testing::internal::GetCapturedStdout();
	const std::string warning = "can't run as a CUDA graph";
	EXPECT_NE(log.find(warning), std::string::npos) << log;
	EXPECT_EQ(log.find(warning), log.rfind(warning)) << log;

	const RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();
	EXPECT_EQ(stats.captureFailures, (uint64_t)1);
	EXPECT_EQ(stats.fallbacks, (uint64_t)calls);
	EXPECT_EQ(stats.cacheEntries, (uint64_t)0);
#endif
}

TEST(CudaCapture, TellsDeviceFailuresFromRefusedCaptures) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	struct Case {
		const char* label;
		cudaError_t code;
		bool deviceFailed;
	};

	const Case cases[] = {
		{"a host read during a capture", cudaErrorStreamCaptureUnsupported, false},
		{"a capture that another call invalidated", cudaErrorStreamCaptureInvalidated, false},
		{"refused arguments", cudaErrorInvalidValue, false},
		{"no memory left", cudaErrorMemoryAllocation, false},
		{"a kernel that read outside its memory", cudaErrorIllegalAddress, true},
		{"a kernel that ran too long", cudaErrorLaunchTimeout, true},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		const c10::AcceleratorError error({__func__, __FILE__, __LINE__}, testCase.code, testCase.label);
		EXPECT_EQ(RocketForge::IsCudaDeviceError(error), testCase.deviceFailed);
		EXPECT_EQ(RocketForge::IsCudaOutOfMemory(error), testCase.code == cudaErrorMemoryAllocation);
	}

	EXPECT_FALSE(RocketForge::IsCudaDeviceError(std::runtime_error("the network's own check")));
#endif
}

TEST(ModelManager, CudaGraphCaptureFailureDoesNotRemainCached) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;

	const int obsSize = 4;
	const int numActions = 5;
	const torch::Device device = torch::Device(torch::kCUDA);

	RocketForge::PartialModelConfig policyConfig = {};
	policyConfig.layerSizes = { 8 };

	RocketForge::NetworkSet models({.policy = policyConfig, .addLayerNorm = false}, {obsSize, numActions}, device);
	RocketForge::ModelManager::ClearCudaGraphCache();
	RocketForge::ModelManager::ResetCudaGraphStats();

	torch::Tensor obs = torch::randn({ 16, obsSize }, device);
	// Deliberately use the wrong action count. The graph warmup fails before capture,
	// then the eager fallback reports the same invalid input to the caller.
	torch::Tensor invalidMasks = torch::ones(
		{ 16, numActions - 1 },
		torch::TensorOptions().dtype(torch::kUInt8).device(device)
	);
	bool threw = false;
	try {
		RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, invalidMasks, 1.0f, 0.0f, true);
	} catch (const std::exception&) {
		threw = true;
	}

	RocketForge::CudaGraphStats stats = RocketForge::ModelManager::GetCudaGraphStats();
	ASSERT_TRUE(threw);
	ASSERT_EQ(stats.cacheEntries, (uint64_t)0);
	ASSERT_EQ(stats.captureFailures, (uint64_t)1);
#endif
}

namespace {
	// Every row shares one observation, so the actions drawn across the rows estimate that observation's distribution.
	void CheckFusedSampling(int numActions, bool fp16, bool useGraph) {
		SCOPED_TRACE(testing::Message() << numActions << " actions, fp16 " << fp16 << ", graph " << useGraph);
		torch::NoGradGuard noGrad;
		torch::manual_seed(321);
		const torch::Device device(torch::kCUDA);
		const int obsSize = 6, rows = 16384;
		const float temperature = 0.7f, minActionProbability = 0.02f;

		RocketForge::PartialModelConfig policy;
		policy.layerSizes = {32};
		RocketForge::NetworkSetConfig config{.policy = policy};
		config.inference.fp16 = fp16;
		RocketForge::NetworkSet models(config, {obsSize, numActions}, device);

		const auto obs = torch::randn({1, obsSize}, device).expand({rows, obsSize}).contiguous();
		auto masks = torch::ones({rows, numActions}, obs.options().dtype(torch::kUInt8));
		masks.index_put_({torch::indexing::Slice(), torch::arange(1, numActions, 5, device)}, 0);
		const auto probs =
			RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, masks, temperature, minActionProbability, false);

		torch::Tensor actions, logProbs;
		RocketForge::ModelManager::InferActionsFromModels(
			models,
			obs,
			masks,
			false,
			temperature,
			&actions,
			&logProbs,
			minActionProbability,
			useGraph
		);
		const auto chosenProbs = probs.gather(1, actions.unsqueeze(1)).flatten();
		EXPECT_EQ(actions.scalar_type(), torch::kLong);
		EXPECT_TRUE(torch::all(masks.gather(1, actions.unsqueeze(1)) == 1).item<bool>());
		EXPECT_LT((logProbs - chosenProbs.log()).abs().max().item<float>(), 1e-4f);

		// Four standard errors of the most uncertain frequency.
		const auto frequencies = torch::bincount(actions, {}, numActions).to(torch::kFloat) / rows;
		EXPECT_LT((frequencies - probs[0]).abs().max().item<float>(), 4.f * 0.5f / std::sqrt(static_cast<float>(rows)));

		torch::Tensor again;
		RocketForge::ModelManager::InferActionsFromModels(
			models,
			obs,
			masks,
			false,
			temperature,
			&again,
			nullptr,
			minActionProbability,
			useGraph
		);
		EXPECT_FALSE(torch::equal(actions, again));

		torch::Tensor greedy, greedyLogProbs;
		RocketForge::ModelManager::InferActionsFromModels(
			models,
			obs,
			masks,
			true,
			temperature,
			&greedy,
			&greedyLogProbs,
			minActionProbability,
			useGraph
		);
		EXPECT_TRUE(torch::equal(greedy, probs.argmax(1)));
		EXPECT_LT((greedyLogProbs - std::get<0>(probs.max(1)).log()).abs().max().item<float>(), 1e-4f);

		if (useGraph)
			return;

		torch::Tensor noActions, noLogProbs;
		RocketForge::ModelManager::InferActionsFromModels(
			models,
			obs.slice(0, 0, 0),
			masks.slice(0, 0, 0),
			false,
			temperature,
			&noActions,
			&noLogProbs,
			minActionProbability,
			false
		);
		EXPECT_EQ(noActions.numel(), 0);
		EXPECT_EQ(noLogProbs.numel(), 0);
	}
}

TEST(ModelManager, SampleActionsIntoMatchesInferActions) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	const torch::Device device(torch::kCUDA);
	constexpr int obsSize = 123, numActions = 90;
	constexpr float temperature = 0.85f, minProbability = 0.01f;
	constexpr bool deterministic = false;

	for (const bool fp16 : {false, true}) {
		RocketForge::PartialModelConfig policy;
		policy.layerSizes = {256, 256};
		RocketForge::NetworkSetConfig config{.policy = policy, .addLayerNorm = true};
		config.inference.fp16 = fp16;
		torch::manual_seed(317);
		RocketForge::NetworkSet models(config, {obsSize, numActions}, device);

		for (const int rows : {1, 7, 256, 512, 1000}) {
			SCOPED_TRACE(testing::Message() << rows << " rows, fp16 " << fp16);
			const auto obs = torch::randn({rows, obsSize}, device);
			const auto masks = torch::ones({rows, numActions}, obs.options().dtype(torch::kUInt8));
			masks.select(1, numActions / 2).zero_();
			if (!RocketForge::ModelManager::CanSampleActionsInto(masks))
				GTEST_SKIP() << "Fused action sampling is unavailable";

			torch::Tensor actions, logProbs;
			constexpr uint64_t seed = 447;
			torch::manual_seed(seed);
			RocketForge::ModelManager::SampleActionsInto(models, obs, masks, deterministic, temperature, minProbability, actions, logProbs);
			const auto nextDraw = torch::rand({16}, device);

			torch::manual_seed(seed);
			torch::Tensor chosen, scores;
			RocketForge::ModelManager::InferActionsFromModels(
				models,
				obs,
				masks,
				deterministic,
				temperature,
				&chosen,
				&scores,
				minProbability
			);

			EXPECT_TRUE(torch::equal(nextDraw, torch::rand({16}, device)));
			EXPECT_TRUE(torch::equal(actions, chosen));
			EXPECT_TRUE(torch::equal(logProbs, scores)) << (logProbs - scores).abs().max().item<float>();
		}
	}
}

TEST(ModelManager, SampledEntropiesMatchThePolicyDistribution) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	const torch::Device device(torch::kCUDA);
	const int obsSize = 12, rows = 300;
	const float temperature = 0.8f, minActionProbability = 0.01f;
	const bool deterministic = false, persistentInputs = false;

	struct Case {
		const char* label;
		int numActions;
		bool fp16, useGraph;
	};

	// The kernel and LibTorch sum each row's terms in different orders.
	const float entropyRounding = 1e-5f;

	// 90 actions take the fused sampler; 300 are wider than it samples, so they take LibTorch's distribution.
	const Case cases[] = {
		{"fused eager", 90, false, false},
		{"fused graph", 90, false, true},
		{"fused fp16 graph", 90, true, true},
		{"libtorch eager", 300, false, false},
		{"libtorch graph", 300, false, true},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		RocketForge::PartialModelConfig policy;
		policy.layerSizes = {32};
		RocketForge::NetworkSetConfig config{.policy = policy};
		config.inference.fp16 = testCase.fp16;
		torch::manual_seed(91);
		RocketForge::NetworkSet models(config, {obsSize, testCase.numActions}, device);

		const torch::Tensor obs = torch::randn({rows, obsSize}, device);
		torch::Tensor masks = torch::ones({rows, testCase.numActions}, obs.options().dtype(torch::kUInt8));
		masks.index_put_({torch::indexing::Slice(), torch::arange(1, testCase.numActions, 3, device)}, 0);

		const uint64_t seed = 17;
		torch::Tensor plainActions, plainLogProbs, actions, logProbs, entropies;
		torch::manual_seed(seed);
		RocketForge::ModelManager::InferActionsFromModels(
			models,
			obs,
			masks,
			deterministic,
			temperature,
			&plainActions,
			&plainLogProbs,
			minActionProbability,
			testCase.useGraph
		);
		torch::manual_seed(seed);
		RocketForge::ModelManager::InferActionsFromModels(
			models,
			obs,
			masks,
			deterministic,
			temperature,
			&actions,
			&logProbs,
			minActionProbability,
			testCase.useGraph,
			RocketForge::CudaGraphBatchPolicy::PowerOfTwo,
			persistentInputs,
			std::nullopt,
			&entropies
		);

		// Asking for entropies leaves the draws and their log probabilities as they were.
		EXPECT_TRUE(torch::equal(actions, plainActions));
		EXPECT_TRUE(torch::equal(logProbs, plainLogProbs));

		// The probabilities come from the same kind of forward, since half-precision logits can round differently in a captured one.
		const torch::Tensor probs =
			RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, masks, temperature, minActionProbability, testCase.useGraph);
		ASSERT_EQ(entropies.sizes(), (std::vector<int64_t>{rows}));
		EXPECT_LT((entropies - RocketForge::PolicyEntropy(probs)).abs().max().item<float>(), entropyRounding);
	}
}

TEST(ModelManager, FusedSamplerDrawsFromThePolicyDistribution) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	for (const int numActions : {37, 200})
		for (const bool fp16 : {false, true})
			for (const bool useGraph : {false, true})
				CheckFusedSampling(numActions, fp16, useGraph);
#endif
}

TEST(ModelManager, WideSamplerDrawsFromThePolicyDistribution) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	torch::manual_seed(653);
	const torch::Device device(torch::kCUDA);
	const int obsSize = 6, rows = 16384, numActions = 1944;
	const float temperature = 0.7f, minActionProbability = 0;

	RocketForge::PartialModelConfig policy;
	policy.layerSizes = {32};
	RocketForge::NetworkSetConfig config{.policy = policy};
	RocketForge::NetworkSet models(config, {obsSize, numActions}, device);

	// A peaked distribution, so a few hundred actions carry nearly all the mass and their frequencies are checkable.
	const auto obs = (torch::randn({1, obsSize}, device) * 40).expand({rows, obsSize}).contiguous();
	auto masks = torch::ones({rows, numActions}, obs.options().dtype(torch::kUInt8));
	masks.index_put_({torch::indexing::Slice(), torch::arange(1, numActions, 5, device)}, 0);

	const bool wide = true;
	EXPECT_FALSE(RocketForge::ModelManager::CanSampleActionsInto(masks));
	if (!RocketForge::ModelManager::CanSampleActionsInto(masks, wide))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	const auto probs = RocketForge::ModelManager::InferPolicyProbsFromModels(models, obs, masks, temperature, minActionProbability);

	for (const bool deterministic : {false, true}) {
		SCOPED_TRACE(testing::Message() << "deterministic " << deterministic);
		torch::Tensor actions, logProbs;
		RocketForge::ModelManager::SampleActionsInto(
			models,
			obs,
			masks,
			deterministic,
			temperature,
			minActionProbability,
			actions,
			logProbs
		);

		const auto chosenProbs = probs.gather(1, actions.unsqueeze(1)).flatten();
		EXPECT_TRUE(torch::all(masks.gather(1, actions.unsqueeze(1)) == 1).item<bool>());
		EXPECT_LT((logProbs - chosenProbs.log()).abs().max().item<float>(), 1e-4f);

		if (deterministic) {
			EXPECT_TRUE(torch::equal(actions, probs.argmax(1)));
			continue;
		}

		// Four standard errors of the most uncertain frequency.
		const auto frequencies = torch::bincount(actions, {}, numActions).to(torch::kFloat) / rows;
		EXPECT_LT((frequencies - probs[0]).abs().max().item<float>(), 4.f * 0.5f / std::sqrt(static_cast<float>(rows)));
		EXPECT_GT(torch::count_nonzero(frequencies).item<int64_t>(), 1);
	}
}

TEST(ModelManager, FusedSamplerNeverPicksNearZeroActions) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	torch::manual_seed(5);
	const torch::Device device(torch::kCUDA);

	// The kernel sums runs of 8 neighbouring actions, so each run ends with an action that only a rounding error could pick.
	const int rows = 65536, numActions = 256, run = 8;
	const float nearZeroLogit = -60;
	torch::Tensor logits = torch::randn({rows, numActions}, device);
	const torch::Tensor nearZero = torch::arange(numActions, device) % run == run - 1;
	logits.masked_fill_(nearZero, nearZeroLogit);
	const torch::Tensor masks = torch::ones({rows, numActions}, logits.options().dtype(torch::kUInt8));

	if (!RocketForge::ModelManager::CanSampleActionsInto(masks))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	// A rounding error decides about one draw in two million, so this many draws meet dozens.
	const int launches = 1500;
	const bool deterministic = false;
	const float temperature = 1, minActionProbability = 0;
	torch::Tensor picks = torch::zeros({}, logits.options().dtype(torch::kLong));

	for (int i = 0; i < launches; ++i) {
		torch::Tensor actions;
		RocketForge::ModelManager::SampleLogitsInto(logits, masks, deterministic, temperature, minActionProbability, actions);
		picks += nearZero.index_select(0, actions).sum();
	}

	EXPECT_EQ(picks.item<int64_t>(), 0);
}

TEST(ModelManager, RecordedLogProbsMatchTrainingForUnlikelyActions) {
	torch::NoGradGuard noGrad;
	const int rows = 1 << 18;
	const bool deterministic = false, maskEntropy = true;
	const float temperature = 1, minActionProbability = 0;

	// Small enough that the epsilon training adds moves the log by 5e-5, and large enough that the fused sampler still draws it.
	const float unlikely = 2e-7f, logRounding = 1e-5f;

	struct Case {
		const char* label;
		int numActions;
		bool cuda, useGraph;
	};

	// 256 actions take the fused sampler on CUDA; 300 are wider than it samples, so they take LibTorch's.
	const Case cases[] = {
		{"cpu", 256, false, false},
		{"fused eager", 256, true, false},
		{"fused graph", 256, true, true},
		{"libtorch eager", 300, true, false},
		{"libtorch graph", 300, true, true},
	};

	for (const Case& testCase : cases) {
		if (testCase.cuda && !torch::cuda::is_available())
			continue;

		SCOPED_TRACE(testCase.label);
		const torch::Device device(testCase.cuda ? torch::kCUDA : torch::kCPU);

		// One linear layer with an identity weight, so the observations are the logits.
		RocketForge::PartialModelConfig policy;
		policy.layerSizes = {};
		RocketForge::NetworkSet models({.policy = policy, .addLayerNorm = false}, {testCase.numActions, testCase.numActions}, device);
		const std::vector<torch::Tensor> parameters = models.Policy().parameters();
		ASSERT_EQ(parameters.size(), 2u);
		parameters[0].copy_(torch::eye(testCase.numActions));
		parameters[1].zero_();

		torch::Tensor logits = torch::full({rows, testCase.numActions}, std::log(unlikely), device);
		logits.select(1, 0).zero_();
		const torch::Tensor masks = torch::ones({rows, testCase.numActions}, logits.options().dtype(torch::kUInt8));

		torch::Tensor actions, logProbs;
		torch::manual_seed(11);
		RocketForge::ModelManager::InferActionsFromModels(
			models,
			logits,
			masks,
			deterministic,
			temperature,
			&actions,
			&logProbs,
			minActionProbability,
			testCase.useGraph
		);

		const torch::Tensor probs = RocketForge::PolicyProbsFromLogits(logits, masks, temperature, minActionProbability);
		const torch::Tensor trained = RocketForge::EvaluatePolicyActions(probs, actions, masks, maskEntropy).logProbs;

		ASSERT_GT(torch::count_nonzero(actions).item<int64_t>(), 0);
		EXPECT_LT((logProbs - trained).abs().max().item<float>(), logRounding);
	}
}

TEST(ModelManager, FreeDestroyedCudaGraphPoolsRemovesPinnedHostPools) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	torch::NoGradGuard noGrad;
	const torch::Device device(torch::kCUDA);
	at::HostAllocator* hostAllocator = at::getHostAllocator(at::kCUDA);
	std::vector<float> unpinned(16);
	void* const noPinnedBlock = nullptr;

	// The lookup a non-blocking copy from unpinned host memory makes, which visits every pool the pinned-host allocator holds.
	auto lookupNanoseconds = [&]() {
		const c10::Stream stream = c10::cuda::getCurrentCUDAStream().unwrap();
		const int lookups = 2000, rounds = 5;
		double fastest = std::numeric_limits<double>::max();

		for (int round = 0; round < rounds; ++round) {
			const auto start = std::chrono::steady_clock::now();

			for (int i = 0; i < lookups; ++i)
				hostAllocator->record_event(unpinned.data(), noPinnedBlock, stream);

			const std::chrono::duration<double, std::nano> elapsed = std::chrono::steady_clock::now() - start;
			fastest = std::min(fastest, elapsed.count() / lookups);
		}

		return fastest;
	};

	RocketForge::ModelManager::FreeDestroyedCudaGraphPools();
	const double baseline = lookupNanoseconds();

	{
		const bool lowPriority = false;
		const RocketForge::ExclusiveCudaStream captureStream(c10::cuda::current_device(), lowPriority);
		const c10::cuda::CUDAStreamGuard streamGuard(captureStream.Stream());
		const torch::Tensor input = torch::ones({8}, device);
		const int graphs = 300;

		for (int i = 0; i < graphs; ++i) {
			at::cuda::CUDAGraph graph;
			graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
			const torch::Tensor output = input + 1;
			graph.capture_end();
		}
	}

	RocketForge::ModelManager::FreeDestroyedCudaGraphPools();

	// Each pool left behind adds about 20 ns to the lookup,
	// so 300 of them would take it from tens of nanoseconds to several microseconds.
	const double timerNoiseNanoseconds = 300;
	EXPECT_LT(lookupNanoseconds(), 3 * baseline + timerNoiseNanoseconds);
#endif
}
