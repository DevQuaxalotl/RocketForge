#include <gtest/gtest.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/Model.h>

#include <vector>

using namespace RocketForge;

namespace {
	RocketForge::NetworkSet MakeTestModels(int numCriticOutputs, int criticNetworks = 1) {
		PartialModelConfig policyConfig = {};
		policyConfig.layerSizes = { 8 };
		PartialModelConfig criticConfig = {};
		criticConfig.layerSizes = { 8 };

		return RocketForge::NetworkSet(
			{.policy = policyConfig, .critic = criticConfig},
			{5, 3, numCriticOutputs, criticNetworks},
			torch::Device(torch::kCPU)
		);
	}
}

TEST(CriticHeadModel, InferCriticHeadsReturnsOneColumnPerHead) {
	auto models = MakeTestModels(4);

	torch::Tensor values = ModelManager::InferCriticHeads(torch::randn({ 6, 5 }), models);

	ASSERT_EQ(values.size(0), (int64_t)6);
	ASSERT_EQ(values.size(1), (int64_t)4);
}

TEST(CriticHeadModel, TwinReadoutAveragesMatchingHeadsAndReportsAbsoluteDifferences) {
	torch::NoGradGuard noGrad;
	auto models = MakeTestModels(2, 2);
	auto obs = torch::randn({ 6, 5 });
	auto first = models.Critic()->Forward(obs);
	auto second = models.Critic(1)->Forward(obs);
	torch::Tensor difference;
	auto mean = ModelManager::InferCriticHeads(obs, models, &difference);
	ASSERT_TRUE(torch::allclose(mean, (first + second) * 0.5f));
	ASSERT_NEAR(difference.item<float>(), (first - second).abs().sum().item<float>(), 1e-6);
}

TEST(CriticHeadModel, SavedStateReadsTheHistogramOnlyOnceLive) {
	const torch::Device cpu(torch::kCPU);
	const int bins = 4;
	const float support = 2.f;
	const RocketForge::HlGaussCheckpoint warm{1, bins, support, 0.75f, 3, false};
	RocketForge::HlGaussCheckpoint live = warm;
	live.live = true;

	EXPECT_FALSE(RocketForge::CriticReadout::ForState(std::nullopt, cpu).UsesHistogram());
	EXPECT_FALSE(RocketForge::CriticReadout::ForState(warm, cpu).UsesHistogram());

	const auto readout = RocketForge::CriticReadout::ForState(live, cpu);
	ASSERT_TRUE(readout.UsesHistogram());
	EXPECT_TRUE(torch::allclose(readout.Centers(), torch::tensor({-1.5f, -0.5f, 0.5f, 1.5f})));
}

TEST(CriticHeadModel, SingleOutputCriticStillFlattens) {
	auto models = MakeTestModels(1);

	torch::Tensor values = ModelManager::InferCriticHeads(torch::randn({6, 5}), models).flatten();

	ASSERT_EQ(values.dim(), (int64_t)1);
	ASSERT_EQ(values.size(0), (int64_t)6);
}

TEST(CriticHeadModel, ExperienceBatchesSkipUndefinedCriticLossWeights) {
	ExperienceBuffer experience(1, torch::Device(torch::kCPU));
	experience.data.states = torch::randn({ 8, 5 });
	experience.data.actions = torch::zeros({ 8 }, torch::kInt64);
	experience.data.logProbs = torch::zeros({ 8 });
	experience.data.targetValues = torch::zeros({ 8 });
	experience.data.actionMasks = torch::ones({ 8, 3 }, torch::kUInt8);
	experience.data.advantages = torch::zeros({ 8 });

	std::vector<ExperienceTensors> batches = experience.GetPackedBatches(4, 1);

	ASSERT_EQ(batches.size(), (size_t)2);
	ASSERT_FALSE(batches[0].criticLossWeights.defined());

	experience.data.targetValues = torch::zeros({ 8, 2 });
	experience.data.criticLossWeights = torch::ones({ 8, 2 });
	batches = experience.GetPackedBatches(4, 1);

	ASSERT_EQ(batches[0].criticLossWeights.size(0), (int64_t)4);
	ASSERT_EQ(batches[0].criticLossWeights.size(1), (int64_t)2);
}
