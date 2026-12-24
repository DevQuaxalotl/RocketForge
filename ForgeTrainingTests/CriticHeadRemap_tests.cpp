#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RocketForgeLearner/Critic/DecomposedCritic.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace RocketForge;

namespace {
	template <typename Fn>
	bool Throws(Fn&& fn) {
		try {
			fn();
		} catch (const std::runtime_error&) {
			return true;
		}
		return false;
	}

	std::unique_ptr<Model> MakeTestCritic(int numHeads, int hiddenSize = 8) {
		PartialModelConfig partialConfig = {};
		partialConfig.layerSizes = { hiddenSize };
		ModelConfig config(partialConfig);
		config.numInputs = 4;
		config.numOutputs = numHeads;
		return std::make_unique<Model>(RocketForge::CRITIC_MODEL_NAME, config, torch::Device(torch::kCPU));
	}

	RocketForge::LearnerConfig MakeTinyPPOConfig() {
		RocketForge::LearnerConfig config = {};
		RocketForge::ApplyVersion1Defaults(config);
		config.rollout.timestepsPerIteration = 8;
		config.rollout.batchSize = 8;
		config.rollout.microBatchSize = 4;
		config.critic.decomposed.enabled = true;
		config.critic.networkCount = 2;
		config.PPO().useGoalCritic.reset();
		config.PPO().useReachability.reset();
		config.PPO().epochs = 1;
		config.training.policy.learningRate = 1e-3f;
		config.training.critic.learningRate = 1e-3f;

		config.networks.sharedHead.layerSizes = { 8 };
		config.networks.sharedHead.addOutputLayer = false;
		config.networks.policy.layerSizes = { 8 };
		config.networks.critic.layerSizes = { 8 };
		return config;
	}
}

TEST(CriticHeadRemap, CopiesTrunkAndRowsByName) {
	torch::manual_seed(5);
	std::unique_ptr<Model> saved = MakeTestCritic(2);
	std::unique_ptr<Model> critic = MakeTestCritic(3);

	RemapCriticHeads(*critic, *saved, { "A", "B" }, { "B", "C", "A" });

	torch::NoGradGuard noGrad;
	torch::Tensor inputs = torch::randn({ 6, 4 });
	torch::Tensor savedValues = saved->Forward(inputs);
	torch::Tensor values = critic->Forward(inputs);

	// Matching outputs on random inputs means both the trunk and each kept row were copied.
	ASSERT_TRUE(torch::allclose(values.select(1, 0), savedValues.select(1, 1)));
	ASSERT_TRUE(torch::allclose(values.select(1, 2), savedValues.select(1, 0)));
	ASSERT_EQ(values.select(1, 1).abs().max().item<float>(), 0.f);
}

TEST(CriticHeadRemap, TrunkShapeMismatchIsFatal) {
	std::unique_ptr<Model> saved = MakeTestCritic(2, 16);
	std::unique_ptr<Model> critic = MakeTestCritic(2, 8);

	ASSERT_TRUE(Throws([&] { RemapCriticHeads(*critic, *saved, { "A", "B" }, { "A", "B" }); }));
}

TEST(CriticHeadRemap, DescribeCriticHeadRemap) {
	struct Case {
		const char* label;
		std::vector<std::string> savedHeads;
		std::vector<std::string> currentHeads;
		const char* expected;
	};

	const Case cases[] = {
		{ "added and removed", { "A", "B", "D" }, { "C", "A", "E" }, "+2 added (C, E), -2 removed (B, D), critic optimizer reset" },
		{ "added only", { "A" }, { "A", "B" }, "+1 added (B), critic optimizer reset" },
		{ "reordered only", { "A", "B" }, { "B", "A" }, "reordered, critic optimizer reset" },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		ASSERT_EQ(DescribeCriticHeadRemap(testCase.savedHeads, testCase.currentHeads), std::string(testCase.expected));
	}
}

TEST(CriticHeadRemap, LearnerLoadsPolicyAndRemapsCriticWithoutItsOptimizer) {
	const std::filesystem::path folder = RocketForgeTests::TestTempDir();

	torch::manual_seed(11);
	auto savedConfig = MakeTinyPPOConfig();
	PPOLearner saved(4, 3, savedConfig, torch::kCPU, true, 2);
	saved.SaveTo(folder);

	// The saved critic optimizer belongs to the old output rows; loading it would throw on this content.
	{
		std::ofstream criticOptimizer(folder / "CRITIC_OPTIM.lt", std::ios::binary | std::ios::trunc);
		criticOptimizer << "not an optimizer";
	}

	auto loadedConfig = MakeTinyPPOConfig();
	PPOLearner loaded(4, 3, loadedConfig, torch::kCPU, true, 3);
	loaded.LoadFromRemappingCriticHeads(folder, { "A", "B" }, { "B", "C", "A" });

	ASSERT_TRUE(torch::equal(loaded.Networks().Policy().CopyParams(), saved.Networks().Policy().CopyParams()));
	ASSERT_TRUE(torch::equal(loaded.Networks().SharedHead()->CopyParams(), saved.Networks().SharedHead()->CopyParams()));

	torch::NoGradGuard noGrad;
	torch::Tensor features = torch::randn({5, saved.Networks().Critic()->config.numInputs});
	for (const char* name : { "critic", "critic2" }) {
		ASSERT_NE(saved.FindModel(name), nullptr);
		ASSERT_NE(loaded.FindModel(name), nullptr);
		torch::Tensor savedValues = saved.FindModel(name)->Forward(features);
		torch::Tensor values = loaded.FindModel(name)->Forward(features);
		ASSERT_TRUE(torch::allclose(values.select(1, 0), savedValues.select(1, 1)));
		ASSERT_TRUE(torch::allclose(values.select(1, 2), savedValues.select(1, 0)));
		ASSERT_EQ(values.select(1, 1).abs().max().item<float>(), 0.f);
	}

	std::filesystem::remove_all(folder);
}
