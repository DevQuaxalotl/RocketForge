#include <gtest/gtest.h>

#include "TestSupport.h"

#include <GigaLearnCPP/PPO/ExperienceBuffer.h>
#include <GigaLearnCPP/PPO/PPOLearner.h>
#include <GigaLearnCPP/Util/Report.h>

#include <ATen/Context.h>
#include <torch/cuda.h>

#include <cmath>

namespace {
	constexpr int OBS_SIZE = 6;
	constexpr int NUM_ACTIONS = 4;
	constexpr int64_t BATCH_SIZE = 8;

	GGL::PPOLearnerConfig MakeTinyPPOConfig() {
		GGL::PPOLearnerConfig config = {};
		config.tsPerItr = BATCH_SIZE;
		config.batchSize = BATCH_SIZE;
		config.microBatchSize = 4;
		config.epochs = 1;
		config.policyLR = 1e-3f;
		config.criticLR = 1e-3f;
		config.entropyScale = 0.0f;
		config.minActionProbability = 0.0f;

		config.sharedHead.layerSizes = { 8 };
		config.sharedHead.addOutputLayer = false;

		config.policy.layerSizes = { 8 };
		config.critic.layerSizes = { 8 };
		return config;
	}

	GGL::ExperienceBuffer MakeTinyExperience(torch::Device device) {
		GGL::ExperienceBuffer experience(123, device);
		experience.data.states = torch::randn({ BATCH_SIZE, OBS_SIZE }, device);
		experience.data.actionMasks = torch::ones({ BATCH_SIZE, NUM_ACTIONS }, torch::TensorOptions().dtype(torch::kBool).device(device));
		experience.data.actions = torch::randint(0, NUM_ACTIONS, { BATCH_SIZE }, torch::TensorOptions().dtype(torch::kInt64).device(device));
		experience.data.logProbs = torch::full({ BATCH_SIZE }, -std::log((float)NUM_ACTIONS), device);
		experience.data.advantages = torch::randn({ BATCH_SIZE }, device);
		experience.data.targetValues = torch::randn({ BATCH_SIZE }, device);
		return experience;
	}

	// TF32 is process-wide, so tests restore the default for whatever runs next.
	struct TF32Restorer {
		~TF32Restorer() { at::globalContext().setAllowTF32CuBLAS(false); }
	};
}

TEST(PPOLearner, AppliesTF32MatmulSettingOnCuda) {
	ROCKETFORGE_REQUIRE_CUDA();
	TF32Restorer restorer;
	GGL::PPOLearnerConfig config = MakeTinyPPOConfig();

	config.useTF32Matmul = true;
	{ GGL::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCUDA); }
	ASSERT_TRUE(at::globalContext().allowTF32CuBLAS());

	config.useTF32Matmul = false;
	{ GGL::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCUDA); }
	ASSERT_FALSE(at::globalContext().allowTF32CuBLAS());
}

TEST(PPOLearner, LeavesTF32OffOnCpu) {
	TF32Restorer restorer;
	GGL::PPOLearnerConfig config = MakeTinyPPOConfig();
	config.useTF32Matmul = true;
	at::globalContext().setAllowTF32CuBLAS(true);

	GGL::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	ASSERT_FALSE(at::globalContext().allowTF32CuBLAS());
}

TEST(PPOLearner, LearnsWithMuon) {
	torch::manual_seed(0);
	GGL::PPOLearnerConfig config = MakeTinyPPOConfig();
	config.sharedHead.optimType = GGL::ModelOptimType::MUON;
	config.policy.optimType = GGL::ModelOptimType::MUON;
	config.critic.optimType = GGL::ModelOptimType::MUON;

	GGL::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	GGL::ExperienceBuffer experience = MakeTinyExperience(torch::kCPU);
	torch::Tensor policyBefore = learner.models["policy"]->CopyParams();

	GGL::Report report = {};
	const bool isFirstIteration = true;
	learner.Learn(experience, report, isFirstIteration);

	torch::Tensor policyAfter = learner.models["policy"]->CopyParams();
	ASSERT_TRUE(torch::isfinite(policyAfter).all().item<bool>());
	ASSERT_FALSE(torch::equal(policyBefore, policyAfter));
}
