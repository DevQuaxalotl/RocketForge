#include "AddOnLearner.h"

#include <gtest/gtest.h>
#include <torch/cuda.h>

using namespace RocketForge;
using torch::Tensor;

LearnerConfig ForgeTests::MakeConfig(const LearnerSetup& setup) {
	LearnerConfig config;
	ApplyVersion1Defaults(config);
	config.gameMode = static_cast<uint8_t>(setup.gameMode);
	config.compute.trainingPrecision = setup.precision;
	config.compute.useTrainingGraphs = setup.trainingGraphs;
	config.obsStandardization.enabled = setup.standardizeObs;
	config.rollout.useCudaGraphs = false;
	config.rollout.timestepsPerIteration = ROWS;
	config.rollout.batchSize = ROWS / 2;
	config.rollout.microBatchSize = setup.microBatchRows;
	config.training.policy.learningRate = setup.policyRate;
	config.training.critic.learningRate = setup.criticRate;
	config.training.policy.customOptimizer = setup.policyOptimizer;
	config.training.critic.customOptimizer = setup.criticOptimizer;

	config.networks.policy.layerSizes = config.networks.critic.layerSizes = {16};

	if (setup.sharedHead) {
		config.networks.sharedHead.layerSizes = {SHARED_WIDTH};
		config.networks.sharedHead.addOutputLayer = false;
	}

	PPOConfig& ppo = config.PPO();
	ppo.epochs = 2;
	ppo.useEntropyController.reset();
	ppo.useReachability.reset();

	if (setup.selfImitation)
		ppo.useSelfImitation.emplace();
	else
		ppo.useSelfImitation.reset();

	if (setup.goalCritic)
		ppo.useGoalCritic.emplace();
	else
		ppo.useGoalCritic.reset();

	ppo.shareCriticTrunk = setup.criticTrunk;
	ppo.addOns = setup.addOns;
	config.critic.networkCount = setup.criticNetworks;
	config.critic.useHlGauss.reset();

	if (setup.firstPassFeatures) {
		config.training.policy.optimizer = ModelOptimType::WIENER_ADAM;
		config.critic.useHlGauss.emplace().warmPasses = 1;
	}

	config.policyUpdate.useFisherPenalty.reset();

	return config;
}

ForgeTests::TestLearner ForgeTests::MakeLearner(const LearnerSetup& setup, torch::Device device) {
	torch::manual_seed(NETWORK_SEED);
	TestLearner result;
	result.config = std::make_unique<LearnerConfig>(MakeConfig(setup));
	result.learner = std::make_unique<PPOLearner>(OBS_WIDTH, ACTIONS, *result.config, device);

	return result;
}

ExperienceTensors ForgeTests::MakeExperience(torch::Device device, uint64_t seed) {
	torch::manual_seed(seed);
	const Tensor masks = torch::rand({ROWS, ACTIONS}) > 0.3;
	masks.select(1, 0).fill_(true);

	ExperienceTensors data;
	data.states = torch::randn({ROWS, OBS_WIDTH}).to(device);
	data.actionMasks = masks.to(torch::kUInt8).to(device);
	data.actions = (torch::rand({ROWS, ACTIONS}) * masks).argmax(1).to(device);
	data.logProbs = (-masks.sum(1).to(torch::kFloat).log() + 0.1f * torch::randn({ROWS})).to(device);
	data.advantages = torch::randn({ROWS}).to(device);
	data.targetValues = torch::randn({ROWS}).to(device);

	// Only a learner with the goal critic reads these.
	data.goalTargets = torch::rand({ROWS}).to(device);

	return data;
}

Report ForgeTests::TrainOn(PPOLearner& learner, ExperienceTensors data, int update) {
	Report report;
	ExperienceBuffer buffer(BUFFER_SEED + update, learner.device);
	buffer.data = std::move(data);
	constexpr bool FIRST_ITERATION = false;
	learner.Learn(buffer, report, FIRST_ITERATION);

	return report;
}

Report ForgeTests::Train(PPOLearner& learner, int updates) {
	Report report;
	for (int update = 0; update < updates; ++update)
		report = TrainOn(learner, MakeExperience(learner.device, NETWORK_SEED + 1 + update), update);

	return report;
}

Tensor ForgeTests::Weights(const Model& model) {
	return model.CopyParams().clone().cpu();
}

std::string ForgeTests::TrainingRun::Name() const {
	return device.str() + " " + std::string(TRAINING_PRECISION_NAMES.NameOf(precision)) + (graphs ? " in graphs" : "");
}

std::vector<ForgeTests::TrainingRun> ForgeTests::TrainingRuns() {
	std::vector<TrainingRun> runs = {{.device = torch::kCPU, .precision = TrainingPrecision::FP32, .graphs = false}};
	if (!torch::cuda::is_available())
		return runs;

	for (const TrainingPrecision precision : {TrainingPrecision::FP32, TrainingPrecision::FP16, TrainingPrecision::BF16})
		for (const bool graphs : {false, true})
			runs.push_back({.device = torch::Device(torch::kCUDA), .precision = precision, .graphs = graphs});

	return runs;
}

void ForgeTests::ExpectSameNetworks(const PPOLearner& actual, const PPOLearner& expected) {
	for (const Model* model : expected.Models()) {
		const Model* other = actual.FindModel(model->modelName);
		ASSERT_NE(other, nullptr) << model->modelName;
		EXPECT_TRUE(Weights(*other).equal(Weights(*model))) << model->modelName;
	}
}

std::string ForgeTests::BuildError(const LearnerSetup& setup) {
	try {
		MakeLearner(setup);
	} catch (const std::exception& error) {
		return error.what();
	}

	return {};
}
