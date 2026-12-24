#include <gtest/gtest.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <optional>

#include "TestSupport.h"

#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/AddOns/EntropyControl/EntropyController.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/AddOns/EntropyControl/EntropyGradientProbe.h>
#include <RocketForgeLearner/Advantages/AdvantageNormalization.h>
#include <RocketForgeLearner/Advantages/AdvantageStage.h>
#include <RocketForgeLearner/Training/PolicyUpdateState.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherController.h>
#include <RocketForgeLearner/AddOns/PolicyCheckpointIdentity.h>
#include <RocketForgeLearner/AddOns/Reachability/Reachability.h>
#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeLearner/Critic/HlGauss/HlGaussLoss.h>
#include <torch/nn/utils/clip_grad.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Training/FP16LossScaler.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>
#include <RocketForgeLearner/AddOns/SelfImitation/SelfImitation.h>
#include "SaveConverter/SaveMigrationSteps.h"
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Metrics/Report.h>

#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <torch/cuda.h>

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#endif

#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <thread>

namespace {
	constexpr int OBS_SIZE = 6;
	constexpr int NUM_ACTIONS = 4;
	constexpr int64_t BATCH_SIZE = 8;

	RocketForge::LearnerConfig MakeTinyPPOConfig() {
		RocketForge::LearnerConfig config = {};

		// CUDA tests compare against CPU or reference updates at FP32 tolerances.
		config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP32;
		config.rollout.timestepsPerIteration = BATCH_SIZE;
		config.rollout.batchSize = BATCH_SIZE;
		config.rollout.microBatchSize = 4;
		config.PPO().epochs = 1;
		config.training.policy.learningRate = 1e-3f;
		config.training.critic.learningRate = 1e-3f;
		config.policyUpdate.entropyScale = 0.0f;
		config.PPO().useEntropyController.reset();
		config.networks.inference.minActionProbability = 0.0f;
		config.PPO().useGoalCritic.reset();
		config.critic.networkCount = 2;
		config.PPO().useSelfImitation.emplace();
		config.critic.useHlGauss.reset();
		config.PPO().useReachability.reset();

		config.networks.sharedHead.layerSizes = { 8 };
		config.networks.sharedHead.addOutputLayer = false;

		config.networks.policy.layerSizes = { 8 };
		config.networks.critic.layerSizes = { 8 };
		return config;
	}

	/** One 24-wide field read and two feed-forward blocks on the shared head, before a 16-wide shared layer. */
	void ConfigureSmallSharedEncoder(Agent& agent) {
		using namespace RocketForge::Entity;
		const Block layers = {CrossAttention{Tokens::Self, Tokens::Field, 3}, Repeat(2, {FeedForward{Tokens::Self, 32}})};
		agent.ConfigureEntityEncoder({.width = 24, .layers = layers}, {16});
	}

	/** The stock six-head field read, in independent policy and critic networks. */
	void ConfigureSingleFieldRead(Agent& agent) {
		using namespace RocketForge::Entity;
		agent.ConfigureEntityEncoder({.width = 192, .layers = {CrossAttention{Tokens::Self, Tokens::Field, 6}, Normalize{Tokens::Self}}});
	}

	RocketForge::ExperienceBuffer MakeTinyExperience(torch::Device device) {
		RocketForge::ExperienceBuffer experience(123, device);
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

	// Autocast is thread-local state, so a failed assertion must not leave it on for later tests.
	struct AutocastRestorer {
		~AutocastRestorer() { RG_AUTOCAST_OFF(); }
	};

	struct LearnResult {
		torch::Tensor policyBefore, policyAfter, criticBefore, criticAfter;
		RocketForge::Report report;
	};

	LearnResult LearnOnce(RocketForge::TrainingPrecision precision, torch::Device device, bool isFirstIteration) {
		torch::manual_seed(0);
		RocketForge::LearnerConfig config = MakeTinyPPOConfig();
		config.compute.trainingPrecision = precision;

		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, device);
		RocketForge::ExperienceBuffer experience = MakeTinyExperience(device);

		LearnResult result = {};
		result.policyBefore = learner.Networks().Policy().CopyParams().clone();
		result.criticBefore = learner.Networks().Critic()->CopyParams().clone();
		learner.Learn(experience, result.report, isFirstIteration);
		result.policyAfter = learner.Networks().Policy().CopyParams().clone();
		result.criticAfter = learner.Networks().Critic()->CopyParams().clone();
		return result;
	}

	float RelativeDifference(float actual, float expected) {
		return std::abs(actual - expected) / std::max(std::abs(expected), 1e-8f);
	}

	void CheckTwinCriticRowAssignment(torch::Device device, int batchSize, int rows) {
		auto config = MakeTinyPPOConfig();
		config.rollout.batchSize = batchSize;
		config.rollout.microBatchSize = 1;
		config.networks.sharedHead.layerSizes.clear();
		config.networks.critic.layerSizes.clear();
		config.training.policy.learningRate = 0.f;
		config.critic.decomposed.enabled = true;

		RocketForge::PPOLearner learner(rows, NUM_ACTIONS, config, device, true, 2);
		torch::Tensor first = learner.Networks().Critic()->parameters().front();
		torch::Tensor second = learner.Networks().Critic(1)->parameters().front();
		ASSERT_FALSE(torch::equal(first, second));

		// Each one-hot observation can update exactly one input column. Only the first reward head is present.
		RocketForge::ExperienceBuffer experience(17, device);
		experience.data.states = torch::eye(rows, device);
		experience.data.targetValues = torch::full({ rows, 2 }, 5.f, device);
		experience.data.criticLossWeights = torch::zeros({ rows, 2 }, device);
		experience.data.criticLossWeights.select(1, 0).fill_(1);
		experience.data.actions = torch::zeros({ rows }, torch::TensorOptions().device(device).dtype(torch::kLong));
		experience.data.advantages = torch::ones({ rows }, device);
		experience.data.logProbs = torch::zeros({ rows }, device);
		experience.data.actionMasks = torch::ones({ rows, NUM_ACTIONS }, device);
		const auto errorBeforeUpdate = [&](RocketForge::Model& critic) {
			RG_NO_GRAD;
			return (critic.Forward(experience.data.states) - experience.data.targetValues).square().select(1, 0);
		};
		const auto firstErrors = errorBeforeUpdate(*learner.Networks().Critic());
		const auto secondErrors = errorBeforeUpdate(*learner.Networks().Critic(1));
		torch::Tensor beforeFirst = first.detach().clone(), beforeSecond = second.detach().clone();
		RocketForge::Report report;
		learner.Learn(experience, report, false);

		torch::Tensor changedFirst = first.ne(beforeFirst), changedSecond = second.ne(beforeSecond);
		ASSERT_EQ(changedFirst[1].sum().item<int>(), 0);
		ASSERT_EQ(changedSecond[1].sum().item<int>(), 0);
		ASSERT_EQ(changedFirst[0].sum().item<int>(), rows == 1 ? 1 : rows / 2);
		ASSERT_EQ(changedSecond[0].sum().item<int>(), rows - rows / 2);
		ASSERT_TRUE((changedFirst[0] | changedSecond[0]).all().item<bool>());

		// The zero-weight reward head still counts in the per-cell mean.
		const auto selectedErrors = rows == 1 ? (firstErrors + secondErrors) * 0.5 : torch::where(changedFirst[0], firstErrors, secondErrors);
		ASSERT_NEAR(report["Critic/Loss"], selectedErrors.mean().item<double>() / 2, 1e-5);
	}
}

TEST(HlGauss, IntegratesClippedGaussianAndDecodesBinCenters) {
	RocketForge::HlGaussConfig config;
	config.bins = 5;
	config.support = 2.5f;

	const auto edges = RocketForge::ModelManager::HistogramEdges(5, config.support, torch::kCPU);
	const auto centers = RocketForge::ModelManager::HistogramCenters(edges);
	const auto mass = RocketForge::HlGaussTargetMass(torch::tensor({0.f, 2.5f, 99.f, -99.f}), edges, config);

	ASSERT_NEAR(mass[0][2].item<double>(), 0.4954400723, 2e-6);
	ASSERT_NEAR(mass[1][4].item<double>(), 0.8175775606, 2e-6);
	ASSERT_TRUE(torch::equal(mass[1], mass[2]));
	ASSERT_TRUE(torch::allclose(mass[1], mass[3].flip({0}), 0, 2e-6));
	ASSERT_TRUE(torch::allclose(mass.sum(-1), torch::ones({4}), 0, 2e-6));

	config.sigmaRatio = 1e38f;
	ASSERT_TRUE(config.IsValid());

	const auto broad = RocketForge::HlGaussTargetMass(torch::tensor({0.f, 2.5f}), edges, config);
	ASSERT_TRUE(torch::allclose(broad, torch::full_like(broad, 0.2), 0, 2e-6));

	const auto logits = torch::arange(1, 6, torch::kFloat32).log().reshape({1, 5});
	ASSERT_NEAR(RocketForge::ModelManager::HistogramReadout(logits, centers).item<double>(), 2.0 / 3, 2e-6);
}

TEST(HlGauss, UnevenCpuChunksMatchWholeBatchLossAndHistogramGradients) {
	auto config = MakeTinyPPOConfig();
	config.critic.useHlGauss.emplace();
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	const auto batch = experience.GetPackedBatches(BATCH_SIZE, BATCH_SIZE).front();
	const auto features = learner.Networks().SharedFeatures(batch.states).detach();
	const auto parameters = learner.Networks().Histogram()->parameters();
	learner.ValueCritic().BeginPass();
	auto loss = [&](int64_t begin, int64_t end) {
		return learner.ValueCritic().Loss(batch, begin, end, features.slice(0, begin, end), 1).histogram;
	};

	// The unsliced production loss is the reference for the same eight rows split 3/3/2.
	const auto whole = loss(0, BATCH_SIZE);
	const auto chunks = loss(0, 3) + loss(3, 6) + loss(6, BATCH_SIZE);
	EXPECT_TRUE(torch::allclose(whole, chunks, 1e-5, 1e-6));
	const auto expected = torch::autograd::grad({whole}, parameters);
	const auto actual = torch::autograd::grad({chunks}, parameters);
	ASSERT_EQ(expected.size(), actual.size());
	for (size_t i = 0; i < expected.size(); ++i)
		EXPECT_TRUE(torch::allclose(expected[i], actual[i], 1e-5, 1e-6)) << "parameter " << i;
}

TEST(HlGauss, PaddedChunksWeightOnlyTheirValidRows) {
	auto config = MakeTinyPPOConfig();
	config.critic.useHlGauss.emplace();
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	experience.data.valid = torch::ones({BATCH_SIZE});
	experience.data.valid[BATCH_SIZE - 1] = 0;

	// Seven valid rows in chunks of three pad the last chunk with two rows; the unpadded rows alone are the reference.
	const int64_t chunkRows = 3;
	const auto padded = experience.GetPackedBatches(BATCH_SIZE, chunkRows).front();
	ASSERT_EQ(padded.validRows, BATCH_SIZE - 1);
	ASSERT_EQ(padded.states.size(0), 3 * chunkRows);
	const auto unpadded = padded.ValidPrefix();
	learner.ValueCritic().BeginPass();
	const auto features = learner.Networks().SharedFeatures(padded.states).detach();
	const auto parameters = learner.Networks().Histogram()->parameters();
	auto loss = [&](const RocketForge::ExperienceTensors& batch, int64_t begin, int64_t end) {
		return learner.ValueCritic().Loss(batch, begin, end, features.slice(0, begin, end), 1).histogram;
	};

	const auto whole = loss(unpadded, 0, padded.validRows);
	torch::Tensor chunks = loss(padded, 0, chunkRows);
	for (int64_t start = chunkRows; start < padded.validRows; start += chunkRows)
		chunks = chunks + loss(padded, start, start + chunkRows);

	EXPECT_TRUE(torch::allclose(whole, chunks, 1e-5, 1e-6));
	const auto expected = torch::autograd::grad({whole}, parameters);
	const auto actual = torch::autograd::grad({chunks}, parameters);
	ASSERT_EQ(expected.size(), actual.size());
	for (size_t i = 0; i < expected.size(); ++i)
		EXPECT_TRUE(torch::allclose(expected[i], actual[i], 1e-5, 1e-6)) << "parameter " << i;
}

TEST(HlGauss, EntityHeadInitializationPreservesConcurrentCpuDraws) {
	Agent agent;
	ConfigureSmallSharedEncoder(agent);
	RocketForge::ModelConfig head(agent.sharedHead);
	head.numInputs = RocketForge::EntityObsLayout::Width(3);
	head.addOutputLayer = true;
	auto draw = [] {
		for (int i = 0; i < 512; ++i)
			torch::rand({7});
	};
	torch::manual_seed(9103);
	draw();

	const auto expected = torch::rand({32});

	torch::manual_seed(9103);
	std::jthread sampler(draw);

	for (int i = 0; i < 8; ++i)
		RocketForge::ModelManager::MakeHistogramHead(head, 5, torch::kCPU);
	sampler.join();

	ASSERT_TRUE(torch::equal(torch::rand({32}), expected));
}

TEST(HlGauss, GateUsesTheFullScalarAverageAcrossTheTwinSplit) {
	for (int count : {1, 2, 3}) {
		SCOPED_TRACE(count);
		auto config = MakeTinyPPOConfig();
		config.critic.networkCount = count;
		config.critic.useHlGauss.emplace();
		config.rollout.microBatchSize = 3;
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
		auto batch = MakeTinyExperience(torch::kCPU);
		double expected;
		{
			torch::NoGradGuard noGrad;
			const auto predictions =
				RocketForge::ModelManager::InferCriticHeads(batch.data.states, learner.Networks()).flatten().to(torch::kFloat64);
			const auto targets = batch.data.targetValues.to(torch::kFloat64);
			expected = 1.0 - (predictions - targets).square().mean().item<double>() / targets.var(false).item<double>();
		}

		RocketForge::Report report;
		learner.Learn(batch, report, false);
		ASSERT_NEAR(report["Debug/Critic HL-Gauss Scalar Explained Variance"], expected, 2e-6);
	}
}

TEST(HlGauss, WarmHeadPreservesScalarControlAndFirstResumedUpdate) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.useFisherPenalty->control = RocketForge::FisherControlMode::Fixed;

	torch::manual_seed(2911);
	RocketForge::PPOLearner scalar(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);

	torch::manual_seed(2911);
	auto warmConfig = config;
	warmConfig.critic.useHlGauss.emplace();
	warmConfig.critic.useHlGauss->warmPasses = 2;
	warmConfig.critic.useHlGauss->tolerance = 1000.f;
	RocketForge::PPOLearner warm(OBS_SIZE, NUM_ACTIONS, warmConfig, torch::kCPU);

	auto same = MakeTinyExperience(torch::kCPU);
	ASSERT_TRUE(torch::equal(same.data.states, experience.data.states));
	RocketForge::Report report;

	// Both paths must see the same stochastic Fisher projection as well as the same PPO batch.
	torch::manual_seed(72);
	scalar.Learn(experience, report, false);

	torch::manual_seed(72);
	warm.Learn(same, report, false);

	ASSERT_EQ(report["Debug/Critic HL-Gauss Passes"], 1);
	ASSERT_NEAR(report["Critic/HL-Gauss Cross Entropy"], std::log(101.), 2e-5);
	ASSERT_FALSE(warm.Readout().UsesHistogram());

	for (const char* name : {"policy", "shared_head", "critic", "critic2"})
		ASSERT_TRUE(torch::allclose(scalar.FindModel(name)->CopyParams(), warm.FindModel(name)->CopyParams(), 1e-5, 2e-6)) << name;

	const auto folder = RocketForgeTests::TestTempDir("warm");

	// Reusing a transfer directory must restore the PPO moments on the very next update.
	std::filesystem::create_directories(folder);
	std::ofstream(folder / "TRANSFER_ADAM.lt") << "stale";

	warm.SaveTo(folder);
	ASSERT_FALSE(std::filesystem::exists(folder / "TRANSFER_ADAM.lt"));

	auto resumedConfig = warmConfig;
	RocketForge::PPOLearner resumed(OBS_SIZE, NUM_ACTIONS, resumedConfig, torch::kCPU);
	resumed.LoadFrom(folder);
	auto restoredBatch = same;

	torch::manual_seed(73);
	warm.Learn(same, report, false);

	torch::manual_seed(73);
	resumed.Learn(restoredBatch, report, false);

	ASSERT_EQ(report["Debug/Critic HL-Gauss Switched"], 1);
	ASSERT_TRUE(resumed.Readout().UsesHistogram());
	for (const char* name : {"policy", "shared_head", "critic", "critic2", "hlg"})
		ASSERT_TRUE(torch::equal(warm.FindModel(name)->CopyParams(), resumed.FindModel(name)->CopyParams())) << name;

	resumed.SaveTo(folder);
	resumed.LoadFrom(folder);
	ASSERT_TRUE(resumed.Readout().UsesHistogram());
	ASSERT_TRUE(resumed.RestoredPolicyOptimizer());

	// A lost optimizer of either network that acts leaves the policy without its momentum.
	for (const char* optimizerFile : {"POLICY_OPTIM.lt", "SHARED_HEAD_OPTIM.lt"}) {
		SCOPED_TRACE(optimizerFile);
		resumed.SaveTo(folder);
		ASSERT_TRUE(std::filesystem::remove(folder / optimizerFile));
		resumed.LoadFrom(folder);
		ASSERT_FALSE(resumed.RestoredPolicyOptimizer());
	}

	auto features = resumed.Networks().ValueFeatures(resumed.Networks().SharedFeatures(same.data.states));
	auto expected =
		RocketForge::ModelManager::HistogramReadout(resumed.Networks().Histogram()->Forward(features), resumed.Readout().Centers());
	auto active = resumed.InferCriticHeads(same.data.states);
	ASSERT_TRUE(torch::equal(expected, active));
	ASSERT_TRUE(torch::equal(active.flatten(), resumed.InferCriticHeads(same.data.states).flatten()));

	resumed.Learn(restoredBatch, report, false);
	ASSERT_EQ(report["Debug/Critic HL-Gauss Switched"], 0);
}

TEST(HlGauss, ValidatesCheckpointIdentityFreshStartsAndInterruptedWrites) {
	auto config = MakeTinyPPOConfig();

	RocketForge::PPOLearner scalar(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	const auto scalarFolder = RocketForgeTests::TestTempDir("scalar");
	scalar.SaveTo(scalarFolder);

	auto liveConfig = config;
	liveConfig.critic.useHlGauss.emplace();
	liveConfig.critic.useHlGauss->warmPasses = 0;

	RocketForge::PPOLearner live(OBS_SIZE, NUM_ACTIONS, liveConfig, torch::kCPU);
	ASSERT_THROW(live.LoadFrom(scalarFolder), c10::Error);

	live.Config().critic.useHlGauss->freshStart = true;
	live.LoadFrom(scalarFolder);
	ASSERT_TRUE(live.Readout().UsesHistogram());

	const auto folder = RocketForgeTests::TestTempDir("live");
	live.SaveTo(folder);

	const auto stateFile = folder / "HLG_STATE.json";
	const auto validState = nlohmann::json::parse(std::ifstream(stateFile));

	for (const char* key : {"schema_version", "bins", "passes"}) {
		SCOPED_TRACE(key);
		auto invalid = validState;
		invalid[key] = key == std::string_view("passes") ? UINT64_MAX : (uint64_t{1} << 32) + validState.at(key).get<uint64_t>();
		std::ofstream(stateFile) << invalid;
		ASSERT_THROW(RocketForge::HlGaussCheckpoint::Read(folder), std::runtime_error);
	}

	std::ofstream(stateFile) << validState;

	std::ofstream(folder / "HLG_OPTIM.lt") << "invalid optimizer archive";
	ASSERT_THROW(live.LoadFrom(folder), c10::Error);
	std::ofstream(folder / "HLG_OPTIM.lt", std::ios::trunc).close();
	ASSERT_THROW(live.LoadFrom(folder), c10::Error);

	live.SaveTo(folder);
	std::ofstream(folder / "RUNNING_STATS.json") << R"({"hl_gauss":true,"critic_networks":2})";
	ASSERT_THROW(scalar.SaveTo(folder), std::runtime_error);
	ASSERT_TRUE(RocketForge::HlGaussCheckpoint::Read(folder)->live);
	std::filesystem::remove(folder / "RUNNING_STATS.json");

	auto changedConfig = config;
	changedConfig.critic.useHlGauss.emplace();
	changedConfig.critic.useHlGauss->support = 4.f;
	changedConfig.critic.useHlGauss->warmPasses = 50;

	RocketForge::PPOLearner changed(OBS_SIZE, NUM_ACTIONS, changedConfig, torch::kCPU);
	ASSERT_THROW(changed.LoadFrom(folder), c10::Error);
	changed.LoadFrom(folder, true);
	ASSERT_FALSE(changed.Readout().UsesHistogram());

	std::ofstream(folder / "HLG_WRITING") << "incomplete";
	ASSERT_THROW(live.LoadFrom(folder), std::runtime_error);
	std::filesystem::remove(folder / "HLG_WRITING");
	std::filesystem::remove(folder / "HLG.lt");
	ASSERT_THROW(live.LoadFrom(folder), std::runtime_error);

	scalar.SaveTo(folder);
	ASSERT_FALSE(RocketForge::HlGaussCheckpoint::Read(folder).has_value());
}

TEST(HlGauss, FrozenCriticWithCustomHeadRateDoesNotAdvanceOrTakeOver) {
	auto config = MakeTinyPPOConfig();
	config.training.critic.learningRate = 0.f;
	config.critic.useHlGauss.emplace();
	config.critic.useHlGauss->learningRate = 0.01f;
	config.critic.useHlGauss->warmPasses = 1;
	config.critic.useHlGauss->tolerance = 1000.f;

	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto batch = MakeTinyExperience(torch::kCPU);

	const auto before = learner.Networks().Histogram()->CopyParams();
	RocketForge::Report report;

	learner.Learn(batch, report, false);
	ASSERT_TRUE(torch::equal(before, learner.Networks().Histogram()->CopyParams()));
	ASSERT_FALSE(learner.Readout().UsesHistogram());

	learner.SetLearningRates(0.001f, 0.001f);
	learner.Learn(batch, report, false);

	ASSERT_EQ(report["Debug/Critic HL-Gauss Passes"], 1);
	ASSERT_TRUE(learner.Readout().UsesHistogram());
}

TEST(HlGauss, RoutesOnlyTheActiveMainLossIntoAnEntityValueTrunk) {
	for (bool live : {false, true}) {
		SCOPED_TRACE(live);
		Agent agent;
		ConfigureSmallSharedEncoder(agent);

		auto config = MakeTinyPPOConfig();
		config.networks.sharedHead.layerSizes.clear();
		config.networks.critic = agent.sharedHead;
		config.networks.critic.addOutputLayer = true;
		config.training.critic.optimizer = RocketForge::ModelOptimType::ADAM;
		config.networks.critic.layerSizes = {16, 8};

		// The goal critic would train the value trunk too, so the stage asks for the trunk without it.
		config.PPO().useGoalCritic.reset();
		config.PPO().shareCriticTrunk = true;

		config.critic.useHlGauss.emplace();
		config.critic.useHlGauss->warmPasses = live ? 0 : 50;

		const int width = RocketForge::EntityObsLayout::Width(1);
		RocketForge::PPOLearner learner(width, NUM_ACTIONS, config, torch::kCPU);

		auto batch = MakeTinyExperience(torch::kCPU);
		batch.data.states = torch::randn({BATCH_SIZE, width});
		batch.data.states.select(1, width - 1).fill_(1);

		const auto before = learner.Networks().ValueTrunk()->CopyParams();
		const auto scalarBefore = learner.Networks().Critic()->CopyParams();
		const auto histogramBefore = learner.Networks().Histogram()->CopyParams();
		RocketForge::Report report;

		learner.Learn(batch, report, false);

		ASSERT_FALSE(torch::equal(histogramBefore, learner.Networks().Histogram()->CopyParams()));
		ASSERT_FALSE(torch::equal(scalarBefore, learner.Networks().Critic()->CopyParams()));

		// The uniform head's zero output weights block its first CE gradient to the trunk.
		ASSERT_EQ(torch::equal(before, learner.Networks().ValueTrunk()->CopyParams()), live);
		learner.Learn(batch, report, false);
		ASSERT_FALSE(torch::equal(before, learner.Networks().ValueTrunk()->CopyParams()));
	}
}

TEST(HlGauss, CountsOnlyQualifiedPassesForTheOneWayHandoff) {
	auto config = MakeTinyPPOConfig();
	config.critic.networkCount = 1;
	config.networks.sharedHead.layerSizes.clear();
	config.networks.critic.layerSizes.clear();
	config.critic.useHlGauss.emplace();
	config.critic.useHlGauss->tolerance = 0;
	config.critic.useHlGauss->warmPasses = 50;

	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto batch = MakeTinyExperience(torch::kCPU);

	auto params = learner.Networks().Critic()->parameters();
	{
		torch::NoGradGuard noGrad;
		params.front().zero_();
		params.back().fill_(4.f);
	}

	batch.data.targetValues = torch::full({BATCH_SIZE}, 4.f);
	const auto folder = RocketForgeTests::TestTempDir("gate");
	learner.SaveTo(folder);

	auto state = RocketForge::HlGaussCheckpoint::Read(folder).value();
	state.passes = 48;
	ASSERT_TRUE(RocketForge::JsonSaveToFile(state, folder / "HLG_STATE.json"));
	learner.LoadFrom(folder);

	RocketForge::Report report;
	learner.Learn(batch, report, false);
	ASSERT_EQ(report["Debug/Critic HL-Gauss Passes"], 49);
	ASSERT_FALSE(learner.Readout().UsesHistogram());

	learner.Learn(batch, report, false);
	ASSERT_EQ(report["Debug/Critic HL-Gauss Passes"], 50);
	ASSERT_FALSE(learner.Readout().UsesHistogram());
	{
		torch::NoGradGuard noGrad;
		params.back().fill_(-20.f);
	}

	learner.Learn(batch, report, false);
	ASSERT_EQ(report["Debug/Critic HL-Gauss Switched"], 1);
	ASSERT_TRUE(learner.Readout().UsesHistogram());
}

TEST(HlGauss, RejectsInvalidSupportAndSkipsDecomposedValueTargets) {
	auto config = MakeTinyPPOConfig();
	config.critic.useHlGauss.emplace();
	config.critic.useHlGauss->sigmaRatio = 0;
	ASSERT_THROW(RocketForge::PPOLearner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU), c10::Error);
	config.critic.useHlGauss->sigmaRatio = 0.75f;
	config.critic.decomposed.enabled = true;
	EXPECT_FALSE(config.UsesHlGauss());
}

TEST(HlGauss, CudaBF16ReadoutAndFP16UpdatesWithGoalTrunk) {
	ROCKETFORGE_REQUIRE_CUDA();

	auto config = MakeTinyPPOConfig();
	config.critic.useHlGauss.emplace();
	config.critic.useHlGauss->warmPasses = 0;
	config.PPO().useGoalCritic.emplace();
	config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
	const torch::Device device(torch::kCUDA);

	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, device);
	auto batch = MakeTinyExperience(device);
	batch.data.goalTargets = torch::ones({BATCH_SIZE}, device);

	RocketForge::Report report;
	learner.Learn(batch, report, false);
	ASSERT_TRUE(std::isfinite(report["Critic/HL-Gauss Cross Entropy"]));

	torch::NoGradGuard noGrad;
	torch::Tensor disagreement, goal;

	const auto full = learner.InferCriticHeads(batch.data.states, &disagreement, &goal);
	const auto chunks = batch.data.states.chunk(2);
	const auto first = learner.InferCriticHeads(chunks[0]);
	const auto second = learner.InferCriticHeads(chunks[1]);

	ASSERT_TRUE(torch::allclose(full, torch::cat({first, second}), 0.002, 0.0002));
	ASSERT_EQ(goal.numel(), BATCH_SIZE);
	ASSERT_TRUE(disagreement.defined());
}

#ifdef RG_CUDA_SUPPORT
TEST(AdvantageStage, CudaValueInferenceMemoryFollowsTheChunkRows) {
	ROCKETFORGE_REQUIRE_CUDA();
	namespace Allocator = c10::cuda::CUDACachingAllocator;
	constexpr auto AGGREGATE = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);

	constexpr int64_t ROWS = 1 << 18, CHUNK_ROWS = ROWS / 16;
	auto config = MakeTinyPPOConfig();
	config.rollout.batchSize = config.rollout.microBatchSize = ROWS;
	const torch::Device device(torch::kCUDA);
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, device);
	RocketForge::AdvantageStage stage(config, learner.ValueCritic().Needs());

	RocketForge::RolloutTensors tensors;
	tensors.states = torch::randn({ROWS, OBS_SIZE});
	tensors.actionMasks = torch::ones({ROWS, NUM_ACTIONS}, torch::kBool);

	// Returns the values and the allocator's peak above what was allocated before the inference.
	const auto predict = [&](int64_t maxChunkRows) {
		torch::NoGradGuard noGrad;
		const c10::DeviceIndex index = c10::cuda::current_device();
		Allocator::resetPeakStats(index);
		const int64_t before = Allocator::getDeviceStats(index).allocated_bytes[AGGREGATE].current;

		RocketForge::Report report;
		const torch::Tensor values =
			stage.Predict(tensors, learner.ValueCritic(), learner.Goal(), learner.CustomAddOns(), maxChunkRows, report).values;

		const int64_t peak = Allocator::getDeviceStats(index).allocated_bytes[AGGREGATE].peak;
		return std::pair{values, peak - before};
	};

	// Each call replaces the device copy of the states, so a first call gives both measurements the same one to replace.
	predict(ROWS);
	const auto [whole, wholePeak] = predict(ROWS);
	const auto [chunked, chunkedPeak] = predict(CHUNK_ROWS);

	EXPECT_TRUE(torch::allclose(whole, chunked, 1e-4, 1e-5));
	EXPECT_LT(chunkedPeak, wholePeak);
}
#endif

TEST(TwinCritics, AssignsOddBatchRowsAndTrainsBothOnASingleton) {
	CheckTwinCriticRowAssignment(torch::kCPU, 5, 5);
	CheckTwinCriticRowAssignment(torch::kCPU, 1, 1);
}

TEST(TwinCritics, OneRowCudaMicrobatchesPreserveTheOptimizerBatchSplit) {
	ROCKETFORGE_REQUIRE_CUDA();
	CheckTwinCriticRowAssignment(torch::Device(torch::kCUDA), 5, 5);
}

namespace {
	/** One-hot rows, so each critic network's input weight column changes only when that network trains on the row. */
	RocketForge::ExperienceBuffer MakeOneHotExperience(int rows) {
		RocketForge::ExperienceBuffer experience(17, torch::kCPU);
		experience.data.states = torch::eye(rows);
		experience.data.targetValues = torch::full({ rows }, 5.f);
		experience.data.actions = torch::zeros({ rows }, torch::kLong);
		experience.data.advantages = torch::ones({ rows });
		experience.data.logProbs = torch::zeros({ rows });
		experience.data.actionMasks = torch::ones({ rows, NUM_ACTIONS }, torch::kBool);
		return experience;
	}

	RocketForge::LearnerConfig MakeLinearCriticConfig(int networks, int64_t batchRows, int64_t microBatchRows) {
		auto config = MakeTinyPPOConfig();
		config.rollout.batchSize = batchRows;
		config.rollout.microBatchSize = microBatchRows;
		config.networks.sharedHead.layerSizes.clear();
		config.networks.critic.layerSizes.clear();
		config.training.policy.learningRate = 0.f;
		config.critic.networkCount = networks;
		return config;
	}
}

TEST(CriticNetworks, ThreeCriticNetworksSplitTheBatch) {
	constexpr int rows = 7;
	auto learnerConfig = MakeLinearCriticConfig(3, rows, 3);
	RocketForge::PPOLearner learner(rows, NUM_ACTIONS, learnerConfig, torch::kCPU);
	const std::vector<RocketForge::Model*> critics = learner.Networks().Critics();
	ASSERT_EQ(critics.size(), 3u);
	std::vector<torch::Tensor> weights, before;
	for (RocketForge::Model* critic : critics) {
		weights.push_back(critic->parameters().front());
		before.push_back(weights.back().detach().clone());
	}

	auto experience = MakeOneHotExperience(rows);
	RocketForge::Report report;
	learner.Learn(experience, report, false);

	// Network k trains on shuffled rows [k*7/3, (k+1)*7/3): two, two and three rows.
	const int expectedRows[] = { 2, 2, 3 };
	torch::Tensor timesTrained = torch::zeros({ rows }, torch::kInt);
	for (size_t k = 0; k < critics.size(); k++) {
		const torch::Tensor changed = weights[k].ne(before[k])[0];
		EXPECT_EQ(changed.sum().item<int>(), expectedRows[k]) << critics[k]->modelName;
		timesTrained += changed.to(torch::kInt);
	}
	EXPECT_TRUE(timesTrained.eq(1).all().item<bool>());
}

TEST(CriticNetworks, ThreeCriticNetworksSplitTheValidRows) {
	// Rows 7 to 9 don't train; the valid rows 0 to 6 split two, two and three among the networks, as a batch of seven would.
	constexpr int rows = 10, validRows = 7;
	auto learnerConfig = MakeLinearCriticConfig(3, validRows, 3);
	RocketForge::PPOLearner learner(rows, NUM_ACTIONS, learnerConfig, torch::kCPU);
	const std::vector<RocketForge::Model*> critics = learner.Networks().Critics();
	ASSERT_EQ(critics.size(), 3u);
	std::vector<torch::Tensor> weights, before;
	for (RocketForge::Model* critic : critics) {
		weights.push_back(critic->parameters().front());
		before.push_back(weights.back().detach().clone());
	}

	auto experience = MakeOneHotExperience(rows);
	experience.data.valid = (torch::arange(rows) < validRows).to(torch::kFloat32);
	RocketForge::Report report;
	learner.Learn(experience, report, false);

	const int expectedRows[] = { 2, 2, 3 };
	torch::Tensor timesTrained = torch::zeros({ rows }, torch::kInt);
	for (size_t k = 0; k < critics.size(); k++) {
		const torch::Tensor changed = weights[k].ne(before[k])[0];
		EXPECT_EQ(changed.sum().item<int>(), expectedRows[k]) << critics[k]->modelName;
		timesTrained += changed.to(torch::kInt);
	}
	EXPECT_TRUE(timesTrained.slice(0, 0, validRows).eq(1).all().item<bool>());
	EXPECT_TRUE(timesTrained.slice(0, validRows).eq(0).all().item<bool>());
}

TEST(CriticNetworks, OneRowBatchTrainsEveryNetwork) {
	auto learnerConfig = MakeLinearCriticConfig(3, 1, 1);
	RocketForge::PPOLearner learner(1, NUM_ACTIONS, learnerConfig, torch::kCPU);
	const std::vector<RocketForge::Model*> critics = learner.Networks().Critics();
	ASSERT_EQ(critics.size(), 3u);
	for (RocketForge::Model* critic : critics)
		critic->CopyWeightsFrom(*critics[0]);
	const torch::Tensor before = critics[0]->CopyParams();

	auto experience = MakeOneHotExperience(1);
	RocketForge::Report report;
	learner.Learn(experience, report, false);

	// The one row trains every network on the same target, so identical networks stay identical.
	EXPECT_FALSE(torch::equal(critics[0]->CopyParams(), before));
	for (RocketForge::Model* critic : critics)
		EXPECT_TRUE(torch::equal(critic->CopyParams(), critics[0]->CopyParams())) << critic->modelName;
}

TEST(CriticNetworks, LoadsTwoNetworksIntoThree) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.useFisherPenalty.reset();
	config.critic.networkCount = 2;
	RocketForge::PPOLearner two(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	RocketForge::Report report;
	two.Learn(experience, report, false);
	const auto folder = RocketForgeTests::TestTempDir("two-into-three");
	two.SaveTo(folder);

	auto threeConfig = config;
	threeConfig.critic.networkCount = 3;
	RocketForge::PPOLearner three(OBS_SIZE, NUM_ACTIONS, threeConfig, torch::kCPU);
	three.LoadFrom(folder);
	for (const char* name : { "critic", "critic2" })
		EXPECT_TRUE(torch::equal(three.FindModel(name)->CopyParams(), two.FindModel(name)->CopyParams())) << name;
	EXPECT_TRUE(torch::equal(three.Networks().Critic(2)->CopyParams(), two.Networks().Critic()->CopyParams()));

	// The new network's optimizer starts empty while the restored ones keep their moments.
	const auto resaved = RocketForgeTests::TestTempDir("two-into-three-resaved");
	std::ofstream(resaved / "RUNNING_STATS.json") << R"({"critic_networks":3})";
	three.SaveTo(resaved);
	EXPECT_LT(std::filesystem::file_size(resaved / "CRITIC3_OPTIM.lt"), std::filesystem::file_size(resaved / "CRITIC_OPTIM.lt"));
}

TEST(CriticNetworks, LoadsThreeNetworksIntoTwo) {
	auto config = MakeTinyPPOConfig();
	config.critic.networkCount = 3;
	RocketForge::PPOLearner three(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	const auto folder = RocketForgeTests::TestTempDir("three-into-two");
	three.SaveTo(folder);
	ASSERT_EQ(RocketForge::CheckpointFolders::CheckpointCriticNetworks(folder), 3);

	auto twoConfig = config;
	twoConfig.critic.networkCount = 2;
	RocketForge::PPOLearner two(OBS_SIZE, NUM_ACTIONS, twoConfig, torch::kCPU);
	two.LoadFrom(folder);
	for (const char* name : { "critic", "critic2" })
		EXPECT_TRUE(torch::equal(two.FindModel(name)->CopyParams(), three.FindModel(name)->CopyParams())) << name;
	EXPECT_EQ(two.Networks().Critic(2), nullptr);
}

TEST(CriticNetworks, RejectsANegativeCount) {
	auto config = MakeTinyPPOConfig();
	config.critic.networkCount = -1;
	EXPECT_THROW(RocketForge::PPOLearner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU), c10::Error);
}

TEST(PPOLearner, MissingPolicyRejectsTheCheckpointBeforeReplacingOtherWeights) {
	auto config = MakeTinyPPOConfig();
	RocketForge::PPOLearner saved(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	RocketForge::PPOLearner active(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	const auto folder = RocketForgeTests::TestTempDir("incomplete-actor");
	saved.SaveTo(folder);
	ASSERT_TRUE(std::filesystem::remove(folder / "POLICY.lt"));
	const auto criticBefore = active.Networks().Critic()->CopyParams();

	EXPECT_THROW(active.LoadFrom(folder), c10::Error);
	EXPECT_TRUE(torch::equal(active.Networks().Critic()->CopyParams(), criticBefore));
}

TEST(PPOLearner, SingleCriticResumeRequiresWeightsAndActorOnlyBootstrapStillWorks) {
	auto config = MakeTinyPPOConfig();
	config.critic.networkCount = 1;
	RocketForge::PPOLearner source(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	const auto folder = RocketForgeTests::TestTempDir("single-critic-restore");
	source.SaveTo(folder);
	ASSERT_TRUE(std::filesystem::remove(folder / "CRITIC.lt"));

	RocketForge::PPOLearner destination(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	const auto originalPolicy = destination.Networks().Policy().CopyParams();
	EXPECT_THROW(destination.LoadFrom(folder), c10::Error);
	EXPECT_TRUE(torch::equal(originalPolicy, destination.Networks().Policy().CopyParams()));

	ASSERT_TRUE(std::filesystem::remove(folder / "CRITIC_OPTIM.lt"));
	std::ofstream(folder / "RUNNING_STATS.json") << R"({"critic_networks":1})";
	EXPECT_THROW(destination.LoadFrom(folder), c10::Error);
	const bool bootstrap = true;
	destination.LoadFrom(folder, bootstrap);
	EXPECT_TRUE(torch::equal(source.Networks().Policy().CopyParams(), destination.Networks().Policy().CopyParams()));
}

TEST(TwinCritics, AnIncompleteTwinCheckpointMustHaveTheCriticsRequestedForLoad) {
	auto config = MakeTinyPPOConfig();
	RocketForge::PPOLearner twin(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto singleConfig = config;
	singleConfig.critic.networkCount = 1;
	RocketForge::PPOLearner single(OBS_SIZE, NUM_ACTIONS, singleConfig, torch::kCPU);
	const auto folder = RocketForgeTests::TestTempDir("incomplete");
	twin.SaveTo(folder);
	std::ofstream(folder / "RUNNING_STATS.json") << R"({"critic_networks":2})";

	ASSERT_THROW(single.SaveTo(folder), c10::Error);
	std::filesystem::remove(folder / "CRITIC2.lt");
	ASSERT_THROW(twin.LoadFrom(folder), c10::Error);
	ASSERT_NO_THROW(single.LoadFrom(folder));

	std::filesystem::remove(folder / "CRITIC.lt");
	ASSERT_THROW(single.LoadFrom(folder), c10::Error);
}

TEST(TwinCritics, ReusingWeightsFolderAfterOptOutPreservesSingleCriticBaseline) {
	auto config = MakeTinyPPOConfig();
	auto folder = RocketForgeTests::TestTempDir("reused");
	RocketForge::PPOLearner twin(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	twin.SaveTo(folder);

	auto singleConfig = config;
	singleConfig.critic.networkCount = 1;
	RocketForge::PPOLearner single(OBS_SIZE, NUM_ACTIONS, singleConfig, torch::kCPU);
	single.SaveTo(folder);
	ASSERT_FALSE(std::filesystem::exists(folder / "CRITIC2.lt"));
	ASSERT_FALSE(std::filesystem::exists(folder / "CRITIC2_OPTIM.lt"));

	twin.LoadFrom(folder);
	for (const char* name : { "critic", "critic2" })
		ASSERT_TRUE(torch::equal(twin.FindModel(name)->CopyParams(), single.Networks().Critic()->CopyParams()));
}

TEST(TwinCritics, UpgradesLegacyWeightsAndRestoresBothOptimizers) {
	auto singleConfig = MakeTinyPPOConfig();
	singleConfig.critic.networkCount = 1;
	RocketForge::PPOLearner single(OBS_SIZE, NUM_ACTIONS, singleConfig, torch::kCPU);
	ASSERT_EQ(single.Networks().Critic(1), nullptr);
	const auto singleFolder = RocketForgeTests::TestTempDir("single");
	single.SaveTo(singleFolder);

	auto config = MakeTinyPPOConfig();
	// The outer learner checkpoints the adaptive Fisher controller separately from these optimizer archives.
	config.policyUpdate.useFisherPenalty->control = RocketForge::FisherControlMode::Fixed;
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	learner.LoadFrom(singleFolder);
	ASSERT_TRUE(torch::equal(single.Networks().Critic()->CopyParams(), learner.Networks().Critic()->CopyParams()));
	ASSERT_TRUE(torch::equal(learner.Networks().Critic()->CopyParams(), learner.Networks().Critic(1)->CopyParams()));
	ASSERT_EQ(learner.ClonePolicy().Models().size(), 2u);
	ASSERT_EQ(learner.ClonePolicy().Critic(1), nullptr);

	auto experience = MakeTinyExperience(torch::kCPU);
	RocketForge::Report report;
	learner.Learn(experience, report, false);
	ASSERT_FALSE(torch::equal(learner.Networks().Critic()->CopyParams(), learner.Networks().Critic(1)->CopyParams()));
	const auto twinFolder = RocketForgeTests::TestTempDir("twin");
	learner.SaveTo(twinFolder);
	ASSERT_TRUE(std::filesystem::is_regular_file(twinFolder / "CRITIC2_OPTIM.lt"));

	single.LoadFrom(twinFolder);
	ASSERT_TRUE(torch::equal(single.Networks().Critic()->CopyParams(), learner.Networks().Critic()->CopyParams()));
	RocketForge::PPOLearner resumed(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	resumed.LoadFrom(twinFolder);

	// The same next update checks saved optimizer moments as well as both weight archives.
	auto sameExperience = experience;
	torch::manual_seed(17);
	learner.Learn(experience, report, false);
	torch::manual_seed(17);
	resumed.Learn(sameExperience, report, false);
	for (const char* name : { "policy", "shared_head", "critic", "critic2" })
		ASSERT_TRUE(torch::equal(learner.FindModel(name)->CopyParams(), resumed.FindModel(name)->CopyParams())) << name;
}

TEST(PolicyObjective, CispoPositiveClampsOnlyTheWeightAndPreservesNegativePpoGradients) {
	const torch::Tensor ratios = torch::tensor({0.5f, 1.05f, 1.25f, 1.6f, 0.7f, 0.95f, 1.6f, 1.6f});
	const torch::Tensor advantages = torch::tensor({2.f, 2.f, 2.f, 2.f, -2.f, -2.f, -2.f, 0.f}).reshape({-1, 1});
	const torch::Tensor old = torch::full_like(ratios, -2.f);
	RocketForge::LearnerConfig config;

	const auto gradient = [&] {
		torch::Tensor logProbs = (old + ratios.log()).requires_grad_(true);
		RocketForge::MeanPolicyLoss(
			logProbs,
			(logProbs - old).exp(),
			advantages,
			config.policyUpdate.policyObjective,
			config.policyUpdate.clipRange
		)
			.backward();
		return logProbs.grad() * ratios.numel();
	};

	EXPECT_TRUE(torch::allclose(gradient(), torch::tensor({-1.6f, -2.1f, -2.5f, -2.56f, 0.f, 1.9f, 3.2f, 0.f})));
	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;
	EXPECT_TRUE(torch::allclose(gradient(), torch::tensor({-1.f, -2.1f, 0.f, 0.f, 0.f, 1.9f, 3.2f, 0.f})));

	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::CispoPositive;
	config.policyUpdate.policyObjective.lowerClip = .4f;
	config.policyUpdate.policyObjective.upperClip = .1f;
	config.policyUpdate.clipRange = .4f;
	EXPECT_TRUE(torch::allclose(gradient(), torch::tensor({-1.2f, -2.1f, -2.2f, -2.2f, 1.4f, 1.9f, 3.2f, 0.f})));
}

TEST(PPOLearner, ReportsTheSharedHeadUpdateMagnitude) {
	const auto learn = [](RocketForge::LearnerConfig config) {
		torch::manual_seed(5);
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
		auto experience = MakeTinyExperience(torch::kCPU);
		RocketForge::Report report;
		const bool firstIteration = false;
		learner.Learn(experience, report, firstIteration);
		return report;
	};

	auto config = MakeTinyPPOConfig();
	ASSERT_FALSE(config.networks.sharedHead.layerSizes.empty());
	EXPECT_GT(learn(config)["Policy/Shared Head Update Magnitude"], 0.);

	config.networks.sharedHead.layerSizes.clear();
	EXPECT_FALSE(learn(config).Has("Policy/Shared Head Update Magnitude"));
}

TEST(PolicyObjective, Version2DefaultLearnerRetainsClippedPositiveUpdatesWithEntropyControlOff) {
	const auto run = [](RocketForge::LearnerConfig config) {
		torch::manual_seed(17);
		config.training.critic.learningRate = 0.f;
		config.policyUpdate.normalizeAdvantages = true;
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
		EXPECT_EQ(learner.entropyController.get(), nullptr);
		auto experience = MakeTinyExperience(torch::kCPU);
		auto& rows = experience.data;
		rows.actions.zero_();
		const torch::Tensor probs =
			RocketForge::ModelManager::InferPolicyProbsFromModels(learner.Networks(), rows.states, rows.actionMasks, 1.f, 0.f);
		rows.advantages = torch::tensor({1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 2.f, 2.f});
		const torch::Tensor ratios = torch::where(rows.advantages > 1, 1.5f, 0.7f);
		rows.logProbs = (probs.detach().select(1, 0) + 1e-11f).log() - ratios.log();

		RocketForge::Report report;
		learner.Learn(experience, report, false);
		EXPECT_DOUBLE_EQ(report["Debug/Policy Positive Advantage Above Clip Fraction"], 1.);
		EXPECT_NEAR(report["Debug/Policy Entropy Bonus"], report["Policy/Entropy"] * config.policyUpdate.entropyScale.Get(), 1e-7);
		return report["Policy/Update Magnitude"];
	};

	auto config = MakeTinyPPOConfig();
	// Isolate the policy objective when all of its sampled actions are clipped.
	config.policyUpdate.useFisherPenalty.reset();
	const double defaultUpdate = run(config);
	EXPECT_GT(defaultUpdate, 0.);
	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::CispoPositive;
	EXPECT_DOUBLE_EQ(run(config), defaultUpdate);
	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;
	EXPECT_EQ(run(config), 0.);

	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::AlgorithmDefault;
	config.policyUpdate.entropyScale = .02f;
	EXPECT_GT(run(config), 0.);
}

TEST(PolicyObjective, ClipFractionCountsPositiveRowsAcrossUnequalBatches) {
	auto config = MakeTinyPPOConfig();
	config.rollout.batchSize = config.rollout.microBatchSize = 3;
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	auto& rows = experience.data;
	{
		torch::NoGradGuard noGrad;
		rows.advantages = torch::tensor({1.f, 0.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f});
		const torch::Tensor ratios = torch::tensor({2.f, 2.f, 1.f, 2.f, 1.f, 2.f, 1.f, 1.f});
		const auto probs =
			RocketForge::ModelManager::InferPolicyProbsFromModels(learner.Networks(), rows.states, rows.actionMasks, 1.f, 0.f);
		rows.logProbs =
			RocketForge::EvaluatePolicyActions(probs, rows.actions, rows.actionMasks, config.policyUpdate.maskEntropy).logProbs -
			ratios.log();
	}

	RocketForge::Report report;
	learner.Learn(experience, report, false);
	EXPECT_NEAR(report["Debug/Policy Positive Advantage Above Clip Fraction"], 2. / 5., 1e-6);

	rows.advantages.zero_();
	learner.Learn(experience, report, false);
	EXPECT_DOUBLE_EQ(report["Debug/Policy Positive Advantage Above Clip Fraction"], 0.);
}

TEST(WienerPPO, DefaultGainsMatchTheConfiguredNumberOfEpochs) {
	const auto train = [](int epochs, int stepsPerMeasurement) {
		torch::manual_seed(17);
		auto config = MakeTinyPPOConfig();
		config.PPO().epochs = epochs;
		config.rollout.batchSize = 4;
		config.rollout.microBatchSize = 2;
		config.training.optimizer.wiener.lag = 0;
		config.training.optimizer.wiener.warmup = 2;
		config.training.optimizer.wiener.stepsPerMeasurement = stepsPerMeasurement;
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
		RocketForge::Report report;
		for (int rollout = 0; rollout < 6; ++rollout) {
			auto experience = MakeTinyExperience(torch::kCPU);
			learner.Learn(experience, report, rollout == 0);
		}

		return report["Optimizer/Wiener Mean Gain"];
	};

	for (const int epochs : {2, 4}) {
		SCOPED_TRACE(epochs);
		const double inherited = train(epochs, 0);
		EXPECT_GT(inherited, 0.0);
		EXPECT_DOUBLE_EQ(inherited, train(epochs, epochs));
		EXPECT_NE(inherited, train(epochs, 3));
	}
}

TEST(WienerPPO, MeasuresOnlyFreshPolicyBatchesAndStartsFreshAfterTransfer) {
	torch::manual_seed(17);
	auto config = MakeTinyPPOConfig();
	config.rollout.batchSize = 4;
	config.rollout.microBatchSize = 2;
	config.PPO().epochs = 3;
	ASSERT_EQ(
		RocketForge::ResolveGroupOptimizer(config, RocketForge::TrainableGroup::Kind::POLICY),
		RocketForge::ModelOptimType::WIENER_ADAM
	);
	config.training.optimizer.wiener.lag = 1;
	config.training.optimizer.wiener.warmup = 1;
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	RocketForge::Report report;
	learner.Learn(experience, report, true);
	EXPECT_EQ(report["Debug/Wiener Measurements"], 2);
	EXPECT_EQ(report["Debug/Wiener Ready Matrices"], 0);
	learner.Learn(experience, report, false);
	EXPECT_EQ(report["Debug/Wiener Measurements"], 4);
	EXPECT_GT(report["Debug/Wiener Ready Matrices"], 0);

	learner.SetLearningRates(0, config.training.critic.learningRate);
	const auto frozen = learner.Networks().Policy().CopyParams().clone();
	learner.Learn(experience, report, false);
	EXPECT_EQ(report["Debug/Wiener Measurements"], 4);
	EXPECT_TRUE(torch::equal(frozen, learner.Networks().Policy().CopyParams()));

	learner.BeginTransfer(0.001f);
	EXPECT_FALSE(learner.Training().GroupFor(learner.Networks().Policy()).HasOptimizer());
	learner.EndTransfer();
	learner.SetLearningRates(config.training.policy.learningRate, config.training.critic.learningRate);
	learner.Learn(experience, report, false);
	EXPECT_EQ(report["Debug/Wiener Measurements"], 2);
	EXPECT_FALSE(report.Has("Optimizer/Wiener Mean Gain"));
	EXPECT_FALSE(report.Has("Optimizer/Wiener Gain EffRank"));
	EXPECT_FALSE(report.Has("Optimizer/Wiener Max Gain"));
	EXPECT_FALSE(report.Has("Debug/Wiener Vec Mean Gain"));
}

TEST(EntropyController, AcceptsAStageStartingAtTheUpperBoundAndForcedActions) {
	auto cfg = MakeTinyPPOConfig();
	cfg.policyUpdate.entropyScale = .3f;
	cfg.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Adaptive;
	RocketForge::EntropyController control(cfg);
	EXPECT_DOUBLE_EQ(control.Coefficient(), cfg.PPO().useEntropyController->maxCoefficient);
	auto forced = torch::ones({1, 1});
	auto mask = torch::ones({1, 1}, torch::kBool);
	const torch::Tensor actions = torch::zeros({1}, torch::kInt64);
	EXPECT_DOUBLE_EQ(RocketForge::EvaluatePolicyActions(forced, actions, mask, true).entropy.mean().item<double>(), 0);
	EXPECT_DOUBLE_EQ(RocketForge::EvaluatePolicyActions(forced, actions, mask, false).entropy.mean().item<double>(), 0);
	cfg.policyUpdate.entropyScale = RocketForge::ScheduledFloat(.02f, .01f, 1000);
	EXPECT_NE(RocketForge::AlgorithmValidationError(cfg), nullptr);
	cfg.policyUpdate.entropyScale = .02f;
	cfg.PPO().useEntropyController->windowTimesteps = 0;
	EXPECT_NE(RocketForge::AlgorithmValidationError(cfg), nullptr);
}

TEST(EntropyController, RejectsAWindowTooShortToHoldFourIterations) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .02f;
	auto& controllerConfig = config.PPO().useEntropyController.emplace();
	controllerConfig.windowTimesteps = RocketForge::EntropyControllerConfig::MIN_WINDOW_UPDATES * config.rollout.timestepsPerIteration;
	EXPECT_EQ(RocketForge::AlgorithmValidationError(config), nullptr);

	// A window of three iterations' timesteps never holds the four updates a decision needs.
	controllerConfig.windowTimesteps -= 1;
	EXPECT_STREQ(
		RocketForge::AlgorithmValidationError(config),
		"Entropy Window Timesteps must be at least four times Timesteps / Iteration"
	);
}

TEST(PPOLearner, ValidationRejectsSettingsThatCannotTrain) {
	struct Case {
		const char* name;
		std::function<void(RocketForge::LearnerConfig&)> change;
		bool valid;
	};

	using Config = RocketForge::LearnerConfig;
	const float notANumber = std::numeric_limits<float>::quiet_NaN();
	const std::vector<Case> cases = {
		{"defaults", [](Config&) {}, true},
		{"gamma above 1", [](Config& c) { c.advantages.gamma = 1.5f; }, false},
		{"gamma of 1", [](Config& c) { c.advantages.gamma = 1; }, true},
		{"gamma not a number", [=](Config& c) { c.advantages.gamma = notANumber; }, false},
		{"lambda below 0", [](Config& c) { c.advantages.lambda = -0.1f; }, false},
		{"critic lambda above 1", [](Config& c) { c.advantages.criticTargetLambda = 9.5f; }, false},
		{"negative policy learning rate", [](Config& c) { c.training.policy.learningRate = -1e-4f; }, false},
		{"learning rate of 0", [](Config& c) { c.training.critic.learningRate = 0.f; }, true},
		{"entropy schedule dips below 0", [](Config& c) { c.policyUpdate.entropyScale = {0.01f, 0.02f, 1000}; }, false},
		{"tick skip below the action delay",
		 [](Config& c) {
			 c.tickSkip = 4;
			 c.actionDelay = 7;
		 },
		 false},
		{"tick skip equal to the action delay", [](Config& c) { c.tickSkip = c.actionDelay = 4; }, true},
		{"no tick skip", [](Config& c) { c.tickSkip = c.actionDelay = 0; }, false},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.name);
		RocketForge::LearnerConfig config = MakeTinyPPOConfig();
		config.PPO().useEntropyController.reset();
		testCase.change(config);
		EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config) == nullptr, testCase.valid);
	}
}

TEST(PPOLearner, TeamEntropyScalesStartTheControllersCoefficients) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .02f;
	config.PPO().useEntropyController.reset();
	config.policyUpdate.entropyScale3v3 = 0.008f;
	EXPECT_EQ(RocketForge::AlgorithmValidationError(config), nullptr);

	config.policyUpdate.entropyScale2v2 = -0.01f;
	EXPECT_STREQ(RocketForge::AlgorithmValidationError(config), "1v1, 2v2 and 3v3 Entropy Scale must be finite and at least 0");

	auto& controllerConfig = config.PPO().useEntropyController.emplace();
	controllerConfig.windowTimesteps = RocketForge::EntropyControllerConfig::MIN_WINDOW_UPDATES * config.rollout.timestepsPerIteration;
	config.policyUpdate.entropyScale2v2 = 0.016f;
	EXPECT_EQ(RocketForge::AlgorithmValidationError(config), nullptr);

	// The controller starts each team size there, so the start has to lie within the coefficients it can reach.
	config.policyUpdate.entropyScale2v2 = 0.5f;
	EXPECT_STREQ(RocketForge::AlgorithmValidationError(config), "1v1, 2v2 and 3v3 Entropy Scale must be within the controller bounds");
}

TEST(EntropyController, RecoversOrthogonalAndParallelGradientComponents) {
	constexpr int groups = 8;
	RocketForge::EntropyGradientGram gram{groups};
	// Every arena has the same 2-D gradients g=(3,4) and h=(2,0).
	gram.policy.assign(groups * groups, 25);
	gram.entropy.assign(groups * groups, 4);
	gram.cross.assign(groups * groups, 6);
	const auto estimate = RocketForge::EstimateEntropyGradients(gram);
	ASSERT_TRUE(estimate.valid);
	EXPECT_DOUBLE_EQ(estimate.refinement, 3);
	EXPECT_DOUBLE_EQ(estimate.perpendicularSquared, 16);
	ASSERT_NEAR(estimate.entropyGradientNorm, 2, 1e-12);
	ASSERT_NEAR(estimate.rawPerpendicularSquared, 16, 1e-12);
	ASSERT_NEAR(estimate.directionCorrection, 0, 1e-12);
	EXPECT_DOUBLE_EQ(estimate.refinementSE, 0);
	EXPECT_DOUBLE_EQ(estimate.perpendicularSE, 0);
	gram.entropy.assign(groups * groups, 0);
	EXPECT_FALSE(RocketForge::EstimateEntropyGradients(gram).valid);
	gram.cross.front() = std::numeric_limits<double>::quiet_NaN();
	EXPECT_FALSE(RocketForge::EstimateEntropyGradients(gram).valid);
}

TEST(EntropyController, NoisyGroupsMatchTheReferenceEstimateAndUncertainty) {
	constexpr int groups = 5;
	const double policy[groups][2] = {{1,3}, {2,4}, {3,2}, {4,5}, {2,1}};
	const double entropy[groups][2] = {{2,0}, {3,1}, {2,-1}, {1,1}, {2,2}};
	const auto dot = [](const auto& a, const auto& b) { return a[0] * b[0] + a[1] * b[1]; };
	RocketForge::EntropyGradientGram gram{groups};
	for (int i = 0; i < groups; ++i) {
		for (int j = 0; j < groups; ++j) {
			gram.policy.push_back(dot(policy[i], policy[j]));
			gram.entropy.push_back(dot(entropy[i], entropy[j]));
			gram.cross.push_back(dot(policy[i], entropy[j]));
		}
	}

	// The expected perpendicular component includes the correction for noise in the entropy direction.
	const auto estimate = RocketForge::EstimateEntropyGradients(gram);
	ASSERT_TRUE(estimate.valid);
	EXPECT_NEAR(estimate.refinement, 3.0882488563032822, 1e-12);
	EXPECT_NEAR(estimate.perpendicularSquared, 3.6036413229864159, 1e-12);
	EXPECT_NEAR(estimate.refinementSE, .83017121707933306, 1e-12);
	EXPECT_NEAR(estimate.perpendicularSE, 6.1999739857050136, 1e-12);
	ASSERT_GT(estimate.directionCorrection, 0);
	ASSERT_NEAR(estimate.rawPerpendicularSquared - estimate.directionCorrection, estimate.perpendicularSquared, 1e-12);
}

TEST(EntropyController, WindowAveragesSignedUpdatesAndEstimatesErrorFromTheirSpread) {
	// Within-update errors play no part: the spread between updates gives the window's uncertainty.
	std::deque<RocketForge::EntropyWindowSample> samples = {
		{.refinement = 1, .perpendicularSquared = -3, .entropyGradientNorm = 2, .timesteps = 100},
		{.refinement = 2, .perpendicularSquared = 0, .entropyGradientNorm = 2, .timesteps = 100},
		{.refinement = 3, .perpendicularSquared = 3, .entropyGradientNorm = 2, .timesteps = 100},
	};
	const auto mean = RocketForge::EstimateEntropyWindow(samples);

	ASSERT_TRUE(mean.valid);
	ASSERT_NEAR(mean.refinement, 2, 1e-12);
	ASSERT_NEAR(mean.perpendicularSquared, 0, 1e-12);
	ASSERT_NEAR(mean.entropyGradientNorm, 2, 1e-12);
	ASSERT_NEAR(mean.refinementSE, std::sqrt(1. / 3), 1e-12);
	ASSERT_NEAR(mean.perpendicularSE, std::sqrt(3.), 1e-12);

	// A larger update carries proportionally more weight.
	const auto weighted = RocketForge::EstimateEntropyWindow({{.refinement = 1, .timesteps = 300}, {.refinement = 5, .timesteps = 100}});
	ASSERT_TRUE(weighted.valid);
	ASSERT_NEAR(weighted.refinement, 2, 1e-12);

	EXPECT_FALSE(RocketForge::EstimateEntropyWindow({samples.front()}).valid);
	samples[1].timesteps = 0;
	EXPECT_FALSE(RocketForge::EstimateEntropyWindow(samples).valid);
}

// The saved state of one team size; player count 0 is the group of every row.
/** The saved block of the team size with this many players; a controller of one group saves that group at the top level. */
static const nlohmann::json& SavedTeam(const nlohmann::json& saved, int players = 0) {
	if (!saved.contains("teams"))
		return saved;

	for (const nlohmann::json& team : saved.at("teams")) {
		if (team.at("players") == players)
			return team;
	}

	throw std::out_of_range("the checkpoint saved no team of " + std::to_string(players) + " players");
}

TEST(EntropyController, ResumesItsWindowForTheSamePolicyAndTrimsItToTheCurrentSize) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .02f;
	config.PPO().useEntropyController.emplace().windowTimesteps = 2400;
	nlohmann::json saved = {{"version", 3}, {"identity", "same policy"}, {"coefficient", .02}, {"calibrated", true}};
	constexpr int SAVED_UPDATES = 6;
	constexpr int UPDATE_TIMESTEPS = 400;

	for (int update = 1; update <= SAVED_UPDATES; update++)
		saved["window"].push_back({{"refinement", update}, {"perpendicular_squared", 1}, {"timesteps", UPDATE_TIMESTEPS}});

	const auto resumedWindow = [&](const std::string& identity) {
		RocketForge::EntropyController controller(config);
		auto loader = RocketForge::JsonArchive::MakeLoader(saved);
		controller.SerializeCheckpoint(loader, identity);
		nlohmann::json resaved;
		auto saver = RocketForge::JsonArchive::MakeSaver(resaved);
		controller.SerializeCheckpoint(saver, identity);
		return SavedTeam(resaved).at("window");
	};

	ASSERT_EQ(resumedWindow("same policy").size(), 6u);

	// The oldest estimate falls outside a 2,000-timestep window once the newer five cover it.
	config.PPO().useEntropyController->windowTimesteps = 2000;
	const auto trimmed = resumedWindow("same policy");
	ASSERT_EQ(trimmed.size(), 5u);
	EXPECT_DOUBLE_EQ(trimmed.front().at("refinement").get<double>(), 2);

	// A window shorter than the updates a decision needs still keeps that many.
	config.PPO().useEntropyController->windowTimesteps = 800;
	const auto kept = resumedWindow("same policy");
	ASSERT_EQ(kept.size(), static_cast<size_t>(RocketForge::EntropyController::MIN_WINDOW_UPDATES));
	EXPECT_DOUBLE_EQ(kept.front().at("refinement").get<double>(), 3);
	EXPECT_TRUE(resumedWindow("different policy").empty());
}

// Loads a saved controller state into a fresh controller for the same policy, then saves what it restored.
static nlohmann::json RestoreAndResave(const RocketForge::LearnerConfig& config, const nlohmann::json& saved) {
	RocketForge::EntropyController controller(config);
	auto loader = RocketForge::JsonArchive::MakeLoader(saved);
	controller.SerializeCheckpoint(loader, "same policy");

	nlohmann::json resaved;
	auto saver = RocketForge::JsonArchive::MakeSaver(resaved);
	controller.SerializeCheckpoint(saver, "same policy");

	return resaved;
}

TEST(EntropyController, RestoresItsWindowOnlyWithinTheSameSegment) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .02f;
	config.PPO().useEntropyController.emplace().windowTimesteps = 1000;
	config.runtime.segmentId = "v1.00_example_ball_chase";
	const nlohmann::json saved = {
		{"version", 3},
		{"identity", "same policy"},
		{"coefficient", .075},
		{"calibrated", true},
		{"segment", "v1.00_example_ball_chase"},
		{"window", nlohmann::json::array({{{"refinement", 1}, {"perpendicular_squared", 1}, {"timesteps", 400}}})}
	};

	const nlohmann::json resumed = RestoreAndResave(config, saved);
	EXPECT_DOUBLE_EQ(SavedTeam(resumed).at("coefficient").get<double>(), .075);
	EXPECT_EQ(SavedTeam(resumed).at("window").size(), 1u);
	EXPECT_EQ(resumed.at("segment"), config.runtime.segmentId);

	// The next segment can train toward different rewards, so it keeps the coefficient but refills the window.
	config.runtime.segmentId = "v1.01_example_ball_chase";
	const nlohmann::json next = RestoreAndResave(config, saved);
	EXPECT_DOUBLE_EQ(SavedTeam(next).at("coefficient").get<double>(), .075);
	EXPECT_TRUE(SavedTeam(next).at("window").empty());

	// A checkpoint that doesn't name its segment can't show that it continues this one.
	nlohmann::json unnamed = saved;
	unnamed.erase("segment");
	config.runtime.segmentId = "v1.00_example_ball_chase";
	EXPECT_TRUE(SavedTeam(RestoreAndResave(config, unnamed)).at("window").empty());
}

TEST(EntropyController, RestoresACoefficientSavedWithoutAWindowAndStartsAnEmptyOne) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .02f;
	config.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Adaptive;
	const nlohmann::json saved = {{"version", 3}, {"identity", "same policy"}, {"coefficient", .075}, {"calibrated", true}};

	const nlohmann::json resumed = RestoreAndResave(config, saved);
	EXPECT_DOUBLE_EQ(SavedTeam(resumed).at("coefficient").get<double>(), .075);
	EXPECT_TRUE(SavedTeam(resumed).at("window").empty());

	// One group keeps saving version 3, which earlier builds can still read.
	EXPECT_EQ(resumed.at("version"), 3);
}

TEST(EntropyController, DropsRestoredUpdatesWithNonfiniteValuesOrNoTimesteps) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .02f;
	config.PPO().useEntropyController.emplace().windowTimesteps = 1000;
	const double nan = std::numeric_limits<double>::quiet_NaN();
	const double infinity = std::numeric_limits<double>::infinity();
	const nlohmann::json saved = {
		{"version", 3},
		{"identity", "same policy"},
		{"coefficient", .02},
		{"calibrated", true},
		{"window",
		 nlohmann::json::array(
			 {{{"refinement", nan}, {"timesteps", 100}},
			  {{"perpendicular_squared", infinity}, {"timesteps", 100}},
			  {{"raw_perpendicular_squared", -infinity}, {"timesteps", 100}},
			  {{"direction_correction", nan}, {"timesteps", 100}},
			  {{"entropy_gradient_norm", infinity}, {"timesteps", 100}},
			  {{"refinement", 1}, {"timesteps", 0}},
			  {{"refinement", 1}, {"timesteps", -100}},
			  {{"refinement", 1}, {"timesteps", nan}},
			  {{"refinement", 2}, {"timesteps", 100}}}
		 )}
	};

	const nlohmann::json window = SavedTeam(RestoreAndResave(config, saved)).at("window");
	ASSERT_EQ(window.size(), 1u);
	EXPECT_DOUBLE_EQ(window.front().at("refinement").get<double>(), 2);
}

TEST(EntropyController, KeepsItsCoefficientAcrossSettingChanges) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .02f;
	config.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Adaptive;
	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::CispoPositive;
	RocketForge::EntropyController source(config);
	nlohmann::json saved;
	auto saver = RocketForge::JsonArchive::MakeSaver(saved);
	source.SerializeCheckpoint(saver, "same policy");
	saved["coefficient"] = .075;

	const auto restore = [&] {
		RocketForge::EntropyController resumed(config);
		auto loader = RocketForge::JsonArchive::MakeLoader(saved);
		resumed.SerializeCheckpoint(loader, "same policy");
		return resumed.Coefficient();
	};
	EXPECT_DOUBLE_EQ(restore(), .075);
	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;
	config.policyUpdate.clipRange = .25f;
	EXPECT_DOUBLE_EQ(restore(), .075);
	config.policyUpdate.entropyScale = .03f;
	config.PPO().useEntropyController->windowTimesteps = 50'000'000;
	EXPECT_DOUBLE_EQ(restore(), .075);

	// New limits clamp the carried coefficient.
	config.PPO().useEntropyController->maxCoefficient = .05;
	EXPECT_DOUBLE_EQ(restore(), .05);

	config.PPO().useEntropyController->mode = RocketForge::EntropyControlMode::Shadow;
	EXPECT_DOUBLE_EQ(restore(), .03f);
}

TEST(EntropyController, ShadowCheckpointsPassNoCoefficientToAdaptiveStages) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .01f;
	config.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Shadow;
	RocketForge::EntropyController shadow(config);
	nlohmann::json saved;
	auto saver = RocketForge::JsonArchive::MakeSaver(saved);
	shadow.SerializeCheckpoint(saver, "same policy");

	config.policyUpdate.entropyScale = .02f;
	config.PPO().useEntropyController->mode = RocketForge::EntropyControlMode::Adaptive;
	RocketForge::EntropyController adaptive(config);
	auto loader = RocketForge::JsonArchive::MakeLoader(saved);
	adaptive.SerializeCheckpoint(loader, "same policy");
	EXPECT_DOUBLE_EQ(adaptive.Coefficient(), .02f);
}

TEST(EntropyController, LogsWhyASavedCoefficientIsDiscarded) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.entropyScale = .02f;
	config.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Adaptive;
	RocketForge::EntropyController controller(config);
	nlohmann::json saved;
	auto saver = RocketForge::JsonArchive::MakeSaver(saved);
	controller.SerializeCheckpoint(saver, "same policy");

	const auto loadLog = [&](const nlohmann::json& state, const std::string& identity) {
		auto loader = RocketForge::JsonArchive::MakeLoader(state);
		testing::internal::CaptureStdout();
		controller.SerializeCheckpoint(loader, identity);
		return testing::internal::GetCapturedStdout();
	};

	EXPECT_EQ(loadLog(nlohmann::json::object(), "same policy"), "");
	EXPECT_EQ(loadLog(saved, "same policy"), "");
	EXPECT_NE(loadLog(saved, "other policy").find("different policy architecture"), std::string::npos);

	nlohmann::json shadow = saved;
	shadow["calibrated"] = false;
	EXPECT_NE(loadLog(shadow, "same policy").find("shadow-mode run"), std::string::npos);

	nlohmann::json older = saved;
	older["version"] = 2;
	EXPECT_NE(loadLog(older, "same policy").find("version differs"), std::string::npos);

	// A coefficient outside the current bounds is clamped into them rather than discarded.
	saved["coefficient"] = 1.0;
	EXPECT_EQ(loadLog(saved, "same policy"), "");
	EXPECT_DOUBLE_EQ(controller.Coefficient(), config.PPO().useEntropyController->maxCoefficient);
}

TEST(PolicyCheckpointIdentity, NamesThePolicyArchitectureOnly) {
	auto config = MakeTinyPPOConfig();
	const auto identityOf = [&] {
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
		return RocketForge::PolicyCheckpointIdentity(learner);
	};
	const std::string identity = identityOf();

	config.critic.networkCount = 3;
	config.policyUpdate.clipRange = .3f;
	config.networks.critic.layerSizes = {16};
	EXPECT_EQ(identityOf(), identity);

	config.networks.policy.layerSizes = {16};
	EXPECT_NE(identityOf(), identity);
}

TEST(EntropyController, HoldsWheneverTheUpperImprovementBoundIsNonpositive) {
	const RocketForge::EntropyControllerConfig cfg;
	constexpr double used = .02;
	constexpr double entropy = .5;
	const RocketForge::EntropyGradientEstimate cases[] =
		{{1, -1, 0, 0, true}, {1, -1, 0, .5, true}, {0, 0, 0, 0, true}, {-1, -1, 0, .25, true}};

	for (const auto& estimate : cases) {
		SCOPED_TRACE(estimate.refinement);
		SCOPED_TRACE(estimate.perpendicularSE);
		const auto decision = RocketForge::DecideEntropyCoefficient(cfg, used, entropy, estimate, 1e6);

		EXPECT_TRUE(decision.invalidWindow);
		EXPECT_FALSE(decision.gated);
		EXPECT_EQ(decision.direction, 0);
		EXPECT_DOUBLE_EQ(decision.proposedCoefficient, used);
	}
}

TEST(EntropyController, GatesAndLimitsOnlyResolvedDirections) {
	RocketForge::EntropyControllerConfig cfg;
	const auto step = [&](double r, double n2, double seR, double seN, double entropy, double used = .02, double timesteps = 1e6) {
		return RocketForge::DecideEntropyCoefficient(cfg, used, entropy, {r, n2, seR, seN, true}, timesteps);
	};

	// A ratio far from the target saturates at a log error of two.
	const double fullStep = 2 * cfg.gainPerMillionSteps;
	const double aboveGate = cfg.maxEntropy + .01;
	EXPECT_NEAR(step(0, 1, 0, 0, cfg.maxEntropy).proposedCoefficient, .02 * std::exp(fullStep), 1e-14);
	EXPECT_TRUE(step(0, 1, 0, 0, aboveGate).gated);
	EXPECT_DOUBLE_EQ(step(0, 1, 0, 0, aboveGate).proposedCoefficient, .02);

	// The step scales with the update's timesteps, so the rate per timestep doesn't depend on batch size.
	EXPECT_NEAR(step(0, 1, 0, 0, .5, .02, 1e6 / 4).proposedCoefficient, .02 * std::exp(fullStep / 4), 1e-14);

	// An interval crossing zero still gives a usable lower ratio bound.
	const auto crossing = step(100, -1, 0, 1, .8);

	EXPECT_FALSE(crossing.invalidWindow);
	EXPECT_EQ(crossing.direction, -1);
	ASSERT_NEAR(crossing.proposedCoefficient, .02 * std::exp(-fullStep), 1e-14);
	EXPECT_EQ(step(5, 1, 0, 0, .5).direction, 0);
	EXPECT_EQ(step(6, 1, 1, 0, .5).direction, 0);
	EXPECT_EQ(step(4, 1, 0, .5, .5).direction, 0);
	EXPECT_DOUBLE_EQ(step(0, 1, 0, 0, .5, cfg.maxCoefficient).proposedCoefficient, cfg.maxCoefficient);
	cfg.minEntropy = .4;
	EXPECT_TRUE(step(20, 1, 0, 0, .39).gated);
	cfg.gainPerMillionSteps = 1;
	EXPECT_NEAR(step(0, 1, 0, 0, .5).proposedCoefficient, .021, 1e-14);
	EXPECT_NEAR(step(100, 1, 0, 0, .5).proposedCoefficient, .02 / 1.05, 1e-14);
}

TEST(EntropyController, RefinementCrossingZeroRulesOutOnlyADecrease) {
	const RocketForge::EntropyControllerConfig config;
	constexpr double used = .02;
	constexpr double entropy = .5;
	constexpr double timesteps = 1e6;

	// Refinement 2 ± 4 crosses zero, and its upper end puts the ratio range across the target of 5.
	const RocketForge::EntropyGradientEstimate straddling = {.refinement = 2, .perpendicularSquared = 1, .refinementSE = 2, .valid = true};
	const RocketForge::EntropyDecision hold = RocketForge::DecideEntropyCoefficient(config, used, entropy, straddling, timesteps);

	EXPECT_FALSE(hold.invalidWindow);
	EXPECT_FALSE(hold.gated);
	EXPECT_EQ(hold.direction, 0);
	EXPECT_DOUBLE_EQ(hold.lowerRatio, 0);
	EXPECT_DOUBLE_EQ(hold.upperRatio, 6);
	EXPECT_DOUBLE_EQ(hold.proposedCoefficient, used);

	// With its upper end below the target, the same crossing calls for an increase.
	const RocketForge::EntropyGradientEstimate below = {.refinement = 1, .perpendicularSquared = 1, .refinementSE = 1, .valid = true};
	const RocketForge::EntropyDecision raise = RocketForge::DecideEntropyCoefficient(config, used, entropy, below, timesteps);

	EXPECT_EQ(raise.direction, 1);
	EXPECT_GT(raise.proposedCoefficient, used);
}

static void CheckAnalyticSharpening(RocketForge::PolicyObjective objective) {
	torch::manual_seed(16);
	auto cfg = MakeTinyPPOConfig();
	cfg.policyUpdate.entropyScale = .02f;
	cfg.policyUpdate.normalizeAdvantages = false;
	cfg.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Adaptive;
	const int totalRows = 9 * cfg.PPO().useEntropyController->arenaGroups;

	// The window holds four updates, the fewest a decision needs.
	cfg.PPO().useEntropyController->windowTimesteps = 4 * totalRows;
	cfg.policyUpdate.maskEntropy = true;
	cfg.policyUpdate.policyObjective.mode = objective;
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, cfg, torch::kCPU);
	auto& control = *learner.entropyController;

	// A zero microbatch uses the optimizer batch size, including for a standalone probe.
	cfg.rollout.microBatchSize = 0;
	auto obs = torch::randn({1, OBS_SIZE});
	auto mask = torch::tensor({{true, true, true, false}});
	auto probs =
		RocketForge::ModelManager::InferPolicyProbsFromModels(learner.Networks(), obs, mask, cfg.networks.inference.temperature, 0.f)
			.detach();
	auto valid = probs.flatten().narrow(0, 0, 3);
	const double expectedEntropy = -(valid * valid.log()).sum().item<double>() / std::log(3.);
	// Each group visits every legal action equally often.
	// With this advantage the clipped policy-loss gradient at ratio one equals the normalized entropy gradient.
	auto advantages = 3 * valid * valid.log() / std::log(3.);
	const bool cispo = objective == RocketForge::PolicyObjective::CispoPositive;
	if (cispo) {
		// A constant baseline times p(a) contributes zero expected score gradient under this uniform fixture.
		// It makes every advantage positive, so only CISPO can recover the same gradient above the PPO clip.
		advantages = (advantages + 3 * valid * (1 - valid.log().min()) / std::log(3.)) / (1 + cfg.policyUpdate.policyObjective.upperClip);
	}
	RocketForge::ExperienceTensors rollout;
	rollout.states = obs.repeat({totalRows, 1});
	rollout.actionMasks = mask.repeat({totalRows, 1});
	rollout.actions = torch::arange(3, torch::kInt64).repeat({totalRows / 3});
	rollout.logProbs = (valid.log() - (cispo ? std::log(1.6f) : 0.f)).repeat({totalRows / 3});
	rollout.advantages = advantages.repeat({totalRows / 3});
	rollout.arenaIndices = torch::arange(cfg.PPO().useEntropyController->arenaGroups, torch::kInt64).repeat_interleave(9);
	std::vector<RocketForge::ExperienceTensors> batches;
	auto rowMap = torch::arange(totalRows, torch::kInt64).view({-1, 9});
	for (int batchIndex = 0; batchIndex < 2; ++batchIndex) {
		RocketForge::ExperienceTensors batch;
		const int repeats = batchIndex + 1;
		const int rows = 3 * cfg.PPO().useEntropyController->arenaGroups * repeats;
		batch.sourceRows = rowMap.narrow(1, batchIndex * 3, 3 * repeats).flatten();
		batch.validRows = rows;
		batches.push_back(batch);
	}

	for (int i = 1; i <= 4; ++i) {
		RocketForge::Report report;
		control.Observe(rollout, batches, learner.Networks(), cfg, report);
		EXPECT_EQ(report["Debug/Entropy Controller Probe Rows"], 72);
		EXPECT_NEAR(report["Debug/Entropy Controller Probe Entropy"], expectedEntropy, 1e-6);
		EXPECT_NEAR(report["Debug/Entropy Controller Gate Entropy"], expectedEntropy, 1e-6);
		EXPECT_NEAR(
			report["Debug/Entropy Controller All Actions Entropy"],
			expectedEntropy * std::log(3.) / std::log(static_cast<double>(NUM_ACTIONS)),
			1e-6
		);
		EXPECT_EQ(report["Debug/Entropy Controller Evaluated"], i == 4);
		if (i == 4) {
			const double refinement = report["Debug/Entropy Controller Refinement"];
			const double norm = report["Debug/Entropy Controller Entropy Gradient Norm"];
			const double pressure = report["Debug/Entropy Controller Entropy Pressure"];

			EXPECT_GT(refinement, 0);
			ASSERT_NEAR(refinement, norm, 1e-6);
			ASSERT_NEAR(pressure, .02f * norm, 1e-12);
			ASSERT_NEAR(report["Debug/Entropy Controller Net Refinement"], refinement - pressure, 1e-12);
			ASSERT_NEAR(report["Entropy Controller/Refinement To Pressure"], refinement / pressure, 1e-10);

			// Analytically zero perpendicular signal can round to either side of zero.
			const double squared = report["Debug/Entropy Controller Perpendicular Squared"];
			const bool invalid = squared + 2 * report["Debug/Entropy Controller Perpendicular SE"] <= 0;

			ASSERT_NEAR(squared, 0, 1e-10);
			EXPECT_EQ(report["Entropy Controller/Invalid Window"], invalid);
			EXPECT_EQ(report["Entropy Controller/Decision"], invalid ? 0 : -1);
			const double fullStep = 2 * cfg.PPO().useEntropyController->gainPerMillionSteps * totalRows / 1e6;
			ASSERT_NEAR(control.Coefficient(), invalid ? .02f : .02f * std::exp(-fullStep), 1e-12);
		}
	}
	nlohmann::json saved;
	auto save = RocketForge::JsonArchive::MakeSaver(saved);
	control.SerializeCheckpoint(save, "fixture");
	auto load = RocketForge::JsonArchive::MakeLoader(saved);
	control.SerializeCheckpoint(load, "fixture");
	RocketForge::Report resumed;
	control.Observe(rollout, batches, learner.Networks(), cfg, resumed);

	// The restored window lets the next update decide at once; its oldest estimate makes room for the new one.
	EXPECT_EQ(resumed["Entropy Controller/Window Updates"], 4);
	EXPECT_EQ(resumed["Debug/Entropy Controller Evaluated"], 1);
}

TEST(EntropyController, GroupedPolicyHeadGradientsMatchAnalyticSharpeningAtFixedWeights) {
	CheckAnalyticSharpening(RocketForge::PolicyObjective::ClippedPPO);
}

TEST(EntropyController, CispoPositiveProbeRetainsTheAnalyticGradientBeyondThePpoClip) {
	CheckAnalyticSharpening(RocketForge::PolicyObjective::CispoPositive);
}

TEST(EntropyController, CudaAutocastMeasuresFiniteGradientsWithoutLeakingTrainingState) {
	ROCKETFORGE_REQUIRE_CUDA();
	AutocastRestorer restorer;
	torch::manual_seed(51);
	torch::Device device(torch::kCUDA);
	auto cfg = MakeTinyPPOConfig();
	cfg.policyUpdate.entropyScale = .02f;
	cfg.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
	cfg.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Shadow;
	cfg.PPO().useEntropyController->windowTimesteps = 4 * BATCH_SIZE;
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, cfg, device);
	auto experience = MakeTinyExperience(device);
	experience.data.arenaIndices = torch::arange(BATCH_SIZE, torch::TensorOptions().device(device).dtype(torch::kInt64));
	for (int i = 1; i <= 4; ++i) {
		RocketForge::Report report;
		learner.Learn(experience, report, false);
		EXPECT_FALSE(at::autocast::is_autocast_enabled(at::kCUDA));
		EXPECT_EQ(report["Debug/Entropy Controller Evaluated"], i == 4);
		EXPECT_TRUE(std::isfinite(report["Debug/Entropy Controller Probe Entropy"]));
		EXPECT_DOUBLE_EQ(report["Entropy Controller/Next Coefficient"], .02f);
	}
}

TEST(EntropyController, GroupedShufflePreservesPerBatchAdvantageNormalization) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.normalizeAdvantages = true;
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	auto& rollout = experience.data;
	rollout.arenaIndices = torch::zeros_like(rollout.actions);
	rollout.valid = torch::ones_like(rollout.advantages);
	rollout.valid[1] = 0;
	// The float validity mask promotes normalized half-precision advantages to float.
	rollout.advantages = torch::arange(BATCH_SIZE, rollout.advantages.options()).square().to(torch::kFloat16);

	const int64_t batchSize = 4, chunkRows = 4;
	auto batches = experience.GetPackedBatches(batchSize, chunkRows);
	ASSERT_EQ(batches.size(), 2u);
	ASSERT_LT(batches.back().validRows, batches.back().paddedRows);
	const int groups = RocketForge::EntropyControllerConfig::MIN_ARENA_GROUPS;
	torch::Tensor expected;
	for (auto& batch : batches) {
		batch.advantages = RocketForge::NormalizeAdvantages(batch.advantages, config.policyUpdate.advantageNormEpsilon, batch.valid);

		// Measure the same samples in isolation, with their own normalized advantages and without optimizer padding.
		auto prefix = batch.ValidPrefix();
		prefix.sourceRows = torch::arange(prefix.validRows, batch.sourceRows.options());
		const auto sample = RocketForge::MeasureEntropyGradients(prefix, {prefix}, learner.Networks(), config, groups);
		ASSERT_TRUE(sample.groupSums.defined());
		expected = expected.defined() ? expected + sample.groupSums : sample.groupSums;
	}

	const auto combined = RocketForge::MeasureEntropyGradients(rollout, batches, learner.Networks(), config, groups);
	ASSERT_TRUE(combined.groupSums.defined());
	EXPECT_EQ(combined.rows, BATCH_SIZE - 1);
	EXPECT_TRUE(torch::allclose(combined.groupSums, expected, 1e-5, 1e-6));
}

TEST(EntropyController, ShorterReplayRecoversFromANonfiniteSample) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	auto config = MakeTinyPPOConfig();
	config.rollout.microBatchSize = 128;
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, device);
	const int groups = RocketForge::EntropyControllerConfig::MIN_ARENA_GROUPS;

	// Both counts use one recorded shape; after rejection the last row is padding.
	const int64_t large = 70, small = 69;
	auto batch = MakeTinyExperience(device).data;
	batch.states = batch.states[0].expand({large, OBS_SIZE});
	batch.actionMasks = batch.actionMasks[0].expand({large, NUM_ACTIONS});
	batch.actions = batch.actions[0].expand({large});
	batch.logProbs = batch.logProbs[0].expand({large}).clone();
	batch.advantages = batch.advantages[0].expand({large});
	batch.arenaIndices = torch::zeros({large}, batch.actions.options());
	batch.logProbs.fill_(std::numeric_limits<float>::quiet_NaN());
	batch.sourceRows = torch::arange(large, batch.actions.options());
	batch.validRows = large;

	RocketForge::PolicyUpdateState state;
	std::vector<RocketForge::TrainableGroup*> optimizerGroups;
	auto stream = state.EnterStream(device, {}, optimizerGroups);
	const auto rejected = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups, &state);
	EXPECT_FALSE(rejected.groupSums.defined());
	state.FinishBatch(optimizerGroups);

	batch.states = batch.states.narrow(0, 0, small);
	batch.actionMasks = batch.actionMasks.narrow(0, 0, small);
	batch.actions = batch.actions.narrow(0, 0, small);
	batch.advantages = batch.advantages.narrow(0, 0, small);
	batch.arenaIndices = batch.arenaIndices.narrow(0, 0, small);
	batch.logProbs = torch::zeros({small}, batch.logProbs.options());
	batch.validRows = small;
	const auto eager = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);
	const auto replay = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups, &state);
	// A changed input dtype arrives before PPO can invalidate its previous staging layout.
	batch.logProbs = batch.logProbs.to(torch::kFloat64);
	const auto changed = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups, &state);
	const auto changedEager = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);
	stream->Finish();

	ASSERT_TRUE(changed.groupSums.defined());
	ASSERT_TRUE(changedEager.groupSums.defined());
	ASSERT_TRUE(torch::allclose(changed.groupSums, changedEager.groupSums, 1e-5, 1e-6));
	ASSERT_EQ(state.Replays(), 1);
	ASSERT_TRUE(eager.groupSums.defined());
	ASSERT_TRUE(replay.groupSums.defined());
	ASSERT_TRUE(torch::allclose(replay.groupSums, eager.groupSums, 1e-5, 1e-6));
	ASSERT_NEAR(replay.meanEntropy, eager.meanEntropy, 1e-6);
}

TEST(EntropyController, FrozenHeadParametersKeepTheirCoordinatesInTheWindow) {
	auto config = MakeTinyPPOConfig();
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto params = learner.Networks().PolicyHeadParameters(2);
	ASSERT_GT(params.size(), 1u);

	auto batch = MakeTinyExperience(torch::kCPU).data;
	batch.arenaIndices = torch::arange(BATCH_SIZE, batch.actions.options());
	batch.sourceRows = batch.arenaIndices;
	batch.validRows = BATCH_SIZE;
	const int groups = RocketForge::EntropyControllerConfig::MIN_ARENA_GROUPS;
	const auto full = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);
	params.front().requires_grad_(false);
	const auto partial = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);

	ASSERT_TRUE(partial.groupSums.defined());
	const int64_t width = (full.groupSums.size(1) - 1) / 2;
	for (const int64_t offset : {int64_t{0}, width})
		full.groupSums.narrow(1, offset, params.front().numel()).zero_();
	ASSERT_TRUE(torch::allclose(partial.groupSums, full.groupSums));

	for (auto& param : params)
		param.requires_grad_(false);
	const auto frozen = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);
	ASSERT_FALSE(frozen.groupSums.defined());
}

namespace {
	/** Each arena group's sums of the probe's two head gradients, from autograd over that group's rows alone, then its row count. */
	torch::Tensor PerGroupHeadGradients(
		RocketForge::PPOLearner& learner,
		const RocketForge::LearnerConfig& config,
		const RocketForge::ExperienceTensors& rows,
		int groups
	) {
		auto& networks = learner.Networks();
		const int depth = std::min(2, networks.Policy().DenseLayerCount());
		const auto parameters = networks.PolicyHeadParameters(depth);
		const auto& inference = config.networks.inference;
		const auto flatten = [](const std::vector<torch::Tensor>& gradients) {
			std::vector<torch::Tensor> flat;
			for (const auto& gradient : gradients)
				flat.push_back(gradient.flatten());
			return torch::cat(flat);
		};

		std::vector<torch::Tensor> sums;

		for (int group = 0; group < groups; ++group) {
			const torch::Tensor selected = (rows.arenaIndices.remainder(groups) == group).nonzero().flatten();
			const torch::Tensor masks = rows.actionMasks.index_select(0, selected);
			const torch::Tensor logits = networks.Policy().Forward(networks.SharedFeatures(rows.states.index_select(0, selected)));
			const torch::Tensor probs =
				RocketForge::PolicyProbsFromLogits(logits, masks, inference.temperature, inference.minActionProbability);
			const RocketForge::PolicyActionEvaluation actions =
				RocketForge::EvaluatePolicyActions(probs, rows.actions.index_select(0, selected), masks, config.policyUpdate.maskEntropy);
			const torch::Tensor ratio = (actions.logProbs - rows.logProbs.index_select(0, selected)).exp();
			const torch::Tensor terms = RocketForge::PolicyLossTerms(
				actions.logProbs,
				ratio,
				rows.advantages.index_select(0, selected),
				config.policyUpdate.policyObjective,
				config.policyUpdate.clipRange
			);

			const bool retainGraph = true;
			const torch::Tensor policy = flatten(torch::autograd::grad({terms.sum()}, parameters, {}, retainGraph));
			const torch::Tensor entropy = flatten(torch::autograd::grad({actions.entropy.sum()}, parameters));
			const torch::Tensor count = torch::full({1}, static_cast<float>(selected.numel()));
			sums.push_back(torch::cat({policy, entropy, count}));
		}

		return torch::stack(sums);
	}

	/** Shuffled rows of five uneven arena groups, the largest holding 20 rows, so a microbatch under 20 splits that group. */
	RocketForge::ExperienceTensors MakeUnevenGroups() {
		const torch::Tensor groupRows = torch::tensor({20, 3, 12, 17, 9}, torch::kInt64);
		const int64_t rows = groupRows.sum().item<int64_t>();
		RocketForge::ExperienceTensors batch;
		batch.states = torch::randn({rows, OBS_SIZE});
		batch.actionMasks = torch::rand({rows, NUM_ACTIONS}) < .8;
		batch.actionMasks.select(1, 0).fill_(true);
		batch.actions = torch::zeros({rows}, torch::kInt64);
		batch.logProbs = torch::randn({rows}) - 1;
		batch.advantages = torch::randn({rows});
		batch.arenaIndices =
			torch::arange(groupRows.numel(), torch::kInt64).repeat_interleave(groupRows).index_select(0, torch::randperm(rows));
		batch.sourceRows = torch::arange(rows, torch::kInt64);
		batch.validRows = rows;

		return batch;
	}
}

TEST(EntropyController, ChunkedProbeMatchesEachGroupsOwnHeadGradients) {
	using RocketForge::ModelActivationType;

	for (const auto activation : {ModelActivationType::SWIGLU, ModelActivationType::RELU}) {
		torch::manual_seed(61);
		auto config = MakeTinyPPOConfig();
		config.policyUpdate.normalizeAdvantages = false;
		config.networks.policy.layerSizes = {8, 8};
		config.networks.policy.activationType = activation;
		config.networks.policy.denseNormAffine = activation == ModelActivationType::SWIGLU;
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);

		const int groups = RocketForge::EntropyControllerConfig::MIN_ARENA_GROUPS;
		const RocketForge::ExperienceTensors batch = MakeUnevenGroups();
		const torch::Tensor expected = PerGroupHeadGradients(learner, config, batch, groups);

		// A microbatch of 7 splits every group but the smallest, 16 splits the two largest, and 64 holds each group in one chunk.
		for (const int microBatch : {7, 16, 64}) {
			config.rollout.microBatchSize = microBatch;
			const RocketForge::EntropyGradientSample sample =
				RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);

			ASSERT_TRUE(sample.groupSums.defined()) << microBatch;
			EXPECT_EQ(sample.rows, batch.validRows);
			EXPECT_TRUE(torch::allclose(sample.groupSums, expected, 1e-5, 1e-6)) << microBatch << ' ' << static_cast<int>(activation);
		}
	}
}

TEST(EntropyController, FP16TrainingMeasuresWithAHalfPrecisionTrunk) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	auto config = MakeTinyPPOConfig();
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, device);

	auto batch = MakeTinyExperience(device).data;
	batch.arenaIndices = torch::arange(BATCH_SIZE, batch.actions.options());
	batch.sourceRows = batch.arenaIndices;
	batch.validRows = BATCH_SIZE;
	const int groups = RocketForge::EntropyControllerConfig::MIN_ARENA_GROUPS;
	const auto full = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);
	config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
	const auto half = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);

	// Rounding the trunk to half precision moves the head gradients slightly, far less than arena groups differ.
	ASSERT_TRUE(full.groupSums.defined());
	ASSERT_TRUE(half.groupSums.defined());
	EXPECT_FALSE(torch::equal(half.groupSums, full.groupSums));
	const double relativeChange = ((half.groupSums - full.groupSums).norm() / full.groupSums.norm()).item<double>();
	EXPECT_LT(relativeChange, 1e-2);
	EXPECT_NEAR(half.meanEntropy, full.meanEntropy, 1e-3);
}

TEST(EntropyController, GateEntropyIsAShareOfEachStatesMaximumWhateverMaskEntropyIs) {
	auto config = MakeTinyPPOConfig();
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);

	// Every row masks the last action, so each state's maximum is log 3 while the parser has 4 actions.
	auto batch = MakeTinyExperience(torch::kCPU).data;
	batch.actionMasks.select(1, NUM_ACTIONS - 1).fill_(false);
	batch.actions = torch::randint(0, NUM_ACTIONS - 1, {BATCH_SIZE}, torch::kInt64);
	batch.arenaIndices = torch::arange(BATCH_SIZE, batch.actions.options());
	batch.sourceRows = batch.arenaIndices;
	batch.validRows = BATCH_SIZE;
	const int groups = RocketForge::EntropyControllerConfig::MIN_ARENA_GROUPS;

	config.policyUpdate.maskEntropy = true;
	const auto masked = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);
	config.policyUpdate.maskEntropy = false;
	const auto unmasked = RocketForge::MeasureEntropyGradients(batch, {batch}, learner.Networks(), config, groups);

	ASSERT_TRUE(masked.groupSums.defined());
	ASSERT_TRUE(unmasked.groupSums.defined());
	EXPECT_NEAR(masked.shareOfMaxEntropy, unmasked.shareOfMaxEntropy, 1e-6);
	EXPECT_NEAR(masked.allActionsEntropy, unmasked.allActionsEntropy, 1e-6);
	EXPECT_NEAR(masked.meanEntropy, masked.shareOfMaxEntropy, 1e-6);
	EXPECT_NEAR(unmasked.meanEntropy, unmasked.allActionsEntropy, 1e-6);

	const double allActionsPerShare = std::log(3.) / std::log(static_cast<double>(NUM_ACTIONS));
	EXPECT_NEAR(masked.allActionsEntropy, masked.shareOfMaxEntropy * allActionsPerShare, 1e-6);
}

// Rewarding the least likely action gives all groups the same gradient with a measurable perpendicular component.
static void SetExploratoryAction(RocketForge::PPOLearner& learner, RocketForge::ExperienceTensors& rows) {
	rows.states = rows.states[0].repeat({BATCH_SIZE, 1});
	rows.arenaIndices = torch::arange(BATCH_SIZE, torch::kInt64);
	const auto& inference = learner.Config().networks.inference;
	const auto probs = RocketForge::ModelManager::InferPolicyProbsFromModels(
		learner.Networks(),
		rows.states,
		rows.actionMasks,
		inference.temperature,
		inference.minActionProbability
	);

	rows.actions = probs.argmin(1);
	rows.logProbs = probs.detach().gather(1, rows.actions.unsqueeze(1)).flatten().log();
	rows.advantages.fill_(1);
}

TEST(EntropyController, PerUpdateEstimatesKeepAPerpendicularComponentThatChangesDirection) {
	torch::manual_seed(47);
	auto cfg = MakeTinyPPOConfig();
	cfg.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;
	cfg.policyUpdate.entropyScale = .02f;
	cfg.policyUpdate.normalizeAdvantages = false;
	auto& controllerConfig = cfg.PPO().useEntropyController.emplace();
	controllerConfig.mode = RocketForge::EntropyControlMode::Shadow;
	controllerConfig.maxEntropy = 1;
	controllerConfig.windowTimesteps = 8 * BATCH_SIZE;
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, cfg, torch::kCPU);
	auto& control = *learner.entropyController;
	auto rows = MakeTinyExperience(torch::kCPU).data;
	SetExploratoryAction(learner, rows);
	rows.validRows = BATCH_SIZE;
	rows.sourceRows = rows.arenaIndices;

	// Flipping the advantages every update reverses the whole policy gradient, as a changing policy reverses its perpendicular part.
	// Summed across updates it would cancel.
	// Each update's own estimate keeps its magnitude, and the refinement averages to zero.
	for (int update = 1; update <= 8; ++update) {
		SCOPED_TRACE(update);
		rows.advantages.fill_(update % 2 ? 1 : -1);
		RocketForge::Report report;
		control.Observe(rows, {rows}, learner.Networks(), cfg, report);
		const bool due = update >= RocketForge::EntropyController::MIN_WINDOW_UPDATES;

		EXPECT_EQ(report["Debug/Entropy Controller Evaluated"], due);
		EXPECT_EQ(report["Entropy Controller/Window Updates"], update);
		EXPECT_DOUBLE_EQ(control.Coefficient(), .02f);

		if (update % 2 || !due)
			continue;

		// With the refinement averaging to zero, the ratio can only call for more entropy once the window is precise enough.
		EXPECT_GT(report["Debug/Entropy Controller Perpendicular Squared"], 0);
		EXPECT_EQ(report["Entropy Controller/Invalid Window"], 0);
		EXPECT_NE(report["Entropy Controller/Decision"], -1);

		if (update == 8) {
			EXPECT_EQ(report["Entropy Controller/Decision"], 1);
			EXPECT_GT(report["Debug/Entropy Controller Proposed Coefficient"], control.Coefficient());
		}
	}

	control.Reset();
	RocketForge::Report fresh;
	control.Observe(rows, {rows}, learner.Networks(), cfg, fresh);
	EXPECT_EQ(fresh["Entropy Controller/Window Updates"], 1);
	EXPECT_EQ(fresh["Debug/Entropy Controller Evaluated"], 0);
}

namespace {
	/** A learner whose controller probes the exploratory rows, BATCH_SIZE timesteps per update. */
	struct ExploratoryProbe {
		RocketForge::LearnerConfig config;
		RocketForge::PPOLearner learner;
		RocketForge::ExperienceTensors rows;

		explicit ExploratoryProbe(const RocketForge::LearnerConfig& probeConfig) :
				config(probeConfig),
				learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU),
				rows(MakeTinyExperience(torch::kCPU).data) {
			SetExploratoryAction(learner, rows);
			rows.validRows = BATCH_SIZE;
			rows.sourceRows = rows.arenaIndices;
		}

		RocketForge::Report Observe() {
			RocketForge::Report report;
			learner.entropyController->Observe(rows, {rows}, learner.Networks(), config, report);

			return report;
		}
	};

	RocketForge::LearnerConfig MakeExploratoryProbeConfig(RocketForge::EntropyControlMode mode, int64_t windowTimesteps) {
		auto config = MakeTinyPPOConfig();
		config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;
		config.policyUpdate.entropyScale = .02f;
		config.policyUpdate.normalizeAdvantages = false;

		auto& controllerConfig = config.PPO().useEntropyController.emplace();
		controllerConfig.mode = mode;
		controllerConfig.maxEntropy = 1;
		controllerConfig.windowTimesteps = windowTimesteps;

		return config;
	}
}

TEST(EntropyController, WaitsForAQuarterOfTheWindowEvenWithFourUpdates) {
	torch::manual_seed(47);

	// A quarter of this window is eight updates, twice the fewest a decision needs.
	constexpr int quarterUpdates = 2 * RocketForge::EntropyController::MIN_WINDOW_UPDATES;
	const int64_t windowTimesteps = 4 * quarterUpdates * BATCH_SIZE;
	ExploratoryProbe probe(MakeExploratoryProbeConfig(RocketForge::EntropyControlMode::Shadow, windowTimesteps));

	for (int update = 1; update <= quarterUpdates; ++update) {
		SCOPED_TRACE(update);
		RocketForge::Report report = probe.Observe();

		EXPECT_EQ(report["Entropy Controller/Window Updates"], update);
		EXPECT_EQ(report["Debug/Entropy Controller Evaluated"], update == quarterUpdates);
	}
}

TEST(EntropyController, DropsItsOldestUpdatesOnceTheWindowIsFull) {
	torch::manual_seed(47);

	constexpr int windowUpdates = RocketForge::EntropyController::MIN_WINDOW_UPDATES;
	constexpr int updates = 7;
	ExploratoryProbe probe(MakeExploratoryProbeConfig(RocketForge::EntropyControlMode::Shadow, windowUpdates * BATCH_SIZE));

	// Each update's refinement scales with its advantages, which identifies the update in the saved window.
	for (int update = 1; update <= updates; ++update) {
		SCOPED_TRACE(update);
		probe.rows.advantages.fill_(update);
		RocketForge::Report report = probe.Observe();
		const int held = std::min(update, windowUpdates);

		EXPECT_EQ(report["Entropy Controller/Window Updates"], held);
		EXPECT_EQ(report["Debug/Entropy Controller Window Timesteps"], static_cast<double>(held * BATCH_SIZE));
	}

	nlohmann::json saved;
	auto saver = RocketForge::JsonArchive::MakeSaver(saved);
	probe.learner.entropyController->SerializeCheckpoint(saver, "fixture");
	const nlohmann::json& window = SavedTeam(saved).at("window");
	ASSERT_EQ(window.size(), static_cast<size_t>(windowUpdates));

	const double newest = window.back().at("refinement").get<double>();
	const double oldestKept = updates - windowUpdates + 1;
	ASSERT_NE(newest, 0);
	EXPECT_NEAR(window.front().at("refinement").get<double>() / newest, oldestKept / updates, 1e-4);
}

namespace {
	constexpr int8_t ONE_V_ONE_PLAYERS = 2;
	constexpr int8_t TWO_V_TWO_PLAYERS = 4;
	constexpr int TEAM_ROWS_PER_GROUP = 4;

	/** A rollout whose arena groups each hold rows of 1v1 and 2v2 arenas, as one batch of every row. */
	struct TeamRollout {
		RocketForge::LearnerConfig config;
		RocketForge::PPOLearner learner;
		RocketForge::ExperienceTensors rows;
		torch::Tensor hostPlayerCounts;
		RocketForge::ExperienceTensors batch;

		explicit TeamRollout(const RocketForge::LearnerConfig& teamConfig) :
				config(teamConfig),
				learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU) {
			const int groups = config.PPO().useEntropyController->arenaGroups;
			const int64_t total = 2 * TEAM_ROWS_PER_GROUP * groups;

			rows.states = torch::randn({total, OBS_SIZE});
			rows.actionMasks = torch::ones({total, NUM_ACTIONS}, torch::kBool);
			rows.actions = torch::randint(0, NUM_ACTIONS, {total}, torch::kInt64);
			rows.logProbs = torch::full({total}, -std::log(static_cast<float>(NUM_ACTIONS)));
			rows.advantages = torch::randn({total});
			rows.arenaIndices = torch::arange(total, torch::kInt64);

			// Alternate blocks of one group-cycle, so every arena group holds rows of both team sizes.
			const torch::Tensor block = torch::arange(total, torch::kInt64).floor_divide(groups).remainder(2);
			hostPlayerCounts = torch::where(block == 0, ONE_V_ONE_PLAYERS, TWO_V_TWO_PLAYERS).to(torch::kInt8);
			rows.playerCounts = hostPlayerCounts.to(torch::kInt64);

			batch.sourceRows = torch::arange(total, torch::kInt64);
			batch.validRows = total;
		}
	};

	RocketForge::LearnerConfig MakeTeamConfig() {
		auto config = MakeTinyPPOConfig();
		config.policyUpdate.entropyScale = .02f;
		config.policyUpdate.normalizeAdvantages = false;
		config.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Adaptive;

		return config;
	}
}

TEST(EntropyController, MeasuresOneTeamSizeFromItsOwnRows) {
	torch::manual_seed(53);
	TeamRollout team(MakeTeamConfig());
	const int groups = team.config.PPO().useEntropyController->arenaGroups;

	const RocketForge::EntropyGradientSample filtered = RocketForge::MeasureEntropyGradients(
		team.rows,
		{team.batch},
		team.learner.Networks(),
		team.config,
		groups,
		nullptr,
		TWO_V_TWO_PLAYERS
	);

	// The same rows as a batch of their own, measured without a filter.
	RocketForge::ExperienceTensors twoVTwo;
	twoVTwo.sourceRows = team.batch.sourceRows.masked_select(team.rows.playerCounts == TWO_V_TWO_PLAYERS);
	twoVTwo.validRows = twoVTwo.sourceRows.numel();
	const RocketForge::EntropyGradientSample reference =
		RocketForge::MeasureEntropyGradients(team.rows, {twoVTwo}, team.learner.Networks(), team.config, groups);

	ASSERT_TRUE(filtered.groupSums.defined());
	EXPECT_EQ(filtered.rows, TEAM_ROWS_PER_GROUP * groups);
	EXPECT_EQ(filtered.rows, reference.rows);
	EXPECT_TRUE(torch::allclose(filtered.groupSums, reference.groupSums, 1e-5, 1e-7));
	EXPECT_NEAR(filtered.shareOfMaxEntropy, reference.shareOfMaxEntropy, 1e-6);
}

TEST(EntropyController, UnevenMatchupsShareTheirLargerTeamsCoefficient) {
	auto config = MakeTeamConfig();
	config.policyUpdate.entropyScale2v2 = .01f;
	TeamRollout team(config);
	auto& controller = *team.learner.entropyController;
	const int8_t oneVTwoPlayers = 3;

	const torch::Tensor counts = torch::tensor({ONE_V_ONE_PLAYERS, oneVTwoPlayers, TWO_V_TWO_PLAYERS}, torch::kInt8);
	const torch::Tensor coefficients = controller.RowCoefficients(counts);

	ASSERT_TRUE(coefficients.defined());
	EXPECT_EQ(RocketForge::TENSOR_TO_VEC<float>(coefficients), (std::vector<float>{.02f, .01f, .01f}));
	EXPECT_DOUBLE_EQ(controller.CoefficientFor(TWO_V_TWO_PLAYERS), .01f);
}

TEST(EntropyController, ControlsEachTeamSizeWithItsOwnCoefficient) {
	torch::manual_seed(59);
	auto config = MakeTeamConfig();
	config.policyUpdate.entropyScale2v2 = .01f;
	TeamRollout team(config);
	auto& controller = *team.learner.entropyController;

	// A rollout of one team size keeps one coefficient for every row.
	EXPECT_FALSE(controller.RowCoefficients(torch::full({3}, ONE_V_ONE_PLAYERS, torch::kInt8)).defined());
	EXPECT_DOUBLE_EQ(controller.Coefficient(), .02f);

	const torch::Tensor coefficients = controller.RowCoefficients(team.hostPlayerCounts);
	ASSERT_TRUE(coefficients.defined());
	const torch::Tensor expected = torch::where(team.hostPlayerCounts == ONE_V_ONE_PLAYERS, .02f, .01f).to(torch::kFloat32);
	EXPECT_TRUE(torch::equal(coefficients, expected));

	RocketForge::Report report;
	controller.Observe(team.rows, {team.batch}, team.learner.Networks(), team.config, report);

	const int64_t teamRows = TEAM_ROWS_PER_GROUP * team.config.PPO().useEntropyController->arenaGroups;
	EXPECT_DOUBLE_EQ(report["Entropy Controller/Coefficient 1v1"], .02f);
	EXPECT_DOUBLE_EQ(report["Entropy Controller/Coefficient 2v2"], .01f);
	EXPECT_EQ(report["Debug/Entropy Controller Probe Rows 1v1"], teamRows);
	EXPECT_EQ(report["Debug/Entropy Controller Probe Rows 2v2"], teamRows);
	EXPECT_FALSE(report.Has("Entropy Controller/Coefficient"));
}

TEST(EntropyController, SavesEachTeamSizeAndCarriesAPooledCheckpointToEvery) {
	auto config = MakeTeamConfig();
	config.policyUpdate.entropyScale2v2 = .01f;
	const nlohmann::json pooled = {
		{"version", 3},
		{"identity", "same policy"},
		{"coefficient", .075},
		{"calibrated", true},
		{"window", nlohmann::json::array({{{"refinement", 1}, {"perpendicular_squared", 1}, {"timesteps", 400}}})}
	};

	const torch::Tensor oneSize = torch::full({2}, ONE_V_ONE_PLAYERS, torch::kInt8);
	const torch::Tensor twoSizes = torch::tensor({ONE_V_ONE_PLAYERS, TWO_V_TWO_PLAYERS}, torch::kInt8);
	const auto restore = [&](const nlohmann::json& saved, const torch::Tensor& playerCounts) {
		auto controller = std::make_unique<RocketForge::EntropyController>(config);
		auto loader = RocketForge::JsonArchive::MakeLoader(saved);
		controller->SerializeCheckpoint(loader, "same policy");
		controller->RowCoefficients(playerCounts);

		return controller;
	};
	const auto save = [](RocketForge::EntropyController& controller) {
		nlohmann::json saved;
		auto saver = RocketForge::JsonArchive::MakeSaver(saved);
		controller.SerializeCheckpoint(saver, "same policy");

		return saved;
	};

	// A pooled coefficient starts every team size, but its window measured them together.
	const auto split = restore(pooled, twoSizes);
	EXPECT_DOUBLE_EQ(split->CoefficientFor(ONE_V_ONE_PLAYERS), .075);
	EXPECT_DOUBLE_EQ(split->CoefficientFor(TWO_V_TWO_PLAYERS), .075);
	const nlohmann::json saved = save(*split);
	EXPECT_EQ(saved.at("version"), 4);
	EXPECT_TRUE(SavedTeam(saved, ONE_V_ONE_PLAYERS).at("window").empty());
	EXPECT_TRUE(SavedTeam(saved, TWO_V_TWO_PLAYERS).at("window").empty());

	// A single team size continues the pooled window as its own.
	EXPECT_EQ(SavedTeam(save(*restore(pooled, oneSize)), ONE_V_ONE_PLAYERS).at("window").size(), 1u);

	// Each team size resumes its own coefficient.
	nlohmann::json edited = saved;

	for (nlohmann::json& team : edited.at("teams")) {
		if (team.at("players") == TWO_V_TWO_PLAYERS)
			team["coefficient"] = .05;
	}

	const auto resumed = restore(edited, twoSizes);
	EXPECT_DOUBLE_EQ(resumed->CoefficientFor(ONE_V_ONE_PLAYERS), .075);
	EXPECT_DOUBLE_EQ(resumed->CoefficientFor(TWO_V_TWO_PLAYERS), .05);

	// Without a checkpoint, each team size starts from its own Entropy Scale.
	RocketForge::EntropyController fresh(config);
	fresh.RowCoefficients(twoSizes);
	EXPECT_DOUBLE_EQ(fresh.CoefficientFor(ONE_V_ONE_PLAYERS), .02f);
	EXPECT_DOUBLE_EQ(fresh.CoefficientFor(TWO_V_TWO_PLAYERS), .01f);
}

TEST(EntropyController, KeepsAOneSizeStagesCoefficientForThatTeamSize) {
	auto config = MakeTeamConfig();
	config.policyUpdate.entropyScale2v2 = .01f;
	const torch::Tensor oneSize = torch::full({2}, ONE_V_ONE_PLAYERS, torch::kInt8);
	const torch::Tensor twoSizes = torch::tensor({ONE_V_ONE_PLAYERS, TWO_V_TWO_PLAYERS}, torch::kInt8);

	RocketForge::EntropyController oneSizeStage(config);
	oneSizeStage.RowCoefficients(oneSize);
	nlohmann::json saved;
	auto saver = RocketForge::JsonArchive::MakeSaver(saved);
	oneSizeStage.SerializeCheckpoint(saver, "same policy");
	ASSERT_EQ(saved.at("version"), 3);
	ASSERT_EQ(saved.at("players"), ONE_V_ONE_PLAYERS);
	saved["coefficient"] = .075;

	RocketForge::EntropyController nextStage(config);
	auto loader = RocketForge::JsonArchive::MakeLoader(saved);
	nextStage.SerializeCheckpoint(loader, "same policy");
	nextStage.RowCoefficients(twoSizes);
	EXPECT_DOUBLE_EQ(nextStage.CoefficientFor(ONE_V_ONE_PLAYERS), .075);
	EXPECT_DOUBLE_EQ(nextStage.CoefficientFor(TWO_V_TWO_PLAYERS), .01f);
}

TEST(EntropyController, ReportsAnIncreaseAboveTheUpperGateAsGatedWithoutChangingTheCoefficient) {
	// With this seed, alternating advantages call for an increase once the window holds eight updates.
	torch::manual_seed(47);
	constexpr int updates = 8;
	auto config = MakeExploratoryProbeConfig(RocketForge::EntropyControlMode::Adaptive, updates * BATCH_SIZE);
	config.PPO().useEntropyController->maxEntropy = 0;
	ExploratoryProbe probe(config);
	RocketForge::Report report;

	for (int update = 1; update <= updates; ++update) {
		probe.rows.advantages.fill_(update % 2 ? 1 : -1);
		report = probe.Observe();
	}

	EXPECT_EQ(report["Entropy Controller/Decision"], 1);
	EXPECT_EQ(report["Entropy Controller/Gated"], 1);
	EXPECT_DOUBLE_EQ(report["Debug/Entropy Controller Proposed Coefficient"], report["Entropy Controller/Coefficient"]);
	EXPECT_DOUBLE_EQ(report["Entropy Controller/Next Coefficient"], report["Entropy Controller/Coefficient"]);
	EXPECT_DOUBLE_EQ(probe.learner.entropyController->Coefficient(), report["Entropy Controller/Coefficient"]);
}

TEST(EntropyController, ShadowPreservesPPOAndAdaptiveFirstChangesTheFollowingUpdate) {
	struct Run {
		std::vector<torch::Tensor> policies, critics;
		std::vector<RocketForge::Report> reports;
		nlohmann::json saved;
	};

	const auto train = [](std::optional<RocketForge::EntropyControlMode> mode) {
		torch::manual_seed(47);
		auto cfg = MakeTinyPPOConfig();
		cfg.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;
		cfg.policyUpdate.entropyScale = .02f;
		cfg.policyUpdate.normalizeAdvantages = false;
		cfg.PPO().epochs = 2;
		cfg.PPO().useEntropyController.reset();
		if (mode) {
			cfg.PPO().useEntropyController.emplace().mode = *mode;
			cfg.PPO().useEntropyController->windowTimesteps = 4 * BATCH_SIZE;
			cfg.PPO().useEntropyController->maxEntropy = 1;

			// Tiny updates need a large gain per million steps for the first decision to reach the policy visibly.
			cfg.PPO().useEntropyController->gainPerMillionSteps = 1e4;
		}
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, cfg, torch::kCPU);
		auto experience = MakeTinyExperience(torch::kCPU);
		SetExploratoryAction(learner, experience.data);
		Run result;
		for (int i = 0; i < 5; ++i) {
			RocketForge::Report report;
			learner.Learn(experience, report, false);
			result.policies.push_back(learner.Networks().Policy().CopyParams().clone());
			result.critics.push_back(learner.Networks().Critic()->CopyParams().clone());
			result.reports.push_back(report);
		}
		if (learner.entropyController) {
			auto ar = RocketForge::JsonArchive::MakeSaver(result.saved);
			learner.entropyController->SerializeCheckpoint(ar, "fixture");
		}
		return result;
	};
	const auto fixed = train(std::nullopt);
	const auto shadow = train(RocketForge::EntropyControlMode::Shadow);
	const auto adaptive = train(RocketForge::EntropyControlMode::Adaptive);
	for (int i = 0; i < 5; ++i) {
		EXPECT_TRUE(fixed.policies[i].equal(shadow.policies[i]));
		EXPECT_TRUE(fixed.critics[i].equal(shadow.critics[i]));
		EXPECT_FALSE(fixed.reports[i].Has("Debug/Entropy Controller Evaluated"));
		EXPECT_EQ(shadow.reports[i]["Debug/Entropy Controller Evaluated"], i >= 3);
		EXPECT_DOUBLE_EQ(shadow.reports[i]["Entropy Controller/Next Coefficient"], .02f);
		if (i < 4) EXPECT_TRUE(fixed.policies[i].equal(adaptive.policies[i]));
	}

	EXPECT_GT(shadow.reports[3]["Debug/Entropy Controller Proposed Coefficient"], .02f);
	const double next = adaptive.reports[3]["Entropy Controller/Next Coefficient"];
	EXPECT_GT(next, .02f);
	EXPECT_DOUBLE_EQ(adaptive.reports[4]["Entropy Controller/Coefficient"], next);
	EXPECT_FALSE(fixed.policies.back().equal(adaptive.policies.back()));

	auto cfg = MakeTinyPPOConfig();
	cfg.policyUpdate.entropyScale = .02f;
	cfg.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;
	cfg.PPO().useEntropyController.emplace().mode = RocketForge::EntropyControlMode::Adaptive;
	cfg.PPO().useEntropyController->windowTimesteps = 4 * BATCH_SIZE;
	cfg.PPO().useEntropyController->maxEntropy = 1;
	RocketForge::EntropyController resumed(cfg);
	auto load = RocketForge::JsonArchive::MakeLoader(adaptive.saved);
	resumed.SerializeCheckpoint(load, "fixture");

	// The controller decides after every update once its window is ready, so the checkpoint holds the last update's coefficient.
	EXPECT_DOUBLE_EQ(resumed.Coefficient(), adaptive.reports[4]["Entropy Controller/Next Coefficient"]);
	resumed.SerializeCheckpoint(load, "different policy");
	EXPECT_DOUBLE_EQ(resumed.Coefficient(), .02f);
	// Version 1 combined the stage identity with the settings and rounded decimal overrides to float; the converter splits them,
	// then keeps only the policy entries of the identity.
	const std::string identity = R"([["policy",8,90,4,[8],true]])";
	nlohmann::json oldSettings;
	auto settingsSaver = RocketForge::JsonArchive::MakeSaver(oldSettings);
	cfg.PPO().useEntropyController->Serialize(settingsSaver);
	oldSettings["max_coefficient"] = static_cast<double>(static_cast<float>(cfg.PPO().useEntropyController->maxCoefficient));
	const auto converted = [&](const nlohmann::json& settings) {
		nlohmann::json stats = {
			{"entropy_controller",
			 {{"version", 1}, {"identity", identity + settings.dump()}, {"coefficient", oldSettings["max_coefficient"]}}}
		};
		RocketForge::MigrateRunningStats(stats, {});
		RocketForge::MigrateControllerCalibrations(stats);
		return stats.at("entropy_controller");
	};

	const nlohmann::json previous = converted(oldSettings);
	auto previousLoad = RocketForge::JsonArchive::MakeLoader(previous);
	resumed.SerializeCheckpoint(previousLoad, identity);
	EXPECT_DOUBLE_EQ(resumed.Coefficient(), cfg.PPO().useEntropyController->maxCoefficient);

	nlohmann::json legacy = nlohmann::json::object();
	auto legacyLoad = RocketForge::JsonArchive::MakeLoader(legacy);
	resumed.SerializeCheckpoint(legacyLoad, "fixture");
	EXPECT_DOUBLE_EQ(resumed.Coefficient(), .02f);
}

TEST(PPOLearner, IndependentEntityNetworksUpdateAndResume) {
	Agent agent;
	ConfigureSingleFieldRead(agent);

	// A different critic encoder keeps the two networks' parameters independent.
	agent.critic.encoder->layers = {
		RocketForge::Entity::SelfAttention{RocketForge::Entity::Tokens::All, 6},
		RocketForge::Entity::Normalize{RocketForge::Entity::Tokens::Self}
	};
	auto config = MakeTinyPPOConfig();
	config.networks.sharedHead = agent.sharedHead;
	config.networks.policy = agent.policy;
	config.networks.critic = agent.critic;
	config.PPO().useSelfImitation.reset();
	constexpr int actions = NUM_ACTIONS;
	const int width = RocketForge::EntityObsLayout::Width(1);
	RocketForge::PPOLearner learner(width, actions, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	auto states = torch::randn({BATCH_SIZE, width});
	states.select(1, width - 1).fill_(1);
	experience.data.states = states.clone();
	const auto policyEncoder = learner.Networks().Policy().seq[0]->parameters();
	const auto criticEncoder = learner.Networks().Critic()->seq[0]->parameters();
	ASSERT_EQ(policyEncoder.size(), criticEncoder.size());
	for (size_t i = 0; i < policyEncoder.size(); ++i)
		EXPECT_NE(policyEncoder[i].data_ptr(), criticEncoder[i].data_ptr());
	const auto initialPolicy = learner.Networks().Policy().CopyParams();
	const auto initialCritic = learner.Networks().Critic()->CopyParams();
	RocketForge::Report report;
	learner.Learn(experience, report, false);
	EXPECT_FALSE(initialPolicy.equal(learner.Networks().Policy().CopyParams()));
	EXPECT_FALSE(initialCritic.equal(learner.Networks().Critic()->CopyParams()));

	const auto folder = RocketForgeTests::TestTempDir("ppo_entity_resume");
	learner.SaveTo(folder);
	ASSERT_FALSE(std::filesystem::exists(folder / "SHARED_HEAD.lt"));
	RocketForge::PPOLearner resumed(width, actions, config, torch::kCPU);
	resumed.LoadFrom(folder);
	for (const char* name : {"policy", "critic"})
		EXPECT_TRUE(learner.FindModel(name)->Forward(states).equal(resumed.FindModel(name)->Forward(states)));
	resumed.Learn(experience, report, false);
	EXPECT_FALSE(resumed.Networks().Policy().CopyParams().equal(learner.Networks().Policy().CopyParams()));
}

/** Trains an attention shared head for one update, then checks that inference rebuilt from the saved setup reproduces it. */
static void CheckSharedEntityEncoderTraining(bool useSwiGLU) {
	Agent agent;
	ConfigureSmallSharedEncoder(agent);
	agent.sharedHead.activationType = agent.policy.activationType = agent.critic.activationType =
		useSwiGLU ? RocketForge::ModelActivationType::SWIGLU : RocketForge::ModelActivationType::RELU;
	EXPECT_TRUE(agent.sharedHead.encoder.has_value());
	EXPECT_FALSE(agent.policy.encoder.has_value());
	EXPECT_FALSE(agent.critic.encoder.has_value());
	auto config = MakeTinyPPOConfig();
	config.networks.sharedHead = agent.sharedHead;
	config.networks.policy = agent.policy;
	config.networks.critic = agent.critic;
	config.PPO().useSelfImitation.reset();

	const int width = RocketForge::EntityObsLayout::Width(1);

	RocketForge::PPOLearner learner(width, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	auto states = torch::randn({BATCH_SIZE, width});
	states.select(1, width - 1).fill_(1);
	experience.data.states = states;

	auto* shared = learner.Networks().SharedHead();
	ASSERT_NE(shared, nullptr);
	const auto query = shared->named_parameters()["seq.entity_encoder.layer_0_q.weight"];
	const auto before = query.detach().clone();

	RocketForge::Report report;
	learner.Learn(experience, report, false);
	EXPECT_FALSE(before.equal(query));

	const auto folder = RocketForgeTests::TestTempDir("shared_entity");
	learner.SaveTo(folder);
	const auto saved = RocketForge::AgentSetupSnapshotToJson(RocketForge::CaptureAgentSetupSnapshot(agent));
	const auto setup = RocketForge::AgentSetupSnapshotFromJson(saved);
	ASSERT_TRUE(setup);
	Agent restored;
	RocketForge::ApplyAgentSetupSnapshot(restored, *setup);
	auto inference = restored.MakeInferenceNetworks(width, NUM_ACTIONS, torch::kCPU);
	inference->Load(folder);
	const auto features = shared->Forward(states);
	const auto restoredFeatures = inference->SharedHead()->Forward(states);
	EXPECT_TRUE(features.equal(restoredFeatures));
	EXPECT_TRUE(learner.Networks().Policy().Forward(features).equal(inference->Policy().Forward(restoredFeatures)));
}

TEST(PPOLearner, SharedEntityEncoderTrainsAndReloadsForInference) {
	const bool useSwiGLU = false;
	CheckSharedEntityEncoderTraining(useSwiGLU);
}

TEST(PPOLearner, SharedSwiGLUEncoderTrainsAndReloadsForInference) {
	const bool useSwiGLU = true;
	CheckSharedEntityEncoderTraining(useSwiGLU);
}

TEST(SelfImitation, CalibratesReturnAndScoringGatesAndCapsPositiveWeights) {
	const torch::Tensor targets = torch::arange(10, torch::kFloat32);
	const torch::Tensor residual = torch::tensor({1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 3.f, -1.f, 100.f});
	const torch::Tensor values = targets - residual;
	const torch::Tensor upper = torch::full_like(targets, 30.f);
	RocketForge::Report report;

	torch::Tensor weights =
		RocketForge::SelfImitation::Weights(targets, values, upper, {}, RocketForge::SelfImitationConfig{}.admissionQuantile, report);
	ASSERT_NEAR(report["SIL/Frac"], 0.3, 1e-6);
	ASSERT_EQ(weights.count_nonzero().item<int>(), 2);
	ASSERT_NEAR(weights[7].item<float>(), 3.f, 1e-6);
	ASSERT_NEAR(weights[9].item<float>(), 2.f * residual.std().item<float>(), 1e-5);

	const torch::Tensor headroom = torch::tensor({5.f, 5.f, 0.f, 0.f, 0.f, 0.f, 0.f, 5.f, 0.f, 0.f});
	weights =
		RocketForge::SelfImitation::Weights(targets, values, upper, headroom, RocketForge::SelfImitationConfig{}.admissionQuantile, report);
	ASSERT_EQ(weights.count_nonzero().item<int>(), 1);
	ASSERT_NEAR(weights[7].item<float>(), 3.f, 1e-6);
	ASSERT_NEAR(report["SIL/Frac"], 0.1, 1e-6);

	weights = RocketForge::SelfImitation::Weights(
		targets,
		values,
		targets,
		headroom,
		RocketForge::SelfImitationConfig{}.admissionQuantile,
		report
	);
	ASSERT_EQ(weights.count_nonzero().item<int>(), 0);
	ASSERT_EQ(report["SIL/Mean W"], 0);
}

TEST(SelfImitation, ScoringReturnsBootstrapAtTruncations) {
	// Goals (rewards above 1) count; a goal ends the return, and each truncation adds γ times its bootstrap, in row order.
	const auto rewards = torch::tensor({1.f, 4.f, -2.f, 3.f, 0.f, 8.f});
	const auto terminals = torch::tensor({0, 1, 0, 2, 0, 2}, torch::kInt8);
	const auto bootstraps = torch::tensor({2.f, 6.f});
	const auto expected = torch::tensor({2.f, 4.f, 2.f, 4.f, 5.5f, 11.f});
	ASSERT_TRUE(torch::equal(RocketForge::SelfImitation::ScoringReturns(rewards, terminals, bootstraps, 0.5f), expected));

	EXPECT_THROW(RocketForge::SelfImitation::ScoringReturns(rewards, terminals.slice(0, 1), bootstraps, 0.5f), c10::Error);
	EXPECT_THROW(RocketForge::SelfImitation::ScoringReturns(rewards, terminals, bootstraps.slice(0, 0, 1), 0.5f), c10::Error);
	EXPECT_THROW(RocketForge::SelfImitation::ScoringReturns(rewards, terminals, torch::Tensor(), 0.5f), c10::Error);

	const auto noTruncations = torch::tensor({0, 1, 0, 1, 0, 1}, torch::kInt8);
	ASSERT_TRUE(torch::equal(
		RocketForge::SelfImitation::ScoringReturns(rewards, noTruncations, torch::Tensor(), 0.5f),
		torch::tensor({2.f, 4.f, 1.5f, 3.f, 4.f, 8.f})
	));
}

TEST(SelfImitation, ScoringBootstrapsAreNonNegative) {
	torch::manual_seed(5);
	auto config = MakeTinyPPOConfig();
	RocketForge::ModelConfig critic = config.networks.BuildModelConfig(config.networks.critic);
	critic.numInputs = OBS_SIZE;
	critic.numOutputs = 1;
	RocketForge::SelfImitation selfImitation(critic, config, torch::kCPU, false);

	const auto states = torch::randn({ 50, OBS_SIZE }) * 10;
	const auto bootstraps = selfImitation.ScoringBootstraps(nullptr, states, 7);
	ASSERT_EQ(bootstraps.sizes(), torch::IntArrayRef({ 50 }));
	EXPECT_TRUE(bootstraps.device().is_cpu());
	EXPECT_GE(bootstraps.min().item<float>(), 0.f);

	// An untrained head predicts some negative scoring returns, and they become 0, not something else.
	EXPECT_GT((bootstraps == 0).sum().item<int64_t>(), 0);
	EXPECT_TRUE(torch::allclose(bootstraps, selfImitation.ScoringBootstraps(nullptr, states, 50)));
}

TEST(SelfImitation, PassSizeDoesNotChangeWhatTheReturnFitLearns) {
	constexpr int64_t ROWS = 32768, SMALL_PASS_ROWS = 4096;
	const bool sharedFeatures = false;
	auto config = MakeTinyPPOConfig();
	config.PPO().useSelfImitation->returnWarmupUpdates = 1;
	RocketForge::ModelConfig critic = config.networks.BuildModelConfig(config.networks.critic);
	critic.numInputs = OBS_SIZE;
	critic.numOutputs = 1;

	// The second call's weights come from the predictor the first call fitted.
	const auto fittedWeights = [&](int64_t stepRows, int64_t passRows) {
		torch::manual_seed(9);
		RocketForge::SelfImitation selfImitation(critic, config, torch::kCPU, sharedFeatures);
		RocketForge::ExperienceTensors batch;
		batch.states = torch::randn({ROWS, OBS_SIZE});
		const torch::Tensor targets = batch.states.select(1, 0) + 1, values = torch::zeros({ROWS});

		RocketForge::Report report;
		for (int update = 0; update < 2; ++update)
			selfImitation.Prepare(batch, targets, values, nullptr, stepRows, passRows, report);

		return batch.silWeights;
	};

	const torch::Tensor whole = fittedWeights(ROWS, ROWS);
	ASSERT_GT(whole.sum().item<float>(), 0.f);
	EXPECT_TRUE(torch::allclose(whole, fittedWeights(ROWS, SMALL_PASS_ROWS), 1e-3, 1e-4));
	EXPECT_FALSE(torch::allclose(whole, fittedWeights(SMALL_PASS_ROWS, SMALL_PASS_ROWS), 1e-3, 1e-4));
}

TEST(SelfImitation, SparseImitationLossIncludesThePaddedTailAtAnyMicrobatchSize) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	const auto targets = torch::zeros({ BATCH_SIZE });
	const auto terminals = torch::ones({ BATCH_SIZE }, torch::kInt8);

	for (int microBatchSize : { 1, 6 }) {
		SCOPED_TRACE(microBatchSize);
		auto config = MakeTinyPPOConfig();
		config.rollout.batchSize = 3;
		config.rollout.microBatchSize = microBatchSize;
		config.networks.sharedHead.layerSizes.clear();
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, device);
		auto experience = MakeTinyExperience(device);
		RocketForge::Report report;
		learner.PrepareSelfImitation(experience.data, targets, targets, targets, terminals, {}, report);

		// Find the last packed row without advancing the learner's shuffle: 8 rows at a batch of 3 make batches of 3, 3 and 2,
		// each padded to 3 rows: one chunk of 3, or three chunks of 1.
		auto preview = experience;
		preview.data.silWeights = torch::arange(BATCH_SIZE, device);
		const auto batches = preview.GetPackedBatches(config.rollout.batchSize, microBatchSize);
		ASSERT_EQ(batches.size(), 3u);
		ASSERT_EQ(batches.back().validRows, 2);
		ASSERT_EQ(batches.back().silWeights.numel(), 3);
		ASSERT_EQ(batches.back().chunkRows, microBatchSize == 1 ? 1 : 3);
		const int64_t tailRow = batches.back().silWeights[batches.back().validRows - 1].item<int64_t>();
		experience.data.advantages.zero_();
		experience.data.silWeights = torch::zeros_like(experience.data.advantages);
		experience.data.silWeights[tailRow] = 2.f;

		// A uniform policy gives the selected action a known negative log probability.
		{
			torch::NoGradGuard guard;
			for (auto& parameter : learner.Networks().Policy().parameters())
				parameter.zero_();
		}
		learner.Learn(experience, report, false);

		// The last batch's one weighted row is its whole SIL loss, weight 2 times the coefficient times -log(1/actions);
		// the other batches have none, and the report averages the batches.
		const float lastBatchLoss = 2.f * RocketForge::SelfImitationConfig{}.coefficient * std::log(float(NUM_ACTIONS));
		ASSERT_NEAR(report["SIL/Loss"], lastBatchLoss / batches.size(), 1e-6);
	}
}

TEST(SelfImitation, DisabledStageClearsRolloutTensorsAndSavesNoAuxiliaryState) {
	auto config = MakeTinyPPOConfig();
	config.PPO().useSelfImitation.reset();
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	auto experience = MakeTinyExperience(torch::kCPU);
	experience.data.silWeights = torch::ones({ BATCH_SIZE });
	experience.data.scoringReturns = torch::ones({ BATCH_SIZE });
	RocketForge::Report report;
	learner.PrepareSelfImitation(experience.data, {}, {}, {}, {}, {}, report);
	ASSERT_FALSE(experience.data.silWeights.defined());
	ASSERT_FALSE(experience.data.scoringReturns.defined());
	learner.Learn(experience, report, false);
	ASSERT_FALSE(report.Has("SIL/Loss"));

	const auto folder = RocketForgeTests::TestTempDir("self_imitation_off");
	learner.SaveTo(folder);
	ASSERT_FALSE(RocketForge::SelfImitation::HasCheckpoint(folder));
}

TEST(SelfImitation, TrainsTheActorAndRestoresBothWarmupsFromCheckpoint) {
	struct ThreadCountRestorer {
		int threads = at::get_num_threads();
		~ThreadCountRestorer() { at::set_num_threads(threads); }
	} previous;
	at::set_num_threads(1);

	const auto folder = RocketForgeTests::TestTempDir("self_imitation");
	const auto legacy = RocketForgeTests::TestTempDir("before_self_imitation");
	torch::manual_seed(12);
	auto config = MakeTinyPPOConfig();
	ASSERT_TRUE(config.PPO().useSelfImitation);
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	learner.SaveTo(legacy);
	ASSERT_FALSE(RocketForge::SelfImitation::HasCheckpoint(legacy));
	auto experience = MakeTinyExperience(torch::kCPU);
	const auto targets = torch::arange(1, BATCH_SIZE + 1, torch::kFloat32);
	const auto zeros = torch::zeros_like(targets);
	const auto ends = torch::ones({ BATCH_SIZE }, torch::kInt8);
	experience.data.advantages = zeros;
	RocketForge::Report report;

	for (int update = 0; update < RocketForge::SelfImitationConfig{}.scoringWarmupUpdates; ++update) {
		learner.PrepareSelfImitation(experience.data, targets, zeros, targets, ends, {}, report);
		ASSERT_EQ(experience.data.silWeights.defined(), update >= RocketForge::SelfImitationConfig{}.returnWarmupUpdates);
		ASSERT_EQ(report["SIL/Gate Uses Hpos"], 0);
		learner.Learn(experience, report, false);
		if (update == RocketForge::SelfImitationConfig{}.returnWarmupUpdates) {
			ASSERT_GT(report["SIL/Loss"], 0);
			ASSERT_GT(report["Policy/Update Magnitude"], 0);
		}
	}

	learner.SaveTo(folder);
	ASSERT_TRUE(RocketForge::SelfImitation::HasCheckpoint(folder));
	RocketForge::PPOLearner resumed(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	resumed.LoadFrom(folder);
	auto resumedExperience = experience;
	learner.PrepareSelfImitation(experience.data, targets, zeros, targets, ends, {}, report);
	RocketForge::Report resumedReport;
	resumed.PrepareSelfImitation(resumedExperience.data, targets, zeros, targets, ends, {}, resumedReport);
	ASSERT_EQ(resumedReport["SIL/Gate Uses Hpos"], 1);
	ASSERT_TRUE(torch::equal(experience.data.silWeights, resumedExperience.data.silWeights));
	resumed.Learn(resumedExperience, resumedReport, false);
	ASSERT_TRUE(std::isfinite(resumedReport["SIL/Loss"]));

	resumed.LoadFrom(legacy);
	resumed.PrepareSelfImitation(resumedExperience.data, targets, zeros, targets, ends, {}, resumedReport);
	ASSERT_FALSE(resumedExperience.data.silWeights.defined());
	ASSERT_EQ(resumedReport["SIL/Gate Uses Hpos"], 0);

	// A fresh learner can overwrite the same numbered checkpoint before its first scoring update.
	RocketForge::PPOLearner fresh(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	fresh.SaveTo(folder);
	EXPECT_FALSE(RocketForge::SelfImitation::HasCheckpoint(folder));
}

TEST(PPOLearner, AppliesTF32MatmulSettingOnCuda) {
	ROCKETFORGE_REQUIRE_CUDA();
	TF32Restorer restorer;
	RocketForge::LearnerConfig config = MakeTinyPPOConfig();

	config.compute.useTF32Matmul = true;
	{ RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCUDA); }
	ASSERT_TRUE(at::globalContext().allowTF32CuBLAS());

	config.compute.useTF32Matmul = false;
	{ RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCUDA); }
	ASSERT_FALSE(at::globalContext().allowTF32CuBLAS());
}

TEST(PPOLearner, LeavesTF32OffOnCpu) {
	TF32Restorer restorer;
	RocketForge::LearnerConfig config = MakeTinyPPOConfig();
	config.compute.useTF32Matmul = true;
	at::globalContext().setAllowTF32CuBLAS(true);

	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	ASSERT_FALSE(at::globalContext().allowTF32CuBLAS());
}

TEST(PPOLearner, LearnsWithMuon) {
	torch::manual_seed(0);
	RocketForge::LearnerConfig config = MakeTinyPPOConfig();
	config.training.defaultOptimizer = RocketForge::ModelOptimType::MUON;

	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	RocketForge::ExperienceBuffer experience = MakeTinyExperience(torch::kCPU);
	torch::Tensor policyBefore = learner.Networks().Policy().CopyParams();

	RocketForge::Report report = {};
	const bool isFirstIteration = true;
	learner.Learn(experience, report, isFirstIteration);

	torch::Tensor policyAfter = learner.Networks().Policy().CopyParams();
	ASSERT_TRUE(torch::isfinite(policyAfter).all().item<bool>());
	ASSERT_FALSE(torch::equal(policyBefore, policyAfter));
}

TEST(FP16LossScaler, KeepsOneScaleTensorThatTracksTheScaleOnTheLearnersDevice) {
	ROCKETFORGE_REQUIRE_CUDA();

	// The learner names its device without an index; a recorded graph keeps reading the first scale tensor it was given.
	const torch::Device learnerDevice(torch::kCUDA);
	RocketForge::FP16LossScaler scaler;
	const torch::Tensor scale = scaler.ScaleTensor(learnerDevice);
	const void* storage = scale.data_ptr();

	torch::Tensor parameter = torch::zeros({4}, torch::TensorOptions().device(learnerDevice).requires_grad(true));
	parameter.mutable_grad() = torch::full({4}, std::numeric_limits<float>::infinity(), parameter.options());
	const std::vector<torch::Tensor> parameters = {parameter};
	ASSERT_FALSE(scaler.UnscaleGradients(parameters));

	EXPECT_EQ(scaler.ScaleTensor(learnerDevice).data_ptr(), storage);
	EXPECT_EQ(scale.item<float>(), scaler.Scale());
}

TEST(PPOLearner, FP16IsTheDefaultAndFallsBackToFP32OnTheCPUAndInPPG) {
	using RocketForge::TrainingPrecision;
	EXPECT_EQ(RocketForge::LearnerConfig{}.compute.trainingPrecision, TrainingPrecision::FP16);
	EXPECT_EQ(RocketForge::ResolveTrainingPrecision(TrainingPrecision::FP16, true, true), TrainingPrecision::FP16);
	EXPECT_EQ(RocketForge::ResolveTrainingPrecision(TrainingPrecision::FP16, true, false), TrainingPrecision::FP32);
	EXPECT_EQ(RocketForge::ResolveTrainingPrecision(TrainingPrecision::FP16, false, true), TrainingPrecision::FP32);
	EXPECT_EQ(RocketForge::ResolveTrainingPrecision(TrainingPrecision::BF16, false, true), TrainingPrecision::BF16);

	auto config = MakeTinyPPOConfig();
	config.compute.trainingPrecision = TrainingPrecision::FP16;
	EXPECT_EQ(
		RocketForge::PPOLearner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU).Config().compute.trainingPrecision,
		TrainingPrecision::FP32
	);
}

TEST(PPOLearner, CPURejectsBF16) {
	auto config = MakeTinyPPOConfig();
	config.compute.trainingPrecision = RocketForge::TrainingPrecision::BF16;
	EXPECT_THROW(RocketForge::PPOLearner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU), c10::Error);
}

TEST(PPOLearner, ReducedPrecisionTrainingUpdatesModelsAndRestoresAutocast) {
	ROCKETFORGE_REQUIRE_CUDA();
	AutocastRestorer restorer;

	const bool isFirstIteration = true;

	for (auto precision : {RocketForge::TrainingPrecision::BF16, RocketForge::TrainingPrecision::FP16}) {
		SCOPED_TRACE(RocketForge::TRAINING_PRECISION_NAMES.NameOf(precision));
		LearnResult result = LearnOnce(precision, torch::kCUDA, isFirstIteration);

		EXPECT_TRUE(torch::isfinite(result.policyAfter).all().item<bool>());
		EXPECT_TRUE(torch::isfinite(result.criticAfter).all().item<bool>());
		EXPECT_FALSE(torch::equal(result.policyBefore, result.policyAfter));
		EXPECT_FALSE(torch::equal(result.criticBefore, result.criticAfter));
		EXPECT_FALSE(at::autocast::is_autocast_enabled(at::kCUDA));
	}
}

TEST(PPOLearner, FP16ScopeHandlesCachedWeightsFromSuspendedBF16Autocast) {
	ROCKETFORGE_REQUIRE_CUDA();
	const auto input = torch::ones({4, 4}, torch::kCUDA);
	const auto weight = torch::ones_like(input).set_requires_grad(true);
	RocketForge::AutocastGuard outer(true, at::kBFloat16);

	// Populate the weight cache without requiring a native BF16 matmul.
	auto cached = at::autocast::cached_cast(at::kBFloat16, weight, at::kCUDA);
	ASSERT_EQ(cached.scalar_type(), at::kBFloat16);
	at::autocast::set_autocast_enabled(at::kCUDA, false);
	{
		RocketForge::AutocastGuard inner(true, at::kHalf);
		ASSERT_EQ(input.mm(weight).scalar_type(), at::kHalf);
	}
	ASSERT_FALSE(at::autocast::is_autocast_enabled(at::kCUDA));
	ASSERT_EQ(at::autocast::get_autocast_dtype(at::kCUDA), at::kBFloat16);
}

TEST(PPOLearner, FP16SkipsAnOverflowThenResumesWithUnscaledGradients) {
	ROCKETFORGE_REQUIRE_CUDA();
	auto config = MakeTinyPPOConfig();
	config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
	torch::manual_seed(0);
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCUDA);
	auto experience = MakeTinyExperience(torch::kCUDA);
	auto targets = experience.data.targetValues.clone();
	experience.data.targetValues.fill_(1e8f);

	auto policyBefore = learner.Networks().Policy().CopyParams();
	auto criticBefore = learner.Networks().Critic()->CopyParams();
	RocketForge::Report report;
	learner.Learn(experience, report, false);
	ASSERT_EQ(report["Optimizer/AMP Skipped Steps"], 1);
	ASSERT_EQ(report["Optimizer/AMP Loss Scale"], 2048);
	ASSERT_TRUE(torch::equal(policyBefore, learner.Networks().Policy().CopyParams()));
	ASSERT_TRUE(torch::equal(criticBefore, learner.Networks().Critic()->CopyParams()));

	experience.data.targetValues.copy_(targets);
	learner.Learn(experience, report, false);

	ASSERT_EQ(report["Optimizer/AMP Skipped Steps"], 0);
	ASSERT_EQ(learner.Networks().Policy().parameters().front().scalar_type(), torch::kFloat32);
	ASSERT_FALSE(torch::equal(policyBefore, learner.Networks().Policy().CopyParams()));
	ASSERT_FALSE(torch::equal(criticBefore, learner.Networks().Critic()->CopyParams()));

	const auto reference = LearnOnce(RocketForge::TrainingPrecision::FP32, torch::kCUDA, false);
	const char* gradNorm = "Policy/Gradient Norm";
	ASSERT_NEAR(report[gradNorm], reference.report[gradNorm], 0.01 * reference.report[gradNorm] + 1e-6);

	for (int i = 1; i < 32; ++i)
		learner.Learn(experience, report, false);

	ASSERT_EQ(report["Optimizer/AMP Loss Scale"], 4096);
}

TEST(PPOLearner, LateFp16OverflowRejectsTheWholePaddedBatchAndItsAuxiliaryUpdates) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::manual_seed(12);

	auto config = MakeTinyPPOConfig();
	config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
	config.rollout.microBatchSize = 3;
	config.PPO().useGoalCritic.emplace();
	config.PPO().useReachability.emplace();
	config.critic.useHlGauss.emplace();
	config.critic.useHlGauss->warmPasses = 1;
	config.critic.useHlGauss->tolerance = 1e8f;

	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCUDA);
	auto experience = MakeTinyExperience(torch::kCUDA);
	auto& data = experience.data;

	data.goalTargets = torch::zeros_like(data.targetValues);
	data.reachGoals = torch::randn({BATCH_SIZE, 2, 6}, data.states.options());
	data.reachBallMoved = torch::ones_like(data.actions);

	const auto cpuTargets = data.targetValues.cpu();
	RocketForge::Report report;

	learner.PrepareSelfImitation(
		data,
		cpuTargets,

		torch::zeros_like(cpuTargets),
		cpuTargets,
		torch::ones({BATCH_SIZE}, torch::kInt8),
		{},
		report
	);

	// Preview the same shuffle, then poison only its last valid row.
	auto preview = experience;
	preview.data.targetValues = torch::arange(BATCH_SIZE, data.actions.options());
	const auto packed = preview.GetPackedBatches(BATCH_SIZE, config.rollout.microBatchSize).front();
	ASSERT_LT(packed.chunkRows, packed.validRows);
	ASSERT_LT(packed.validRows, packed.states.size(0));
	const auto lastRow = packed.targetValues[packed.validRows - 1].item<int64_t>();
	data.targetValues[lastRow] = 1e8f;

	std::vector<torch::Tensor> weights;
	for (auto* model : learner.Models())
		weights.push_back(model->CopyParams());
	const double fisherCoefficient = learner.fisherController->Coefficient();

	learner.Learn(experience, report, false);
	ASSERT_EQ(report["Optimizer/AMP Skipped Steps"], 1);
	ASSERT_TRUE(report.Has("Debug/Wiener Measurements"));
	EXPECT_EQ(report["Debug/Wiener Measurements"], 0);

	size_t index = 0;
	for (auto* model : learner.Models())
		EXPECT_TRUE(torch::equal(weights[index++], model->CopyParams())) << model->modelName;

	EXPECT_FALSE(learner.Readout().UsesHistogram());
	EXPECT_EQ(learner.reach->state.gate.lastAccuracy, -1.f);
	EXPECT_EQ(learner.fisherController->Coefficient(), fisherCoefficient);

	const auto checkpoint = RocketForgeTests::TestTempDir("rejected-fp16-batch");
	learner.SaveTo(checkpoint);

	torch::Tensor counters;
	torch::load(counters, (checkpoint / "SIL_UPDATES.lt").string());
	EXPECT_EQ(counters[1].item<int64_t>(), 0);
}

TEST(PPOLearner, PartialFP16OverflowDefersTheCriticHandoff) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::manual_seed(7);

	auto config = MakeTinyPPOConfig();
	config.rollout.batchSize = BATCH_SIZE / 2;
	config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
	config.critic.useHlGauss.emplace();
	config.critic.useHlGauss->warmPasses = 1;
	config.critic.useHlGauss->tolerance = 1e10f;

	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCUDA);
	auto experience = MakeTinyExperience(torch::kCUDA);

	const auto targets = experience.data.targetValues.clone();
	experience.data.targetValues.narrow(0, 0, 1).fill_(1e8f);

	const auto before = learner.Networks().Policy().CopyParams();
	RocketForge::Report partial;
	learner.Learn(experience, partial, false);
	ASSERT_EQ(partial["Optimizer/AMP Skipped Steps"], 1);
	ASSERT_FALSE(torch::equal(before, learner.Networks().Policy().CopyParams()));
	ASSERT_FALSE(learner.Readout().UsesHistogram());

	experience.data.targetValues.copy_(targets);
	RocketForge::Report complete;
	learner.Learn(experience, complete, false);
	ASSERT_EQ(complete["Optimizer/AMP Skipped Steps"], 0);
	ASSERT_EQ(complete["Debug/Critic HL-Gauss Passes"], 1);
	ASSERT_TRUE(learner.Readout().UsesHistogram());
}

TEST(PPOLearner, ReducedPrecisionLossesStayCloseToFullPrecision) {
	ROCKETFORGE_REQUIRE_CUDA();
	AutocastRestorer restorer;
	const bool isFirstIteration = false;

	LearnResult fullPrecision = LearnOnce(RocketForge::TrainingPrecision::FP32, torch::kCUDA, isFirstIteration);

	for (auto precision : {RocketForge::TrainingPrecision::BF16, RocketForge::TrainingPrecision::FP16}) {
		SCOPED_TRACE(RocketForge::TRAINING_PRECISION_NAMES.NameOf(precision));
		LearnResult reduced = LearnOnce(precision, torch::kCUDA, isFirstIteration);

		const char* const metrics[] = {"Critic/Loss", "Policy/Entropy"};

		for (const char* metric : metrics) {
			SCOPED_TRACE(metric);
			const float expected = fullPrecision.report[metric];
			const float actual = reduced.report[metric];
			EXPECT_LT(RelativeDifference(actual, expected), 0.05f) << "full=" << expected << " reduced=" << actual;
		}
	}
}

TEST(GuidingPolicy, MatchingPolicyLeavesTheUpdateUnchangedAndADistantOneIsReportedAndPulledToward) {
	const torch::Device cpu(torch::kCPU);
	const uint64_t learnerSeed = 3, guideSeed = 4;
	auto config = MakeTinyPPOConfig();
	torch::manual_seed(learnerSeed);
	RocketForge::PPOLearner plain(OBS_SIZE, NUM_ACTIONS, config, cpu);
	const auto matchingFolder = RocketForgeTests::TestTempDir("matching-guide");
	plain.Networks().Save(matchingFolder);

	torch::manual_seed(guideSeed);
	RocketForge::NetworkSet guide(config.networks, {OBS_SIZE, NUM_ACTIONS}, cpu);
	const auto distantFolder = RocketForgeTests::TestTempDir("distant-guide");
	guide.Save(distantFolder);

	// Each guided learner reads its own settings, which the list keeps alive for the whole test.
	std::list<RocketForge::LearnerConfig> guidedConfigs;
	auto guided = [&](const std::filesystem::path& folder) {
		auto& guidedConfig = guidedConfigs.emplace_back(config);
		RocketForge::GuidingPolicyConfig& guiding = guidedConfig.policyUpdate.guidingPolicy.emplace();
		guiding.path = folder;
		guiding.strength = 5.f;
		torch::manual_seed(learnerSeed);
		return std::make_unique<RocketForge::PPOLearner>(OBS_SIZE, NUM_ACTIONS, guidedConfig, cpu);
	};
	auto matching = guided(matchingFolder);
	auto distant = guided(distantFolder);

	const auto experience = MakeTinyExperience(cpu);
	const auto& data = experience.data;
	auto distanceToGuide = [&](const RocketForge::PPOLearner& learner) {
		RG_NO_GRAD;
		const auto probs = learner.Networks().PolicyProbs(learner.Networks().SharedFeatures(data.states), data.actionMasks);
		const auto guideProbs = guide.PolicyProbs(guide.SharedFeatures(data.states), data.actionMasks);
		return (guideProbs - probs).abs().mean(-1).mean().item<double>();
	};
	const double initialDistance = distanceToGuide(*distant);

	std::map<const RocketForge::PPOLearner*, RocketForge::Report> reports;

	for (RocketForge::PPOLearner* learner : {&plain, matching.get(), distant.get()}) {
		RocketForge::ExperienceBuffer buffer(123, cpu);
		buffer.data = data;

		// Learn draws from the global generator, so each learner starts it from the same state.
		torch::manual_seed(learnerSeed);
		const bool isFirstIteration = false;
		learner->Learn(buffer, reports[learner], isFirstIteration);
	}

	// |guide - policy| has a zero gradient where the two agree, so a matching guide changes nothing.
	EXPECT_EQ(reports[matching.get()]["Policy/Guiding Loss"], 0);
	for (RocketForge::Model* model : plain.Models())
		EXPECT_TRUE(torch::equal(model->CopyParams(), matching->FindModel(model->modelName)->CopyParams())) << model->modelName;

	// Both microbatches run before the single optimizer step, so the reported loss is the distance before the update.
	EXPECT_NEAR(reports[distant.get()]["Policy/Guiding Loss"], initialDistance, 1e-6);
	EXPECT_LT(distanceToGuide(*distant), distanceToGuide(plain));
}

TEST(PPOLearner, LearnReportsEveryPhaseTime) {
	const LearnResult result = LearnOnce(RocketForge::TrainingPrecision::FP32, torch::kCPU, false);

	for (const char* phase :
		 {"Timing/Phase Learn Shuffle",
		  "Timing/Phase Learn Forward",
		  "Timing/Phase Learn Backward",
		  "Timing/Phase Learn Grad Clip",
		  "Timing/Phase Learn Optimizer Step",
		  "Timing/Phase Learn Metric Sync"}) {
		SCOPED_TRACE(phase);
		ASSERT_TRUE(result.report.Has(phase));
		EXPECT_GE(result.report[phase], 0.0);
	}
}

TEST(GoalCritic, ComputesTargetsAndBlendedAdvantagesAcrossTruncations) {
	// The reference trainer at revision 1bbaaf79: ZeroSum::Project, GAE::Compute and the centered rollout blend.
	const std::vector<RocketForge::GoalCriticRow> rows = {
		{100, 0, false},
		{101, 0, false},
		{102, 1, false},
		{100, 0, true},
		{101, 0, true},
		{102, -1, true},
		{103, 0, false},
		{104, 0, false},
		{103, 0, true},
		{104, 0, true},
		{105, 0, true},
		{106, 0, false}
	};
	auto flags = torch::tensor({0,0,1,0,0,1,0,2,0,2,2,1}, torch::kInt8);
	auto values = torch::tensor({.7f,.3f,.8f,.1f,.5f,.1f,-.2f,.6f,.1f,.2f,.8f,.3f});
	auto boots = torch::tensor({.8f,.2f,-.3f});
	auto main = torch::tensor({2.f,-3.f,1.f,-1.f,.5f,.7f,-.3f,2.f,-.7f,.15f,-1.f,.8f});
	const auto original = main.clone();
	RocketForge::Report report;
	const float gamma = RocketForge::GoalCriticConfig{}.Gamma(4);
	const float lambda = static_cast<float>(std::sqrt(.95));
	auto targets = RocketForge::PrepareGoalCritic(rows, flags, values, boots, gamma, lambda, .25f, main, report);
	auto expectedTargets = torch::tensor({.95553124f,.98324645f,1.f,-.95553124f,-.98324645f,-1.f,
		.29729098f,.29991001f,-.29729101f,-.29991001f,-.29991001f,0.f});
	auto expectedAdvantages = torch::tensor({2.38125205f,-2.40757299f,1.37852109f,-1.26605630f,.02276877f,.43667468f,
		-.02156201f,2.10692620f,-.86324221f,.15826954f,-1.48545849f,.70947951f});
	ASSERT_TRUE(torch::allclose(targets, expectedTargets, 0, 3e-7));
	ASSERT_TRUE(torch::allclose(main, expectedAdvantages, 0, 3e-7));
	ASSERT_NEAR(report["Goal Critic/Blend Beta"], .25, 1e-7);
	ASSERT_NEAR(report["Goal Critic/Blend Scale"], .4937280118, 3e-7);
	ASSERT_NEAR(report["Goal Critic/Zero-Sum Corrected Share"], 10. / 12., 1e-12);
	main = original.clone();
	ASSERT_TRUE(torch::equal(targets, RocketForge::PrepareGoalCritic(rows, flags, values, boots, gamma, lambda, 0, main, report)));
	ASSERT_TRUE(torch::equal(main, original));

	// Arena steps spread too widely for a direct table group the same way.
	std::vector<RocketForge::GoalCriticRow> spread = rows;
	for (auto& row : spread)
		row.arenaStep *= 1'000'000'007;
	main = original.clone();
	ASSERT_TRUE(torch::equal(targets, RocketForge::PrepareGoalCritic(spread, flags, values, boots, gamma, lambda, .25f, main, report)));
	ASSERT_TRUE(torch::allclose(main, expectedAdvantages, 0, 3e-7));
}

TEST(GoalCritic, ColumnPredictionsAndBootstrapsProduceOneTargetPerRow) {
	constexpr float GAMMA = 0.5f, LAMBDA = 1.f, BETA = 0.25f;
	const auto normal = static_cast<int8_t>(RLGC::TerminalType::NORMAL);
	const auto truncated = static_cast<int8_t>(RLGC::TerminalType::TRUNCATED);
	const auto flags = torch::tensor(std::vector<int8_t>{normal, truncated, normal, truncated});
	const auto values = torch::tensor({0.25f, -0.5f, -0.25f, 0.5f});
	const auto bootstrap = torch::tensor({0.75f, -0.75f});
	const auto rows =
		RocketForge::GoalCriticRows(torch::tensor({1.f, 0.f, -1.f, 0.f}), torch::tensor({1, 2, 1, 2}), torch::tensor({0, 0, 1, 1}));
	const auto original = torch::tensor({2.f, 1.f, -2.f, -1.f});
	auto flatAdvantages = original.clone();
	auto columnAdvantages = original.clone();
	RocketForge::Report report;

	const auto flat = RocketForge::PrepareGoalCritic(rows, flags, values, bootstrap, GAMMA, LAMBDA, BETA, flatAdvantages, report);
	const auto column = RocketForge::PrepareGoalCritic(
		rows,
		flags,
		values.unsqueeze(1),
		bootstrap.unsqueeze(1),
		GAMMA,
		LAMBDA,
		BETA,
		columnAdvantages,
		report
	);

	ASSERT_TRUE(column.equal(torch::tensor({1.f, 0.375f, -1.f, -0.375f})));
	EXPECT_TRUE(column.equal(flat));
	EXPECT_TRUE(columnAdvantages.equal(flatAdvantages));
}

TEST(GoalCritic, UnequalTeamsAndDegenerateBatches) {
	std::vector<RocketForge::GoalCriticRow> rows = {{1, 0, false}, {1, 0, true}, {1, 0, true}, {2, 0, true}};
	auto values = torch::tensor({1.f,.2f,.4f,.5f});
	auto flags = torch::ones({4}, torch::kInt8);
	auto main = torch::ones({4});
	RocketForge::Report report;
	RocketForge::PrepareGoalCritic(rows, flags, values, {}, 1.f, 1.f, .25f, main, report);
	ASSERT_NEAR(report["Goal Critic/Zero-Sum Mean"], (.35 - .45 - .25 + .5) / 4, 1e-6);
	ASSERT_FALSE(report.Has("Goal Critic/Blend Beta"));
	ASSERT_TRUE(torch::equal(main, torch::ones_like(main)));
}

namespace {
	void CheckGoalUpdate(torch::Device device, bool twin) {
		auto cfg = MakeTinyPPOConfig();
		cfg.networks.sharedHead.layerSizes.clear();
		cfg.networks.critic.layerSizes = {4};
		cfg.networks.addLayerNorm = false;
		cfg.networks.critic.activationType = RocketForge::ModelActivationType::RELU;
		cfg.PPO().useSelfImitation.reset();
		cfg.training.policy.learningRate = 0.f;
		cfg.critic.networkCount = twin ? 2 : 1;
		cfg.PPO().useGoalCritic.emplace();
		cfg.PPO().useGoalCritic->beta = 0;
		cfg.rollout.microBatchSize = 2;
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, cfg, device);
		auto batch = MakeTinyExperience(device);
		batch.data.goalTargets = torch::linspace(-1, 1, BATCH_SIZE, batch.data.states.options());
		const auto actor = learner.Networks().Policy().CopyParams();

		// Independent autograd graph for the shared value forward, split twin loss and full-row goal regression.
		std::map<std::string, std::vector<torch::Tensor>> params;
		std::vector<std::unique_ptr<torch::optim::Adam>> optims;
		for (const char* name : {"critic_trunk", "critic", "critic2", "goal_critic"}) {
			if (!learner.FindModel(name))
				continue;
			for (auto p : learner.FindModel(name)->parameters())
				params[name].push_back(p.detach().clone().requires_grad_(true));
			const double lr =
				std::string_view(name) == "goal_critic" ? cfg.PPO().useGoalCritic->learningRate : cfg.training.critic.learningRate.Get();
			optims.emplace_back(std::make_unique<torch::optim::Adam>(params[name], torch::optim::AdamOptions(lr)));
		}
		auto linear = [&](const char* name, torch::Tensor x) {
			return torch::linear(x, params.at(name)[0], params.at(name)[1]);
		};
		std::vector<int64_t> order(BATCH_SIZE);
		std::iota(order.begin(), order.end(), int64_t{0});
		auto random = batch.rng;
		std::shuffle(order.begin(), order.end(), random);
		auto ix = torch::tensor(order).to(device);
		auto features = linear("critic_trunk", batch.data.states.index_select(0, ix)).relu();
		auto target = batch.data.targetValues.index_select(0, ix);
		auto goalPred = linear("goal_critic", features).flatten();
		auto goalLoss = torch::mse_loss(goalPred, batch.data.goalTargets.index_select(0, ix));
		auto mainPred = twin ? torch::cat({linear("critic", features.slice(0, 0, 4)), linear("critic2", features.slice(0, 4))})
			: linear("critic", features);
		auto loss = goalLoss + torch::mse_loss(mainPred.flatten(), target);
		loss.backward();
		for (auto& [name, parameters] : params)
			torch::nn::utils::clip_grad_norm_(parameters, .5);
		for (auto& optimizer : optims)
			optimizer->step();

		RocketForge::Report report;
		learner.Learn(batch, report, false);

		// The metric is the whole batch's mean, however many microbatches the update split it into.
		ASSERT_NEAR(report["Goal Critic/Loss"], goalLoss.item<double>(), 2e-6);
		for (const auto& [name, expected] : params) {
			SCOPED_TRACE(name);
			auto actual = learner.FindModel(name)->parameters();
			for (size_t i = 0; i < actual.size(); ++i)
				ASSERT_TRUE(torch::allclose(actual[i], expected[i], 0, 2e-6));
		}

		ASSERT_TRUE(torch::equal(actor, learner.Networks().Policy().CopyParams()));
		ASSERT_EQ(learner.ClonePolicy().Models().size(), 1u);
	}
}

TEST(GoalCritic, CPUUpdateMatchesReferenceWithSingleAndTwinCritics) {
	CheckGoalUpdate(torch::kCPU, false);
	CheckGoalUpdate(torch::kCPU, true);
}

TEST(GoalCritic, CudaMicrobatchUpdateMatchesReference) {
	ROCKETFORGE_REQUIRE_CUDA();
	CheckGoalUpdate(torch::Device(torch::kCUDA), true);
}

TEST(CriticTrunk, AStageSplitsTheCriticWithoutTheGoalCriticAndItsCheckpointsConvertBothWays) {
	auto flatConfig = MakeTinyPPOConfig();
	flatConfig.networks.critic.layerSizes = {8, 8};
	flatConfig.PPO().useSelfImitation.reset();
	auto splitConfig = flatConfig;
	splitConfig.PPO().shareCriticTrunk = true;
	auto resumedConfig = splitConfig;

	RocketForge::PPOLearner flat(OBS_SIZE, NUM_ACTIONS, flatConfig, torch::kCPU);
	RocketForge::PPOLearner split(OBS_SIZE, NUM_ACTIONS, splitConfig, torch::kCPU);
	ASSERT_EQ(flat.Networks().ValueTrunk(), nullptr);
	ASSERT_NE(split.Networks().ValueTrunk(), nullptr);
	EXPECT_EQ(split.GoalHead(), nullptr);

	auto batch = MakeTinyExperience(torch::kCPU);
	const torch::Tensor states = batch.data.states.clone();
	const auto values = [&](const RocketForge::PPOLearner& learner) {
		return RocketForge::ModelManager::InferCriticHeads(states, learner.Networks()).flatten();
	};
	const auto firstCriticValues = [&](const RocketForge::PPOLearner& learner) {
		const RocketForge::NetworkSet& networks = learner.Networks();
		return networks.Critic()->Forward(networks.ValueFeatures(networks.SharedFeatures(states)));
	};

	// Splitting a flat checkpoint keeps the first critic's values: its lower layers become the trunk every network shares.
	const auto flatFolder = RocketForgeTests::TestTempDir("trunk_from_flat");
	flat.SaveTo(flatFolder);
	EXPECT_FALSE(RocketForge::CheckpointFolders::CheckpointUsesCriticTrunk(flatFolder));
	split.LoadFrom(flatFolder);
	EXPECT_TRUE(torch::allclose(firstCriticValues(split), firstCriticValues(flat)));

	// The other networks' output layers don't fit that trunk, so they copy the first one's, and so does the value they average to.
	ASSERT_GT(split.Networks().Critics().size(), 1u);
	EXPECT_TRUE(torch::allclose(values(split), firstCriticValues(flat).flatten()));

	const torch::Tensor trunkBefore = split.Networks().ValueTrunk()->CopyParams().clone();
	RocketForge::Report report;
	const bool isFirstIteration = false;
	split.Learn(batch, report, isFirstIteration);
	EXPECT_FALSE(torch::equal(split.Networks().ValueTrunk()->CopyParams(), trunkBefore));

	const auto splitFolder = RocketForgeTests::TestTempDir("trunk_saved");
	split.SaveTo(splitFolder);
	EXPECT_TRUE(RocketForge::CheckpointFolders::CheckpointUsesCriticTrunk(splitFolder));
	EXPECT_FALSE(RocketForge::CheckpointFolders::CheckpointUsesGoalCritic(splitFolder));
	EXPECT_TRUE(std::filesystem::is_regular_file(splitFolder / "CRITIC_TRUNK.lt"));
	EXPECT_TRUE(std::filesystem::is_regular_file(splitFolder / "CRITIC_TRUNK_OPTIM.lt"));
	EXPECT_FALSE(std::filesystem::exists(splitFolder / "GOAL_CRITIC.lt"));

	RocketForge::PPOLearner resumed(OBS_SIZE, NUM_ACTIONS, resumedConfig, torch::kCPU);
	resumed.LoadFrom(splitFolder);

	for (RocketForge::Model* model : split.Models())
		EXPECT_TRUE(torch::equal(model->CopyParams(), resumed.FindModel(model->modelName)->CopyParams())) << model->modelName;

	// The split checkpoint folds back into a flat critic with every network's values.
	flat.LoadFrom(splitFolder);
	EXPECT_TRUE(torch::allclose(values(flat), values(split)));
}

namespace {
	RocketForge::LearnerConfig EncoderOnlyCriticConfig() {
		Agent agent;
		ConfigureSingleFieldRead(agent);
		auto config = MakeTinyPPOConfig();
		config.networks.sharedHead = agent.sharedHead;
		config.networks.policy = agent.policy;
		config.networks.critic = agent.critic;
		config.networks.critic.layerSizes.clear();
		config.critic.networkCount = 1;
		config.PPO().useSelfImitation.reset();

		return config;
	}
}

TEST(CriticTrunk, SplittingAndFoldingAnEncoderOnlyCriticPreservesItsWeights) {
	const int width = RocketForge::EntityObsLayout::Width(1);
	auto flatConfig = EncoderOnlyCriticConfig();
	auto splitConfig = flatConfig;
	splitConfig.PPO().shareCriticTrunk = true;
	RocketForge::PPOLearner flat(width, NUM_ACTIONS, flatConfig, torch::kCPU);
	RocketForge::PPOLearner split(width, NUM_ACTIONS, splitConfig, torch::kCPU);
	ASSERT_NE(split.Networks().ValueTrunk(), nullptr);
	ASSERT_TRUE(split.Networks().ValueTrunk()->config.HasEncoder());
	ASSERT_FALSE(split.Networks().Critic()->config.HasEncoder());

	const auto flatFolder = RocketForgeTests::TestTempDir("flat");
	flat.SaveTo(flatFolder);
	split.LoadFrom(flatFolder);

	const auto original = flat.Networks().Critic()->CopyParams();
	const auto joined = torch::cat({split.Networks().ValueTrunk()->CopyParams(), split.Networks().Critic()->CopyParams()});
	ASSERT_TRUE(original.equal(joined));

	const auto splitFolder = RocketForgeTests::TestTempDir("split");
	split.SaveTo(splitFolder);
	RocketForge::PPOLearner folded(width, NUM_ACTIONS, flatConfig, torch::kCPU);
	folded.LoadFrom(splitFolder);
	EXPECT_TRUE(original.equal(folded.Networks().Critic()->CopyParams()));
}

TEST(CriticTrunk, AResumeRejectsMissingEncoderWeightsBeforeLoadingThePolicy) {
	const int width = RocketForge::EntityObsLayout::Width(1);
	auto config = EncoderOnlyCriticConfig();
	config.PPO().shareCriticTrunk = true;
	RocketForge::PPOLearner source(width, NUM_ACTIONS, config, torch::kCPU);
	RocketForge::PPOLearner resumed(width, NUM_ACTIONS, config, torch::kCPU);
	const auto folder = RocketForgeTests::TestTempDir();
	source.SaveTo(folder);
	std::ofstream(folder / RocketForge::RUNNING_STATS_FILE_NAME) << R"({"goal_critic":false,"critic_trunk":true,"critic_networks":1})";
	std::filesystem::rename(folder / "CRITIC_TRUNK.lt", folder / "held.lt");

	const auto before = resumed.Networks().Policy().CopyParams();
	ASSERT_FALSE(before.equal(source.Networks().Policy().CopyParams()));
	EXPECT_THROW(resumed.LoadFrom(folder), c10::Error);
	EXPECT_TRUE(before.equal(resumed.Networks().Policy().CopyParams()));
}

TEST(CriticTrunk, SavingToAMismatchedStatsFolderLeavesItsWeightsIntact) {
	for (bool savedTrunk : {false, true}) {
		SCOPED_TRACE(savedTrunk ? "split to flat" : "flat to split");
		auto originalConfig = MakeTinyPPOConfig();
		originalConfig.PPO().shareCriticTrunk = savedTrunk;
		auto changedConfig = originalConfig;
		changedConfig.PPO().shareCriticTrunk = !savedTrunk;
		RocketForge::PPOLearner original(OBS_SIZE, NUM_ACTIONS, originalConfig, torch::kCPU);
		RocketForge::PPOLearner changed(OBS_SIZE, NUM_ACTIONS, changedConfig, torch::kCPU);
		const auto folder = RocketForgeTests::TestTempDir(savedTrunk ? "split" : "flat");
		std::ofstream(folder / RocketForge::RUNNING_STATS_FILE_NAME)
			<< (savedTrunk ? R"({"goal_critic":false,"critic_trunk":true,"critic_networks":2})"
						   : R"({"goal_critic":false,"critic_networks":2})");
		original.SaveTo(folder);

		EXPECT_THROW(changed.SaveTo(folder), c10::Error);

		RocketForge::PPOLearner resumed(OBS_SIZE, NUM_ACTIONS, originalConfig, torch::kCPU);
		resumed.LoadFrom(folder);
		for (const auto* model : original.Models())
			EXPECT_TRUE(model->CopyParams().equal(resumed.FindModel(model->modelName)->CopyParams())) << model->modelName;
	}
}

TEST(CriticTrunk, TheTrunkCarriesOverWhenTheGoalCriticIsTurnedOnOrOff) {
	auto trunkConfig = MakeTinyPPOConfig();
	trunkConfig.PPO().useSelfImitation.reset();
	trunkConfig.PPO().shareCriticTrunk = true;
	auto goalConfig = trunkConfig;
	goalConfig.PPO().useGoalCritic.emplace();

	RocketForge::PPOLearner trunkOnly(OBS_SIZE, NUM_ACTIONS, trunkConfig, torch::kCPU);
	RocketForge::PPOLearner withGoal(OBS_SIZE, NUM_ACTIONS, goalConfig, torch::kCPU);
	const auto sameValueNetworks = [&] {
		for (const char* name : {"critic_trunk", "critic", "critic2"}) {
			if (!torch::equal(trunkOnly.FindModel(name)->CopyParams(), withGoal.FindModel(name)->CopyParams()))
				return false;
		}

		return true;
	};
	ASSERT_FALSE(sameValueNetworks());

	const auto goalFolder = RocketForgeTests::TestTempDir("trunk_from_goal");
	withGoal.SaveTo(goalFolder);
	trunkOnly.LoadFrom(goalFolder);
	EXPECT_TRUE(sameValueNetworks());

	RocketForge::PPOLearner fresh(OBS_SIZE, NUM_ACTIONS, trunkConfig, torch::kCPU);
	const auto trunkFolder = RocketForgeTests::TestTempDir("goal_from_trunk");
	fresh.SaveTo(trunkFolder);
	withGoal.LoadFrom(trunkFolder);
	EXPECT_TRUE(torch::equal(withGoal.Networks().ValueTrunk()->CopyParams(), fresh.Networks().ValueTrunk()->CopyParams()));
	EXPECT_TRUE(torch::equal(withGoal.Networks().Critic()->CopyParams(), fresh.Networks().Critic()->CopyParams()));
	ASSERT_NE(withGoal.GoalHead(), nullptr);
}

TEST(CriticTrunk, ACheckpointsRecordNamesItsTrunkApartFromItsGoalCritic) {
	const auto folder = RocketForgeTests::TestTempDir("trunk_record");
	const auto recorded = [&](const char* stats) {
		std::ofstream(folder / RocketForge::RUNNING_STATS_FILE_NAME) << stats;

		return std::pair{
			RocketForge::CheckpointFolders::CheckpointUsesCriticTrunk(folder),
			RocketForge::CheckpointFolders::CheckpointUsesGoalCritic(folder)
		};
	};
	constexpr bool TRUNK = true, NO_TRUNK = false, GOAL = true, NO_GOAL = false;

	EXPECT_EQ(recorded(R"({"goal_critic": false, "critic_trunk": true})"), (std::pair{TRUNK, NO_GOAL}));
	EXPECT_EQ(recorded(R"({"goal_critic": true, "critic_trunk": true})"), (std::pair{TRUNK, GOAL}));
	EXPECT_EQ(recorded(R"({"goal_critic": true, "critic_trunk": false})"), (std::pair{NO_TRUNK, GOAL}));
	EXPECT_EQ(recorded(R"({"goal_critic": false})"), (std::pair{NO_TRUNK, NO_GOAL}));

	// A record from before the trunk had its own flag: only the goal critic split the critic then.
	EXPECT_EQ(recorded(R"({"goal_critic": true})"), (std::pair{TRUNK, GOAL}));
}

TEST(GoalCritic, ReusingAWeightsFolderRestoresTheNewActorAndValueLayout) {
	const auto folder = RocketForgeTests::TestTempDir("reused-goal");
	auto config = MakeTinyPPOConfig();
	config.PPO().useGoalCritic.emplace();
	RocketForge::PPOLearner withGoal(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	withGoal.SaveTo(folder);
	ASSERT_TRUE(RocketForge::CheckpointFolders::CheckpointUsesGoalCritic(folder));

	auto plainConfig = config;
	plainConfig.networks.sharedHead = {};
	plainConfig.PPO().useGoalCritic.reset();
	RocketForge::PPOLearner plain(OBS_SIZE, NUM_ACTIONS, plainConfig, torch::kCPU);
	plain.SaveTo(folder);
	EXPECT_FALSE(RocketForge::CheckpointFolders::CheckpointUsesGoalCritic(folder));
	EXPECT_FALSE(std::filesystem::exists(folder / "SHARED_HEAD_OPTIM.lt"));

	auto restoredConfig = plainConfig;
	RocketForge::PPOLearner restored(OBS_SIZE, NUM_ACTIONS, restoredConfig, torch::kCPU);
	restored.LoadFrom(folder);

	for (RocketForge::Model* model : plain.Models()) {
		EXPECT_TRUE(torch::equal(model->CopyParams(), restored.FindModel(model->modelName)->CopyParams())) << model->modelName;
	}
}

TEST(GoalCritic, ConvertsCheckpointsAndResumesFullOptimizerState) {
	auto cfg = MakeTinyPPOConfig();
	cfg.policyUpdate.useFisherPenalty->control = RocketForge::FisherControlMode::Fixed;
	cfg.networks.critic.layerSizes = {8, 8};
	cfg.PPO().useSelfImitation.reset();
	RocketForge::PPOLearner original(OBS_SIZE, NUM_ACTIONS, cfg, torch::kCPU);
	auto legacy = RocketForgeTests::TestTempDir("legacy");
	original.SaveTo(legacy);
	auto batch = MakeTinyExperience(torch::kCPU);
	auto goalConfig = cfg;
	goalConfig.PPO().useGoalCritic.emplace();
	RocketForge::PPOLearner train(OBS_SIZE, NUM_ACTIONS, goalConfig, torch::kCPU);
	train.LoadFrom(legacy);
	auto primary = original.Networks().Critic()->Forward(original.Networks().SharedHead()->Forward(batch.data.states));
	const auto features = train.Networks().ValueFeatures(train.Networks().SharedFeatures(batch.data.states));
	ASSERT_TRUE(torch::allclose(primary, train.Networks().Critic()->Forward(features)));

	// The trunk comes from the first critic, so the second one's saved output layers wouldn't fit it.
	ASSERT_TRUE(torch::equal(train.Networks().Critic(1)->CopyParams(), train.Networks().Critic()->CopyParams()));
	batch.data.goalTargets = torch::randn({BATCH_SIZE});
	RocketForge::Report report;
	train.Learn(batch, report, false);
	const auto saved = RocketForgeTests::TestTempDir("goal");
	train.SaveTo(saved);
	auto resumedConfig = goalConfig;
	RocketForge::PPOLearner resumed(OBS_SIZE, NUM_ACTIONS, resumedConfig, torch::kCPU);
	resumed.LoadFrom(saved);
	original.LoadFrom(saved);
	auto expected = RocketForge::ModelManager::InferCriticHeads(batch.data.states, train.Networks()).flatten();
	ASSERT_TRUE(torch::allclose(expected, RocketForge::ModelManager::InferCriticHeads(batch.data.states, original.Networks()).flatten()));
	auto second = batch;
	torch::manual_seed(17);
	train.Learn(batch, report, false);
	torch::manual_seed(17);
	resumed.Learn(second, report, false);

	for (auto model : train.Models()) {
		SCOPED_TRACE(model->modelName);
		ASSERT_TRUE(torch::equal(model->CopyParams(), resumed.FindModel(model->modelName)->CopyParams()));
	}
}

TEST(GoalCritic, FitsOnlyValidRowsWithBothMainCriticsFrozen) {
	for (const bool linear : {false, true}) {
		auto cfg = MakeTinyPPOConfig();
		cfg.PPO().useSelfImitation.reset();
		cfg.PPO().useGoalCritic.emplace();
		cfg.training.critic.learningRate = cfg.training.policy.learningRate = 0.f;
		if (linear)
			cfg.networks.critic.layerSizes.clear();
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, cfg, torch::kCPU);
		auto batch = MakeTinyExperience(torch::kCPU);
		auto goal = learner.GoalHead();
		torch::Tensor values;
		learner.InferCriticHeads(batch.data.states, nullptr, &values);
		batch.data.goalTargets = values.detach() + 100.f;
		batch.data.goalTargets[0] = values[0].detach() + 2.f;
		batch.data.valid = torch::zeros_like(values);
		batch.data.valid[0] = 1.f;
		auto initialGoal = goal->CopyParams();
		auto initialMain = learner.Networks().Critic()->CopyParams();
		auto initialTwin = learner.Networks().Critic(1)->CopyParams();
		RocketForge::Report report;
		learner.Learn(batch, report, false);
		EXPECT_NEAR(report["Goal Critic/Loss"], 4., 1e-5);
		EXPECT_FALSE(torch::equal(initialGoal, goal->CopyParams()));
		EXPECT_TRUE(torch::equal(initialMain, learner.Networks().Critic()->CopyParams()));
		EXPECT_TRUE(torch::equal(initialTwin, learner.Networks().Critic(1)->CopyParams()));
	}
}

TEST(GoalCritic, RemapsDecomposedTwinsAcrossGoalLayoutChanges) {
	auto cfg = MakeTinyPPOConfig();
	cfg.critic.decomposed.enabled = true;
	cfg.networks.critic.layerSizes = {8, 4};
	cfg.PPO().useSelfImitation.reset();
	RocketForge::PPOLearner legacy(OBS_SIZE, NUM_ACTIONS, cfg, torch::kCPU, true, 2);
	const auto oldFolder = RocketForgeTests::TestTempDir("goal_remap_legacy");
	legacy.SaveTo(oldFolder);
	auto goalConfig = cfg;
	goalConfig.PPO().useGoalCritic.emplace();
	RocketForge::PPOLearner goal(OBS_SIZE, NUM_ACTIONS, goalConfig, torch::kCPU, true, 3);
	goal.LoadFromRemappingCriticHeads(oldFolder, {"score", "touch"}, {"touch", "score", "pass"});
	auto batch = MakeTinyExperience(torch::kCPU);
	auto inputs = goal.Networks().ValueFeatures(goal.Networks().SharedFeatures(batch.data.states));
	auto oldInputs = legacy.Networks().ValueFeatures(legacy.Networks().SharedFeatures(batch.data.states));
	auto expected = legacy.Networks().Critic()->Forward(oldInputs);
	auto migrated = goal.Networks().Critic()->Forward(inputs);
	ASSERT_TRUE(torch::allclose(expected.select(1, 0), migrated.select(1, 1)));
	ASSERT_TRUE(torch::allclose(expected.select(1, 1), migrated.select(1, 0)));
	ASSERT_EQ(migrated.select(1, 2).count_nonzero().item<int>(), 0);
	batch.data.targetValues = torch::randn({BATCH_SIZE, 3});
	batch.data.criticLossWeights = torch::ones_like(batch.data.targetValues);
	batch.data.goalTargets = torch::randn({BATCH_SIZE});
	RocketForge::Report report;
	goal.Learn(batch, report, false);
	const auto newFolder = RocketForgeTests::TestTempDir("goal_remap_saved");
	goal.SaveTo(newFolder);
	ASSERT_TRUE(std::filesystem::is_regular_file(newFolder / "GOAL_CRITIC.lt"));
	ASSERT_TRUE(std::filesystem::is_regular_file(newFolder / "GOAL_CRITIC_OPTIM.lt"));
	auto resumedConfig = goalConfig;
	RocketForge::PPOLearner resumed(OBS_SIZE, NUM_ACTIONS, resumedConfig, torch::kCPU, true, 3);
	resumed.LoadFrom(newFolder);
	EXPECT_TRUE(torch::equal(goal.GoalHead()->CopyParams(), resumed.GoalHead()->CopyParams()));
	EXPECT_TRUE(resumed.Training().GroupFor(*resumed.GoalHead()).Load(newFolder, torch::kCPU));
	legacy.LoadFromRemappingCriticHeads(newFolder, {"touch", "score", "pass"}, {"score", "touch"});
	auto postFeatures = goal.Networks().ValueFeatures(goal.Networks().SharedFeatures(batch.data.states));
	auto foldedFeatures = legacy.Networks().ValueFeatures(legacy.Networks().SharedFeatures(batch.data.states));
	for (const char* name : {"critic", "critic2"}) {
		auto trained = goal.FindModel(name)->Forward(postFeatures);
		auto folded = legacy.FindModel(name)->Forward(foldedFeatures);
		EXPECT_TRUE(torch::allclose(trained.select(1, 0), folded.select(1, 1)));
		EXPECT_TRUE(torch::allclose(trained.select(1, 1), folded.select(1, 0)));
	}
}

TEST(GoalCritic, EntityTwinsAndGoalShareOnlyTheValueEncoder) {
	Agent agent;
	ConfigureSingleFieldRead(agent);
	auto cfg = MakeTinyPPOConfig();
	cfg.networks.sharedHead = agent.sharedHead;
	cfg.networks.policy = agent.policy;
	cfg.networks.critic = agent.critic;
	cfg.PPO().useGoalCritic.emplace();
	const int width = RocketForge::EntityObsLayout::Width(1);
	RocketForge::PPOLearner learner(width, NUM_ACTIONS, cfg, torch::kCPU);
	ASSERT_NE(learner.Networks().ValueTrunk(), nullptr);

	for (const char* name : {"policy", "critic_trunk"}) {
		SCOPED_TRACE(name);
		EXPECT_TRUE(learner.FindModel(name)->config.encoder.has_value());
		EXPECT_EQ(learner.FindModel(name)->config.Activation(), RocketForge::ModelActivationType::SWIGLU);
	}

	EXPECT_EQ(learner.Networks().ValueTrunk()->GetParamCount(), 407936);

	for (const char* name : {"critic", "critic2", "goal_critic"}) {
		SCOPED_TRACE(name);
		ASSERT_NE(learner.FindModel(name), nullptr);
		EXPECT_FALSE(learner.FindModel(name)->config.encoder.has_value());
		EXPECT_EQ(learner.FindModel(name)->config.Activation(), RocketForge::ModelActivationType::SWIGLU);
		EXPECT_EQ(learner.FindModel(name)->GetParamCount(), 265473);
	}

	auto states = torch::randn({BATCH_SIZE, width});
	states.select(1, width - 1).fill_(1);
	torch::Tensor goal;
	auto values = learner.InferCriticHeads(states, nullptr, &goal);
	auto features = learner.Networks().ValueFeatures(learner.Networks().SharedFeatures(states));
	auto first = learner.Networks().Critic()->Forward(features);
	auto second = learner.Networks().Critic(1)->Forward(features);
	ASSERT_TRUE(torch::allclose(values, (first + second) / 2));
	ASSERT_TRUE(torch::allclose(goal, learner.GoalHead()->Forward(features).flatten()));
	const auto gradients = torch::autograd::grad(
		{goal.sum()},
		{learner.Networks().Policy().parameters().front(), learner.Networks().ValueTrunk()->parameters().front()},
		{},
		false,
		false,
		true
	);
	EXPECT_FALSE(gradients[0].defined());
	ASSERT_TRUE(gradients[1].defined());
	EXPECT_GT(gradients[1].abs().sum().item<float>(), 0.f);
}

namespace {
	/** The rows of a buffer for the packing tests: random obs, actions and targets, with the policy's own log probs nudged off it. */
	RocketForge::ExperienceBuffer MakeRandomExperience(int64_t rows, torch::Device device) {
		RocketForge::ExperienceBuffer experience(31, device);
		experience.data.states = torch::randn({ rows, OBS_SIZE }, device);
		experience.data.actionMasks = torch::ones({ rows, NUM_ACTIONS }, torch::TensorOptions().dtype(torch::kBool).device(device));
		experience.data.actions = torch::randint(0, NUM_ACTIONS, { rows }, torch::TensorOptions().dtype(torch::kInt64).device(device));
		experience.data.logProbs = torch::full({ rows }, -std::log((float)NUM_ACTIONS), device) + 0.1f * torch::randn({ rows }, device);
		experience.data.advantages = torch::randn({ rows }, device);
		experience.data.targetValues = torch::randn({ rows }, device);
		return experience;
	}

	/** The features-off config: one critic network, no Fisher penalty, SIL or entropy controller. */
	RocketForge::LearnerConfig MakeFeaturesOffConfig(int64_t batchSize, int64_t microBatchSize, int criticNetworks) {
		RocketForge::LearnerConfig config = MakeTinyPPOConfig();
		config.rollout.batchSize = batchSize;
		config.rollout.microBatchSize = microBatchSize;
		config.critic.networkCount = criticNetworks;
		config.policyUpdate.useFisherPenalty.reset();
		config.PPO().useSelfImitation.reset();
		config.policyUpdate.entropyScale = 0.01f;
		return config;
	}
}

TEST(TensorAvgTracker, FiniteSumsLeaveABadBatchOutOfTheMean) {
	RocketForge::TensorAvgTracker tracker;
	EXPECT_FALSE(tracker.ReadMean());

	const auto add = [&](float sum, float samples) { tracker.AddFiniteSum(torch::tensor(sum), torch::tensor(samples)); };
	add(std::numeric_limits<float>::quiet_NaN(), 4);
	EXPECT_FALSE(tracker.ReadMean());

	add(6, 1);
	add(std::numeric_limits<float>::infinity(), 4);
	add(2, 3);
	ASSERT_TRUE(tracker.ReadMean());
	EXPECT_DOUBLE_EQ(*tracker.ReadMean(), 2);
}

TEST(PPOLearner, AFrozenPolicyReportsNoPolicyLosses) {
	RocketForge::LearnerConfig config = MakeFeaturesOffConfig(24, 24, 1);
	RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
	learner.SetLearningRates(0, config.training.critic.learningRate);
	auto experience = MakeTinyExperience(torch::kCPU);

	for (const bool isFirstIteration : {true, false}) {
		SCOPED_TRACE(isFirstIteration);
		RocketForge::Report report;
		learner.Learn(experience, report, isFirstIteration);

		for (const char* metric : {"Policy/Entropy", "Policy/KL Divergence", "Policy/Loss", "Policy/Clip Fraction", "Policy/Gradient Norm"})
			EXPECT_FALSE(report.Has(metric)) << metric;
		EXPECT_EQ(report.Has("Critic/Loss"), !isFirstIteration);
	}
}

TEST(PPOLearner, PaddedLastBatchTrainsLikeItsValidRows) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);

	// 72 rows at a batch of 32 make two batches of 36: padded to 48 at a microbatch of 16, and whole at a microbatch of 6.
	for (int criticNetworks : { 1, 3 }) {
		SCOPED_TRACE(criticNetworks);
		torch::manual_seed(4);
		RocketForge::ExperienceBuffer source = MakeRandomExperience(72, device);

		std::vector<torch::Tensor> policies, critics;
		for (int64_t microBatchSize : { 16, 6 }) {
			torch::manual_seed(8);
			auto learnerConfig = MakeFeaturesOffConfig(32, microBatchSize, criticNetworks);
			RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, learnerConfig, device);
			RocketForge::ExperienceBuffer experience = source;
			RocketForge::Report report;
			learner.Learn(experience, report, false);
			policies.push_back(learner.Networks().Policy().CopyParams().cpu());
			std::vector<torch::Tensor> criticParams;
			for (RocketForge::Model* critic : learner.Networks().Critics())
				criticParams.push_back(critic->CopyParams().cpu());
			critics.push_back(torch::cat(criticParams));
		}

		EXPECT_TRUE(torch::allclose(policies[0], policies[1], 1e-5, 1e-6)) << (policies[0] - policies[1]).abs().max().item<float>();
		EXPECT_TRUE(torch::allclose(critics[0], critics[1], 1e-5, 1e-6)) << (critics[0] - critics[1]).abs().max().item<float>();
	}
}

TEST(PPOLearner, MicroBatchSizeDoesNotChangeWhatEachExtraTrains) {
	ROCKETFORGE_REQUIRE_CUDA();
	using RocketForge::ExperienceTensors;
	using Weights = std::map<std::string, torch::Tensor>;
	const torch::Device device(torch::kCUDA);
	constexpr int64_t ROWS = 72, OPTIMIZER_BATCH = 36;
	constexpr float LEARNING_RATE = 0.1f;

	struct Extra {
		const char* name;

		/** A network the extra's loss trains. */
		const char* trains;

		std::function<void(RocketForge::LearnerConfig&)> enable;
		std::function<void(ExperienceTensors&)> addRows;
	};

	const Extra extras[] = {
		{"Fisher penalty",
		 "policy",
		 [](auto& config) {
			 // Strong enough to show in the weights.
			 config.policyUpdate.useFisherPenalty = RocketForge::FisherPenaltyConfig{
				 .coefficient = 0.1f,
				 .rowsPerBatch = 24,
				 .control = RocketForge::FisherControlMode::Fixed
			 };
		 },
		 [](ExperienceTensors&) {}},
		{"self-imitation",
		 "policy",
		 [](auto& config) { config.PPO().useSelfImitation.emplace(); },
		 [](ExperienceTensors& rows) { rows.silWeights = torch::rand({ROWS}, rows.advantages.options()); }},
		{"goal critic",
		 RocketForge::GOAL_CRITIC_MODEL_NAME,
		 [](auto& config) { config.PPO().useGoalCritic.emplace().learningRate = LEARNING_RATE; },
		 [](ExperienceTensors& rows) { rows.goalTargets = torch::linspace(-1, 1, ROWS, rows.advantages.options()); }},
		{"HL-Gauss critic",
		 RocketForge::HISTOGRAM_MODEL_NAME,
		 [](auto& config) {
			 config.critic.useHlGauss.emplace();
			 config.critic.useHlGauss->warmPasses = 0;
		 },
		 [](ExperienceTensors&) {}},
	};

	const auto weightsAfter = [&](int updates, const Extra* extra, int64_t microBatchSize) {
		torch::manual_seed(4);
		RocketForge::ExperienceBuffer experience = MakeRandomExperience(ROWS, device);
		const int criticNetworks = 1;
		RocketForge::LearnerConfig config = MakeFeaturesOffConfig(OPTIMIZER_BATCH, microBatchSize, criticNetworks);

		// Adam's steps ignore a gradient's scale, so a loss weighted wrongly would still give the same weights.
		// An epsilon far above every gradient makes the steps proportional to it.
		config.training.optimizer.adamEpsilon = 1;
		config.training.wienerPolicyForPPO = false;
		config.training.policy.learningRate = LEARNING_RATE;
		config.training.critic.learningRate = LEARNING_RATE;

		const float noClipping = 1e6f;
		config.training.policy.gradClipNorm = noClipping;
		config.training.critic.gradClipNorm = noClipping;
		config.training.sharedHead.gradClipNorm = noClipping;

		if (extra) {
			extra->enable(config);
			extra->addRows(experience.data);
		}

		torch::manual_seed(8);
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, device);
		RocketForge::Report report;
		const bool isFirstIteration = false;
		for (int update = 0; update < updates; ++update)
			learner.Learn(experience, report, isFirstIteration);

		Weights weights;
		for (const RocketForge::Model* model : learner.Models())
			weights[model->modelName] = model->CopyParams();
		return weights;
	};

	const Extra* const noExtra = nullptr;
	const int untrained = 0, trained = 1;
	const Weights plain = weightsAfter(trained, noExtra, OPTIMIZER_BATCH);

	for (const Extra& extra : extras) {
		SCOPED_TRACE(extra.name);
		const Weights whole = weightsAfter(trained, &extra, OPTIMIZER_BATCH);

		// An extra with its own network must move it; any other must change what the plain update does to the network they share.
		const Weights without = plain.contains(extra.trains) ? plain : weightsAfter(untrained, &extra, OPTIMIZER_BATCH);
		EXPECT_FALSE(torch::allclose(whole.at(extra.trains), without.at(extra.trains), 1e-3, 1e-4)) << "the extra trained nothing";

		// Twelve splits a batch evenly; eight leaves its last chunk half empty.
		for (const int64_t microBatchSize : {12, 8}) {
			for (const auto& [model, weights] : weightsAfter(trained, &extra, microBatchSize)) {
				const torch::Tensor& expected = whole.at(model);
				EXPECT_TRUE(torch::allclose(weights, expected, 1e-5, 1e-5))
					<< model << " at " << microBatchSize << " rows: " << (weights - expected).abs().max().item<float>();
			}
		}
	}
}

TEST(PPOLearner, InvalidRowsInTheBufferChangeNothing) {
	torch::manual_seed(4);
	RocketForge::ExperienceBuffer valid = MakeRandomExperience(64, torch::kCPU);

	// The same 64 rows with a row of garbage after every second one, marked as not training.
	RocketForge::ExperienceBuffer mixed = MakeRandomExperience(96, torch::kCPU);
	const torch::Tensor isValid = torch::arange(96) % 3 != 2;
	const torch::Tensor validPositions = isValid.nonzero().flatten();
	for (auto field :
		 {&RocketForge::ExperienceTensors::states,
		  &RocketForge::ExperienceTensors::actionMasks,
		  &RocketForge::ExperienceTensors::actions,
		  &RocketForge::ExperienceTensors::logProbs,
		  &RocketForge::ExperienceTensors::advantages,
		  &RocketForge::ExperienceTensors::targetValues})
		mixed.data.*field = (mixed.data.*field).index_copy(0, validPositions, valid.data.*field);
	mixed.data.valid = isValid.to(torch::kFloat32);

	std::vector<torch::Tensor> policies, critics;
	std::vector<RocketForge::Report> reports;
	for (RocketForge::ExperienceBuffer* experience : {&valid, &mixed}) {
		torch::manual_seed(8);
		auto learnerConfig = MakeFeaturesOffConfig(24, 24, 1);
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, learnerConfig, torch::kCPU);
		RocketForge::Report report;
		learner.Learn(*experience, report, false);
		policies.push_back(learner.Networks().Policy().CopyParams());
		critics.push_back(learner.Networks().Critic()->CopyParams());
		reports.push_back(report);
	}

	EXPECT_TRUE(torch::equal(policies[0], policies[1]));
	EXPECT_TRUE(torch::equal(critics[0], critics[1]));
	for (const char* metric : {"Policy/Entropy", "Policy/KL Divergence", "Policy/Loss", "Critic/Loss", "Policy/Clip Fraction"})
		EXPECT_EQ(reports[0][metric], reports[1][metric]) << metric;
}

namespace {
	/** The self-imitation weights of a second update, which depend on how many optimizer steps the first one took. */
	torch::Tensor SelfImitationWeightsAfterOneUpdate(int64_t microBatchSize, std::optional<int64_t> stageMicroBatchSize) {
		constexpr int64_t ROWS = 20'000;
		auto config = MakeTinyPPOConfig();
		config.rollout.batchSize = ROWS;
		config.rollout.microBatchSize = microBatchSize;
		config.rollout.stageMicroBatchSize = stageMicroBatchSize;
		config.PPO().useSelfImitation->returnWarmupUpdates = 0;
		config.PPO().useSelfImitation->returnLearningRate = 0.1f;

		torch::manual_seed(7);
		RocketForge::PPOLearner learner(OBS_SIZE, NUM_ACTIONS, config, torch::kCPU);
		RocketForge::ExperienceTensors batch;
		batch.states = torch::randn({ROWS, OBS_SIZE});
		const torch::Tensor targets = batch.states.sum(1);
		const torch::Tensor zeros = torch::zeros({ROWS});

		RocketForge::Report report;
		for (int update = 0; update < 2; update++)
			learner.PrepareSelfImitation(batch, targets, zeros, zeros, torch::zeros({ROWS}, torch::kInt8), {}, report);

		return batch.silWeights;
	}
}

TEST(SelfImitation, AMachineMicroBatchDoesNotChangeItsOptimizerSteps) {
	const torch::Tensor stage = SelfImitationWeightsAfterOneUpdate(10'000, std::nullopt);
	const torch::Tensor machine = SelfImitationWeightsAfterOneUpdate(20'000, 10'000);
	const torch::Tensor largerStageRows = SelfImitationWeightsAfterOneUpdate(20'000, std::nullopt);

	EXPECT_TRUE(torch::allclose(machine, stage));
	EXPECT_FALSE(torch::allclose(largerStageRows, stage));
}
