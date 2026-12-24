#include <gtest/gtest.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include "CustomOptimizer/PlainAdam.h"
#include "TestSupport.h"

#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/Algorithms/PPG/PPGLearner.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeInference/Networks/Model.h>
#include <torch/cuda.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

namespace {
	RocketForge::LearnerConfig MakeTinyPPOConfig() {
		RocketForge::LearnerConfig config = {};
		config.rollout.timestepsPerIteration = 8;
		config.rollout.batchSize = 8;
		config.rollout.microBatchSize = 4;
		config.PPO().epochs = 1;
		config.training.policy.learningRate = 1e-3f;
		config.training.critic.learningRate = 1e-3f;
		config.policyUpdate.entropyScale = 0.0f;
		config.networks.inference.minActionProbability = 0.0f;

		config.networks.sharedHead.layerSizes = { 8 };
		config.networks.sharedHead.addOutputLayer = false;

		config.networks.policy.layerSizes = { 8 };
		config.networks.critic.layerSizes = { 8 };
		return config;
	}

	RocketForge::LearnerConfig WithTinyPPG(RocketForge::LearnerConfig config) {
		config.networks.sharedHead = {};
		RocketForge::PPGConfig& ppg = config.UsePPG();
		ppg.policyEpochs = 1;
		ppg.criticEpochs = 1;
		ppg.auxiliary.phaseInterval = 1;
		ppg.auxiliary.epochs = 1;
		ppg.auxiliary.batchSize = 4;
		return config;
	}

	/** Random rows of a 4-input, 3-action batch in which every action is legal. */
	RocketForge::ExperienceBuffer PhaseRows(int rows, torch::Device device = torch::kCPU) {
		RocketForge::ExperienceBuffer experience(73, device);
		auto& data = experience.data;

		data.states = torch::randn({rows, 4}, device);
		data.actionMasks = torch::ones({rows, 3}, torch::TensorOptions().dtype(torch::kBool).device(device));
		data.actions = torch::zeros({rows}, torch::TensorOptions().dtype(torch::kInt64).device(device));
		data.logProbs = torch::full({rows}, -std::log(3.f), device);
		data.advantages = torch::randn({rows}, device);
		data.targetValues = torch::randn({rows}, device);

		return experience;
	}
}

TEST(PPG, StagePreflightChecksAuxiliaryNumericsAndExplicitDevice) {
	auto config = WithTinyPPG(MakeTinyPPOConfig());
	auto& auxiliary = config.PPG().auxiliary;

	EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config), nullptr);

	for (auto field :
		 {&RocketForge::PPGAuxiliaryConfig::valueLossScale,
		  &RocketForge::PPGAuxiliaryConfig::policyCloneLossScale,
		  &RocketForge::PPGAuxiliaryConfig::trueCriticLossScale,
		  &RocketForge::PPGAuxiliaryConfig::gradClip,
		  &RocketForge::PPGAuxiliaryConfig::policyLR,
		  &RocketForge::PPGAuxiliaryConfig::criticLR}) {
		const float original = auxiliary.*field;

		for (float invalid : {-1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
			auxiliary.*field = invalid;
			EXPECT_NE(RocketForge::StageAlgorithmValidationError(config), nullptr);
		}

		auxiliary.*field = original;
	}

	config.compute.trainingPrecision = RocketForge::TrainingPrecision::BF16;
	config.compute.deviceType = RocketForge::LearnerDeviceType::AUTO;
	EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config), nullptr);
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	EXPECT_STREQ(RocketForge::StageAlgorithmValidationError(config), "BF16 training requires CUDA");
	config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
	EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config), nullptr);
	config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP32;
	EXPECT_EQ(RocketForge::StageAlgorithmValidationError(config), nullptr);
}

TEST(PPG, OutputOnlyModelHeadIsValid) {
	RocketForge::PartialModelConfig partial = {};
	partial.addOutputLayer = true;

	RocketForge::ModelConfig config(partial);
	config.addLayerNorm = false;
	config.numInputs = 4;
	config.numOutputs = 1;

	RocketForge::Model model(RocketForge::AUX_CRITIC_MODEL_NAME, config, torch::kCPU);
	torch::Tensor input = torch::randn({ 2, 4 });
	torch::Tensor output = model.Forward(input);
	torch::Tensor features = model.ForwardTrunk(input);

	ASSERT_EQ(output.size(0), 2);
	ASSERT_EQ(output.size(1), 1);
	ASSERT_EQ(features.size(0), 2);
	ASSERT_EQ(features.size(1), 4);
	ASSERT_EQ(model.TrunkWidth(), 4);
}

TEST(PPG, RejectsWienerAdamOnEitherNetwork) {
	for (bool policy : {true, false}) {
		SCOPED_TRACE(policy ? "policy" : "critic");
		auto config = WithTinyPPG(MakeTinyPPOConfig());
		auto& group = policy ? config.training.policy : config.training.critic;
		group.optimizer = RocketForge::ModelOptimType::WIENER_ADAM;
		EXPECT_THROW(RocketForge::PPGLearner(4, 3, config, torch::kCPU), c10::Error);
	}
}

TEST(PPG, RejectsExplicitTwinCritics) {
	auto config = WithTinyPPG(MakeTinyPPOConfig());
	config.critic.networkCount = 2;
	EXPECT_THROW(RocketForge::PPGLearner(4, 3, config, torch::kCPU), c10::Error);
}

TEST(PPG, RefusesExplicitCriticNetworks) {
	auto config = WithTinyPPG(MakeTinyPPOConfig());
	config.critic.networkCount = 2;
	try {
		RocketForge::PPGLearner learner(4, 3, config, torch::kCPU);
		FAIL() << "PPG built two critic networks";
	} catch (const c10::Error& error) {
		EXPECT_NE(std::string(error.what()).find("Critic Networks"), std::string::npos) << error.what();
	}
}

TEST(PPG, DefaultStageBuildsWithOneCriticAndFisher) {
	RocketForge::LearnerConfig config = {};
	config.networks.policy.layerSizes = { 8 };
	config.networks.critic.layerSizes = { 8 };
	config = WithTinyPPG(config);
	ASSERT_TRUE(config.policyUpdate.useFisherPenalty.has_value());
	RocketForge::PPGLearner learner(4, 3, config, torch::kCPU);
	EXPECT_EQ(learner.Networks().Critic(1), nullptr);
}

TEST(PPG, RejectsCispoPositive) {
	auto config = MakeTinyPPOConfig();
	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::CispoPositive;
	auto ppgConfig = WithTinyPPG(config);
	EXPECT_THROW(RocketForge::PPGLearner(4, 3, ppgConfig, torch::kCPU), c10::Error);
}

TEST(PPG, UsesFullPolicyAndCriticNetworksWithoutSharedHeads) {
	auto learnerConfig = WithTinyPPG(MakeTinyPPOConfig());
	RocketForge::PPGLearner learner(4, 3, learnerConfig, torch::kCPU);
	RocketForge::NetworkSet policyModels = learner.ClonePolicy();

	EXPECT_EQ(learner.Config().policyUpdate.policyObjective.mode, RocketForge::PolicyObjective::ClippedPPO);
	EXPECT_EQ(
		RocketForge::ResolveGroupOptimizer(learner.Config(), RocketForge::TrainableGroup::Kind::POLICY),
		RocketForge::ModelOptimType::ADAM
	);
	EXPECT_EQ(RocketForge::ResolveCriticNetworkCount(learner.Config()), 1);
	EXPECT_EQ(learner.GoalHead(), nullptr);
	EXPECT_EQ(learner.Networks().Critic(1), nullptr);
	EXPECT_EQ(learner.Networks().SharedHead(), nullptr);
	EXPECT_EQ(learner.Networks().ValueTrunk(), nullptr);
	EXPECT_EQ(policyModels.Models().size(), 1u);
	EXPECT_EQ(policyModels.Critic(), nullptr);
	EXPECT_EQ(policyModels.Find(RocketForge::AUX_CRITIC_MODEL_NAME), nullptr);
	ASSERT_EQ(learner.Networks().Policy().config.numInputs, 4);
	ASSERT_EQ(learner.Networks().Critic()->config.numInputs, 4);
	ASSERT_EQ(learner.AuxCritic().config.numInputs, 8);
	ASSERT_TRUE(learner.Training().GroupFor(learner.Networks().Policy()).HasOptimizer());
	ASSERT_TRUE(learner.Training().GroupFor(*learner.Networks().Critic()).HasOptimizer());
	ASSERT_TRUE(learner.Training().GroupFor(learner.AuxCritic()).HasOptimizer());
}

TEST(PPG, CheckpointPersistsTrainingOptimizersOutsideModels) {
	const std::filesystem::path folder = RocketForgeTests::TestTempDir();

	auto learnerConfig = WithTinyPPG(MakeTinyPPOConfig());
	RocketForge::PPGLearner learner(4, 3, learnerConfig, torch::kCPU);
	learner.SaveTo(folder);

	ASSERT_TRUE(std::filesystem::file_size(folder / "POLICY_OPTIM.lt") > 0);
	ASSERT_TRUE(std::filesystem::file_size(folder / "CRITIC_OPTIM.lt") > 0);
	ASSERT_TRUE(std::filesystem::file_size(folder / "AUX_CRITIC_OPTIM.lt") > 0);
	ASSERT_TRUE(std::filesystem::file_size(folder / "AUX_CRITIC.lt") > 0);
	auto resumedConfig = WithTinyPPG(MakeTinyPPOConfig());
	RocketForge::PPGLearner resumed(4, 3, resumedConfig, torch::kCPU);
	resumed.LoadFrom(folder);
	EXPECT_TRUE(torch::equal(learner.AuxCritic().CopyParams(), resumed.AuxCritic().CopyParams()));
	EXPECT_TRUE(resumed.Training().GroupFor(resumed.AuxCritic()).Load(folder, torch::kCPU));

	std::filesystem::remove_all(folder);
}

/** Runs one PPG update, with or without the policy's output layer, and checks that both phases report finite results. */
static void CheckPolicyAndAuxiliaryPhases(bool outputLayer) {
	const int64_t batchSize = 8;
	const int64_t obsSize = 4;
	const int64_t numActions = 3;

	auto config = MakeTinyPPOConfig();
	config.networks.policy.addOutputLayer = outputLayer;
	if (!outputLayer)
		config.networks.policy.layerSizes = {5, static_cast<int>(numActions)};
	config.policyUpdate.maskEntropy = true;
	config.policyUpdate.entropyScale = .02f;
	auto learnerConfig = WithTinyPPG(config);
	RocketForge::PPGLearner learner((int)obsSize, (int)numActions, learnerConfig, torch::kCPU);

	ASSERT_EQ(learner.AuxCritic().config.numInputs, config.networks.policy.layerSizes.back());

	RocketForge::ExperienceBuffer experience(123, torch::kCPU);
	experience.data.states = torch::randn({ batchSize, obsSize });
	experience.data.actionMasks = torch::ones({ batchSize, numActions }, torch::kBool);
	experience.data.actions = torch::randint(0, numActions, { batchSize }, torch::kInt64);
	experience.data.logProbs = torch::full({ batchSize }, -std::log((float)numActions));
	experience.data.advantages = torch::randn({ batchSize });
	experience.data.targetValues = torch::randn({ batchSize });

	// A forced action in an otherwise ordinary batch must contribute zero entropy and a finite gradient.
	experience.data.actionMasks[0].fill_(false);
	experience.data.actionMasks[0][0].fill_(true);
	experience.data.actions[0].zero_();
	experience.data.logProbs[0].zero_();

	RocketForge::Report report = {};
	learner.Learn(experience, report, false);

	ASSERT_TRUE(learner.Networks().Policy().CopyParams().isfinite().all().item<bool>());

	ASSERT_TRUE(report.Has("PPG/Aux Phase Ran"));
	ASSERT_EQ(report["PPG/Aux Phase Ran"], 1.0);
	ASSERT_TRUE(report.Has("PPG/Aux Total Loss"));
	ASSERT_TRUE(std::isfinite(report["PPG/Aux Total Loss"]));

	ASSERT_TRUE(report.Has("Policy/Entropy"));
	ASSERT_TRUE(std::isfinite(report["Policy/Entropy"]));
	ASSERT_TRUE(report.Has("Debug/Policy Loss Abs"));
	ASSERT_TRUE(std::isfinite(report["Debug/Policy Loss Abs"]));

	ASSERT_TRUE(report.Has("Debug/Policy Entropy Bonus"));
	ASSERT_TRUE(std::isfinite(report["Debug/Policy Entropy Bonus"]));
	ASSERT_TRUE(report.Has("Policy/Entropy Bonus Ratio"));
	ASSERT_TRUE(std::isfinite(report["Policy/Entropy Bonus Ratio"]));
}

TEST(PPG, LearnRunsPolicyAndAuxiliaryPhases) {
	const bool outputLayer = true;
	CheckPolicyAndAuxiliaryPhases(outputLayer);
}

TEST(PPG, TheAuxiliaryCriticFollowsTheCriticsCustomOptimizer) {
	RocketForge::LearnerConfig config = WithTinyPPG(MakeTinyPPOConfig());
	config.training.critic.customOptimizer = RocketForge::CustomOptimizerConfig{ForgeTests::PlainAdam::NAME};
	RocketForge::PPGLearner learner(4, 3, config, torch::kCPU);
	const torch::Tensor critic = learner.Networks().Critic()->CopyParams().clone();
	const torch::Tensor auxiliary = learner.AuxCritic().CopyParams().clone();

	constexpr int ROWS = 8, UPDATES = 2;
	constexpr bool FIRST_ITERATION = false;
	RocketForge::Report report;

	for (int update = 0; update < UPDATES; ++update) {
		RocketForge::ExperienceBuffer experience = PhaseRows(ROWS);
		learner.Learn(experience, report, FIRST_ITERATION);
	}

	EXPECT_FALSE(learner.Networks().Critic()->CopyParams().equal(critic));
	EXPECT_FALSE(learner.AuxCritic().CopyParams().equal(auxiliary));

	for (const std::string& network : {learner.Networks().Critic()->modelName, learner.AuxCritic().modelName})
		EXPECT_GT(report[ForgeTests::PlainAdam::STEPS_METRIC + network], 0) << network;
}

TEST(PPG, AuxiliaryCriticUsesCompleteFeaturesWhenPolicyHasNoOutputProjection) {
	const bool outputLayer = false;
	CheckPolicyAndAuxiliaryPhases(outputLayer);
}

TEST(PPG, DefaultAuxBatchUsesPPOBatchSize) {
	const int64_t batchSize = 8;
	const int64_t obsSize = 4;
	const int64_t numActions = 3;

	RocketForge::LearnerConfig config = WithTinyPPG(MakeTinyPPOConfig());
	config.PPG().auxiliary.batchSize = 0;
	RocketForge::PPGLearner learner((int)obsSize, (int)numActions, config, torch::kCPU);

	RocketForge::ExperienceBuffer experience(123, torch::kCPU);
	experience.data.states = torch::randn({ batchSize, obsSize });
	experience.data.actionMasks = torch::ones({ batchSize, numActions }, torch::kBool);
	experience.data.actions = torch::randint(0, numActions, { batchSize }, torch::kInt64);
	experience.data.logProbs = torch::full({ batchSize }, -std::log((float)numActions));
	experience.data.advantages = torch::randn({ batchSize });
	experience.data.targetValues = torch::randn({ batchSize });

	RocketForge::Report report = {};
	learner.Learn(experience, report, false);

	ASSERT_TRUE(report.Has("PPG/Aux Batch Size"));
	ASSERT_EQ(report["PPG/Aux Batch Size"], (double)config.rollout.batchSize);
	ASSERT_TRUE(report.Has("PPG/Aux Optim Steps"));
	ASSERT_EQ(report["PPG/Aux Optim Steps"], 1.0);
}

// Transfer learning swaps every model's optimizer for its own; ending it must re-attach PPG's aux critic too.
TEST(PPG, EndingTransferReattachesEveryOptimizer) {
	auto learnerConfig = WithTinyPPG(MakeTinyPPOConfig());
	RocketForge::PPGLearner learner(4, 3, learnerConfig, torch::kCPU);
	learner.BeginTransfer(1e-3f);
	ASSERT_NO_THROW(learner.EndTransfer());
	EXPECT_TRUE(learner.Training().GroupFor(learner.AuxCritic()).HasOptimizer());
}

TEST(PPG, PaddedLastBatchTrainsLikeItsValidRows) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	const int64_t rows = 72, obsSize = 4, numActions = 3;

	torch::manual_seed(4);
	RocketForge::ExperienceBuffer source(31, device);
	source.data.states = torch::randn({ rows, obsSize }, device);
	source.data.actionMasks = torch::ones({ rows, numActions }, torch::TensorOptions().dtype(torch::kBool).device(device));
	source.data.actions = torch::randint(0, numActions, { rows }, torch::TensorOptions().dtype(torch::kInt64).device(device));
	source.data.logProbs = torch::full({ rows }, -std::log((float)numActions), device) + 0.1f * torch::randn({ rows }, device);
	source.data.advantages = torch::randn({ rows }, device);
	source.data.targetValues = torch::randn({ rows }, device);

	// 72 rows at a batch of 32 make two batches of 36: padded to 48 at a microbatch of 16, and whole at a microbatch of 6.
	std::vector<torch::Tensor> policies, critics;
	for (int64_t microBatchSize : { 16, 6 }) {
		auto config = MakeTinyPPOConfig();
		config.rollout.batchSize = 32;
		config.rollout.microBatchSize = microBatchSize;
		config.policyUpdate.entropyScale = .01f;
		config = WithTinyPPG(config);
		config.PPG().auxiliary.epochs = 0;

		torch::manual_seed(8);
		RocketForge::PPGLearner learner((int)obsSize, (int)numActions, config, device);
		RocketForge::ExperienceBuffer experience = source;
		RocketForge::Report report;
		learner.Learn(experience, report, false);
		policies.push_back(learner.Networks().Policy().CopyParams().cpu());
		critics.push_back(learner.Networks().Critic()->CopyParams().cpu());
	}

	EXPECT_TRUE(torch::allclose(policies[0], policies[1], 1e-5, 1e-6)) << (policies[0] - policies[1]).abs().max().item<float>();
	EXPECT_TRUE(torch::allclose(critics[0], critics[1], 1e-5, 1e-6)) << (critics[0] - critics[1]).abs().max().item<float>();
}

TEST(PPG, RejectsAnExplicitSharedHead) {
	auto config = WithTinyPPG(MakeTinyPPOConfig());
	config.networks.sharedHead.layerSizes = {8};

	try {
		RocketForge::PPGLearner learner(4, 3, config, torch::kCPU);
		FAIL() << "PPG accepted a shared head";
	} catch (const c10::Error& error) {
		EXPECT_NE(std::string(error.what()).find("shared head"), std::string::npos);
	}
}

TEST(PPG, ConstantAdvantagesOnlyMoveTheActorWhenNormalizationIsOff) {
	for (bool normalize : {false, true}) {
		torch::manual_seed(92);
		auto config = WithTinyPPG(MakeTinyPPOConfig());
		config.PPG().auxiliary.epochs = 0;
		config.policyUpdate.useFisherPenalty.reset();
		config.policyUpdate.normalizeAdvantages = normalize;

		RocketForge::PPGLearner learner(4, 3, config, torch::kCPU);
		auto experience = PhaseRows(8);
		experience.data.advantages.fill_(1);

		const auto before = learner.Networks().Policy().CopyParams();
		RocketForge::Report report;
		learner.Learn(experience, report, false);

		EXPECT_EQ(torch::equal(before, learner.Networks().Policy().CopyParams()), normalize);
	}
}

TEST(PPG, UsesUnclampedImportanceRatiosAndTheConfiguredPolicyClipNorm) {
	auto config = WithTinyPPG(MakeTinyPPOConfig());
	config.PPG().auxiliary.epochs = 0;
	config.policyUpdate.useFisherPenalty.reset();
	config.policyUpdate.normalizeAdvantages = false;
	config.training.policy.gradClipNorm = .037f;

	RocketForge::PPGLearner learner(4, 3, config, torch::kCPU);
	auto experience = PhaseRows(8);
	auto& data = experience.data;

	data.logProbs = learner.Networks().PolicyProbs(data.states, data.actionMasks).detach().select(1, 0).log() - 25;
	data.advantages.fill_(-1);

	RocketForge::Report report;
	learner.Learn(experience, report, false);
	EXPECT_NEAR(report["PPG/Policy Mean KL Divergence"] / std::exp(25.), 1., 1e-4);

	const double norm = report["Policy/Gradient Norm"];
	ASSERT_GT(norm, 1);
	EXPECT_NEAR(norm * report["Debug/Policy Gradient Applied Scale"], .037, 1e-6);
}

TEST(PPG, FisherUsesTheConfiguredPolicyPhaseController) {
	torch::manual_seed(10);
	auto data = PhaseRows(8);
	std::vector<torch::Tensor> policies;
	using Mode = RocketForge::FisherControlMode;

	for (std::optional<Mode> mode : {std::optional<Mode>{}, std::optional{Mode::Fixed}, std::optional{Mode::Adaptive}}) {
		auto config = WithTinyPPG(MakeTinyPPOConfig());
		config.PPG().auxiliary.epochs = 0;

		if (mode)
			config.policyUpdate.useFisherPenalty->control = *mode;
		else
			config.policyUpdate.useFisherPenalty.reset();

		torch::manual_seed(32);
		RocketForge::PPGLearner learner(4, 3, config, torch::kCPU);
		auto experience = data;

		// A zero policy advantage isolates the Fisher gradient.
		experience.data.advantages.zero_();
		RocketForge::Report report;
		learner.Learn(experience, report, false);
		EXPECT_EQ(report.Has("Optimizer/Fisher Penalty"), mode.has_value());
		EXPECT_EQ(report.Has("Debug/Fisher Next Coefficient"), mode == Mode::Adaptive);
		EXPECT_EQ(bool(learner.fisherController), mode == Mode::Adaptive);
		policies.push_back(learner.Networks().Policy().CopyParams());
	}

	EXPECT_FALSE(torch::equal(policies[0], policies[1]));
	EXPECT_TRUE(torch::equal(policies[1], policies[2]));
}

TEST(PPG, ResumingAnUnevenAuxiliaryCyclePreservesTheNextUpdate) {
	torch::manual_seed(26);
	auto config = WithTinyPPG(MakeTinyPPOConfig());

	auto& aux = config.PPG().auxiliary;
	aux.phaseInterval = 2;
	aux.batchSize = 32;
	aux.policyLR = .006f;
	aux.criticLR = .007f;
	config.policyUpdate.useFisherPenalty.reset();

	RocketForge::PPGLearner original(4, 3, config, torch::kCPU, 12);
	auto first = PhaseRows(10);
	first.data.valid = torch::tensor({1, 0, 1, 1, 1, 1, 1, 1, 1, 1});
	RocketForge::Report firstReport;
	original.Learn(first, firstReport, false);

	ASSERT_EQ(firstReport["PPG/Aux Buffer Timesteps"], 9);
	ASSERT_EQ(firstReport["PPG/Aux Phase Ran"], 0);

	const auto folder = RocketForgeTests::TestTempDir("ppg-mid-cycle");
	original.SaveTo(folder);
	ASSERT_TRUE(std::filesystem::is_regular_file(folder / "PPG_AUX_BUFFER.lt"));

	RocketForge::NetworkSet actor(config.networks, {4, 3}, torch::kCPU);
	actor.Load(folder, false);
	ASSERT_EQ(actor.Models().size(), 1u);
	EXPECT_TRUE(torch::equal(actor.Policy().CopyParams(), original.Networks().Policy().CopyParams()));

	first.data.states.fill_(1000);

	// The saved nine-row phase survives a smaller collector on resume.
	RocketForge::PPGLearner resumed(4, 3, config, torch::kCPU, 6);
	resumed.LoadFrom(folder);
	auto second = PhaseRows(6);

	for (auto* learner : {&original, &resumed}) {
		auto experience = second;
		torch::manual_seed(71);
		RocketForge::Report report;
		learner->Learn(experience, report, false);

		EXPECT_EQ(report["PPG/Aux Phase Ran"], 1);
		EXPECT_EQ(report["PPG/Aux Buffer Timesteps"], 15);
		EXPECT_EQ(report["PPG/Aux Optim Steps"], 1);

		EXPECT_NEAR(report["PPG/Aux Policy Clone KL"], 0., 1e-6);
		EXPECT_FLOAT_EQ(learner->Training().PolicyGroup().LearningRate(), config.training.policy.learningRate.Get());
		EXPECT_FLOAT_EQ(learner->Training().CriticGroup().LearningRate(), config.training.critic.learningRate.Get());
		EXPECT_FLOAT_EQ(learner->Training().GroupFor(learner->AuxCritic()).LearningRate(), config.training.policy.learningRate.Get());
	}

	for (auto* model : original.Models())
		EXPECT_TRUE(torch::equal(model->CopyParams(), resumed.FindModel(model->modelName)->CopyParams())) << model->modelName;

	RocketForge::PPGLearner bootstrap(4, 3, config, torch::kCPU, 12);
	bootstrap.LoadFrom(folder, true);

	RocketForge::Report bootstrapReport;
	bootstrap.Learn(second, bootstrapReport, false);
	EXPECT_EQ(bootstrapReport["PPG/Aux Phase Ran"], 0);
	EXPECT_EQ(bootstrapReport["PPG/Aux Buffer Timesteps"], 6);

	bootstrap.BeginTransfer(.001f);
	bootstrap.EndTransfer();
	RocketForge::Report afterTransfer;
	bootstrap.Learn(second, afterTransfer, false);
	EXPECT_EQ(afterTransfer["PPG/Aux Phase Ran"], 0);

	resumed.SaveTo(folder);
	EXPECT_FALSE(std::filesystem::exists(folder / "PPG_AUX_BUFFER.lt"));
}

TEST(PPG, ResumeRejectsAChangedIntervalOrCorruptCycleAndStartsAFreshCycleWithoutOne) {
	torch::manual_seed(27);
	auto config = WithTinyPPG(MakeTinyPPOConfig());
	config.PPG().auxiliary.phaseInterval = 3;
	config.policyUpdate.useFisherPenalty.reset();
	RocketForge::PPGLearner original(4, 3, config, torch::kCPU, 12);

	auto first = PhaseRows(10);
	RocketForge::Report firstReport;
	original.Learn(first, firstReport, false);
	ASSERT_EQ(firstReport["PPG/Aux Phase Ran"], 0);

	const auto folder = RocketForgeTests::TestTempDir("ppg-resume-paths");
	original.SaveTo(folder);
	const auto cycleFile = folder / "PPG_AUX_BUFFER.lt";
	ASSERT_TRUE(std::filesystem::is_regular_file(cycleFile));

	auto changed = config;
	changed.PPG().auxiliary.phaseInterval = 2;
	RocketForge::PPGLearner differentInterval(4, 3, changed, torch::kCPU, 12);

	try {
		differentInterval.LoadFrom(folder);
		ADD_FAILURE() << "A cycle saved under another phase interval was resumed";
	} catch (const c10::Error& error) {
		EXPECT_NE(
			std::string(error.what_without_backtrace()).find("saved with Aux Phase Interval 3 under Aux Phase Interval 2"),
			std::string::npos
		) << error.what_without_backtrace();
	}

	std::ofstream(cycleFile, std::ios::binary | std::ios::trunc) << "not an archive";
	RocketForge::PPGLearner corrupt(4, 3, config, torch::kCPU, 12);
	EXPECT_ANY_THROW(corrupt.LoadFrom(folder));

	// A checkpoint without the cycle file, such as one saved at a cycle boundary, resumes with an empty cycle.
	std::filesystem::remove(cycleFile);
	RocketForge::PPGLearner withoutCycle(4, 3, config, torch::kCPU, 12);
	withoutCycle.LoadFrom(folder);
	auto second = PhaseRows(6);
	RocketForge::Report report;
	withoutCycle.Learn(second, report, false);
	EXPECT_EQ(report["PPG/Aux Phase Ran"], 0);
	EXPECT_EQ(report["PPG/Aux Buffer Timesteps"], 6);
}

TEST(PPG, BFloat16PolicyMatchesPPOAndTheCriticMatchesFloat32PPG) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);

	auto config = MakeTinyPPOConfig();
	config.networks.sharedHead = {};
	config.critic.networkCount = 1;

	config.training.policy.optimizer = RocketForge::ModelOptimType::ADAM;
	config.critic.useHlGauss.reset();
	config.PPO().useReachability.reset();
	config.PPO().useSelfImitation.reset();
	config.PPO().useEntropyController.reset();
	config.PPO().useGoalCritic.reset();
	config.policyUpdate.useFisherPenalty.reset();
	config.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;

	auto source = PhaseRows(8, device);
	std::vector<torch::Tensor> policies, critics;

	for (int mode = 0; mode < 3; ++mode) {
		auto settings = config;
		settings.compute.trainingPrecision = mode == 2 ? RocketForge::TrainingPrecision::FP32 : RocketForge::TrainingPrecision::BF16;
		torch::manual_seed(68);
		std::unique_ptr<RocketForge::PPOLearner> learner;

		if (mode == 0) {
			learner = std::make_unique<RocketForge::PPOLearner>(4, 3, settings, device);
		} else {
			settings = WithTinyPPG(settings);
			settings.PPG().auxiliary.epochs = 0;
			learner = std::make_unique<RocketForge::PPGLearner>(4, 3, settings, device);
		}

		auto experience = source;
		RocketForge::Report report;
		learner->Learn(experience, report, false);
		policies.push_back(learner->Networks().Policy().CopyParams());
		critics.push_back(learner->Networks().Critic()->CopyParams());
	}

	EXPECT_TRUE(torch::equal(policies[0], policies[1]));
	EXPECT_TRUE(torch::equal(critics[1], critics[2]));
}
