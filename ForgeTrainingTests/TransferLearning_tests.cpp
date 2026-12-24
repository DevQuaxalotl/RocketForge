#include <gtest/gtest.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherController.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Transfer/TransferLearning.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <torch/cuda.h>
#include <atomic>
#include <cstdlib>
#include "TestSupport.h"
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RLGymCPP/StateSetters/KickoffState.h>

namespace {
	RocketForge::LearnerConfig TinyConfig() {
		RocketForge::LearnerConfig config;
		config.PPO().useReachability.emplace();
		config.rollout.batchSize = 12;
		config.rollout.microBatchSize = 4;
		config.networks.sharedHead.layerSizes = { 8 };
		config.networks.sharedHead.addOutputLayer = false;
		config.networks.policy.layerSizes = { 8 };
		config.networks.critic.layerSizes = { 8 };
		config.networks.inference.minActionProbability = 0;
		return config;
	}

	void CopyModels(RocketForge::PPOLearner& from, RocketForge::PPOLearner& to) {
		torch::NoGradGuard noGrad;

		for (auto* model : from.Models()) {
			std::vector<torch::Tensor> sourceParams = model->parameters(), destinationParams = to.FindModel(model->modelName)->parameters();
			for (size_t i = 0; i < sourceParams.size(); i++) destinationParams[i].copy_(sourceParams[i]);
		}
	}

	std::vector<torch::Device> Devices() {
		std::vector<torch::Device> devices{ torch::kCPU };
		if (const char* enabled = std::getenv("ROCKETFORGE_TEST_GPU"); enabled && std::string(enabled) == "1") {
			TORCH_CHECK(torch::cuda::is_available(), "GPU transfer checks requested without CUDA");
			devices.emplace_back(torch::kCUDA);
		}

		return devices;
	}

	class CountingProjection : public torch::nn::Module {
	public:
		int64_t largestBatch = 0, calls = 0;

		explicit CountingProjection(std::shared_ptr<torch::nn::LinearImpl> projection) :
				_projection(register_module("projection", std::move(projection))) {}

		torch::Tensor forward(torch::Tensor input) {
			largestBatch = std::max(largestBatch, input.size(0));
			++calls;
			return _projection->forward(input);
		}

	private:
		std::shared_ptr<torch::nn::LinearImpl> _projection;
	};

	/**
	 * Wraps the policy's output layer to count the batches it sees.
	 * The wrapper shares the layer's weights, so the optimizer still updates the same tensors.
	 */
	std::shared_ptr<CountingProjection> Track(RocketForge::PPOLearner& learner) {
		auto& policy = learner.Networks().Policy();
		auto counter = std::make_shared<CountingProjection>(policy.seq->ptr<torch::nn::LinearImpl>(policy.seq->size() - 1));
		*std::prev(policy.seq->end()) = torch::nn::AnyModule(counter);
		return counter;
	}
}

TEST(TransferLearning, KnownLossesUseCategoricalTargets) {
	torch::Tensor logits = torch::tensor({ { 0.f, 0.f, 12.f } }).requires_grad_(true);
	RocketForge::TransferLearning::Targets target{torch::tensor({{.75f, .25f, 0.f}}), torch::tensor({{true, true, false}})};
	torch::Tensor logProbs = RocketForge::TransferLearning::ConditionalLogProbs(logits, target.mask);
	RocketForge::TransferLearnConfig config;
	config.lossScale = 1;
	config.useKLDiv = true;
	const double forward = .75 * std::log(1.5) + .25 * std::log(.5);
	const double reverse = .5 * std::log(2. / 3) + .5 * std::log(2.);
	ASSERT_NEAR(RocketForge::TransferLearning::LossRows(logProbs, target, config).item<float>(), .85 * forward + .15 * reverse, 1e-6);
	config.reverseKlFraction = 0;

	const torch::Tensor klLoss = RocketForge::TransferLearning::LossRows(logProbs, target, config);
	EXPECT_NEAR(klLoss.item<float>(), .75 * std::log(1.5) + .25 * std::log(.5), 1e-6);
	klLoss.sum().backward();
	EXPECT_NEAR(logits.grad()[0][0].item<float>(), -.25, 1e-6);
	EXPECT_NEAR(logits.grad()[0][1].item<float>(), .25, 1e-6);
	EXPECT_EQ(logits.grad()[0][2].item<float>(), 0);

	config.useHardActionLabels = true;
	EXPECT_NEAR(RocketForge::TransferLearning::LossRows(logProbs, target, config).item<float>(), std::log(2.), 1e-6);

	config.useHardActionLabels = false;
	config.useKLDiv = false;
	EXPECT_NEAR(RocketForge::TransferLearning::LossRows(logProbs, target, config).item<float>(), .5 / 3, 1e-6);
}

TEST(TransferLearning, MappingRespectsBothMasksAndExtraActions) {
	torch::Tensor teacher = torch::tensor({ { .2f, .3f, .5f }, { .2f, .3f, .5f } });
	torch::Tensor map = torch::tensor({ { 2, -1, 0, 1 }, { -1, -1, -1, -1 } }, torch::kInt64);
	torch::Tensor teacherMask = torch::tensor({ { true, false, true }, { true, true, true } });
	torch::Tensor studentMask = torch::ones({ 2, 4 }, torch::kBool);

	RocketForge::TransferLearning::Targets target = RocketForge::TransferLearning::MapTargets(teacher, teacherMask, studentMask, map);
	EXPECT_TRUE(torch::allclose(target.probabilities[0], torch::tensor({ 5.f / 7, 0.f, 2.f / 7, 0.f })));
	EXPECT_EQ(target.mask[0].sum().item<int>(), 2);
	EXPECT_EQ(target.mask[1].sum().item<int>(), 0);
	EXPECT_EQ(target.probabilities[1].sum().item<float>(), 0);

	for (int mode = 0; mode < 3; mode++) {
		torch::Tensor logits = torch::tensor({ { -1000.f, 2000.f, 1000.f, 20.f }, { 5.f, 4.f, 3.f, 2.f } }).requires_grad_(true);
		RocketForge::TransferLearnConfig config;
		config.useKLDiv = mode == 1;
		config.useHardActionLabels = mode == 2;
		config.lossExponent = .5f;

		torch::Tensor logProbs = RocketForge::TransferLearning::ConditionalLogProbs(logits, target.mask);
		torch::Tensor loss = RocketForge::TransferLearning::LossRows(logProbs, target, config);
		EXPECT_TRUE(torch::isfinite(loss).all().item<bool>());
		EXPECT_EQ(loss[1].item<float>(), 0);

		loss.sum().backward();
		EXPECT_TRUE(torch::isfinite(logits.grad()).all().item<bool>());
		EXPECT_EQ(logits.grad()[0][1].item<float>(), 0);
		EXPECT_EQ(logits.grad()[0][3].item<float>(), 0);
		EXPECT_EQ(logits.grad()[1].abs().sum().item<float>(), 0);
	}
}

TEST(TransferLearning, TinySharedTeacherMassStillNormalizes) {
	torch::Tensor teacher = torch::tensor({ { 1e-35f, 1.f } });
	torch::Tensor mask = torch::tensor({ { true, false } });
	RocketForge::TransferLearning::Targets target = RocketForge::TransferLearning::MapTargets(teacher, torch::ones_like(mask), mask, {});
	EXPECT_EQ(target.probabilities[0][0].item<float>(), 1);
	EXPECT_EQ(target.probabilities.sum().item<float>(), 1);
}

TEST(TransferLearning, ExactMatchAndSingleLegalActionHaveFiniteZeroLoss) {
	for (float exponent : { .5f, 1.f, 2.f }) {
		torch::Tensor logits = torch::zeros({ 2, 3 }).requires_grad_(true);
		torch::Tensor mask = torch::tensor({ { true, true, false }, { false, true, false } });
		torch::Tensor teacher = torch::tensor({ { .5f, .5f, 0.f }, { 0.f, 1.f, 0.f } });
		RocketForge::TransferLearning::Targets target = RocketForge::TransferLearning::MapTargets(teacher, mask, mask, {});
		RocketForge::TransferLearnConfig config;
		config.useKLDiv = true;
		config.lossExponent = exponent;

		torch::Tensor loss =
			RocketForge::TransferLearning::LossRows(RocketForge::TransferLearning::ConditionalLogProbs(logits, mask), target, config);
		EXPECT_EQ(loss.sum().item<float>(), 0);
		loss.sum().backward();
		EXPECT_TRUE(torch::isfinite(logits.grad()).all().item<bool>());
	}
}

TEST(TransferLearning, ResumedAdamReproducesTheNextUpdateAndPpoStartsFresh) {
	const auto folder = RocketForgeTests::TestTempDir("transfer-adam");
	auto studentConfig = TinyConfig();
	auto teacherConfig = TinyConfig();
	RocketForge::PPOLearner student(4, 3, studentConfig, torch::kCPU), teacher(4, 3, teacherConfig, torch::kCPU);
	auto& oldModels = teacher.Networks();
	const auto rows = torch::randn({ 16, 4 });
	const auto masks = torch::ones({ 16, 3 }, torch::kBool);
	RocketForge::TransferLearnConfig config;
	RocketForge::Report report;
	auto update = [&](RocketForge::PPOLearner& learner) {
		torch::manual_seed(412);
		learner.TransferLearn(oldModels, rows, rows, masks, masks, {}, report, config);
	};
	update(student);
	EXPECT_FALSE(student.Training().GroupFor(student.Networks().Policy()).HasOptimizer());
	student.SaveTo(folder);
	auto resumedConfig = TinyConfig();
	RocketForge::PPOLearner resumed(4, 3, resumedConfig, torch::kCPU);
	resumed.LoadFrom(folder);
	resumed.BeginTransfer(config.lr, folder);

	// The learner's stats file carries the Fisher controller, so hand its state over the same way.
	ASSERT_TRUE(student.fisherController && resumed.fisherController);
	nlohmann::json fisherState;
	auto saver = RocketForge::JsonArchive::MakeSaver(fisherState);
	student.fisherController->SerializeCheckpoint(saver, "run");
	auto loader = RocketForge::JsonArchive::MakeLoader(fisherState);
	resumed.fisherController->SerializeCheckpoint(loader, "run");
	update(student);
	update(resumed);
	ASSERT_TRUE(torch::equal(student.Networks().Policy().CopyParams(), resumed.Networks().Policy().CopyParams()));
	ASSERT_TRUE(torch::equal(student.Networks().SharedHead()->CopyParams(), resumed.Networks().SharedHead()->CopyParams()));
	resumed.EndTransfer();
	EXPECT_TRUE(resumed.Training().GroupFor(resumed.Networks().Policy()).HasOptimizer());

	for (auto* actor : {resumed.Networks().SharedHead(), &resumed.Networks().Policy()}) {
		for (const auto& parameter : actor->parameters())
			ASSERT_FALSE(parameter.grad().defined());
	}
	const auto ppoFolder = RocketForgeTests::TestTempDir("ppo-handoff");
	resumed.SaveTo(ppoFolder);
	ASSERT_TRUE(std::filesystem::exists(ppoFolder / "POLICY_OPTIM.lt"));
	ASSERT_FALSE(std::filesystem::exists(ppoFolder / "TRANSFER_ADAM.lt"));
}

TEST(TransferLearning, FadeCountsFreshPlayerDecisionsAndSaturates) {
	using Config = RocketForge::TransferLearnConfig;
	EXPECT_DOUBLE_EQ(Config::StudentShare(0), 0);
	EXPECT_DOUBLE_EQ(Config::StudentShare(500'000'000), .5);
	EXPECT_LT(Config::StudentShare(999'999'999), 1);
	EXPECT_DOUBLE_EQ(Config::StudentShare(1'000'000'000), 1);
	EXPECT_DOUBLE_EQ(Config::StudentShare(UINT64_MAX), 1);
}

class TransferBatching : public ::testing::TestWithParam<int> {};

TEST_P(TransferBatching, MatchesFullBatchAndBoundsBothModels) {
	for (const torch::Device& device : Devices()) {
		SCOPED_TRACE(device.str());
		torch::manual_seed(712);

		RocketForge::LearnerConfig studentConfig = TinyConfig();
		studentConfig.networks.inference.minActionProbability = .01f;
		studentConfig.policyUpdate.useFisherPenalty->rowsPerChunk = 3;

		// A replayed recording doesn't call the networks, so the calls below can only be counted without graphs.
		studentConfig.compute.useTrainingGraphs = false;
		auto teacherConfig = TinyConfig();
		RocketForge::PPOLearner full(4, 4, studentConfig, device), micro(4, 4, studentConfig, device), teacher(6, 3, teacherConfig, device);
		CopyModels(full, micro);
		auto trackedStudent = Track(micro);
		auto trackedTeacher = Track(teacher);

		auto& oldModels = teacher.Networks();
		torch::Tensor teacherBefore = teacher.Networks().Policy().CopyParams();
		torch::Tensor criticBefore = micro.Networks().Critic()->CopyParams();
		torch::Tensor studentBefore = micro.Networks().Policy().CopyParams();
		torch::Tensor sharedBefore = micro.Networks().SharedHead()->CopyParams();

		torch::Tensor newObs = torch::randn({ 11, 4 }), oldObs = torch::randn({ 11, 6 });
		torch::Tensor newMask = torch::ones({ 11, 4 }, torch::kBool), oldMask = torch::ones({ 11, 3 }, torch::kBool);
		torch::Tensor map = torch::tensor({2, -1, 0, 1}, torch::kInt32).repeat({11, 1});
		map[2].fill_(-1);
		oldMask[4][1] = false;
		newMask[5][0] = false;

		RocketForge::TransferLearnConfig config;
		config.useKLDiv = GetParam() == 1;
		config.useHardActionLabels = GetParam() == 2;
		config.lossScale = 1;
		config.lr = .002f;
		config.epochs = 3;

		RocketForge::Report fullReport, microReport;
		config.stepsPerEpoch = 2;
		torch::manual_seed(724);
		full.TransferLearn(oldModels, newObs, oldObs, newMask, oldMask, map, fullReport, config);
		trackedTeacher->largestBatch = trackedTeacher->calls = 0;
		config.microBatchSize = 3;
		torch::manual_seed(724);
		micro.TransferLearn(oldModels, newObs, oldObs, newMask, oldMask, map, microReport, config);

		EXPECT_EQ(trackedStudent->largestBatch, 3);
		EXPECT_EQ(trackedTeacher->largestBatch, 3);

		// Four diagnostic chunks, then two imitation chunks and two Fisher chunks for each of six updates.
		EXPECT_EQ(trackedStudent->calls, 4 + 6 * (2 + 2));
		EXPECT_EQ(trackedTeacher->calls, 4);
		EXPECT_EQ(microReport["Transfer/Optimizer Steps"], 6);
		EXPECT_EQ(microReport["Transfer/Supervised Rows"], 10);

		for (const char* metric : {"Transfer/Learn Loss", "Transfer/Learn Accuracy", "Policy/Entropy", "Transfer/Old Policy Entropy"})
			EXPECT_NEAR(fullReport[metric], microReport[metric], 2e-6) << metric;

		for (auto* model : {full.Networks().SharedHead(), &full.Networks().Policy()})
			EXPECT_TRUE(torch::allclose(model->CopyParams(), micro.FindModel(model->modelName)->CopyParams(), 2e-5, 2e-6))
				<< model->modelName;

		EXPECT_TRUE(torch::equal(teacherBefore, teacher.Networks().Policy().CopyParams()));
		EXPECT_TRUE(torch::equal(criticBefore, micro.Networks().Critic()->CopyParams()));
		EXPECT_FALSE(torch::equal(studentBefore, micro.Networks().Policy().CopyParams()));
		EXPECT_FALSE(torch::equal(sharedBefore, micro.Networks().SharedHead()->CopyParams()));

		for (auto* model : oldModels.Models())
			for (auto& parameter : model->parameters()) EXPECT_FALSE(parameter.grad().defined());
	}
}

INSTANTIATE_TEST_SUITE_P(LossModes, TransferBatching, ::testing::Values(0, 1, 2));

TEST(TransferLearning, GraphsTrainTheSameWeightsAsEagerUpdates) {
	ROCKETFORGE_REQUIRE_CUDA();
	constexpr int UPDATES = 3;
	const torch::Device device = torch::kCUDA;

	for (const RocketForge::TrainingPrecision precision : {RocketForge::TrainingPrecision::FP32, RocketForge::TrainingPrecision::FP16}) {
		SCOPED_TRACE(static_cast<int>(precision));
		torch::manual_seed(731);

		RocketForge::LearnerConfig eagerConfig = TinyConfig();
		eagerConfig.compute.trainingPrecision = precision;
		eagerConfig.compute.useTrainingGraphs = false;
		RocketForge::LearnerConfig graphConfig = eagerConfig;
		graphConfig.compute.useTrainingGraphs = true;

		RocketForge::LearnerConfig teacherConfig = TinyConfig();
		RocketForge::PPOLearner eager(4, 3, eagerConfig, device), graph(4, 3, graphConfig, device), teacher(4, 3, teacherConfig, device);
		CopyModels(eager, graph);

		// Batches of five or six rows, so that every update also packs padding.
		const torch::Tensor obs = torch::randn({43, 4});
		torch::Tensor masks = torch::ones({43, 3}, torch::kBool);
		masks[7].fill_(false);
		RocketForge::TransferLearnConfig config;
		config.microBatchSize = 4;
		RocketForge::Report eagerReport, graphReport;

		for (int update = 0; update < UPDATES; update++) {
			for (const auto& [learner, report] : {std::pair(&eager, &eagerReport), std::pair(&graph, &graphReport)}) {
				torch::manual_seed(740 + update);
				learner->TransferLearn(teacher.Networks(), obs, obs, masks, masks, {}, *report, config);
			}
		}

		EXPECT_GT(graphReport["Debug/Training Graph Replays"], 0);
		EXPECT_EQ(graphReport["Transfer/Optimizer Steps"], config.epochs * config.stepsPerEpoch);

		for (RocketForge::Model* model : {eager.Networks().SharedHead(), &eager.Networks().Policy()})
			EXPECT_TRUE(torch::equal(model->CopyParams(), graph.FindModel(model->modelName)->CopyParams())) << model->modelName;
	}
}

TEST(TransferLearning, FP16TrainsCloseToFP32) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device = torch::kCUDA;
	torch::manual_seed(751);

	RocketForge::LearnerConfig fullConfig = TinyConfig();
	fullConfig.compute.trainingPrecision = RocketForge::TrainingPrecision::FP32;
	RocketForge::LearnerConfig halfConfig = TinyConfig();
	halfConfig.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
	RocketForge::LearnerConfig teacherConfig = TinyConfig();
	RocketForge::PPOLearner full(4, 3, fullConfig, device), half(4, 3, halfConfig, device), teacher(4, 3, teacherConfig, device);
	CopyModels(full, half);

	const torch::Tensor obs = torch::randn({64, 4});
	const torch::Tensor masks = torch::ones({64, 3}, torch::kBool);
	RocketForge::TransferLearnConfig config;
	RocketForge::Report fullReport, halfReport;

	for (const auto& [learner, report] : {std::pair(&full, &fullReport), std::pair(&half, &halfReport)}) {
		torch::manual_seed(752);
		learner->TransferLearn(teacher.Networks(), obs, obs, masks, masks, {}, *report, config);
	}

	EXPECT_EQ(halfReport["Transfer/Optimizer Steps"], config.epochs * config.stepsPerEpoch);
	EXPECT_NEAR(fullReport["Transfer/Learn Loss"], halfReport["Transfer/Learn Loss"], fullReport["Transfer/Learn Loss"] * 0.01);

	// One update moves each weight by at most the learning rate per step, so this allows a small part of that movement.
	const double tolerance = 0.1 * config.lr * config.epochs * config.stepsPerEpoch;
	const double relativeTolerance = 0;

	for (RocketForge::Model* model : {full.Networks().SharedHead(), &full.Networks().Policy()})
		EXPECT_TRUE(torch::allclose(model->CopyParams(), half.FindModel(model->modelName)->CopyParams(), relativeTolerance, tolerance))
			<< model->modelName;
}

TEST(TransferLearning, OverflowedStepsLeaveTheStudentAlone) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device = torch::kCUDA;

	for (const bool graphs : {false, true}) {
		SCOPED_TRACE(graphs);
		torch::manual_seed(761);

		RocketForge::LearnerConfig studentConfig = TinyConfig();
		studentConfig.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;
		studentConfig.compute.useTrainingGraphs = graphs;
		RocketForge::LearnerConfig teacherConfig = TinyConfig();
		RocketForge::PPOLearner student(4, 3, studentConfig, device), teacher(4, 3, teacherConfig, device);
		const torch::Tensor policyBefore = student.Networks().Policy().CopyParams();
		const torch::Tensor sharedBefore = student.Networks().SharedHead()->CopyParams();

		// Large enough that no loss scale the scaler reaches within one update keeps the gradients finite.
		RocketForge::TransferLearnConfig config;
		config.lossScale = 1e38f;
		config.epochs = 1;

		const torch::Tensor obs = torch::randn({32, 4});
		const torch::Tensor masks = torch::ones({32, 3}, torch::kBool);
		RocketForge::Report report;
		student.TransferLearn(teacher.Networks(), obs, obs, masks, masks, {}, report, config);

		EXPECT_EQ(report["Transfer/Optimizer Steps"], 0);
		EXPECT_EQ(report["Optimizer/AMP Skipped Steps"], config.stepsPerEpoch);
		EXPECT_FALSE(report.Has("Debug/Fisher Next Coefficient"));
		EXPECT_TRUE(torch::equal(policyBefore, student.Networks().Policy().CopyParams()));
		EXPECT_TRUE(torch::equal(sharedBefore, student.Networks().SharedHead()->CopyParams()));
	}
}

TEST(TransferLearning, ConditionalProbabilitiesMatchRuntimeForIdenticalSpaces) {
	auto studentConfig = TinyConfig();
	RocketForge::PPOLearner student(4, 3, studentConfig, torch::kCPU);
	torch::Tensor obs = torch::randn({ 5, 4 });
	torch::Tensor masks = torch::ones({ 5, 3 }, torch::kBool);
	masks[1][2] = false;
	masks[2].fill_(false);
	masks[2][1] = true;
	masks[3].fill_(false);

	torch::NoGradGuard noGrad;
	const float temperature = 1.3f;
	torch::Tensor hidden = student.Networks().SharedHead()->Forward(obs);
	torch::Tensor logits = student.Networks().Policy().Forward(hidden) / temperature;

	for (float floor : { 0.f, .01f }) {
		torch::Tensor expected = RocketForge::ModelManager::InferPolicyProbsFromModels(student.Networks(), obs, masks, temperature, floor);
		torch::Tensor actual = RocketForge::TransferLearning::ConditionalLogProbs(logits, masks, floor).exp() * masks;
		EXPECT_TRUE(torch::allclose(actual, expected, 1e-6, 1e-7));
	}
}

TEST(TransferLearning, UnlabeledBatchDoesNotAdvanceMomentumOrDecay) {
	RocketForge::LearnerConfig studentConfig = TinyConfig();
	studentConfig.training.policy.optimizer = RocketForge::ModelOptimType::ADAMW;
	auto teacherConfig = TinyConfig();
	RocketForge::PPOLearner student(4, 3, studentConfig, torch::kCPU), teacher(4, 3, teacherConfig, torch::kCPU);
	torch::Tensor obs = torch::randn({ 5, 4 });
	torch::Tensor masks = torch::ones({ 5, 3 }, torch::kBool);
	auto& oldModels = teacher.Networks();
	RocketForge::TransferLearnConfig config;
	config.microBatchSize = 2;
	config.epochs = 1;

	RocketForge::Report report;
	student.TransferLearn(oldModels, obs, obs, masks, masks, {}, report, config);
	torch::Tensor before = student.Networks().Policy().CopyParams();
	student.TransferLearn(oldModels, obs, obs, masks, masks, torch::full({ 5, 3 }, -1, torch::kInt64), report, config);

	EXPECT_TRUE(torch::equal(before, student.Networks().Policy().CopyParams()));
	EXPECT_EQ(report["Transfer/Optimizer Steps"], 0);
	EXPECT_EQ(report["Transfer/Skipped Rows"], 5);
}

TEST(TransferLearning, RejectsInvalidLaterRowsBeforeChangingParameters) {
	auto studentConfig = TinyConfig();
	auto teacherConfig = TinyConfig();
	RocketForge::PPOLearner student(4, 3, studentConfig, torch::kCPU), teacher(4, 3, teacherConfig, torch::kCPU);
	torch::Tensor obs = torch::randn({ 5, 4 }), masks = torch::ones({ 5, 3 }, torch::kBool);
	auto& oldModels = teacher.Networks();
	RocketForge::TransferLearnConfig config;
	config.microBatchSize = 2;
	RocketForge::Report report;
	torch::Tensor before = student.Networks().Policy().CopyParams();

	for (int badIndex : { -2, 3, 0 }) {
		torch::Tensor map = torch::arange(3, torch::kInt64).repeat({ 5, 1 });
		map[4][2] = badIndex;
		EXPECT_THROW(student.TransferLearn(oldModels, obs, obs, masks, masks, map, report, config), c10::Error);
	}

	EXPECT_THROW(student.TransferLearn(oldModels, obs, obs.slice(0, 0, 4), masks, masks, {}, report, config), c10::Error);

	config.microBatchSize = -1;
	EXPECT_THROW(student.TransferLearn(oldModels, obs, obs, masks, masks, {}, report, config), c10::Error);

	config.microBatchSize = 2;
	config.lossExponent = std::numeric_limits<float>::quiet_NaN();
	EXPECT_THROW(student.TransferLearn(oldModels, obs, obs, masks, masks, {}, report, config), c10::Error);

	EXPECT_TRUE(torch::equal(before, student.Networks().Policy().CopyParams()));
}

namespace {
	class TransferTestObs final : public RLGC::ObsBuilder {
	public:
		/** seenModes, when given, gets a bit for each game mode observed. */
		explicit TransferTestObs(std::atomic<unsigned>* seenModes = nullptr) : _seenModes(seenModes) {}

		RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override {
			if (_seenModes)
				*_seenModes |= ModeBit(state.gameMode);

			return { player.pos.x, player.pos.y, player.pos.z, 1.f };
		}

		static unsigned ModeBit(RocketSim::GameMode mode) { return 1u << static_cast<int>(mode); }

	private:
		std::atomic<unsigned>* _seenModes;
	};

	/** Observations that name their arena and player, so that a row in the wrong place shows. */
	class TransferRowObs final : public RLGC::ObsBuilder {
	public:
		explicit TransferRowObs(int arena) : _arena(arena) {}

		RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState&) override {
			return {static_cast<float>(_arena), static_cast<float>(player.carId), player.team == RocketSim::Team::BLUE ? 1.f : -1.f, 1.f};
		}

	private:
		int _arena;
	};

	class TransferTestActions final : public RLGC::ActionParser {
	public:
		explicit TransferTestActions(int* count, bool maskOrange = false) : count(count), maskOrange(maskOrange) {}
		int GetActionAmount() override { return 2; }
		bool UsesActionMask() override { return maskOrange; }
		void GetActionMaskInto(const RLGC::Player& player, const RLGC::GameState&, std::vector<uint8_t>& out) override {
			out.assign(2, player.team != RocketSim::Team::ORANGE);
		}
		RLGC::Action ParseAction(int index, const RLGC::Player&, const RLGC::GameState&) override {
			if (count) ++*count;
			RLGC::Action result{};
			result.throttle = index ? 1.f : -1.f;
			return result;
		}
	private:
		int* count;
		bool maskOrange;
	};

	class TransferTestAgent final : public Agent {
	public:
		// The teachers are standalone learners, whose networks default to SwiGLU.
		TransferTestAgent() { modelActivationType = RocketForge::ModelActivationType::SWIGLU; }

		std::atomic<unsigned>* seenModes = nullptr;

		RLGC::ObsBuilder* MakeObsBuilder() const override { return new TransferTestObs(seenModes); }
		RLGC::ActionParser* MakeActionParser() const override { return new TransferTestActions(nullptr); }
	};
}

static void CheckTransferResume(RocketForge::LearnerAlgorithm algorithm) {
	const auto root = RocketForgeTests::TestTempDir("transfer-resume");
	const auto teacherFolder = root / "teacher";
	std::filesystem::create_directories(teacherFolder);
	auto teacherConfig = TinyConfig();
	RocketForge::PPOLearner teacher(4, 2, teacherConfig, torch::kCPU);
	teacher.ClonePolicy().Save(teacherFolder);

	int teacherActions = 0, studentActions = 0;
	auto makeEnv = [&](int, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
		env.arena->AddCar(RocketSim::Team::BLUE);
		env.arena->AddCar(RocketSim::Team::ORANGE);
		env.obsBuilder = new TransferTestObs;
		env.actionParser = new TransferTestActions(&studentActions);
		env.stateSetter = new RLGC::KickoffState;
		return env;
	};
	RocketForge::LearnerConfig config = TinyConfig();

	if (algorithm == RocketForge::LearnerAlgorithm::PPG) {
		config.UsePPG();
		config.networks.sharedHead = {};
	} else
		config.PPO().useEntropyController.reset();
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	config.numGames = 1;
	config.obsStandardization.enabled = true;
	config.sendMetrics = false;
	config.skillTracker.enabled = false;
	config.runtime.checkpointFolder = root / "student";
	config.runtime.stopAtTotalTimesteps = 0;
	RocketForge::TransferLearnConfig transfer;
	transfer.batchSize = 4;
	transfer.epochs = 1;
	transfer.stepsPerEpoch = 1;
	transfer.oldModelsPath = teacherFolder;
	transfer.makeOldObsFn = [] { return new TransferTestObs; };
	transfer.makeOldActFn = [&] { return new TransferTestActions(&teacherActions, true); };
	auto agent = std::make_shared<TransferTestAgent>();
	TransferTestAgent studentAgent;
	studentAgent.trainingEngineVersion = 2;
	studentAgent.tickSkip = config.tickSkip;
	studentAgent.actionDelay = config.actionDelay;
	agent->trainingEngineVersion = 2;
	agent->tickSkip = 4;
	agent->actionDelay = 1;
	agent->policy = teacher.Config().networks.policy;
	agent->sharedHead = teacher.Config().networks.sharedHead;
	transfer.teacherAgent = agent;
	transfer.studentAgent = &studentAgent;
	transfer.evaluationTeamSizes = { 1 };
	transfer.evaluationIntervalSteps = 5;
	transfer.evaluationGamesPerMode = 3;
	transfer.evaluationSeconds = 1;

	double savedCoefficient = 0;
	{
		RocketForge::LearnerConfig firstConfig = config;
		int updates = 0, evaluations = 0;
		RocketForge::Learner* active = nullptr;
		firstConfig.runtime.onIterationReport = [&](const RocketForge::Report& report) {
			if (report.Has("Transfer/Matches/1v1/Games")) {
				EXPECT_EQ(report["Transfer/Matches/1v1/Games"], 3);
				EXPECT_EQ(active->TransferTimesteps(), 8);
				evaluations++;
			}
			if (report.Has("Progress/Collected Timesteps")) {
				for (const char* key :
					 {"Timing/Collection Time",
					  "Timing/Consumption Time",
					  "Timing/Iteration Time",
					  "Progress/Collection Steps Per Second",
					  "Progress/Consumption Steps Per Second",
					  "Progress/Steps Per Second"})
					EXPECT_TRUE(report.Has(key)) << key;

				EXPECT_NEAR(report["Timing/Iteration Time"], report["Timing/Collection Time"] + report["Timing/Consumption Time"], 1e-6);
				EXPECT_EQ(report["Transfer/Next Evaluation"], updates == 0 ? 5 : 10);
				EXPECT_EQ(report.Has("Transfer/Evaluation Time"), report.Has("Transfer/Matches/1v1/Games"));

				EXPECT_EQ(report["Transfer/Skipped Rows"], 2);
				EXPECT_TRUE(report.Has("Debug/Fisher Next Coefficient"));
				savedCoefficient = report["Debug/Fisher Next Coefficient"];
				if (++updates == 2)
					active->RequestStop();
			}
		};

		RocketForge::Learner learner(makeEnv, firstConfig);
		active = &learner;
		learner.SetProgress(2'000'000'000, learner.TransferTimesteps());
		learner.StartTransferLearn(transfer);
		ASSERT_EQ(updates, 2);
		ASSERT_EQ(evaluations, 1);
		ASSERT_EQ(teacherActions, 8);
		ASSERT_NEAR(learner.Envs().state.gameStates.front().deltaTime, agent->tickSkip / 120., 1e-6);
		ASSERT_EQ(studentActions, 0);
		ASSERT_EQ(learner.TransferTimesteps(), 8);
		ASSERT_TRUE(std::filesystem::exists(config.runtime.checkpointFolder / "2000000008" / "TRANSFER_ADAM.lt"));
	}
	{
		// Stop at the first iteration past the checkpoint at 2'000'000'008.
		RocketForge::LearnerConfig resumeConfig = config;
		resumeConfig.runtime.stopAtTotalTimesteps = 2'000'000'009;

		int updates = 0, evaluations = 0;
		RocketForge::Learner* active = nullptr;
		resumeConfig.runtime.onIterationReport = [&](const RocketForge::Report& report) {
			if (report.Has("Transfer/Matches/1v1/Games"))
				evaluations++;

			if (report.Has("Progress/Collected Timesteps")) {
				EXPECT_EQ(report["Progress/Collected Timesteps"], 2);
				EXPECT_DOUBLE_EQ(report["Transfer/Student Played Fraction"], 1);
				if (++updates > 1)
					active->RequestStop();
			}
		};

		RocketForge::Learner learner(makeEnv, resumeConfig);
		active = &learner;
		ASSERT_EQ(learner.TotalTimesteps(), 2'000'000'008);
		ASSERT_EQ(learner.TransferTimesteps(), 8);
		ASSERT_EQ(learner.TransferIterations(), 2);
		ASSERT_TRUE(learner.TrainingAlgorithm().fisherController);
		ASSERT_NE(savedCoefficient, config.policyUpdate.useFisherPenalty->coefficient);
		ASSERT_EQ(learner.TrainingAlgorithm().fisherController->Coefficient(), savedCoefficient);

		// Exercise a late checkpoint without simulating a billion decisions.
		learner.SetProgress(learner.TotalTimesteps(), RocketForge::TransferLearnConfig::FADE_TIMESTEPS);
		learner.StartTransferLearn(transfer);
		ASSERT_EQ(teacherActions, 8);
		ASSERT_EQ(studentActions, 2);
		EXPECT_EQ(updates, 1);
		EXPECT_EQ(evaluations, 0);
		EXPECT_EQ(learner.TotalTimesteps(), 2'000'000'010);
		EXPECT_TRUE(std::filesystem::exists(config.runtime.checkpointFolder / "2000000010" / "TRANSFER_ADAM.lt"));
		ASSERT_NEAR(learner.Envs().state.gameStates.front().deltaTime, config.tickSkip / 120., 1e-6);
		ASSERT_EQ(learner.TransferIterations(), 3);
	}
	{
		config.runtime.stopAtTotalTimesteps = 2'000'000'009;
		RocketForge::Learner learner(makeEnv, config);
		learner.StartTransferLearn(transfer);
		EXPECT_EQ(learner.TransferIterations(), 3);
		EXPECT_EQ(studentActions, 2);
	}
}

TEST(TransferLearning, CollectsWithTheEpisodeOwnerAndResumesPastTheFade) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	CheckTransferResume(RocketForge::LearnerAlgorithm::PPO);
}

TEST(TransferLearning, PpgStudentResumesItsAdaptiveFisherController) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	CheckTransferResume(RocketForge::LearnerAlgorithm::PPG);
}

TEST(TransferLearning, EndsAtTheIterationLimitAndRaisesTheStopFlagAtItsTarget) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const auto root = RocketForgeTests::TestTempDir("transfer-ends");
	const auto teacherFolder = root / "teacher";
	std::filesystem::create_directories(teacherFolder);
	RocketForge::LearnerConfig teacherConfig = TinyConfig();
	RocketForge::PPOLearner teacher(4, 2, teacherConfig, torch::kCPU);
	teacher.ClonePolicy().Save(teacherFolder);

	auto makeEnv = [](int, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
		env.arena->AddCar(RocketSim::Team::BLUE);
		env.arena->AddCar(RocketSim::Team::ORANGE);
		env.obsBuilder = new TransferTestObs;
		env.actionParser = new TransferTestActions(nullptr);
		env.stateSetter = new RLGC::KickoffState;
		return env;
	};

	RocketForge::LearnerConfig config = TinyConfig();
	config.PPO().useEntropyController.reset();
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	config.numGames = 1;
	config.sendMetrics = false;
	config.skillTracker.enabled = false;

	auto agent = std::make_shared<TransferTestAgent>();
	agent->policy = teacher.Config().networks.policy;
	agent->sharedHead = teacher.Config().networks.sharedHead;

	// Each batch is two steps of the arena's two players.
	RocketForge::TransferLearnConfig transfer;
	transfer.batchSize = 4;
	transfer.epochs = 1;
	transfer.stepsPerEpoch = 1;
	transfer.oldModelsPath = teacherFolder;
	transfer.makeOldObsFn = [] { return new TransferTestObs; };
	transfer.makeOldActFn = [] { return new TransferTestActions(nullptr); };
	transfer.teacherAgent = agent;

	{
		RocketForge::LearnerConfig limitConfig = config;
		limitConfig.runtime.checkpointFolder = root / "limit";
		limitConfig.runtime.stopAfterIterations = 2;

		RocketForge::Learner learner(makeEnv, limitConfig);
		learner.StartTransferLearn(transfer);
		EXPECT_EQ(learner.TransferIterations(), 2);
		EXPECT_FALSE(learner.StopRequested());
	}
	{
		RocketForge::LearnerConfig targetConfig = config;
		targetConfig.runtime.checkpointFolder = root / "target";
		targetConfig.runtime.stopAtTotalTimesteps = 8;

		RocketForge::Learner learner(makeEnv, targetConfig);
		learner.StartTransferLearn(transfer);
		EXPECT_EQ(learner.TotalTimesteps(), 8);
		EXPECT_EQ(learner.TransferIterations(), 2);
		EXPECT_TRUE(learner.StopRequested());
		EXPECT_TRUE(std::filesystem::exists(targetConfig.runtime.checkpointFolder / "8" / "TRANSFER_ADAM.lt"));
	}
}

TEST(TransferLearning, EvaluatesInTheTrainingModeAndRefusesATeacherFromAnother) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const RocketSim::GameMode mode = RocketSim::GameMode::SNOWDAY;

	const std::filesystem::path root = RocketForgeTests::TestTempDir("transfer-mode");
	const std::filesystem::path teacherFolder = root / "teacher";
	std::filesystem::create_directories(teacherFolder);
	RocketForge::LearnerConfig teacherConfig = TinyConfig();
	RocketForge::PPOLearner teacher(4, 2, teacherConfig, torch::kCPU);
	teacher.ClonePolicy().Save(teacherFolder);

	auto makeEnv = [mode](int, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(mode);
		env.arena->AddCar(RocketSim::Team::BLUE);
		env.arena->AddCar(RocketSim::Team::ORANGE);
		env.obsBuilder = new TransferTestObs;
		env.actionParser = new TransferTestActions(nullptr);
		env.stateSetter = new RLGC::KickoffState;
		return env;
	};

	RocketForge::LearnerConfig config = TinyConfig();
	config.PPO().useEntropyController.reset();
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	config.numGames = 1;
	config.gameMode = static_cast<uint8_t>(mode);
	config.sendMetrics = false;
	config.skillTracker.enabled = false;
	config.runtime.stopAfterIterations = 1;

	int games = 0;
	config.runtime.onIterationReport = [&](const RocketForge::Report& report) {
		if (report.Has("Transfer/Matches/1v1/Games"))
			games += static_cast<int>(report["Transfer/Matches/1v1/Games"]);
	};

	std::atomic<unsigned> seenModes = 0;
	const auto makeAgent = [&] {
		auto agent = std::make_shared<TransferTestAgent>();
		agent->tickSkip = config.tickSkip;
		agent->actionDelay = config.actionDelay;
		agent->policy = teacher.Config().networks.policy;
		agent->sharedHead = teacher.Config().networks.sharedHead;
		agent->gameMode = mode;
		agent->seenModes = &seenModes;
		return agent;
	};
	const std::shared_ptr<TransferTestAgent> teacherAgent = makeAgent();
	const std::shared_ptr<TransferTestAgent> studentAgent = makeAgent();

	RocketForge::TransferLearnConfig transfer;
	transfer.batchSize = 4;
	transfer.epochs = 1;
	transfer.stepsPerEpoch = 1;
	transfer.oldModelsPath = teacherFolder;
	transfer.makeOldObsFn = [] { return new TransferTestObs; };
	transfer.makeOldActFn = [] { return new TransferTestActions(nullptr); };
	transfer.teacherAgent = teacherAgent;
	transfer.studentAgent = studentAgent.get();
	transfer.evaluationTeamSizes = {1};
	transfer.evaluationIntervalSteps = 4;
	transfer.evaluationGamesPerMode = 2;
	transfer.evaluationSeconds = 1;

	RocketForge::Learner learner(makeEnv, config);

	teacherAgent->gameMode = RocketSim::GameMode::SOCCAR;
	EXPECT_THROW(learner.StartTransferLearn(transfer), c10::Error);

	teacherAgent->gameMode = mode;
	learner.StartTransferLearn(transfer);
	EXPECT_EQ(games, transfer.evaluationGamesPerMode);
	EXPECT_EQ(seenModes.load(), TransferTestObs::ModeBit(mode));
}

TEST(TransferLearning, EveryArenasRowsStayPaired) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	constexpr int ARENAS = 8, STEPS = 3, PLAYERS = 4 * 2 + 4 * 4;

	const std::filesystem::path root = RocketForgeTests::TestTempDir("transfer-rows");
	const std::filesystem::path teacherFolder = root / "teacher";
	std::filesystem::create_directories(teacherFolder);
	RocketForge::LearnerConfig teacherConfig = TinyConfig();
	RocketForge::PPOLearner teacher(4, 2, teacherConfig, torch::kCPU);
	teacher.ClonePolicy().Save(teacherFolder);

	// Alternate 1v1 and 2v2, so that a row's place isn't a multiple of its arena.
	auto makeEnv = [](int index, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);

		for (int car = 0; car < 1 + index % 2; car++) {
			env.arena->AddCar(RocketSim::Team::BLUE);
			env.arena->AddCar(RocketSim::Team::ORANGE);
		}

		env.obsBuilder = new TransferRowObs(index);
		env.actionParser = new TransferTestActions(nullptr);
		env.stateSetter = new RLGC::KickoffState;
		return env;
	};

	RocketForge::LearnerConfig config = TinyConfig();
	config.PPO().useEntropyController.reset();
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	config.numGames = ARENAS;
	config.sendMetrics = false;
	config.skillTracker.enabled = false;
	config.runtime.stopAfterIterations = 1;

	RocketForge::Report collected;
	config.runtime.onIterationReport = [&](const RocketForge::Report& report) {
		if (report.Has("Progress/Collected Timesteps"))
			collected = report;
	};

	auto agent = std::make_shared<TransferTestAgent>();
	agent->policy = teacher.Config().networks.policy;
	agent->sharedHead = teacher.Config().networks.sharedHead;

	int teacherArena = 0;
	RocketForge::TransferLearnConfig transfer;
	transfer.batchSize = STEPS * PLAYERS;
	transfer.oldModelsPath = teacherFolder;
	transfer.makeOldObsFn = [&] { return new TransferRowObs(teacherArena++); };
	transfer.makeOldActFn = [] { return new TransferTestActions(nullptr); };
	transfer.teacherAgent = agent;

	// One player per step has no action that both may take.
	const uint32_t firstCar = 1;
	int arenasSeen = 0;
	transfer.mapActsFn = [&](const RLGC::Player& player, const RLGC::GameState& state) {
		if (&player == &state.players.front())
			arenasSeen++;
		const bool unmapped = arenasSeen % ARENAS == 2 && player.carId == firstCar;
		return unmapped ? std::vector<int>{-1, -1} : std::vector<int>{0, 1};
	};

	RocketForge::Learner learner(makeEnv, config);
	CopyModels(teacher, learner.TrainingAlgorithm());

	// Halfway through the fade, both the teacher and the student control some of the arenas.
	learner.SetProgress(learner.TotalTimesteps(), RocketForge::TransferLearnConfig::FADE_TIMESTEPS / 2);
	learner.StartTransferLearn(transfer);

	EXPECT_EQ(arenasSeen, STEPS * ARENAS);
	EXPECT_EQ(collected["Progress/Collected Timesteps"], STEPS * PLAYERS);
	EXPECT_EQ(collected["Transfer/Skipped Rows"], STEPS);
	EXPECT_GT(collected["Transfer/Student Played Fraction"], 0);
	EXPECT_LT(collected["Transfer/Student Played Fraction"], 1);

	// The student starts as a copy of the teacher, so they agree on every row whose two observations belong together.
	EXPECT_EQ(collected["Transfer/Learn Accuracy"], 1);
	EXPECT_NEAR(collected["Transfer/Learn Loss"], 0, 1e-6);
}
