#include "TestSupport.h"
#include <RocketForgeLearner/AddOns/Fisher/FisherPenalty.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/cuda.h>

using namespace RocketForge;
using torch::Tensor;

namespace {
	RocketForge::LearnerConfig DenseConfig() {
		RocketForge::LearnerConfig config;
		config.PPO().useGoalCritic.reset();
		config.PPO().useReachability.reset();
		config.critic.useHlGauss.reset();
		config.networks.policy.activationType = ModelActivationType::RELU;
		config.networks.policy.layerSizes = {2};
		config.networks.addLayerNorm = false;
		config.networks.critic = config.networks.policy;
		config.policyUpdate.useFisherPenalty->gradientProbe = false;
		config.policyUpdate.useFisherPenalty->control = FisherControlMode::Fixed;
		return config;
	}

	/** BF16 microbatch splits round their accumulated gradients differently, so they need a looser relative tolerance than FP32. */
	void ExpectSameFisherUpdate(const Report& whole, const Report& split, int64_t sampled, double tolerance = 1e-3) {
		ASSERT_EQ(whole["Debug/Fisher Rows"], sampled);
		ASSERT_EQ(split["Debug/Fisher Rows"], sampled);
		ASSERT_GT(whole["Debug/Fisher Grad Norm Penalty"], 0);
		ASSERT_GT(whole["Debug/Fisher Next Coefficient"], 0);
		const char* metrics[] = {
			"Debug/Fisher P",
			"Optimizer/Fisher Max Channel KL",
			"Debug/Fisher Grad Norm Penalty",
			"Optimizer/Fisher Grad Share",
			"Debug/Fisher Next Coefficient"
		};
		for (const char* key : metrics) {
			SCOPED_TRACE(key);
			ASSERT_NEAR(split[key], whole[key], 1e-9 + std::abs(whole[key]) * tolerance);
		}
	}

	void CheckAttention(torch::Device device, bool useSwiGLU) {
		namespace Layout = RocketForge::EntityObsLayout;
		using namespace RocketForge::Entity;
		const auto activation = useSwiGLU ? ModelActivationType::SWIGLU : ModelActivationType::RELU;

		for (const bool selfAttention : {false, true}) {
			auto config = DenseConfig();
			// Smooth activations keep the tiny test actor responsive for every sampled action.
			config.networks.policy.activationType = ModelActivationType::TANH;
			config.networks.sharedHead = config.networks.policy;
			config.networks.sharedHead.addOutputLayer = false;
			const Tokens tokens = selfAttention ? Tokens::All : Tokens::Self;
			const Block reads = selfAttention ? Repeat(2, {SelfAttention{Tokens::All, 2}})
											  : Repeat(2, {CrossAttention{Tokens::Self, Tokens::InputEntities, 2}});
			config.networks.sharedHead.encoder =
				EncoderPlan{.width = 8, .layers = {reads, Repeat(2, {FeedForward{tokens, 12, activation}})}};
			config.policyUpdate.useFisherPenalty->gradientProbe = true;
			config.policyUpdate.useFisherPenalty->control = FisherControlMode::Adaptive;
			config.policyUpdate.useFisherPenalty->rowsPerBatch = 4;
			config.compute.trainingPrecision =
				device.is_cuda() ? RocketForge::TrainingPrecision::BF16 : RocketForge::TrainingPrecision::FP32;
			config.rollout.batchSize = 7;
			config.rollout.microBatchSize = 3;
			config.PPO().epochs = 1;
			torch::manual_seed(91);
			PPOLearner learner(Layout::Width(1), 3, config, device);
			ExperienceBuffer experience(19, device);
			auto& batch = experience.data;
			batch.states = torch::randn({7, Layout::Width(1)}, device);
			batch.actionMasks = torch::ones({7, 3}, torch::TensorOptions().device(device).dtype(torch::kBool));
			batch.actions = torch::zeros({7}, torch::TensorOptions().device(device).dtype(torch::kLong));
			batch.logProbs = torch::full({7}, -std::log(3.f), device);
			batch.targetValues = torch::randn({7}, device);
			batch.advantages = torch::randn({7}, device);

			auto* shared = learner.Networks().SharedHead();
			std::vector<Tensor> hidden;
			auto tapped = shared->ForwardWithActivations(batch.states, hidden);
			ASSERT_TRUE(torch::allclose(tapped, shared->Forward(batch.states), 1e-4, 2e-5));
			ASSERT_EQ(hidden.size(), 3);
			ASSERT_EQ(hidden[0].size(-1), 12);
			ASSERT_EQ(hidden.back().size(-1), config.networks.sharedHead.layerSizes.back());
			ASSERT_EQ(hidden[0].size(1), selfAttention ? Layout::CarSlots(Layout::Width(1)) + 2 : 1);

			Report report;
			torch::manual_seed(93);
			learner.Learn(experience, report, false);
			ASSERT_EQ(report["Debug/Fisher Sites"], 4);
			ASSERT_GT(report["Debug/Fisher Grad Norm Penalty"], 0);
			ASSERT_GT(report["Debug/Fisher Grad Norm PPO"], 0);
			for (Model* model : {learner.Networks().SharedHead(), &learner.Networks().Policy()})
				ASSERT_TRUE(model->CopyParams().isfinite().all().item<bool>());

			config.rollout.microBatchSize = config.rollout.batchSize;
			torch::manual_seed(91);
			PPOLearner whole(Layout::Width(1), 3, config, device);
			ExperienceBuffer sameShuffle(19, device);
			sameShuffle.data = experience.data;
			Report wholeReport;
			torch::manual_seed(93);
			whole.Learn(sameShuffle, wholeReport, false);
			const double tolerance = config.compute.trainingPrecision == RocketForge::TrainingPrecision::BF16 ? 5e-3 : 1e-3;
			ExpectSameFisherUpdate(wholeReport, report, config.policyUpdate.useFisherPenalty->rowsPerBatch, tolerance);
		}
	}
}

TEST(FisherPenalty, EachEstimatorMatchesTheExactActionExpectationOnFiftyThousandRows) {
	auto config = DenseConfig();
	config.networks.inference.temperature = 1.4f;
	config.networks.inference.minActionProbability = .07f;
	config.policyUpdate.useFisherPenalty->coefficient = 1.f;
	PPOLearner learner(2, 3, config, torch::kCPU);
	auto* actor = &learner.Networks().Policy();
	const auto params = actor->parameters();
	{
		torch::NoGradGuard guard;
		params[0].copy_(torch::eye(2));
		params[1].zero_();
		params[2].copy_(torch::tensor({{.5f, -.25f}, {3.f, 2.f}, {-.6f, .4f}}));
		params[3].zero_();
	}

	const auto state = torch::tensor({{.7f, 1.1f}});
	const auto mask = torch::tensor({{true, false, true}});
	const auto logits = actor->Forward(state).detach();
	const auto soft = PolicyProbsFromLogits(logits, mask, config.networks.inference.temperature, 0)[0];
	const auto probs = PolicyProbsFromLogits(logits, mask, config.networks.inference.temperature, config.networks.inference.minActionProbability)[0];
	const auto weights = params[2].detach();
	const auto averageWeight = torch::matmul(soft, weights);
	Tensor expectedChannels = torch::zeros({2}, torch::kDouble);
	for (int action : {0, 2}) {
		const auto gradient = (weights[action] - averageWeight) * soft[action] * (1 - 2 * config.networks.inference.minActionProbability)
			/ (config.networks.inference.temperature * probs[action]);
		expectedChannels += (state[0] * gradient).square().to(torch::kDouble) * probs[action].item<double>();
	}
	const double expected = expectedChannels.sum().item<double>();
	const double expectedMax = expectedChannels.max().item<double>();

	constexpr int64_t batchRows = 50'000;
	config.policyUpdate.useFisherPenalty->rowsPerBatch = 12'800;
	for (FisherEstimator estimator : {FisherEstimator::SampledAction, FisherEstimator::ActionProjection}) {
		SCOPED_TRACE(FISHER_ESTIMATOR_NAMES.NameOf(estimator));
		config.policyUpdate.useFisherPenalty->estimator = estimator;
		torch::manual_seed(97);
		FisherPenalty fisher(learner.Networks(), config, config.policyUpdate.useFisherPenalty->coefficient);
		fisher.BackwardBatch(state.expand({batchRows, 2}), mask.expand({batchRows, 3}));

		Report report;
		fisher.ReportMetrics(report, "unused");
		ASSERT_EQ(report["Debug/Fisher Sites"], 1);
		ASSERT_EQ(report["Debug/Fisher Rows"], config.policyUpdate.useFisherPenalty->rowsPerBatch);
		ASSERT_NEAR(report["Debug/Fisher P"], expected, expected * .025);
		ASSERT_NEAR(report["Optimizer/Fisher Max Channel KL"], expectedMax / 2, expectedMax * .0125);
		ASSERT_NEAR(report["Debug/Fisher Peak Ratio"], expectedMax / expectedChannels.mean().item<double>(), .05);
		ASSERT_EQ(report["Debug/Fisher Peak Ratio"], report["Debug/Fisher Peak Ratio Site 0"]);
		ASSERT_EQ(report["Debug/Fisher Peak Site"], 0);
	}
}

TEST(FisherPenalty, FixedDrawDoubleBackwardMatchesParameterFiniteDifference) {
	auto config = DenseConfig();
	config.networks.policy.activationType = ModelActivationType::TANH;
	config.policyUpdate.useFisherPenalty->coefficient = .2f;
	// Finite differences recompute projection weights, which the training gradient holds fixed; a fixed draw holds still.
	config.policyUpdate.useFisherPenalty->estimator = FisherEstimator::SampledAction;
	torch::manual_seed(81);
	PPOLearner learner(2, 3, config, torch::kCPU);
	Tensor obs = torch::tensor({{.3f, -.8f}});
	Tensor mask = torch::tensor({{true, false, true}});
	auto parameter = learner.Networks().Policy().parameters()[2];
	auto score = [&] {
		torch::manual_seed(42);
		FisherPenalty fisher(learner.Networks(), config, config.policyUpdate.useFisherPenalty->coefficient);
		fisher.BackwardBatch(obs, mask);
		Report report;
		fisher.ReportMetrics(report, "unused");
		return report["Optimizer/Fisher Penalty"];
	};
	score();
	const double gradient = parameter.grad()[0][0].item<double>();
	const float original = parameter[0][0].item<float>();
	constexpr float delta = .001f;
	auto perturbedScore = [&](float change) {
		{
			torch::NoGradGuard guard;
			parameter[0][0].fill_(original + change);
		}
		return score();
	};
	const double plus = perturbedScore(delta);
	const double minus = perturbedScore(-delta);
	ASSERT_GT(std::abs(gradient), 1e-5);
	ASSERT_NEAR(gradient, (plus - minus) / (2 * delta), 2e-5);
}

TEST(FisherPenalty, SharpPolicyWithoutExplorationFloorMatchesLogSoftmaxGradient) {
	auto config = DenseConfig();
	config.networks.inference.minActionProbability = 0;
	config.policyUpdate.useFisherPenalty->coefficient = 1;
	PPOLearner learner(2, 3, config, torch::kCPU);
	Model* actor = &learner.Networks().Policy();
	const auto parameters = actor->parameters();
	{
		torch::NoGradGuard guard;
		parameters[0].copy_(torch::eye(2));
		parameters[1].zero_();
		parameters[2].copy_(torch::tensor({{2.f, -1.f}, {1.f, -.4f}, {-.4f, .3f}}));
		parameters[3].copy_(torch::tensor({0.f, -60.f, 0.f}));
	}

	// The middle action is legal but has probability around 1e-27. Its logit still has a finite second derivative.
	const Tensor observations = torch::tensor({{.4f, 1.2f}}).expand({32, 2});
	const Tensor mask = torch::ones({32, 3}, torch::kBool);
	std::vector<Tensor> hidden;
	const Tensor logProbs = actor->ForwardWithActivations(observations, hidden).log_softmax(-1);
	torch::manual_seed(83);
	const Tensor signs = torch::randint(0, 2, {32, 3}, torch::kFloat32) * 2 - 1;
	const Tensor weights = logProbs.detach().exp().sqrt() * signs;
	const auto gradients = torch::autograd::grad({(weights * logProbs).sum()}, hidden, {}, true, true);
	const Tensor expectedScore = (gradients.front() * hidden.front()).square().sum(1).mean();
	const auto expected = torch::autograd::grad({expectedScore}, parameters);

	torch::manual_seed(83);
	FisherPenalty fisher(learner.Networks(), config, config.policyUpdate.useFisherPenalty->coefficient);
	fisher.BackwardBatch(observations, mask);
	Report report;
	fisher.ReportMetrics(report, "unused");
	ASSERT_NEAR(report["Debug/Fisher P"], expectedScore.item<double>(), 1e-5);
	for (size_t i = 0; i < parameters.size(); ++i)
		ASSERT_TRUE(torch::allclose(parameters[i].grad(), expected[i], 1e-5, 1e-7)) << i;
}

TEST(FisherPenalty, GradientShareComparesWholeOptimizerBatchesForAnySplit) {
	auto config = DenseConfig();
	config.networks.policy.layerSizes = {6};
	config.networks.policy.activationType = ModelActivationType::TANH;
	config.policyUpdate.useFisherPenalty->gradientProbe = true;
	config.policyUpdate.useFisherPenalty->coefficient = .05f;
	config.policyUpdate.useFisherPenalty->rowsPerBatch = 11;
	torch::manual_seed(61);
	PPOLearner learner(3, 4, config, torch::kCPU);
	constexpr int64_t batchRows = 64;
	const auto obs = torch::randn({batchRows, 3});
	const auto mask = torch::ones({batchRows, 4}, torch::kBool);
	const auto weights = torch::randn({4});
	auto* actor = &learner.Networks().Policy();
	const auto params = actor->parameters();

	const auto run = [&](int64_t chunk, bool primary, bool penalty) {
		for (auto parameter : params)
			parameter.mutable_grad() = Tensor();

		torch::manual_seed(5);
		FisherPenalty fisher(learner.Networks(), config, config.policyUpdate.useFisherPenalty->coefficient);
		if (penalty)
			fisher.BackwardBatch(obs, mask);
		for (int64_t offset = 0; offset < batchRows; offset += chunk) {
			const int64_t count = std::min(chunk, batchRows - offset);
			const Tensor rows = obs.narrow(0, offset, count);
			if (primary)
				((actor->Forward(rows) * weights).sum() / batchRows).backward();
		}

		fisher.EndBatch();
		Report report;
		fisher.ReportMetrics(report, "Primary");

		std::vector<Tensor> norms;
		for (const auto& parameter : params)
			norms.push_back(parameter.grad().norm());
		return std::make_pair(report, torch::stack(norms).norm().item<double>());
	};

	const double penaltyNorm = run(batchRows, false, true).second;
	const double primaryNorm = run(batchRows, true, false).second;
	for (int64_t chunk : {batchRows, int64_t{16}, int64_t{5}}) {
		SCOPED_TRACE(chunk);
		const Report report = run(chunk, true, true).first;
		ASSERT_EQ(report["Debug/Fisher Rows"], 11);
		ASSERT_NEAR(report["Primary"], primaryNorm, primaryNorm * 1e-4);
		ASSERT_NEAR(report["Debug/Fisher Grad Norm Penalty"], penaltyNorm, penaltyNorm * 1e-4);
		ASSERT_NEAR(report["Optimizer/Fisher Grad Share"], penaltyNorm / primaryNorm, penaltyNorm / primaryNorm * 1e-4);
	}
}

TEST(FisherPenalty, EstimatorsAgreeOnTheExpectedGradient) {
	auto config = DenseConfig();
	config.networks.policy.layerSizes = {4};
	config.networks.policy.activationType = ModelActivationType::TANH;
	config.policyUpdate.useFisherPenalty->coefficient = 1.f;
	constexpr int64_t rows = 50'000;
	config.policyUpdate.useFisherPenalty->rowsPerBatch = rows;
	torch::manual_seed(71);
	PPOLearner learner(2, 3, config, torch::kCPU);
	const auto obs = torch::tensor({{.4f, -.9f}}).expand({rows, 2});
	const auto mask = torch::tensor({{true, true, true}}).expand({rows, 3});
	const auto params = learner.Networks().Policy().parameters();

	const auto gradient = [&](FisherEstimator estimator) {
		config.policyUpdate.useFisherPenalty->estimator = estimator;
		for (auto parameter : params)
			parameter.mutable_grad() = Tensor();

		torch::manual_seed(3);
		FisherPenalty fisher(learner.Networks(), config, config.policyUpdate.useFisherPenalty->coefficient);
		fisher.BackwardBatch(obs, mask);

		std::vector<Tensor> parts;
		for (const auto& parameter : params)
			parts.push_back(parameter.grad().flatten());
		return torch::cat(parts);
	};

	// Each estimator averages one draw per row, so 50,000 copies of a row approach the same expected gradient.
	const Tensor sampled = gradient(FisherEstimator::SampledAction);
	const Tensor projected = gradient(FisherEstimator::ActionProjection);
	ASSERT_GT(projected.norm().item<double>(), 0);
	ASSERT_LT((projected - sampled).norm().item<double>(), .03 * sampled.norm().item<double>());
}

TEST(FisherPenalty, ChunkSizeBoundsMemoryWithoutChangingThePenalty) {
	auto config = DenseConfig();
	config.networks.policy.layerSizes = {6};
	config.networks.policy.activationType = ModelActivationType::TANH;
	config.policyUpdate.useFisherPenalty->coefficient = .05f;
	config.policyUpdate.useFisherPenalty->rowsPerBatch = 40;
	torch::manual_seed(67);
	PPOLearner learner(3, 4, config, torch::kCPU);
	const auto obs = torch::randn({64, 3});
	const auto mask = torch::ones({64, 4}, torch::kBool);
	const auto params = learner.Networks().Policy().parameters();

	const auto run = [&](int64_t rowsPerChunk) {
		config.policyUpdate.useFisherPenalty->rowsPerChunk = rowsPerChunk;
		for (auto parameter : params)
			parameter.mutable_grad() = Tensor();

		torch::manual_seed(9);
		FisherPenalty fisher(learner.Networks(), config, config.policyUpdate.useFisherPenalty->coefficient);
		fisher.BackwardBatch(obs, mask);
		Report report;
		fisher.ReportMetrics(report, "unused");

		std::vector<Tensor> gradients;
		for (const auto& parameter : params)
			gradients.push_back(parameter.grad().flatten());
		return std::make_tuple(report["Optimizer/Fisher Penalty"], report["Debug/Fisher Rows"], torch::cat(gradients));
	};

	const auto [wholeTerm, wholeRows, wholeGradients] = run(512);
	const auto [chunkedTerm, chunkedRows, chunkedGradients] = run(7);
	ASSERT_EQ(wholeRows, 40);
	ASSERT_EQ(chunkedRows, 40);
	ASSERT_NEAR(chunkedTerm, wholeTerm, wholeTerm * 1e-5);
	ASSERT_TRUE(torch::allclose(chunkedGradients, wholeGradients, 1e-5, 1e-8));
}

TEST(FisherPenalty, MillionRowBatchUsesOnlyTheSelectedRowsRandomDraws) {
	auto config = DenseConfig();
	PPOLearner learner(2, 3, config, torch::kCPU);
	const Tensor state = torch::tensor({{.4f, -.9f}});
	const Tensor mask = torch::tensor({{true, false, true}});
	for (auto estimator : {FisherEstimator::SampledAction, FisherEstimator::ActionProjection}) {
		config.policyUpdate.useFisherPenalty->estimator = estimator;
		const auto run = [&](int64_t batchRows) {
			FisherPenalty fisher(learner.Networks(), config, config.policyUpdate.useFisherPenalty->coefficient);
			torch::manual_seed(17);
			fisher.BackwardBatch(state.expand({batchRows, 2}), mask.expand({batchRows, 3}));
			Report report;
			fisher.ReportMetrics(report, "unused");
			return std::make_pair(report["Debug/Fisher Rows"], torch::rand({8}));
		};
		const auto reference = run(config.policyUpdate.useFisherPenalty->rowsPerBatch);
		const auto large = run(1'000'000);
		ASSERT_EQ(large.first, config.policyUpdate.useFisherPenalty->rowsPerBatch);
		ASSERT_TRUE(torch::equal(large.second, reference.second));
	}
}

TEST(FisherPenalty, SelfAttentionScoreMatchesAChannelGateSharedByAllTokens) {
	namespace Layout = RocketForge::EntityObsLayout;
	auto config = DenseConfig();
	config.networks.policy.layerSizes.clear();
	using namespace RocketForge::Entity;
	config.networks.policy.encoder = EncoderPlan{
		.width = 8,
		.layers = {Repeat(2, {SelfAttention{Tokens::All, 2}}), FeedForward{Tokens::All, 8}},
	};
	// The expected score reproduces one sampled action's gradient.
	config.policyUpdate.useFisherPenalty->estimator = FisherEstimator::SampledAction;
	torch::manual_seed(13);
	PPOLearner learner(Layout::Width(1), 3, config, torch::kCPU);
	auto obs = torch::randn({1, Layout::Width(1)});
	obs.slice(1, -Layout::CarSlots(Layout::Width(1))).fill_(1);
	auto mask = torch::ones({1, 3}, torch::kBool);
	auto* actor = &learner.Networks().Policy();
	auto probs = PolicyProbsFromLogits(actor->Forward(obs), mask, config.networks.inference.temperature, config.networks.inference.minActionProbability);
	torch::manual_seed(15);
	const double draw = torch::rand({1}).item<double>();
	const int action = (probs.detach().cumsum(1) <= draw).sum().item<int>();
	probs[0][action].log().backward();

	// Scaling a column of the down-projection gates that channel simultaneously at every token.
	auto weight = actor->named_parameters()["seq.entity_encoder.layer_2_down.weight"];
	const double expected = (weight.detach() * weight.grad()).sum(0).square().sum().item<double>();
	ASSERT_GT(expected, 0);
	torch::manual_seed(15);
	FisherPenalty fisher(learner.Networks(), config, config.policyUpdate.useFisherPenalty->coefficient);
	fisher.BackwardBatch(obs, mask);
	Report report;
	fisher.ReportMetrics(report, "unused");
	ASSERT_NEAR(report["Debug/Fisher P"], expected, expected * 2e-4);
}

TEST(FisherPenalty, EntityActorHandlesUnevenMicrobatches) {
	for (const bool useSwiGLU : {false, true}) {
		SCOPED_TRACE(testing::Message() << "SwiGLU=" << useSwiGLU);
		CheckAttention(torch::kCPU, useSwiGLU);
	}
}

TEST(FisherPenalty, CudaEntityActorSupportsDoubleBackward) {
	ROCKETFORGE_REQUIRE_CUDA();

	for (const bool useSwiGLU : {false, true}) {
		SCOPED_TRACE(testing::Message() << "SwiGLU=" << useSwiGLU);
		CheckAttention(torch::Device(torch::kCUDA), useSwiGLU);
	}
}

TEST(FisherPenalty, DefaultTransferCompletesFiftyThousandRowsInTwentyFourSteps) {
	torch::manual_seed(551);
	auto config = DenseConfig();
	config.networks.policy.layerSizes = {16};
	config.networks.policy.activationType = ModelActivationType::TANH;
	config.policyUpdate.useFisherPenalty->gradientProbe = true;
	PPOLearner teacher(4, 5, config, torch::kCPU), student(4, 5, config, torch::kCPU);
	auto& old = teacher.Networks();
	TransferLearnConfig transfer;
	const auto obs = torch::randn({transfer.batchSize, 4});
	const auto mask = torch::ones({transfer.batchSize, 5}, torch::kBool);
	Report report;
	student.TransferLearn(old, obs, obs, mask, mask, {}, report, transfer);
	ASSERT_EQ(report["Transfer/Supervised Rows"], 50'000);
	ASSERT_EQ(report["Transfer/Optimizer Steps"], 24);
	ASSERT_EQ(report["Debug/Fisher Rows"], config.policyUpdate.useFisherPenalty->rowsPerBatch);
	ASSERT_GT(report["Debug/Fisher Grad Norm Transfer"], 0);
	ASSERT_GT(report["Optimizer/Fisher Grad Share"], 0);
	ASSERT_NEAR(report["Optimizer/Fisher Penalty"], config.policyUpdate.useFisherPenalty->coefficient * report["Debug/Fisher P"], 1e-10);
}

TEST(FisherPenalty, TransferMicrobatchSizePreservesSampleAndControllerDecision) {
	auto config = DenseConfig();
	config.networks.policy.activationType = ModelActivationType::TANH;
	config.policyUpdate.useFisherPenalty->gradientProbe = true;
	config.policyUpdate.useFisherPenalty->control = FisherControlMode::Adaptive;
	config.policyUpdate.useFisherPenalty->rowsPerBatch = 11;
	torch::manual_seed(89);
	PPOLearner teacher(3, 4, config, torch::kCPU);
	auto& old = teacher.Networks();
	const Tensor obs = torch::randn({53, 3});
	const Tensor studentMask = torch::rand({53, 4}) > .25;
	const Tensor teacherMask = torch::ones_like(studentMask);
	teacherMask.slice(0, 0, 7).fill_(false);
	for (auto estimator : {FisherEstimator::SampledAction, FisherEstimator::ActionProjection}) {
		config.policyUpdate.useFisherPenalty->estimator = estimator;
		const auto run = [&](int64_t microBatchSize) {
			torch::manual_seed(97);
			PPOLearner student(3, 4, config, torch::kCPU);
			TransferLearnConfig transfer;
			transfer.epochs = 1;
			transfer.stepsPerEpoch = 2;
			transfer.microBatchSize = microBatchSize;
			Report report;
			student.TransferLearn(old, obs, obs, studentMask, teacherMask, {}, report, transfer);
			return report;
		};
		const Report whole = run(53);
		const Report split = run(3);
		ExpectSameFisherUpdate(whole, split, config.policyUpdate.useFisherPenalty->rowsPerBatch);
	}
}

TEST(FisherPenalty, TransferRegularizesStudentEvenWhenOnlyOneLabelIsShared) {
	auto config = DenseConfig();
	config.policyUpdate.useFisherPenalty->gradientProbe = true;
	torch::manual_seed(23);
	PPOLearner teacher(2, 2, config, torch::kCPU);
	auto& old = teacher.Networks();
	auto teacherBefore = old.Policy().CopyParams();
	auto obs = torch::randn({7, 2});
	auto studentMasks = torch::ones({7, 3}, torch::kBool);
	auto teacherMasks = torch::ones({7, 2}, torch::kBool);
	auto map = torch::tensor({0, -1, -1}, torch::kLong).repeat({7, 1});
	map[0].fill_(-1);
	TransferLearnConfig transfer;
	transfer.epochs = 1;
	transfer.stepsPerEpoch = 1;
	transfer.microBatchSize = 4;
	const RocketForge::FisherPenaltyConfig fisher = *config.policyUpdate.useFisherPenalty;
	for (float coefficient : {0.f, fisher.coefficient}) {
		torch::manual_seed(17);
		config.policyUpdate.useFisherPenalty.reset();
		if (coefficient > 0)
			config.policyUpdate.useFisherPenalty = fisher;
		PPOLearner student(2, 3, config, torch::kCPU);
		auto before = student.Networks().Policy().CopyParams();
		auto criticBefore = student.Networks().Critic()->CopyParams();
		Report report;
		student.TransferLearn(old, obs, obs, studentMasks, teacherMasks, map, report, transfer);
		ASSERT_EQ(report["Transfer/Learn Loss"], 0);
		ASSERT_EQ(report["Transfer/Supervised Rows"], 6);
		ASSERT_EQ(report["Transfer/Optimizer Steps"], 1);
		ASSERT_EQ(report.Has("Debug/Fisher P"), coefficient > 0);
		if (coefficient > 0) {
			ASSERT_GT(report["Debug/Fisher Grad Norm Penalty"], 0);
			ASSERT_NEAR(report["Debug/Fisher Grad Norm Transfer"], 0, 1e-8);
		}

		ASSERT_EQ(torch::equal(before, student.Networks().Policy().CopyParams()), coefficient == 0);
		ASSERT_TRUE(torch::equal(criticBefore, student.Networks().Critic()->CopyParams()));
		ASSERT_TRUE(torch::equal(teacherBefore, old.Policy().CopyParams()));
	}
}
