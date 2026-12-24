#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RocketForgeLearner/Optimizers/Muon.h>
#include <RocketForgeLearner/Training/TrainableGroup.h>
#include <torch/optim/adamw.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>

namespace {
	constexpr float TEST_LEARNING_RATE = 1e-2f;
	constexpr int NEWTON_SCHULZ_STEPS = RocketForge::MuonConfig{}.newtonSchulzSteps;

	void ExpectSingularValuesNearOne(const torch::Tensor& matrix) {
		torch::Tensor singularValues = torch::linalg_svdvals(matrix);
		ASSERT_TRUE((singularValues > 0.5f).all().item<bool>()) << singularValues;
		ASSERT_TRUE((singularValues < 1.5f).all().item<bool>()) << singularValues;
	}

	torch::Tensor MakeMatrix(int64_t rows, int64_t cols) {
		return torch::randn({ rows, cols }).requires_grad_(true);
	}

	torch::Tensor CloneMatrix(const torch::Tensor& matrix) {
		return matrix.detach().clone().requires_grad_(true);
	}

	void StepWithGradient(RocketForge::Muon& muon, torch::Tensor& matrix, const torch::Tensor& gradient) {
		matrix.mutable_grad() = gradient.clone();
		muon.Step();
	}

	RocketForge::Model MakeModel(std::vector<int> layerSizes, bool addOutputLayer, bool readsObservation, bool attention = false) {
		RocketForge::PartialModelConfig partialConfig = {};
		partialConfig.layerSizes = std::move(layerSizes);
		partialConfig.addOutputLayer = addOutputLayer;

		RocketForge::ModelConfig config(partialConfig);
		config.readsObservation = readsObservation;

		if (attention) {
			using namespace RocketForge::Entity;
			config.encoder = EncoderPlan{.width = 8, .layers = {CrossAttention{Tokens::Self, Tokens::Field, 2}}};
		}
		config.numInputs = attention ? RocketForge::EntityObsLayout::Width(1) : 6;
		config.numOutputs = 4;
		return RocketForge::Model("policy", config, torch::Device(torch::kCPU));
	}
}

TEST(Muon, OrthogonalizeBringsSingularValuesNearOne) {
	torch::manual_seed(0);

	torch::Tensor result = RocketForge::Muon::Orthogonalize(torch::randn({8, 16}), NEWTON_SCHULZ_STEPS);

	ExpectSingularValuesNearOne(result);
}

TEST(Muon, OrthogonalizeKeepsTheShapeOfTallMatrices) {
	torch::manual_seed(0);

	torch::Tensor result = RocketForge::Muon::Orthogonalize(torch::randn({16, 8}), NEWTON_SCHULZ_STEPS);

	ASSERT_EQ(result.sizes(), torch::IntArrayRef({ 16, 8 }));
	ExpectSingularValuesNearOne(result);
}

TEST(Muon, StepIsInvariantToGradientScale) {
	torch::manual_seed(0);
	torch::Tensor smallGradMatrix = MakeMatrix(8, 8);
	torch::Tensor largeGradMatrix = CloneMatrix(smallGradMatrix);
	torch::Tensor gradient = torch::randn({ 8, 8 });

	RocketForge::Muon smallGradMuon({smallGradMatrix}, RocketForge::MuonConfig{});
	RocketForge::Muon largeGradMuon({largeGradMatrix}, RocketForge::MuonConfig{});
	smallGradMuon.SetLearningRate(TEST_LEARNING_RATE);
	largeGradMuon.SetLearningRate(TEST_LEARNING_RATE);

	StepWithGradient(smallGradMuon, smallGradMatrix, gradient);
	StepWithGradient(largeGradMuon, largeGradMatrix, gradient * 1000);

	ASSERT_TRUE(torch::allclose(smallGradMatrix, largeGradMatrix, 0, 1e-4));
}

TEST(Muon, StepClearsGradients) {
	torch::manual_seed(0);
	torch::Tensor matrix = MakeMatrix(8, 8);

	RocketForge::Muon muon({matrix}, RocketForge::MuonConfig{});
	muon.SetLearningRate(TEST_LEARNING_RATE);
	StepWithGradient(muon, matrix, torch::randn({ 8, 8 }));

	ASSERT_FALSE(matrix.grad().defined());
}

TEST(Muon, SaveLoadRoundTripsMomentum) {
	torch::manual_seed(0);
	torch::Tensor matrixA = MakeMatrix(8, 8);

	RocketForge::Muon muonA({matrixA}, RocketForge::MuonConfig{});
	muonA.SetLearningRate(TEST_LEARNING_RATE);
	StepWithGradient(muonA, matrixA, torch::randn({ 8, 8 }));

	torch::serialize::OutputArchive savedArchive;
	muonA.Save(savedArchive);
	std::stringstream stream;
	savedArchive.save_to(stream);

	torch::Tensor matrixB = CloneMatrix(matrixA);
	RocketForge::Muon muonB({matrixB}, RocketForge::MuonConfig{});
	muonB.SetLearningRate(TEST_LEARNING_RATE);

	torch::serialize::InputArchive loadedArchive;
	loadedArchive.load_from(stream);
	ASSERT_TRUE(muonB.Load(loadedArchive));

	torch::Tensor gradient = torch::randn({ 8, 8 });
	StepWithGradient(muonA, matrixA, gradient);
	StepWithGradient(muonB, matrixB, gradient);

	ASSERT_TRUE(torch::allclose(matrixA, matrixB, 0, 1e-6));
}

TEST(Muon, LoadRejectsMismatchedShapes) {
	torch::manual_seed(0);
	RocketForge::Muon savedMuon({MakeMatrix(8, 8)}, RocketForge::MuonConfig{});

	torch::serialize::OutputArchive savedArchive;
	savedMuon.Save(savedArchive);
	std::stringstream stream;
	savedArchive.save_to(stream);

	RocketForge::Muon loadedMuon({MakeMatrix(4, 4)}, RocketForge::MuonConfig{});
	torch::serialize::InputArchive loadedArchive;
	loadedArchive.load_from(stream);

	ASSERT_FALSE(loadedMuon.Load(loadedArchive));
}

TEST(Muon, DenseModelsKeepTheirMatrixPartition) {
	// Muon takes the projections in [first, end): every hidden matrix, but never the observation input or the output layer.
	struct Case {
		const char* label;
		bool output, readsObservation;
		size_t first, end;
	};

	const Case cases[] = {
		{"standalone policy", true, true, 1, 3},
		{"policy behind shared features", true, false, 0, 3},
		{"shared head", false, true, 1, 3},
		{"critic behind a value trunk", true, false, 0, 3},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		auto model = MakeModel({8, 8, 8}, testCase.output, testCase.readsObservation);
		std::vector<torch::Tensor> projections;
		for (const auto& module : model.seq->children())
			if (auto* linear = module->as<torch::nn::LinearImpl>())
				projections.push_back(linear->weight);

		const auto matrices = RocketForge::SelectMuonMatrices(model.Parameters());
		ASSERT_EQ(matrices.size(), testCase.end - testCase.first);
		for (size_t i = testCase.first; i < testCase.end; ++i)
			EXPECT_TRUE(matrices[i - testCase.first].is_same(projections[i]));
	}
}

TEST(Muon, FirstDenseMatrixAfterAnEntityEncoderUsesMuon) {
	const bool addOutputLayer = true;
	const bool readsObservation = true;
	const bool attention = true;
	auto model = MakeModel({8}, addOutputLayer, readsObservation, attention);
	const auto matrices = RocketForge::SelectMuonMatrices(model.Parameters());
	ASSERT_EQ(matrices.size(), 1);
	ASSERT_TRUE(matrices[0].is_same(model.seq->at<torch::nn::LinearImpl>(1).weight));
}
