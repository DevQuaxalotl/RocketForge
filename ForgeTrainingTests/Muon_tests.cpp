#include <gtest/gtest.h>

#include "TestSupport.h"

#include <GigaLearnCPP/Optimizers/Muon.h>

namespace {
	constexpr float TEST_LEARNING_RATE = 1e-2f;
	constexpr int NEWTON_SCHULZ_STEPS = GGL::MuonConfig{}.newtonSchulzSteps;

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

	void StepWithGradient(GGL::Muon& muon, torch::Tensor& matrix, const torch::Tensor& gradient) {
		matrix.mutable_grad() = gradient.clone();
		muon.Step();
	}

	GGL::Model MakeModel(std::vector<int> layerSizes, bool addOutputLayer) {
		GGL::PartialModelConfig partialConfig = {};
		partialConfig.layerSizes = std::move(layerSizes);
		partialConfig.addOutputLayer = addOutputLayer;

		GGL::ModelConfig config = partialConfig;
		config.numInputs = 6;
		config.numOutputs = 4;
		return GGL::Model("policy", config, torch::Device(torch::kCPU));
	}
}

TEST(Muon, OrthogonalizeBringsSingularValuesNearOne) {
	torch::manual_seed(0);

	torch::Tensor result = GGL::Muon::Orthogonalize(torch::randn({ 8, 16 }), NEWTON_SCHULZ_STEPS);

	ExpectSingularValuesNearOne(result);
}

TEST(Muon, OrthogonalizeKeepsTheShapeOfTallMatrices) {
	torch::manual_seed(0);

	torch::Tensor result = GGL::Muon::Orthogonalize(torch::randn({ 16, 8 }), NEWTON_SCHULZ_STEPS);

	ASSERT_EQ(result.sizes(), torch::IntArrayRef({ 16, 8 }));
	ExpectSingularValuesNearOne(result);
}

TEST(Muon, StepIsInvariantToGradientScale) {
	torch::manual_seed(0);
	torch::Tensor smallGradMatrix = MakeMatrix(8, 8);
	torch::Tensor largeGradMatrix = CloneMatrix(smallGradMatrix);
	torch::Tensor gradient = torch::randn({ 8, 8 });

	GGL::Muon smallGradMuon({ smallGradMatrix }, GGL::MuonConfig{});
	GGL::Muon largeGradMuon({ largeGradMatrix }, GGL::MuonConfig{});
	smallGradMuon.SetLearningRate(TEST_LEARNING_RATE);
	largeGradMuon.SetLearningRate(TEST_LEARNING_RATE);

	StepWithGradient(smallGradMuon, smallGradMatrix, gradient);
	StepWithGradient(largeGradMuon, largeGradMatrix, gradient * 1000);

	ASSERT_TRUE(torch::allclose(smallGradMatrix, largeGradMatrix, 0, 1e-4));
}

TEST(Muon, StepClearsGradients) {
	torch::manual_seed(0);
	torch::Tensor matrix = MakeMatrix(8, 8);

	GGL::Muon muon({ matrix }, GGL::MuonConfig{});
	muon.SetLearningRate(TEST_LEARNING_RATE);
	StepWithGradient(muon, matrix, torch::randn({ 8, 8 }));

	ASSERT_FALSE(matrix.grad().defined());
}

TEST(Muon, SaveLoadRoundTripsMomentum) {
	torch::manual_seed(0);
	torch::Tensor matrixA = MakeMatrix(8, 8);

	GGL::Muon muonA({ matrixA }, GGL::MuonConfig{});
	muonA.SetLearningRate(TEST_LEARNING_RATE);
	StepWithGradient(muonA, matrixA, torch::randn({ 8, 8 }));

	torch::serialize::OutputArchive savedArchive;
	muonA.Save(savedArchive);
	std::stringstream stream;
	savedArchive.save_to(stream);

	torch::Tensor matrixB = CloneMatrix(matrixA);
	GGL::Muon muonB({ matrixB }, GGL::MuonConfig{});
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
	GGL::Muon savedMuon({ MakeMatrix(8, 8) }, GGL::MuonConfig{});

	torch::serialize::OutputArchive savedArchive;
	savedMuon.Save(savedArchive);
	std::stringstream stream;
	savedArchive.save_to(stream);

	GGL::Muon loadedMuon({ MakeMatrix(4, 4) }, GGL::MuonConfig{});
	torch::serialize::InputArchive loadedArchive;
	loadedArchive.load_from(stream);

	ASSERT_FALSE(loadedMuon.Load(loadedArchive));
}

TEST(Muon, SelectsOnlyHiddenMatrices) {
	struct Case {
		const char* label;
		std::vector<int> layerSizes;
		bool addOutputLayer;
		bool readsObservation;
		size_t expectedMatrices;
	};

	const Case cases[] = {
		{ "output layer, reads observation", { 8, 8, 8 }, true, true, 2 },
		{ "output layer, reads features", { 8, 8, 8 }, true, false, 3 },
		{ "single layer without output layer", { 8 }, false, true, 0 },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		GGL::Model model = MakeModel(testCase.layerSizes, testCase.addOutputLayer);

		std::vector<torch::Tensor> matrices = GGL::SelectMuonMatrices(model, testCase.readsObservation);

		ASSERT_EQ(matrices.size(), testCase.expectedMatrices);

		// The output layer has 4 rows and the observation layer 6 columns, so neither can pass for a hidden 8x8 layer.
		for (const torch::Tensor& matrix : matrices) {
			ASSERT_EQ(matrix.size(0), 8);
			if (testCase.readsObservation)
				ASSERT_EQ(matrix.size(1), 8);
		}
	}
}
