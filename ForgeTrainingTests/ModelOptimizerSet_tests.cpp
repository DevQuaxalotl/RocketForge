#include <gtest/gtest.h>

#include "TestSupport.h"

#include <GigaLearnCPP/Optimizers/ModelOptimizer.h>

namespace {
	constexpr float TEST_GRADIENT = 1e-5f;
	constexpr float TEST_LEARNING_RATE = 1e-2f;

	GGL::ModelConfig MakeTinyModelConfig() {
		GGL::PartialModelConfig partialConfig = {};
		partialConfig.layerSizes = { 4 };

		GGL::ModelConfig config = partialConfig;
		config.numInputs = 3;
		config.numOutputs = 1;
		return config;
	}

	std::unique_ptr<GGL::Model> MakeTinyModel() {
		return std::make_unique<GGL::Model>("policy", MakeTinyModelConfig(), torch::Device(torch::kCPU));
	}

	/** Steps with a constant gradient and returns how far the first weight moved. */
	float StepWithConstantGradient(GGL::ModelOptimizerSet& optimizers, GGL::Model& model) {
		std::vector<torch::Tensor> parameters = model.parameters();
		for (torch::Tensor& parameter : parameters)
			parameter.mutable_grad() = torch::full_like(parameter, TEST_GRADIENT);

		const float before = parameters[0].flatten()[0].item<float>();
		optimizers.Step(model);
		const float after = parameters[0].flatten()[0].item<float>();

		return before - after;
	}

	float FirstStepWithEpsilon(float adamEpsilon) {
		std::unique_ptr<GGL::Model> model = MakeTinyModel();
		GGL::ModelSet models;
		models.Add(model.get());

		GGL::ModelOptimizerSettings settings;
		settings.adamEpsilon = adamEpsilon;

		GGL::ModelOptimizerSet optimizers;
		optimizers.Attach(models, settings);
		optimizers.SetLearningRate(*model, TEST_LEARNING_RATE);

		return StepWithConstantGradient(optimizers, *model);
	}
}

TEST(ModelOptimizerSet, AdamEpsilonScalesTheStep) {
	// A first Adam step moves a weight by lr * g / (|g| + eps).
	const float stepDefault = FirstStepWithEpsilon(GGL::ModelOptimizerSettings{}.adamEpsilon);
	const float stepLarge = FirstStepWithEpsilon(1e-5f);

	ASSERT_NEAR(stepDefault, 9.99e-3f, 1e-5f);
	ASSERT_NEAR(stepLarge, 5.0e-3f, 1e-5f);
}

TEST(ModelOptimizerSet, LoadKeepsTheConfiguredAdamEpsilon) {
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("ModelOptimizerSetLoad");

	std::unique_ptr<GGL::Model> savedModel = MakeTinyModel();
	GGL::ModelSet savedModels;
	savedModels.Add(savedModel.get());

	GGL::ModelOptimizerSet savedOptimizers;
	savedOptimizers.Attach(savedModels, GGL::ModelOptimizerSettings{});
	savedOptimizers.SetLearningRate(*savedModel, TEST_LEARNING_RATE);
	StepWithConstantGradient(savedOptimizers, *savedModel);
	savedOptimizers.Save(savedModels, folder);

	std::unique_ptr<GGL::Model> loadedModel = MakeTinyModel();
	GGL::ModelSet loadedModels;
	loadedModels.Add(loadedModel.get());

	GGL::ModelOptimizerSettings largeEpsilon;
	largeEpsilon.adamEpsilon = 1e-5f;

	GGL::ModelOptimizerSet loadedOptimizers;
	loadedOptimizers.Attach(loadedModels, largeEpsilon);
	loadedOptimizers.Load(loadedModels, folder);
	loadedOptimizers.SetLearningRate(*loadedModel, TEST_LEARNING_RATE);

	// Constant gradients keep the bias-corrected moments at g, so every step equals the first-step formula.
	const float stepAfterLoad = StepWithConstantGradient(loadedOptimizers, *loadedModel);

	ASSERT_NEAR(stepAfterLoad, 5.0e-3f, 1e-5f);
}
