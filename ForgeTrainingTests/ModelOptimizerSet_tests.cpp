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

	/** A numOutputs of 0 builds the model without an output layer. */
	std::unique_ptr<GGL::Model> MakeModel(
		const char* name,
		std::vector<int> layerSizes,
		int numInputs,
		int numOutputs,
		GGL::ModelOptimType optimType)
	{
		GGL::PartialModelConfig partialConfig = {};
		partialConfig.layerSizes = std::move(layerSizes);
		partialConfig.optimType = optimType;
		partialConfig.addOutputLayer = numOutputs > 0;

		GGL::ModelConfig config = partialConfig;
		config.numInputs = numInputs;
		config.numOutputs = numOutputs;
		return std::make_unique<GGL::Model>(name, config, torch::Device(torch::kCPU));
	}

	/** A shared head with no hidden-to-hidden matrix, feeding a policy and a critic with one each. */
	struct TinyModelSet {
		std::unique_ptr<GGL::Model> sharedHead, policy, critic;
		GGL::ModelSet models;

		explicit TinyModelSet(GGL::ModelOptimType optimType) {
			const int noOutputLayer = 0;
			sharedHead = MakeModel("shared_head", { 8 }, 6, noOutputLayer, optimType);
			policy = MakeModel("policy", { 8, 8 }, 8, 4, optimType);
			critic = MakeModel("critic", { 8, 8 }, 8, 1, optimType);

			models.Add(sharedHead.get());
			models.Add(policy.get());
			models.Add(critic.get());
		}

		void CopyParametersFrom(TinyModelSet& other) {
			torch::NoGradGuard noGrad;
			for (GGL::Model* model : models) {
				std::vector<torch::Tensor> to = model->parameters();
				std::vector<torch::Tensor> from = other.models[model->modelName]->parameters();
				for (size_t i = 0; i < to.size(); i++)
					to[i].copy_(from[i]);
			}
		}

		std::vector<torch::Tensor> SnapshotParameters() {
			std::vector<torch::Tensor> snapshot;
			for (GGL::Model* model : models)
				for (const torch::Tensor& parameter : model->parameters())
					snapshot.push_back(parameter.detach().clone());
			return snapshot;
		}

		void SetGradients(const std::vector<torch::Tensor>& gradients) {
			size_t index = 0;
			for (GGL::Model* model : models)
				for (torch::Tensor& parameter : model->parameters())
					parameter.mutable_grad() = gradients[index++].clone();
		}

		std::vector<torch::Tensor> MakeGradients(bool random) {
			std::vector<torch::Tensor> gradients;
			for (const torch::Tensor& parameter : SnapshotParameters())
				gradients.push_back(random ? torch::randn_like(parameter) : torch::ones_like(parameter));
			return gradients;
		}
	};

	GGL::ModelOptimizerSet& AttachWithLearningRate(GGL::ModelOptimizerSet& optimizers, TinyModelSet& tiny) {
		optimizers.Attach(tiny.models, GGL::ModelOptimizerSettings{});
		for (GGL::Model* model : tiny.models)
			optimizers.SetLearningRate(*model, TEST_LEARNING_RATE);
		return optimizers;
	}

	/** Returns how many parameter tensors differ from the snapshot; flags every non-finite parameter as a failure. */
	size_t CountChangedParameters(TinyModelSet& tiny, const std::vector<torch::Tensor>& before) {
		std::vector<torch::Tensor> after = tiny.SnapshotParameters();
		size_t changed = 0;
		for (size_t i = 0; i < after.size(); i++) {
			if (!torch::isfinite(after[i]).all().item<bool>())
				ADD_FAILURE() << "parameter " << i << " is not finite";
			if (!torch::equal(after[i], before[i]))
				changed++;
		}
		return changed;
	}

	void ExpectStepChangesEveryParameter(GGL::ModelOptimizerSet& optimizers, TinyModelSet& tiny) {
		std::vector<torch::Tensor> before = tiny.SnapshotParameters();
		const bool randomGradients = false;
		tiny.SetGradients(tiny.MakeGradients(randomGradients));
		optimizers.StepAll(tiny.models);

		EXPECT_EQ(CountChangedParameters(tiny, before), before.size());
	}
}

TEST(ModelOptimizerSet, MuonUpdatesEveryParameter) {
	torch::manual_seed(0);
	TinyModelSet tiny(GGL::ModelOptimType::MUON);
	GGL::ModelOptimizerSet optimizers;
	AttachWithLearningRate(optimizers, tiny);

	ExpectStepChangesEveryParameter(optimizers, tiny);
}

TEST(ModelOptimizerSet, MuonTrainsAModelWithNoHiddenMatrix) {
	torch::manual_seed(0);
	TinyModelSet tiny(GGL::ModelOptimType::MUON);
	GGL::ModelOptimizerSet optimizers;
	AttachWithLearningRate(optimizers, tiny);

	std::vector<torch::Tensor> parameters = tiny.sharedHead->parameters();
	std::vector<torch::Tensor> before;
	for (torch::Tensor& parameter : parameters) {
		before.push_back(parameter.detach().clone());
		parameter.mutable_grad() = torch::ones_like(parameter);
	}

	optimizers.Step(*tiny.sharedHead);

	for (size_t i = 0; i < parameters.size(); i++)
		EXPECT_FALSE(torch::equal(parameters[i], before[i])) << "parameter " << i;
}

TEST(ModelOptimizerSet, LoadingAnotherOptimizersStateResetsInsteadOfFailing) {
	struct Case {
		const char* label;
		GGL::ModelOptimType savedType;
		GGL::ModelOptimType loadedType;
	};

	const Case cases[] = {
		{ "ADAM into MUON", GGL::ModelOptimType::ADAM, GGL::ModelOptimType::MUON },
		{ "MUON into ADAM", GGL::ModelOptimType::MUON, GGL::ModelOptimType::ADAM },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		torch::manual_seed(0);
		const std::filesystem::path folder = RocketForgeTests::TestTempDir("ModelOptimizerSetCrossLoad");

		TinyModelSet saved(testCase.savedType);
		GGL::ModelOptimizerSet savedOptimizers;
		AttachWithLearningRate(savedOptimizers, saved);
		ExpectStepChangesEveryParameter(savedOptimizers, saved);
		savedOptimizers.Save(saved.models, folder);

		// The learning rate is set before Load, so a reset optimizer has to keep it.
		TinyModelSet loaded(testCase.loadedType);
		GGL::ModelOptimizerSet loadedOptimizers;
		AttachWithLearningRate(loadedOptimizers, loaded);
		ASSERT_NO_THROW(loadedOptimizers.Load(loaded.models, folder));

		ExpectStepChangesEveryParameter(loadedOptimizers, loaded);
	}
}

TEST(ModelOptimizerSet, MuonSaveLoadRoundTrips) {
	torch::manual_seed(0);
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("ModelOptimizerSetMuonRoundTrip");
	const bool randomGradients = true;

	TinyModelSet original(GGL::ModelOptimType::MUON);
	GGL::ModelOptimizerSet originalOptimizers;
	AttachWithLearningRate(originalOptimizers, original);
	original.SetGradients(original.MakeGradients(randomGradients));
	originalOptimizers.StepAll(original.models);
	originalOptimizers.Save(original.models, folder);

	TinyModelSet restored(GGL::ModelOptimType::MUON);
	restored.CopyParametersFrom(original);
	GGL::ModelOptimizerSet restoredOptimizers;
	AttachWithLearningRate(restoredOptimizers, restored);
	restoredOptimizers.Load(restored.models, folder);

	std::vector<torch::Tensor> gradients = original.MakeGradients(randomGradients);
	original.SetGradients(gradients);
	restored.SetGradients(gradients);
	originalOptimizers.StepAll(original.models);
	restoredOptimizers.StepAll(restored.models);

	std::vector<torch::Tensor> originalParameters = original.SnapshotParameters();
	std::vector<torch::Tensor> restoredParameters = restored.SnapshotParameters();
	for (size_t i = 0; i < originalParameters.size(); i++)
		EXPECT_TRUE(torch::allclose(originalParameters[i], restoredParameters[i], 0, 1e-6)) << "parameter " << i;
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
