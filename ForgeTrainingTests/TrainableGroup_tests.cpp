#include <gtest/gtest.h>

#include "TestSupport.h"
#include <RocketForgeLearner/Training/TrainableNetworks.h>
#include <torch/optim/adam.h>
#include <torch/serialize.h>
#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/cuda.h>
#endif

using namespace RocketForge;

namespace {
	constexpr float TEST_RATE = 0.01f;

	/** Small dense networks; the policy uses its own optimizer type and the critic and shared head use type. */
	LearnerConfig TinyConfig(ModelOptimType type, ModelOptimType policy) {
		LearnerConfig config;
		ApplyVersion1Defaults(config);
		config.networks.sharedHead.layerSizes = {8};
		config.networks.sharedHead.addOutputLayer = false;
		config.networks.policy.layerSizes = config.networks.critic.layerSizes = {8, 8};
		config.training.policy.optimizer = policy;
		config.training.critic.optimizer = config.training.sharedHead.optimizer = type;
		config.training.policy.learningRate = config.training.critic.learningRate = TEST_RATE;
		return config;
	}

	TrainableNetworks TinyNetworks(ModelOptimType type, std::optional<ModelOptimType> policy = {}) {
		auto config = TinyConfig(type, policy.value_or(type));
		return TrainableNetworks(NetworkSet(config.networks, {6, 4, 1, 2}, torch::kCPU), config);
	}

	void SetGradients(Model& model, float scale) {
		int i = 0;

		for (auto parameter : model.parameters()) {
			auto values = torch::arange(1, parameter.numel() + 1, parameter.options()).view_as(parameter);
			parameter.mutable_grad() = values * (scale / ++i);
		}
	}

	void Step(TrainableNetworks& networks, float scale) {
		for (auto* model : networks.Models())
			SetGradients(*model, scale);
		networks.PolicyGroup().BeginPass(0);
		networks.StepAll();
	}

	Model TinyModel() {
		ModelConfig config{PartialModelConfig{}};
		config.layerSizes = {4};
		config.numInputs = 3;
		config.numOutputs = 1;
		return Model(POLICY_MODEL_NAME, config, torch::kCPU);
	}

	/** Steps group once with a small constant gradient and returns how far the first weight moved down. */
	float ConstantGradientStep(TrainableGroup& group, Model& model) {
		const auto parameters = model.parameters();
		for (auto& p : parameters)
			p.mutable_grad() = torch::full_like(p, 1e-5f);
		const float before = parameters.front().flatten()[0].item<float>();
		group.Step();
		return before - parameters.front().flatten()[0].item<float>();
	}
}

TEST(TrainableGroup, MuonTrainsEveryParameterIncludingModelsWithoutHiddenMatrices) {
	auto training = TinyNetworks(ModelOptimType::MUON);
	std::vector<torch::Tensor> before;
	for (auto* model : training.Models())
		for (auto& parameter : model->parameters())
			before.push_back(parameter.detach().clone());
	Step(training, 1);
	size_t index = 0;

	for (auto* model : training.Models()) {
		for (auto& parameter : model->parameters()) {
			EXPECT_TRUE(torch::isfinite(parameter).all().item<bool>());
			EXPECT_FALSE(torch::equal(before[index++], parameter)) << model->modelName;
		}
	}
}

TEST(TrainableGroup, MuonResumesBothHalvesOfEveryGroup) {
	auto original = TinyNetworks(ModelOptimType::MUON);
	Step(original, 1);
	const auto folder = RocketForgeTests::TestTempDir("MuonRoundTrip");
	original.Save(folder);
	EXPECT_TRUE(std::filesystem::is_regular_file(folder / "POLICY_OPTIM.lt"));
	EXPECT_TRUE(std::filesystem::is_regular_file(folder / "CRITIC2_OPTIM.lt"));

	auto restored = TinyNetworks(ModelOptimType::MUON);
	restored.Load(folder, torch::kCPU);
	Step(original, -0.5f);
	Step(restored, -0.5f);
	for (auto* model : original.Models())
		EXPECT_TRUE(torch::equal(model->CopyParams(), restored.Find(model->modelName)->CopyParams())) << model->modelName;
}

TEST(TrainableGroup, IncompatibleOptimizerResetsOnlyItsGroupAndKeepsItsRate) {
	for (auto other : {ModelOptimType::WIENER_ADAM, ModelOptimType::MUON}) {
		for (bool enableOnLoad : {false, true}) {
			const auto savedType = enableOnLoad ? ModelOptimType::ADAM : other;
			const auto loadedType = enableOnLoad ? other : ModelOptimType::ADAM;
			auto source = TinyNetworks(ModelOptimType::ADAM, savedType);
			Step(source, 1);
			const auto folder = RocketForgeTests::TestTempDir("GroupCrossLoad");
			source.Save(folder);

			auto target = TinyNetworks(ModelOptimType::ADAM, loadedType);
			auto fresh = TinyNetworks(ModelOptimType::ADAM, loadedType);
			target.Networks().Load(folder);
			fresh.Networks().Load(folder);

			for (auto* model : target.Models()) {
				const bool policy = model == &target.Networks().Policy();
				EXPECT_EQ(target.GroupFor(*model).Load(folder, torch::kCPU), !policy);
				if (policy)
					EXPECT_THROW(target.GroupFor(*model).Load(folder, torch::kCPU, true), c10::Error);
			}

			Step(source, -0.5f);
			Step(target, -0.5f);
			Step(fresh, -0.5f);

			for (auto* model : target.Models()) {
				const bool policy = model == &target.Networks().Policy();
				auto* expected = (policy ? fresh : source).Find(model->modelName);
				EXPECT_TRUE(torch::equal(model->CopyParams(), expected->CopyParams())) << model->modelName;
			}
		}
	}
}

TEST(TrainableGroup, SwappedCriticAndSharedHeadOptimizersResetOnlyTheirGroups) {
	for (bool muonOnLoad : {false, true}) {
		SCOPED_TRACE(muonOnLoad);
		const auto savedType = muonOnLoad ? ModelOptimType::ADAM : ModelOptimType::MUON;
		const auto loadedType = muonOnLoad ? ModelOptimType::MUON : ModelOptimType::ADAM;
		auto source = TinyNetworks(savedType, ModelOptimType::ADAM);
		Step(source, 1);
		const auto folder = RocketForgeTests::TestTempDir("NonPolicyCrossLoad");
		source.Save(folder);

		auto target = TinyNetworks(loadedType, ModelOptimType::ADAM);
		auto fresh = TinyNetworks(loadedType, ModelOptimType::ADAM);
		target.Networks().Load(folder);
		fresh.Networks().Load(folder);

		for (auto* model : target.Models()) {
			const bool policy = model == &target.Networks().Policy();
			EXPECT_EQ(target.GroupFor(*model).Load(folder, torch::kCPU), policy) << model->modelName;
			if (!policy)
				EXPECT_THROW(target.GroupFor(*model).Load(folder, torch::kCPU, true), c10::Error) << model->modelName;
		}

		Step(source, -0.5f);
		Step(target, -0.5f);
		Step(fresh, -0.5f);

		for (auto* model : target.Models()) {
			const bool policy = model == &target.Networks().Policy();
			auto* expected = (policy ? source : fresh).Find(model->modelName);
			EXPECT_TRUE(torch::equal(model->CopyParams(), expected->CopyParams())) << model->modelName;
		}
	}
}

TEST(TrainableGroup, AdamUsesConfiguredEpsilonBeforeAndAfterRestore) {
	auto model = TinyModel();
	ModelOptimizerSettings settings;
	TrainableGroup saver(model, ModelOptimType::ADAM, settings, 0.5f);
	saver.SetLearningRate(TEST_RATE);

	EXPECT_NEAR(ConstantGradientStep(saver, model), 9.99e-3f, 1e-5f);
	const auto folder = RocketForgeTests::TestTempDir("GroupEpsilon");
	saver.Save(folder);

	settings.adamEpsilon = 1e-5f;
	TrainableGroup changed(model, ModelOptimType::ADAM, settings, 0.5f);
	changed.SetLearningRate(TEST_RATE);
	EXPECT_NEAR(ConstantGradientStep(changed, model), 5.0e-3f, 1e-5f);

	ASSERT_TRUE(changed.Load(folder, torch::kCPU));
	EXPECT_NEAR(ConstantGradientStep(changed, model), 5.0e-3f, 1e-5f);
}

TEST(TrainableGroup, ReleasedOptimizerRejectsUpdatesUntilReset) {
	auto model = TinyModel();
	TrainableGroup group(model, ModelOptimType::ADAM, {}, 0.5f);

	group.ReleaseOptimizerState();
	EXPECT_FALSE(group.IsCaptureSafe());

	EXPECT_THROW(group.BeginPass(0), c10::Error);
	EXPECT_THROW(group.BetweenGraphs(), c10::Error);
	EXPECT_THROW(group.Step(), c10::Error);
	EXPECT_THROW(group.StepEagerly(), c10::Error);

	group.SetLearningRate(TEST_RATE);
	group.ResetOptimizer();
	EXPECT_GT(ConstantGradientStep(group, model), 0);
}

TEST(TrainableGroup, MagSgdLeavesWeightsUnchangedForZeroGradients) {
	auto model = TinyModel();
	TrainableGroup group(model, ModelOptimType::MAGSGD, {}, 0.5f);
	group.SetLearningRate(TEST_RATE);
	const auto before = model.CopyParams();

	for (auto& parameter : model.parameters())
		parameter.mutable_grad() = torch::zeros_like(parameter);

	group.StepEagerly();
	EXPECT_TRUE(torch::equal(before, model.CopyParams()));
	EXPECT_GT(ConstantGradientStep(group, model), 0);
}

TEST(TrainableGroup, ClipReportsNormAndScaleOnTheGradientDevice) {
	auto model = TinyModel();
	TrainableGroup group(model, ModelOptimType::ADAM, {}, 2.5f);
	ASSERT_FALSE(group.ClipGradients().norm.defined());

	auto parameter = model.parameters().front();
	parameter.mutable_grad() = torch::zeros_like(parameter);
	parameter.mutable_grad().flatten()[0] = 3;
	parameter.mutable_grad().flatten()[1] = 4;

	const auto clip = group.ClipGradients();
	EXPECT_EQ(clip.norm.device(), parameter.device());
	EXPECT_FLOAT_EQ(clip.norm.item<float>(), 5.f);
	EXPECT_NEAR(clip.appliedScale.item<float>(), 0.5f, 1e-6f);
	EXPECT_NEAR(parameter.grad().norm().item<float>(), 2.5f, 1e-5f);

	group.ZeroGradients();
	EXPECT_FALSE(parameter.grad().defined());
}

TEST(TrainableGroup, SharedHeadTakesTheLowerRateAndValueTrunkTakesTheCriticRate) {
	auto config = TinyConfig(ModelOptimType::ADAM, ModelOptimType::ADAM);
	TrainableNetworks groups(NetworkSet(config.networks, {6, 4, 1, 2, true}, torch::kCPU), config);

	for (float critic : {0.01f, 0.03f}) {
		groups.SetLearningRates(0.02f, critic);
		EXPECT_FLOAT_EQ(groups.PolicyGroup().LearningRate(), 0.02f);
		EXPECT_FLOAT_EQ(groups.SharedHeadGroup()->LearningRate(), std::min(0.02f, critic));
		EXPECT_FLOAT_EQ(groups.ValueTrunkGroup()->LearningRate(), critic);
		for (int i = 0; i < groups.CriticGroupCount(); ++i)
			EXPECT_FLOAT_EQ(groups.CriticGroup(i).LearningRate(), critic);
	}
}

TEST(TrainableGroup, LoadsLegacyModelAndTransferAdamArchives) {
	for (bool transfer : {false, true}) {
		const auto folder = RocketForgeTests::TestTempDir("GroupLegacyAdam");
		auto model = TinyModel();
		torch::optim::Adam legacy(model.parameters(), torch::optim::AdamOptions(TEST_RATE));
		SetGradients(model, 1);
		legacy.step();
		legacy.zero_grad();
		const auto file = transfer ? "TRANSFER_ADAM.lt" : "POLICY_OPTIM.lt";
		torch::save(legacy, (folder / file).string());

		auto restored = TinyModel();
		restored.CopyWeightsFrom(model);

		TrainableGroup
			group(transfer ? "transfer" : POLICY_MODEL_NAME, restored.Parameters(), ModelOptimType::ADAM, {}, 1.f, transfer ? file : "");
		group.SetLearningRate(TEST_RATE);
		ASSERT_TRUE(group.Load(folder, torch::kCPU, true));

		SetGradients(restored, -0.5f);
		SetGradients(model, -0.5f);
		legacy.step();

		group.Step();
		EXPECT_TRUE(torch::equal(model.CopyParams(), restored.CopyParams()));
	}
}

TEST(TrainableGroup, CudaReplayMatchesEagerAcrossRateChangesFilterWarmupAndResume) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();
	const auto device = torch::Device(torch::kCUDA, 0);
	torch::cuda::synchronize();
	c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());

	// A standalone test has no preceding training forward to initialize the CUDA allocator and cuBLAS.
	const auto warmup = torch::ones({2, 2}, torch::TensorOptions().device(device));
	warmup.mm(warmup);
	for (auto type :
		 {ModelOptimType::ADAM, ModelOptimType::ADAMW, ModelOptimType::MAGSGD, ModelOptimType::MUON, ModelOptimType::WIENER_ADAM}) {
		SCOPED_TRACE(static_cast<int>(type));

		ModelOptimizerSettings settings;
		settings.wiener.warmup = 2;
		settings.wiener.lag = 2;
		settings.wiener.stepsPerMeasurement = 2;
		settings.muon.weightDecay = 0.02f;
		auto config = TinyModel().config;
		config.layerSizes = {8, 4};

		Model cpu(POLICY_MODEL_NAME, config, torch::kCPU);
		Model gpu(POLICY_MODEL_NAME, cpu.config, device);
		Model eagerGpu(POLICY_MODEL_NAME, cpu.config, device);
		gpu.CopyWeightsFrom(cpu);
		eagerGpu.CopyWeightsFrom(cpu);

		TrainableGroup deviceEager(eagerGpu, type, settings, 0.5f);
		const auto eagerParameters = eagerGpu.parameters();
		TrainableGroup eager(cpu, type, settings, 0.5f);
		TrainableGroup captured(gpu, type, settings, 0.5f);
		ASSERT_TRUE(captured.IsCaptureSafe());

		auto original = cpu.parameters(), replay = gpu.parameters();
		size_t active = replay.size() - 2;
		for (size_t i = 0; i < active; ++i)
			replay[i].mutable_grad() = torch::zeros_like(replay[i]);

		// The last bias is outside this graph. Its moments and weight decay must also stay inactive.
		const auto frozen = replay.back().detach().clone();
		const auto scale = torch::ones({}, replay.front().options());
		auto captureStep = [&] {
			auto graph = std::make_unique<at::cuda::CUDAGraph>();
			graph->capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
			captured.ApplyGradientClip({{}, scale});
			captured.Step();
			graph->capture_end();
			return graph;
		};
		auto graph = captureStep();

		const auto folder = RocketForgeTests::TestTempDir("ReplayResume");

		for (int step = 0; step < 40; ++step) {
			SCOPED_TRACE(step);
			const float rate = step < 12 ? 0.003f : 0.0007f;
			eager.SetLearningRate(rate);
			captured.SetLearningRate(rate);
			deviceEager.SetLearningRate(rate);

			for (size_t i = 0; i < active; ++i) {
				auto coordinates = torch::arange(original[i].numel(), original[i].options()).reshape_as(original[i]);
				original[i].mutable_grad() = (coordinates * 0.35 + step * 0.7).sin() + 0.3;
				if (step == 2)
					original[i].mutable_grad().zero_();
				replay[i].mutable_grad().copy_(original[i].grad());
				eagerParameters[i].mutable_grad() = original[i].grad().to(device);
			}

			if (step == 14)
				continue;

			eager.BeginPass(step % 2);
			captured.BeginPass(step % 2);
			eager.ClipGradients();
			eager.StepEagerly();

			scale.copy_(captured.GradientClip().appliedScale);
			captured.BetweenGraphs(scale);
			graph->replay();

			deviceEager.BeginPass(step % 2);
			deviceEager.ClipGradients();
			deviceEager.StepEagerly();

			for (size_t i = 0; i < original.size(); ++i) {
				ASSERT_TRUE(torch::allclose(original[i], replay[i].cpu(), 1e-4, 3e-6)) << i;
				ASSERT_TRUE(torch::allclose(eagerParameters[i], replay[i], 1e-4, 3e-6)) << i;
			}

			if (step == 18) {
				captured.Save(folder);
				ASSERT_TRUE(eager.Load(folder, torch::kCPU, true));
				graph.reset();
				ASSERT_TRUE(captured.Load(folder, device, true));

				// A newly active parameter needs its first update after resume, while the final bias stays frozen.
				replay[active].mutable_grad() = torch::zeros_like(replay[active]);
				++active;
				graph = captureStep();
			}
		}

		EXPECT_TRUE(torch::equal(frozen, replay.back()));
	}
#endif
}

TEST(TrainableGroup, NonFiniteGradientSkipsTheEagerStep) {
	auto model = TinyModel();
	TrainableGroup group(model, ModelOptimType::ADAM, {}, 0.5f);
	group.SetLearningRate(TEST_RATE);
	ConstantGradientStep(group, model);

	const auto parameters = model.parameters();
	std::vector<torch::Tensor> before;

	for (const auto& p : parameters) {
		before.push_back(p.detach().clone());
		p.mutable_grad() = torch::full_like(p, 1e-5f);
	}

	parameters.front().mutable_grad().flatten()[0] = NAN;

	group.StepEagerly();
	for (size_t i = 0; i < parameters.size(); ++i)
		EXPECT_TRUE(torch::equal(parameters[i], before[i])) << "parameter " << i << " moved";

	// The optimizer state stays usable: the next finite step moves the weights and keeps them finite.
	EXPECT_GT(ConstantGradientStep(group, model), 0.f);
	for (const auto& p : parameters)
		EXPECT_TRUE(torch::isfinite(p).all().item<bool>());
}

TEST(TrainableGroup, NonFiniteGradientInOneNetworkSkipsEveryNetworksStep) {
	auto training = TinyNetworks(ModelOptimType::ADAM);
	Step(training, 1);

	std::vector<torch::Tensor> before;

	for (auto* model : training.Models()) {
		SetGradients(*model, 1);
		for (const auto& parameter : model->parameters())
			before.push_back(parameter.detach().clone());
	}

	training.Models().back()->parameters().front().mutable_grad().flatten()[0] = NAN;
	EXPECT_FALSE(training.StepAll());

	size_t index = 0;

	for (auto* model : training.Models()) {
		for (const auto& parameter : model->parameters())
			EXPECT_TRUE(torch::equal(parameter, before[index++])) << model->modelName << " moved";
	}

	// Every group's gradients were released, so the next clean step starts from fresh ones.
	Step(training, 1);

	for (auto* model : training.Models()) {
		for (const auto& parameter : model->parameters())
			EXPECT_TRUE(torch::isfinite(parameter).all().item<bool>()) << model->modelName;
	}
}
