#include "TestSupport.h"
#include "SaveConverter/SaveMigrationSteps.h"
#include <torch/cuda.h>
#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAContext.h>
#endif
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <gtest/gtest.h>
#include <torch/autograd.h>

#include <tuple>

using namespace RocketForge;
using namespace RocketForge;
namespace Layout = RocketForge::EntityObsLayout;

TEST(SwiGLU, DenseLayerMatchesTwoProjectionsAndTheirGradients) {
	ModelConfig config(PartialModelConfig{});
	config.numInputs = 3;
	config.layerSizes = {2};
	config.activationType = ModelActivationType::SWIGLU;
	config.addOutputLayer = false;
	config.addLayerNorm = false;
	Model model(RocketForge::SHARED_HEAD_MODEL_NAME, config, torch::kCPU);
	const auto params = model.named_parameters();
	const auto weight = params["seq.swiglu_0.weight"];
	const auto bias = params["seq.swiglu_0.bias"];
	const auto rows = torch::tensor({{1.f, -2.f, 3.f}, {-1.f, 0.5f, 2.f}});
	const auto upstream = torch::tensor({{0.5f, -1.f}, {2.f, 1.f}});
	auto project = [&](int start) { return torch::linear(rows, weight.narrow(0, start, 2), bias.narrow(0, start, 2)); };
	const auto gate = project(0);
	const auto value = project(2);
	const auto sigmoid = gate.sigmoid();
	const auto output = model.Forward(rows);
	ASSERT_TRUE(torch::allclose(output, gate * sigmoid * value));
	ASSERT_EQ(output.size(1), 2);

	const bool createGraph = true;
	const auto gradients = torch::autograd::grad({(output * upstream).sum()}, {weight, bias}, {}, std::nullopt, createGraph);
	const auto gateGrad = upstream * value * sigmoid * (1 + gate * (1 - sigmoid));
	const auto valueGrad = upstream * gate * sigmoid;
	const auto projectedGrad = torch::cat({gateGrad, valueGrad}, -1);
	const auto expectedGradient = projectedGrad.t().matmul(rows);
	EXPECT_TRUE(torch::allclose(gradients[0], expectedGradient, 1e-5, 1e-6));
	EXPECT_TRUE(torch::allclose(gradients[1], projectedGrad.sum(0), 1e-5, 1e-6));

	const auto curvature = torch::autograd::grad({gradients[0].sum()}, {weight});
	const auto expectedCurvature = torch::autograd::grad({expectedGradient.sum()}, {weight});
	EXPECT_TRUE(torch::allclose(curvature[0], expectedCurvature[0], 1e-5, 1e-5));
}

TEST(SwiGLU, DenseArchivesDistinguishIdenticallySizedWeights) {
	torch::NoGradGuard guard;
	ModelConfig config(PartialModelConfig{});
	config.numInputs = 5;
	config.addOutputLayer = false;
	config.layerSizes = {6};
	config.activationType = ModelActivationType::RELU;
	Model plain(RocketForge::SHARED_HEAD_MODEL_NAME, config, torch::kCPU);
	config.layerSizes = {3};
	config.activationType = ModelActivationType::SWIGLU;
	Model gated(RocketForge::SHARED_HEAD_MODEL_NAME, config, torch::kCPU);
	const auto folder = RocketForgeTests::TestTempDir("dense_swiglu");
	const auto rows = torch::randn({2, 5});
	for (auto* source : {&plain, &gated}) {
		Model& other = source == &plain ? gated : plain;
		const auto before = other.Forward(rows);
		source->Save(folder);
		EXPECT_ANY_THROW(other.Load(folder, false));
		EXPECT_TRUE(other.Forward(rows).equal(before));
		Model restored(RocketForge::SHARED_HEAD_MODEL_NAME, source->config, torch::kCPU);
		restored.Load(folder, false);
		EXPECT_TRUE(restored.Forward(rows).equal(source->Forward(rows)));
	}
}

TEST(SwiGLU, SetupsWithoutADefaultActivationNeedConverting) {
	Agent agent;
	auto json = AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(agent));
	json.erase("default_activation");
	EXPECT_FALSE(AgentSetupSnapshotFromJson(json));
}

TEST(ModelActivation, ConverterRejectsFixedEncoderWeightsAndPreservesAModularPlan) {
	Agent agent;
	auto setup = AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(agent));
	setup["policy"]["attention_passes"] = 1;
	EXPECT_THROW(RocketForge::MigrateAgentSetup(setup, 2), std::runtime_error);

	agent.ConfigureEntityEncoder({.width = 8, .readout = {RocketForge::Entity::SelfToken{}}});
	agent.policy.layerSizes.clear();
	setup = AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(agent));
	const auto encoder = setup["policy"]["encoder"];
	setup.erase("default_activation");
	setup["activation_type"] = static_cast<int>(ModelActivationType::TANH);
	setup["policy"]["activation_type"] = nullptr;
	EXPECT_TRUE(RocketForge::MigrateAgentSetup(setup, 2));
	EXPECT_EQ(setup["policy"]["encoder"], encoder);
	EXPECT_EQ(setup["policy"]["activation_type"], static_cast<int>(ModelActivationType::TANH));
	EXPECT_TRUE(AgentSetupSnapshotFromJson(setup));
}

TEST(SwiGLU, SavedEncoderRestoresOverADifferentPreset) {
	using namespace RocketForge::Entity;
	Agent agent;
	const Block layers = {CrossAttention{Tokens::Self, Tokens::Field, 6}, FeedForward{Tokens::Self, 344}};
	agent.ConfigureEntityEncoder({.width = 192, .layers = layers});
	const auto previous = CaptureAgentSetupSnapshot(agent);
	const auto json = AgentSetupSnapshotToJson(previous);

	agent.ConfigureEntityEncoder({.width = 192, .layers = {CrossAttention{Tokens::Self, Tokens::Field, 6}}});
	EXPECT_FALSE(SameAgentSetupSnapshot(previous, CaptureAgentSetupSnapshot(agent)));
	const auto parsed = AgentSetupSnapshotFromJson(json);
	ASSERT_TRUE(parsed);
	ApplyAgentSetupSnapshot(agent, *parsed);
	EXPECT_EQ(agent.policy.encoder, previous.policy.encoder);
	EXPECT_EQ(agent.critic.encoder, previous.critic.encoder);
	EXPECT_EQ(AgentSetupSnapshotToHashJson(CaptureAgentSetupSnapshot(agent)), AgentSetupSnapshotToHashJson(previous));
}

TEST(ModelActivation, EachNetworkResolvesItsSelectionInTrainingAndInference) {
	Agent agent;
	{
		using namespace RocketForge::Entity;
		agent.ConfigureEntityEncoder(
			{.width = 192,
			 .layers = {CrossAttention{Tokens::Self, Tokens::Field, 6}, FeedForward{Tokens::Self, 64, ModelActivationType::SWIGLU}}},
			{16}
		);
	}
	agent.modelActivationType = ModelActivationType::SIGMOID;
	agent.policy.activationType = ModelActivationType::TANH;
	agent.critic.activationType = ModelActivationType::LEAKY_RELU;

	const auto saved = AgentSetupSnapshotFromJson(AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(agent)));
	ASSERT_TRUE(saved);
	Agent restored;
	ApplyAgentSetupSnapshot(restored, *saved);
	for (const auto* source : {&agent, &restored}) {
		EXPECT_EQ(ResolveModelConfig(*source, source->policy).Activation(), ModelActivationType::TANH);
		EXPECT_EQ(ResolveModelConfig(*source, source->policy).Activation(), ModelActivationType::TANH);
		EXPECT_EQ(ResolveModelConfig(*source, source->critic).Activation(), ModelActivationType::LEAKY_RELU);
		const auto shared = ResolveModelConfig(*source, source->sharedHead);
		EXPECT_EQ(shared.Activation(), ModelActivationType::SIGMOID);
		EXPECT_EQ(shared.encoder->layers.steps.back().activation, ModelActivationType::SWIGLU);
	}
}

TEST(ModelActivation, ConvertedAgentWideSetupsKeepTheActivationsTheyTrainedWith) {
	Agent agent;
	agent.ConfigureDenseNetwork();
	auto json = AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(agent));
	json.erase("default_activation");
	json["activation_type"] = static_cast<int>(ModelActivationType::TANH);
	for (const char* name : {"shared_head", "policy", "critic"})
		json[name]["activation_type"] = static_cast<int>(ModelActivationType::LEAKY_RELU);

	json["critic"]["use_dense_swiglu"] = true;
	const int unrecordedEngine = 0;
	EXPECT_TRUE(RocketForge::MigrateAgentSetup(json, unrecordedEngine));
	const auto converted = AgentSetupSnapshotFromJson(json);
	ASSERT_TRUE(converted);
	ApplyAgentSetupSnapshot(agent, *converted);
	EXPECT_EQ(ResolveModelConfig(agent, agent.policy).Activation(), ModelActivationType::TANH);
	EXPECT_EQ(ResolveModelConfig(agent, agent.critic).Activation(), ModelActivationType::SWIGLU);
	EXPECT_FALSE(RocketForge::MigrateAgentSetup(json, unrecordedEngine));
}

TEST(SwiGLU, OutputOnlyHeadsKeepTheirSetupAndEnsembleCompatibility) {
	Agent agent;

	// Every head output-only, including the {256} shared head the base Agent has by default.
	agent.sharedHead.layerSizes.clear();
	agent.policy.layerSizes.clear();
	agent.critic.layerSizes.clear();
	const auto plain = CaptureAgentSetupSnapshot(agent);
	auto models = agent.MakeInferenceNetworks(3, 2, torch::kCPU);
	RecentPolicyEnsemble ensemble(2);
	ensemble.SetSlot(0, *models);

	agent.sharedHead.activationType = ModelActivationType::SWIGLU;
	agent.policy.activationType = ModelActivationType::SWIGLU;
	agent.critic.activationType = ModelActivationType::SWIGLU;
	const auto requested = CaptureAgentSetupSnapshot(agent);
	const auto saved = AgentSetupSnapshotFromJson(AgentSetupSnapshotToJson(requested));
	ASSERT_TRUE(saved);
	EXPECT_EQ(saved->policy.activationType, ModelActivationType::SWIGLU);
	EXPECT_TRUE(SameAgentSetupSnapshot(plain, *saved));
	EXPECT_EQ(AgentSetupSnapshotToHashJson(plain), AgentSetupSnapshotToHashJson(*saved));

	models = agent.MakeInferenceNetworks(3, 2, torch::kCPU);
	EXPECT_TRUE(ensemble.IsCompatible(*models));
}

class ModelActivationPlacement : public testing::TestWithParam<std::tuple<bool, ModelActivationType, bool>> {};

TEST_P(ModelActivationPlacement, RestoresSetupAndWeights) {
	using namespace RocketForge::Entity;
	const auto [selfAttention, encoder, dense] = GetParam();
	const bool gatedEncoder = encoder == ModelActivationType::SWIGLU;
	const auto folder = RocketForgeTests::TestTempDir("encoder_swiglu");
	const auto rows = torch::randn({3, Layout::Width(1)});
	const Tokens tokens = selfAttention ? Tokens::All : Tokens::Self;
	const Block read = selfAttention ? Block{SelfAttention{Tokens::All, 2}} : Block{CrossAttention{Tokens::Self, Tokens::Field, 2}};
	Agent agent;
	agent.ConfigureEntityEncoder({.width = 8, .layers = {Repeat(2, read), Repeat(2, {FeedForward{tokens, 5, encoder}})}});
	agent.policy.layerSizes = {7};
	agent.policy.activationType = dense ? ModelActivationType::SWIGLU : ModelActivationType::RELU;
	agent.critic.activationType = ModelActivationType::LEAKY_RELU;
	const auto setup = CaptureAgentSetupSnapshot(agent);
	const auto json = AgentSetupSnapshotToJson(setup);
	EXPECT_FALSE(json.at("policy").contains("use_dense_swiglu"));
	const auto parsed = AgentSetupSnapshotFromJson(json);
	ASSERT_TRUE(parsed);
	Agent restored;
	ApplyAgentSetupSnapshot(restored, *parsed);
	EXPECT_EQ(restored.policy.Activation(), agent.policy.Activation());
	EXPECT_EQ(restored.policy.encoder, agent.policy.encoder);
	EXPECT_EQ(restored.critic.Activation(), ModelActivationType::LEAKY_RELU);

	std::unique_ptr<RocketForge::NetworkSet> built, loaded;
	built = agent.MakeInferenceNetworks(Layout::Width(1), 4, torch::kCPU);
	loaded = restored.MakeInferenceNetworks(Layout::Width(1), 4, torch::kCPU);
	const auto logits = built->Policy().Forward(rows);
	logits.square().mean().backward();
	const auto grad = built->Policy().named_parameters()["seq.entity_encoder.layer_2_up.weight"].grad();
	ASSERT_EQ(grad.size(0), gatedEncoder ? 10 : 5);
	if (gatedEncoder) {
		for (const auto& branch : grad.chunk(2, 0))
			EXPECT_GT(branch.abs().sum().item<float>(), 0.f);
	}

	built->Save(folder);
	loaded->Load(folder);
	EXPECT_TRUE(logits.equal(loaded->Policy().Forward(rows)));
	auto mismatch = loaded->Policy().config;
	mismatch.encoder->layers.steps[2].hidden = 6;
	Model wrong(RocketForge::POLICY_MODEL_NAME, mismatch, torch::kCPU);
	const auto before = wrong.Forward(rows);
	EXPECT_ANY_THROW(wrong.Load(folder, false));
	EXPECT_TRUE(before.equal(wrong.Forward(rows)));
}

INSTANTIATE_TEST_SUITE_P(
	EncoderAndDense,
	ModelActivationPlacement,
	testing::Combine(
		testing::Bool(),
		testing::Values(
			ModelActivationType::RELU,
			ModelActivationType::LEAKY_RELU,
			ModelActivationType::SIGMOID,
			ModelActivationType::TANH,
			ModelActivationType::SWIGLU
		),
		testing::Bool()
	)
);

TEST(SwiGLU, StackedSelfPlayMatchesDenseInferenceWithAndWithoutLayerNorm) {
	torch::NoGradGuard guard;
	for (const bool layerNorm : {false, true}) {
		Agent agent;
		agent.ConfigureDenseNetwork({5});
		agent.addLayerNorm = layerNorm;
		agent.sharedHead.activationType = ModelActivationType::SWIGLU;
		agent.policy.activationType = ModelActivationType::SWIGLU;
		agent.policy.layerSizes = {7, 3};
		auto models = agent.MakeInferenceNetworks(4, 6, torch::kCPU);
		EXPECT_EQ(models->Policy().config.addLayerNorm, layerNorm);
		EXPECT_EQ(models->SharedHead()->config.addLayerNorm, layerNorm);
		RecentPolicyEnsemble ensemble(2);
		const auto rows = torch::randn({2, 3, 4});
		const auto masks = torch::ones({2, 3, 6}, torch::kBool);
		for (int slot = 0; slot < 2; ++slot)
			ensemble.SetSlot(slot, *models);

		const auto probs = ensemble.InferPolicyProbs(rows, masks, 1.f, 0.f, false);
		for (int slot = 0; slot < 2; ++slot) {
			const auto expected = ModelManager::InferPolicyProbsFromModels(*models, rows[slot], masks[slot], 1.f, 0.f, false);
			EXPECT_TRUE(torch::allclose(probs[slot], expected, 2e-5, 2e-5));
		}
	}
}

TEST(SwiGLU, CudaTailChannelsAndStridedGradientsMatchTheReference) {
	ROCKETFORGE_REQUIRE_CUDA();
	ModelConfig config(PartialModelConfig{});
	config.numInputs = 7;
	config.layerSizes = {137};
	config.activationType = ModelActivationType::SWIGLU;
	config.addOutputLayer = false;
	config.addLayerNorm = false;
	Model model("policy", config, torch::Device("cuda"));
	auto params = model.named_parameters();
	auto weight = params["seq.swiglu_0.weight"], bias = params["seq.swiglu_0.bias"];
	auto rows = torch::randn({9, 7}, weight.options());
	auto upstream = torch::randn({137, 9}, weight.options()).t();
	auto actual = model.Forward(rows);
	auto halves = torch::linear(rows, weight, bias).chunk(2, -1);
	auto expected = (halves[0] * halves[0].sigmoid()) * halves[1];
	ASSERT_TRUE(torch::allclose(actual, expected, 1e-5, 1e-6));
	auto first = torch::autograd::grad({actual}, {weight}, {upstream}, true, true)[0];
	auto reference = torch::autograd::grad({expected}, {weight}, {upstream}, true, true)[0];
	EXPECT_TRUE(torch::allclose(first, reference, 1e-5, 1e-5));
	auto direction = torch::randn_like(first);
	auto second = torch::autograd::grad({first}, {weight}, {direction})[0];
	auto referenceSecond = torch::autograd::grad({reference}, {weight}, {direction})[0];
	EXPECT_TRUE(torch::allclose(second, referenceSecond, 1e-5, 1e-5));

#ifdef RG_CUDA_SUPPORT
	for (const auto type : {at::kHalf, at::kBFloat16}) {
		if (type == at::kBFloat16 && at::cuda::getDeviceProperties(weight.get_device())->major < 8)
			continue;
		SCOPED_TRACE(static_cast<int>(type));
		RocketForge::AutocastGuard autocast(true, type);
		auto output = model.Forward(rows);
		auto projected = torch::linear(rows, weight, bias).chunk(2, -1);
		auto referenceOutput = torch::silu(projected[0]) * projected[1];
		ASSERT_EQ(output.scalar_type(), type);
		ASSERT_TRUE(torch::equal(output, referenceOutput));
		auto grad = upstream.to(type);
		auto resultGrad = torch::autograd::grad({output}, {weight}, {grad}, true)[0];
		auto referenceGrad = torch::autograd::grad({referenceOutput}, {weight}, {grad})[0];
		EXPECT_TRUE(torch::equal(resultGrad, referenceGrad));
	}
#endif
}

TEST(SwiGLU, ReducedPrecisionLayersStayInTheirTypeAndTrainTheirNorms) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device cuda("cuda");
	ModelConfig config(PartialModelConfig{});
	config.numInputs = 33;
	config.numOutputs = 5;
	config.layerSizes = {64, 48};
	config.activationType = ModelActivationType::SWIGLU;
	Model model("critic", config, cuda);
	const auto rows = torch::randn({256, 33}, cuda);
	const auto reference = model.Forward(rows).detach();

	// Autocast would run each layer norm, and the activation after it, in FP32.
	std::vector<torch::Tensor> activations;
	torch::Tensor reduced;
	{
		AutocastGuard autocast(true, at::kHalf);
		reduced = model.ForwardWithActivations(rows, activations);
	}

	ASSERT_EQ(activations.size(), config.layerSizes.size());
	for (const auto& activation : activations)
		EXPECT_EQ(activation.scalar_type(), at::kHalf);
	EXPECT_TRUE(torch::allclose(reduced.to(torch::kFloat), reference, 2e-2, 2e-2));

	reduced.to(torch::kFloat).sum().backward();
	for (const auto& parameter : model.named_parameters()) {
		SCOPED_TRACE(parameter.key());
		ASSERT_TRUE(parameter.value().grad().defined());
		EXPECT_EQ(parameter.value().grad().scalar_type(), torch::kFloat);
	}
}

TEST(ModelManager, FP16PolicyInferenceKeepsProbabilitiesCloseToFP32) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard guard;
	const torch::Device cuda("cuda");
	Agent agent;
	agent.ConfigureDenseNetwork();
	agent.policy.layerSizes = {64, 64};

	NetworkSetConfig config;
	config.policy = ResolveModelConfig(agent, agent.policy);
	const NetworkShape shape{20, 8};
	NetworkSet fp32(config, shape, cuda);
	config.inference.fp16 = true;
	NetworkSet fp16(config, shape, cuda);
	fp16.Policy().CopyWeightsFrom(fp32.Policy());

	const auto rows = torch::randn({300, 20}, cuda);
	const auto masks = torch::ones({300, 8}, torch::TensorOptions().dtype(torch::kUInt8).device(cuda));
	for (const bool cudaGraph : {false, true}) {
		SCOPED_TRACE(cudaGraph);
		const auto expected = ModelManager::InferPolicyProbsFromModels(fp32, rows, masks, 1.f, 0.f, cudaGraph);
		const auto actual = ModelManager::InferPolicyProbsFromModels(fp16, rows, masks, 1.f, 0.f, cudaGraph);
		ASSERT_EQ(actual.scalar_type(), torch::kFloat);
		EXPECT_LT((actual - expected).abs().max().item<float>(), 5e-3f);
		EXPECT_TRUE(torch::allclose(actual.sum(1), torch::ones({300}, cuda), 0, 1e-5));
	}

	// A captured graph reads the converted weights, so it must still see an in-place update that bumps no version counter.
	const auto before = ModelManager::InferPolicyProbsFromModels(fp16, rows, masks, 1.f, 0.f, true);
	for (auto& parameter : fp16.Policy().parameters())
		parameter.data().mul_(0.5f);
	const auto replayed = ModelManager::InferPolicyProbsFromModels(fp16, rows, masks, 1.f, 0.f, true);
	const auto eager = ModelManager::InferPolicyProbsFromModels(fp16, rows, masks, 1.f, 0.f, false);
	EXPECT_GT((replayed - before).abs().max().item<float>(), 1e-3f);
	EXPECT_TRUE(torch::equal(replayed, eager));
}

TEST(Model, NoGradAutocastInferenceMatchesAutocastExactly) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device cuda("cuda");
	ModelConfig config(PartialModelConfig{});
	config.numInputs = 33;
	config.numOutputs = 5;
	config.layerSizes = {64, 48};
	config.addLayerNorm = true;
	Model model("policy", config, cuda);
	const auto rows = torch::randn({256, 33}, cuda);

	for (const at::ScalarType type : {at::kHalf, at::kBFloat16}) {
		SCOPED_TRACE(c10::toString(type));
		AutocastGuard autocast(true, type);
		const auto autocastOutput = model.Forward(rows).detach();
		torch::Tensor cachedOutput, splitOutput;
		{
			torch::NoGradGuard noGrad;
			cachedOutput = model.Forward(rows);
			splitOutput = model.ForwardHead(model.ForwardTrunk(rows, 1), 1);
		}
		ASSERT_EQ(cachedOutput.scalar_type(), type);
		EXPECT_TRUE(torch::equal(cachedOutput, autocastOutput));
		EXPECT_TRUE(torch::equal(splitOutput, autocastOutput));
	}
}
