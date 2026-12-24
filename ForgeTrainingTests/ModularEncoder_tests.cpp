#include "TestSupport.h"
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>
#include <gtest/gtest.h>
#include <torch/autograd.h>
#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAContext.h>
#endif
#include <limits>

using namespace RocketForge;
using namespace RocketForge::Entity;
using enum Tokens;

namespace {
	ModelConfig SmallConfig() {
		PartialModelConfig partial;
		partial.encoder = EncoderPlan{
			.input = {.groups = {{GroupKind::Self, 1, 2}, {GroupKind::Ball, 1, 2}, {GroupKind::Cars, 2, 2}}},
			.width = 2,
		};
		ModelConfig config(partial);
		config.numInputs = 10;
		config.numOutputs = 3;
		return config;
	}

	/** The same network and weights on the CPU, where no fused kernel runs. */
	std::unique_ptr<Model> CpuCopy(const Model& model, const ModelConfig& config) {
		auto copy = std::make_unique<Model>("policy", config, torch::kCPU);
		const std::vector<torch::Tensor> from = model.parameters(), to = copy->parameters();
		const torch::NoGradGuard noGrad;
		for (size_t i = 0; i < from.size(); ++i)
			to[i].copy_(from[i]);

		return copy;
	}

	void IdentityEmbeddings(Model& model) {
		torch::NoGradGuard guard;
		auto params = model.named_parameters();

		for (int i = 0; i < 3; ++i) {
			const auto name = "seq.entity_encoder.embed_" + std::to_string(i);
			params[name + ".weight"].copy_(torch::eye(2));
			params[name + ".bias"].zero_();
		}
	}

	void UniformAttention(Model& model, const std::string& name) {
		torch::NoGradGuard guard;
		auto params = model.named_parameters();

		for (const auto* linear : {"_q", "_kv", "_out"}) {
			params[name + linear + ".weight"].zero_();
			params[name + linear + ".bias"].zero_();
		}

		params[name + "_kv.weight"].slice(0, 2).copy_(torch::eye(2));
		params[name + "_out.weight"].copy_(torch::eye(2));
	}
}

TEST(ModularEncoder, AllReadoutsMaskPaddingAndConcatenateInOrder) {
	auto config = SmallConfig();
	config.encoder->readout = {SelfToken{}, MeanPool{Field}, MinPool{Field}, MaxPool{Field}, SumPool{Field}, AttentionPool{Field, 1}};
	Model model("policy", config, torch::kCPU);
	IdentityEmbeddings(model);
	UniformAttention(model, "seq.entity_encoder.pool_5");
	const float nan = std::numeric_limits<float>::quiet_NaN();
	auto rows = torch::tensor({{1.f, 2.f, -2.f, 4.f, 6.f, -8.f, nan, nan, 1.f, 0.f}, {1.f, 2.f, -2.f, 4.f, nan, nan, nan, nan, 0.f, 0.f}})
					.requires_grad_(true);
	auto features = model.ForwardTrunk(rows);
	auto expected = torch::tensor(
		{{1.f, 2.f, 2.f, -2.f, -2.f, -8.f, 6.f, 4.f, 4.f, -4.f, 2.f, -2.f},
		 {1.f, 2.f, -2.f, 4.f, -2.f, 4.f, -2.f, 4.f, -2.f, 4.f, -2.f, 4.f}}
	);
	EXPECT_TRUE(torch::allclose(features, expected));
	auto swapped = rows.index_select(1, torch::tensor({0, 1, 2, 3, 6, 7, 4, 5, 9, 8}, torch::kInt64));
	EXPECT_TRUE(torch::allclose(model.ForwardTrunk(swapped), expected));
	features.sum().backward();
	EXPECT_TRUE(rows.grad().isfinite().all().item<bool>());
	EXPECT_EQ(rows.grad().narrow(1, 6, 2).abs().sum().item<float>(), 0.f);
	for (const auto& p : model.named_parameters())
		if (p.value().grad().defined())
			EXPECT_TRUE(p.value().grad().isfinite().all().item<bool>()) << p.key();
}

TEST(ModularEncoder, SelfReadoutMatchesTheFullTokenPathAndItsGradients) {
	for (auto source : {Field, InputEntities, Self, All}) {
		SCOPED_TRACE(static_cast<int>(source));
		auto config = SmallConfig();
		config.encoder->width = 8;
		config.encoder->layers = {
			Repeat(2, {CrossAttention{Self, InputEntities, 2}, FeedForward{Self, 16}}),
			CrossAttention{Self, source, 2, KeyNorm::PerHead, Gate::DoubleSigmoid},
			Normalize{Self}
		};
		config.encoder->readout = {SelfToken{}};
		Model self("self", config, torch::kCPU);

		// An extra field readout forces the general token-table path. Its self slice has the same weights and loss.
		config.encoder->readout = {SelfToken{}, MeanPool{Field}};
		Model full("full", config, torch::kCPU);
		auto selfParams = self.named_parameters(), fullParams = full.named_parameters();
		{
			torch::NoGradGuard guard;
			for (const auto& item : selfParams)
				if (item.key().starts_with("seq.entity_encoder."))
					fullParams[item.key()].copy_(item.value());
		}

		auto rows = torch::randn({16, 10});
		rows.narrow(1, 8, 2).zero_();
		rows.narrow(1, 8, 1).fill_(1);
		auto first = rows.clone().requires_grad_(true), second = rows.clone().requires_grad_(true);
		auto actual = self.ForwardTrunk(first), expected = full.ForwardTrunk(second).narrow(1, 0, 8);
		ASSERT_TRUE(torch::allclose(actual, expected, 1e-5, 1e-6));
		auto weights = torch::randn_like(actual);
		(actual * weights).sum().backward();
		(expected * weights).sum().backward();
		EXPECT_TRUE(torch::allclose(first.grad(), second.grad(), 1e-5, 1e-6));

		for (const auto& item : selfParams) {
			if (item.key().starts_with("seq.entity_encoder.")) {
				ASSERT_TRUE(item.value().grad().defined()) << item.key();
				EXPECT_TRUE(torch::allclose(item.value().grad(), fullParams[item.key()].grad(), 1e-5, 1e-6)) << item.key();
			}
		}
	}
}

TEST(ModularEncoder, SelfOnlyLossKeepsZeroGradientsForFieldEmbeddings) {
	auto config = SmallConfig();
	config.encoder->layers = {FeedForward{Self, 8}};
	config.encoder->readout = {SelfToken{}};
	Model model("policy", config, torch::kCPU);
	model.ForwardTrunk(torch::ones({3, 10})).sum().backward();
	auto params = model.named_parameters();

	for (const char* group : {"embed_1", "embed_2"}) {
		auto grad = params[std::string("seq.entity_encoder.") + group + ".weight"].grad();
		ASSERT_TRUE(grad.defined());
		EXPECT_EQ(grad.abs().sum().item<float>(), 0.f);
	}
}

TEST(ModularEncoder, FixedMemorySurvivesFieldUpdatesAndSelectsPads) {
	auto config = SmallConfig();
	config.encoder->input.groups.push_back({GroupKind::Pads, 1, 2});
	config.numInputs += 2;
	auto rows = torch::tensor({{2.f, 0.f, 0.f, 3.f, 0.f, 4.f, 0.f, 0.f, 5.f, 0.f, 1.f, 0.f}});

	for (Tokens source : {Field, InputEntities, InputEntitiesAndPads}) {
		const LayerOptions replace{.norm = Norm::None, .residual = false};
		config.encoder->layers = {
			FeedForward{Field, 3, ModelActivationType::RELU, replace},
			CrossAttention{.query = Self, .memory = source, .heads = 1, .options = replace}
		};
		Model model("policy", config, torch::kCPU);
		IdentityEmbeddings(model);
		UniformAttention(model, "seq.entity_encoder.layer_1");
		torch::NoGradGuard guard;
		auto p = model.named_parameters();
		p["seq.entity_encoder.layer_0_down.weight"].zero_();
		p["seq.entity_encoder.layer_0_down.bias"].zero_();
		p["seq.entity_encoder.embed_3.weight"].copy_(torch::eye(2));
		p["seq.entity_encoder.embed_3.bias"].zero_();

		auto memory = rows.slice(1, 0, 6).reshape({1, 3, 2});
		if (source == InputEntitiesAndPads)
			memory = torch::cat({memory, rows.narrow(1, 8, 2).reshape({1, 1, 2})}, 1);
		auto expected = source == Field ? torch::zeros({1, 2}) : torch::layer_norm(memory, {2}).mean(1);
		EXPECT_TRUE(torch::allclose(model.ForwardTrunk(rows), expected, 1e-5, 1e-6));
	}
}

TEST(ModularEncoder, SnapshotsAndWeightsDistinguishEqualWidthArchitectures) {
	using namespace RocketForge;
	Agent agent;
	EncoderPlan plan{.width = 8, .layers = {Repeat(2, TransformerBlock{All, 2, 16})}, .readout = {SelfToken{}, MeanPool{Field}}};
	agent.ConfigureEntityEncoder(plan);
	agent.policy.denseNormAffine = false;
	agent.policy.layerSizes = {8};
	auto json = AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(agent));
	auto saved = AgentSetupSnapshotFromJson(json);
	ASSERT_TRUE(saved);
	Agent restored;
	ApplyAgentSetupSnapshot(restored, *saved);
	EXPECT_EQ(restored.policy.encoder, plan);
	EXPECT_FALSE(restored.policy.denseNormAffine);
	auto explicitPlan = plan;
	explicitPlan.layers = {SelfAttention{All, 2}, FeedForward{All, 16}, SelfAttention{All, 2}, FeedForward{All, 16}};
	EXPECT_EQ(plan.Identity(), explicitPlan.Identity());

	for (const auto& bad : {nlohmann::json("typo"), nlohmann::json(2.5), nlohmann::json(3)}) {
		auto malformed = json;
		malformed["policy"]["encoder"]["layers"][0]["heads"] = bad;
		EXPECT_FALSE(AgentSetupSnapshotFromJson(malformed));
	}

	auto malformed = json;
	malformed["policy"]["encoder"]["input"] = "bad group layout";
	EXPECT_FALSE(AgentSetupSnapshotFromJson(malformed));
	auto folder = RocketForgeTests::TestTempDir();
	const auto width = EntityObsLayout::Width(1);
	auto rows = torch::randn({2, width});
	auto original = agent.MakeInferenceNetworks(width, 5, torch::kCPU);
	original->Save(folder);
	auto roundTrip = restored.MakeInferenceNetworks(width, 5, torch::kCPU);
	roundTrip->Load(folder);
	EXPECT_TRUE(original->Policy().Forward(rows).equal(roundTrip->Policy().Forward(rows)));
	std::swap(restored.policy.encoder->readout[0], restored.policy.encoder->readout[1]);
	auto incompatible = restored.MakeInferenceNetworks(width, 5, torch::kCPU);
	const auto before = incompatible->Policy().Forward(rows);
	EXPECT_ANY_THROW(incompatible->Load(folder));
	EXPECT_TRUE(before.equal(incompatible->Policy().Forward(rows)));
}

TEST(ModularEncoder, SharedEncoderSupportsMultipleCriticsRecentPoliciesAndFisher) {
	using namespace RocketForge;
	auto config = SmallConfig();
	config.encoder->layers = {
		SelfAttention{All, 2, {.norm = Norm::Post}},
		CrossAttention{Self, InputEntities, 1, KeyNorm::PerHead, Gate::DoubleSigmoid},
		FeedForward{Self, 8},
		Normalize{Self, false}
	};
	config.encoder->readout = {SelfToken{}, AttentionPool{All, 2}};
	NetworkSetConfig nets;
	nets.sharedHead.encoder = config.encoder;
	nets.sharedHead.addOutputLayer = false;
	nets.policy.layerSizes = {6};
	nets.critic.layerSizes = {7, 5};
	NetworkSet models(nets, {.obsSize = 10, .numActions = 3, .criticNetworks = 2, .valueTrunk = true}, torch::kCPU);
	auto rows = torch::randn({3, 10}).requires_grad_(true);
	auto f = models.SharedFeatures(rows);
	EXPECT_EQ(f.size(1), 4);
	EXPECT_EQ(models.CriticOutput(1, models.ValueFeatures(f)).size(1), 1);
	auto policy = models.PolicyWithActivations(rows);
	ASSERT_EQ(policy.hidden.size(), 2u);
	auto logits = models.Policy().Forward(f);
	EXPECT_TRUE(torch::allclose(policy.logits, logits, 1e-4, 1e-5));
	auto grad = torch::autograd::grad({policy.logits.square().sum()}, {rows}, {}, true, true)[0];
	EXPECT_TRUE(torch::autograd::grad({grad.square().sum()}, {rows})[0].isfinite().all().item<bool>());

	RecentPolicyEnsemble recent(1);
	recent.SetSlot(0, models);
	EXPECT_TRUE(recent.UsesPerSlotInference());
	auto masks = torch::ones({1, 3, 3}, torch::kBool);
	auto probs = recent.InferPolicyProbs(rows.detach().unsqueeze(0), masks, 1.f, 0.f, true);
	EXPECT_TRUE(torch::allclose(probs[0], logits.detach().softmax(-1), 1e-5, 1e-6));
}

TEST(ModularEncoder, CriticsCanShareJustTheEncoder) {
	using namespace RocketForge;
	NetworkSetConfig config;
	config.critic = SmallConfig();
	config.critic.encoder->readout = {MeanPool{All}, MaxPool{Field}};
	std::unique_ptr<Model> goal;
	NetworkSet models(config, {.obsSize = 10, .numActions = 3, .criticNetworks = 2, .valueTrunk = true}, torch::kCPU, &goal);
	ASSERT_NE(models.ValueTrunk(), nullptr);
	EXPECT_FALSE(models.Critic(0)->config.HasEncoder());
	EXPECT_FALSE(goal->config.HasEncoder());
	auto features = models.ValueFeatures(torch::randn({3, 10}));
	EXPECT_EQ(features.size(1), 4);
	EXPECT_EQ(models.CriticOutput(1, features).size(1), 1);
	EXPECT_EQ(goal->Forward(features).size(1), 1);
}

TEST(ModularEncoder, PoolingCanFeedTheOutputProjectionDirectly) {
	auto config = SmallConfig();
	config.encoder->readout = {AttentionPool{All, 1}};
	Model model("policy", config, torch::kCPU);
	auto rows = torch::randn({3, 10});
	auto normalized = rows.clone();
	normalized.narrow(1, 0, 4).mul_(2).add_(1);
	const auto expected = model.Forward(normalized);
	model.SetInputAffine(torch::stack({torch::ones({4}), torch::full({4}, 2.f)}));
	std::vector<torch::Tensor> hidden;
	auto logits = model.ForwardWithActivations(rows, hidden);
	ASSERT_EQ(hidden.size(), 1u);
	EXPECT_TRUE(torch::allclose(logits, expected, 1e-5, 1e-6));
	auto grad = torch::autograd::grad({logits.square().sum()}, hidden, {}, true, true)[0];
	(hidden[0] * grad).square().mean().backward();
	auto seed = model.named_parameters()["seq.entity_encoder.pool_0_seed"].grad();
	ASSERT_TRUE(seed.defined());
	EXPECT_GT(seed.abs().sum().item<float>(), 0.f);
}

TEST(ModularEncoder, StockBoostPadTokensAgreeAcrossDevices) {
	ROCKETFORGE_REQUIRE_CUDA();
	EncoderPlan plan{
		.input = {.embeddingHidden = 16, .boostPadTokens = true},
		.width = 8,
		.layers = {CrossAttention{Self, InputEntitiesAndPads, 2, KeyNorm::PerHead, Gate::DoubleSigmoid}},
		.readout = {SelfToken{}, AttentionPool{All, 2}}
	};
	Agent agent;
	agent.ConfigureEntityEncoder(plan);
	agent.policy.layerSizes = {12};
	const int width = RocketForge::EntityObsLayout::Width(1);
	auto cpu = agent.MakeInferenceNetworks(width, 3, torch::kCPU);
	auto gpu = agent.MakeInferenceNetworks(width, 3, torch::Device("cuda"));
	auto folder = RocketForgeTests::TestTempDir();
	cpu->Save(folder);
	gpu->Load(folder);
	auto rows = torch::randn({4, width});
	EXPECT_TRUE(torch::allclose(cpu->Policy().Forward(rows), gpu->Policy().Forward(rows.to(gpu->Policy().device)).cpu(), 1e-4, 1e-5));
}

TEST(ModularEncoder, SingleQueryCudaReadsMatchReferenceOutputsAndParameterGradients) {
	ROCKETFORGE_REQUIRE_CUDA();

	struct Case {
		const char* label;
		int width, heads;
		Tokens source;
		int pads;
		bool keyNorm;
	};

	const Case cases[] = {
		{"field, 24-channel heads", 48, 2, Field, 0, false},
		{"field, 32-channel heads", 64, 2, Field, 0, false},
		{"entities, 48-channel heads", 96, 2, InputEntities, 0, false},
		{"entities, per-head key norm", 64, 2, InputEntities, 0, true},
		{"16 tokens, 160-channel heads", 320, 2, InputEntitiesAndPads, 12, false},
		{"44 tokens, 32-channel heads", 192, 6, InputEntitiesAndPads, 40, false},
		{"44 tokens, per-head key norm", 128, 4, InputEntitiesAndPads, 40, true},
		{"2,104 tokens, past the cached backward weights", 64, 2, InputEntitiesAndPads, 2100, false},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		auto config = SmallConfig();

		if (testCase.pads) {
			config.encoder->input.groups.push_back({GroupKind::Pads, testCase.pads, 2});
			config.numInputs += 2 * testCase.pads;
		}

		config.encoder->width = testCase.width;
		config.encoder->layers = {CrossAttention{Self, testCase.source, testCase.heads, testCase.keyNorm ? KeyNorm::PerHead : KeyNorm::None}
		};
		Model model("policy", config, torch::Device("cuda"));
		const std::unique_ptr<Model> cpuModel = CpuCopy(model, config);

		// The last two columns are car presence bits; the first row has no cars.
		const int64_t columns = config.numInputs;
		auto rows = torch::randn({19, columns}, torch::TensorOptions().device(model.device));
		rows.slice(1, columns - 2).copy_(torch::rand({19, 2}, rows.options()).gt(.5));
		rows.select(0, 0).slice(0, columns - 2).zero_();

		auto input = rows.clone().requires_grad_(true);
		auto params = model.parameters();
		params.push_back(input);
		auto actual = model.Forward(input);

		// On the CPU, activation collection reads with explicit attention, which has every derivative.
		const torch::Tensor cpuInput = rows.cpu().requires_grad_(true);
		std::vector<torch::Tensor> cpuParams = cpuModel->parameters(), activations;
		cpuParams.push_back(cpuInput);
		const torch::Tensor expected = cpuModel->ForwardWithActivations(cpuInput, activations);
		ASSERT_TRUE(torch::allclose(actual.cpu(), expected, 1e-4, 1e-5));
		auto gradient = torch::randn_like(actual);
		auto actualGrads = torch::autograd::grad({actual}, params, {gradient}, true);
		auto expectedGrads = torch::autograd::grad({expected}, cpuParams, {gradient.cpu()}, true);
		for (size_t i = 0; i < params.size(); ++i)
			EXPECT_TRUE(torch::allclose(actualGrads[i].cpu(), expectedGrads[i], 5e-4, 5e-5)) << i;

		// Requesting a graph of the gradient switches the fused read to its differentiable backward.
		auto actualWeightGrad = torch::autograd::grad({actual}, {params[0]}, {gradient}, true, true)[0];
		auto expectedWeightGrad = torch::autograd::grad({expected}, {cpuParams[0]}, {gradient.cpu()}, true, true)[0];
		auto direction = torch::randn_like(actualWeightGrad);
		auto second = torch::autograd::grad({actualWeightGrad}, {input}, {direction})[0];
		auto referenceSecond = torch::autograd::grad({expectedWeightGrad}, {cpuInput}, {direction.cpu()})[0];
		EXPECT_TRUE(torch::allclose(second.cpu(), referenceSecond, 5e-4, 5e-5));
	}
}

#ifdef RG_CUDA_SUPPORT
TEST(ModularEncoder, LowPrecisionSingleQueryReadsMatchFullPrecision) {
	ROCKETFORGE_REQUIRE_CUDA();
	auto config = SmallConfig();
	config.encoder->width = 96;
	config.encoder->layers = {CrossAttention{Self, InputEntities, 2}};
	Model model("policy", config, torch::Device("cuda"));
	auto rows = torch::randn({19, 10}, torch::TensorOptions().device(model.device));
	rows.slice(1, 8).copy_(torch::rand({19, 2}, rows.options()).gt(0.5));
	rows.requires_grad_(true);
	auto inputs = model.parameters();
	inputs.push_back(rows);

	const std::unique_ptr<Model> cpuModel = CpuCopy(model, config);
	const torch::Tensor cpuRows = rows.detach().cpu().requires_grad_(true);
	std::vector<torch::Tensor> cpuInputs = cpuModel->parameters();
	cpuInputs.push_back(cpuRows);

	for (auto type : {at::kHalf, at::kBFloat16}) {
		if (type == at::kBFloat16 && at::cuda::getDeviceProperties(rows.get_device())->major < 8)
			continue;
		SCOPED_TRACE(static_cast<int>(type));
		torch::Tensor actual;
		{
			AutocastGuard precision(true, type);
			actual = model.Forward(rows);
		}

		const torch::Tensor expected = cpuModel->Forward(cpuRows);
		auto upstream = torch::randn_like(actual);
		auto gradients = torch::autograd::grad({actual}, inputs, {upstream}, true);
		auto reference = torch::autograd::grad({expected}, cpuInputs, {upstream.cpu().to(expected.scalar_type())});
		gradients.push_back(actual);
		reference.push_back(expected);
		const double tolerance = type == at::kHalf ? 0.007 : 0.05;

		for (size_t i = 0; i < reference.size(); ++i) {
			auto value = reference[i].to(at::kFloat);
			double error = (gradients[i].cpu().to(at::kFloat) - value).norm().item<double>();
			EXPECT_LE(error, tolerance * (1. + value.norm().item<double>())) << i;
		}
	}
}

TEST(ModularEncoder, NonFiniteActiveEntitiesStayInTheirOwnAttentionRow) {
	ROCKETFORGE_REQUIRE_CUDA();
	auto config = SmallConfig();
	config.encoder->width = 64;
	config.encoder->layers = {CrossAttention{Self, InputEntities, 2}};
	Model model("policy", config, torch::Device("cuda"));
	const auto rows = torch::randn({16, 10}, torch::TensorOptions().device(model.device));
	rows.slice(1, 8).fill_(1);

	for (const auto type : {at::kFloat, at::kHalf, at::kBFloat16}) {
		if (type == at::kBFloat16 && at::cuda::getDeviceProperties(rows.get_device())->major < 8)
			continue;
		SCOPED_TRACE(static_cast<int>(type));
		auto clean = rows.clone().requires_grad_(true);
		auto corrupt = rows.clone();
		corrupt[0][0].fill_(std::numeric_limits<float>::quiet_NaN());
		corrupt.requires_grad_(true);
		torch::Tensor reference, result;
		{
			AutocastGuard precision(type != at::kFloat, type);
			reference = model.Forward(clean).slice(0, 1);
			result = model.Forward(corrupt).slice(0, 1);
		}

		ASSERT_TRUE(torch::equal(result, reference));
		auto upstream = torch::randn_like(result);
		auto expected = torch::autograd::grad({reference}, {clean}, {upstream})[0].slice(0, 1);
		auto actual = torch::autograd::grad({result}, {corrupt}, {upstream})[0].slice(0, 1);
		EXPECT_TRUE(torch::equal(actual, expected));
	}
}
#endif
