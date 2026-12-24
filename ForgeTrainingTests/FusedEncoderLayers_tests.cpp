// The fused encoder kernels against LibTorch's operators in FP32, for the batch sizes and layouts that select each of them.
#include "TestSupport.h"
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <gtest/gtest.h>
#include <torch/autograd.h>
#include <torch/cuda.h>
#include <set>

using namespace RocketForge;
using namespace RocketForge::Entity;
using enum Tokens;

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAContext.h>

namespace {
	// Enough rows for the kernels that run whole layers, which smaller batches don't use, and too few to fill the last block.
	constexpr int64_t LARGE_BATCH = 9001, SMALL_BATCH = 301;
	constexpr int NUM_ACTIONS = 12;

	struct Layout {
		const char* label;
		int width = 160, heads = 5, hidden = 256, teamSize = 1;
		bool pads = false;
		Tokens memory = InputEntities;
		bool affine = true;

		// Whether the attention blocks run on the fused kernels.
		bool fused = true;

		// Layers before the attention blocks.
		Block first;

		// A big-pad token, with only the first block reading the pads.
		bool bigPadToken = false;
	};

	const Layout LAYOUTS[] = {
		{"1v1"},
		{"2v2, 5 tokens", 160, 5, 256, 2},
		{"3v3, 7 tokens", 160, 5, 256, 3},
		{"boost pads", 160, 5, 256, 1, true, InputEntitiesAndPads},
		{"entities without the pads", 160, 5, 256, 1, true, InputEntities},
		{"64-channel heads", 128, 2, 192, 1},
		{"one head", 64, 1, 128, 1},
		{"48-channel heads", 96, 2, 128, 1},
		{"256 channels", 256, 8, 512, 1},
		{"past the fused layers' width", 320, 10, 512, 1},
		{"hidden width that isn't a whole slice", 160, 5, 200, 1},
		{"norms without parameters", 160, 5, 256, 1, false, InputEntities, false},
		{"a memory without the self token", 160, 5, 256, 2, false, Field},
		{"a memory that self-attention changes", 160, 5, 256, 1, false, All, true, true, SelfAttention{All, 5}},
		{"tokens in FP32 after a post-norm layer",
		 160,
		 5,
		 256,
		 1,
		 false,
		 InputEntities,
		 true,
		 false,
		 SelfAttention{All, 5, {.norm = Entity::Norm::Post}}},
		{"width that isn't a multiple of four", 150, 5, 200, 1, false, InputEntities, true, false},
		{.label = "big-pad token, 1v1", .bigPadToken = true},
		{.label = "big-pad token, 3v3, 8 tokens", .teamSize = 3, .bigPadToken = true},
	};

	ModelConfig MakeConfig(const Layout& layout) {
		EncoderPlan plan;
		plan.width = layout.width;
		plan.input.boostPadTokens = layout.pads;
		plan.input.bigPadTokens = layout.bigPadToken;
		const LayerOptions options{.affine = layout.affine};
		const CrossAttention read{Self, layout.memory, layout.heads, KeyNorm::None, Gate::None, options};
		const CrossAttention
			firstRead{Self, layout.bigPadToken ? InputEntitiesAndPads : layout.memory, layout.heads, KeyNorm::None, Gate::None, options};
		const FeedForward feedForward{Self, layout.hidden, ModelActivationType::SWIGLU, options};
		plan.layers = {layout.first, firstRead, feedForward, read, feedForward, Normalize{Self, layout.affine}};
		plan.readout = {SelfToken{}};

		PartialModelConfig partial;
		partial.activationType = ModelActivationType::SWIGLU;
		partial.denseNormAffine = layout.affine;
		partial.encoder = plan;
		partial.layerSizes = {64};

		ModelConfig config(partial);
		config.numInputs = EntityObsLayout::Width(layout.teamSize);
		config.numOutputs = NUM_ACTIONS;
		return config;
	}

	/** Random observations where half of the cars are absent and hold values that must not reach any output. */
	torch::Tensor MakeObservations(const Layout& layout, int64_t batch, torch::Device device) {
		const int columns = EntityObsLayout::Width(layout.teamSize), cars = EntityObsLayout::CarSlots(columns);
		torch::Tensor rows = torch::randn({batch, columns}, torch::TensorOptions().device(device));
		const torch::Tensor present = torch::rand({batch, cars}, rows.options()).gt(.5);
		rows.slice(1, columns - cars).copy_(present);

		for (int car = 0; car < cars; ++car)
			rows.narrow(1, EntityObsLayout::CARS_BEGIN + car * EntityObsLayout::CAR, EntityObsLayout::CAR)
				.masked_fill_(present.select(1, car).logical_not().unsqueeze(1), std::numeric_limits<float>::quiet_NaN());

		return rows;
	}

	/** Whether the graph behind `output` holds a node whose name contains `name`. */
	bool HasNode(const torch::Tensor& output, const std::string& name) {
		std::set<torch::autograd::Node*> seen;
		std::vector<torch::autograd::Node*> pending = {output.grad_fn().get()};

		while (!pending.empty()) {
			torch::autograd::Node* node = pending.back();
			pending.pop_back();
			if (!node || !seen.insert(node).second)
				continue;
			if (node->name().find(name) != std::string::npos)
				return true;
			for (const auto& edge : node->next_edges())
				pending.push_back(edge.function.get());
		}

		return false;
	}

	double RelativeError(const torch::Tensor& actual, const torch::Tensor& expected) {
		const torch::Tensor reference = expected.to(at::kDouble);
		return ((actual.to(at::kDouble) - reference).norm() / (reference.norm() + 1e-12)).item<double>();
	}
}

TEST(FusedEncoderLayers, MatchFullPrecisionOutputsAndGradients) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device("cuda");
	const bool hasBFloat = at::cuda::getCurrentDeviceProperties()->major >= 8;

	for (const Layout& layout : LAYOUTS) {
		for (const int64_t batch : {SMALL_BATCH, LARGE_BATCH}) {
			for (const at::ScalarType type : {at::kHalf, at::kBFloat16}) {
				if (type == at::kBFloat16 && !hasBFloat)
					continue;

				SCOPED_TRACE(std::string(layout.label) + ", " + std::to_string(batch) + " rows, " + c10::toString(type));
				torch::manual_seed(7);
				Model model("policy", MakeConfig(layout), device);
				{
					// Initial biases are zeros, which would hide a bias that a kernel leaves out.
					torch::NoGradGuard noGrad;
					for (auto& parameter : model.parameters())
						if (parameter.dim() == 1)
							parameter.add_(torch::randn_like(parameter) * .2);
				}

				const torch::Tensor rows = MakeObservations(layout, batch, device);
				std::vector<torch::Tensor> activations;
				const torch::Tensor expected = model.ForwardWithActivations(rows, activations);
				torch::Tensor actual, inferred;
				{
					AutocastGuard autocast(true, type);
					actual = model.Forward(rows);
					torch::NoGradGuard noGrad;
					inferred = model.Forward(rows);
				}

#ifdef RG_CUDA_MODEL_KERNELS
				// A fused attention block, rather than the separate modules that stand in for one.
				EXPECT_EQ(HasNode(actual, "ReadLayerFunction"), layout.fused && hasBFloat);

				// The computed pad token still goes through the one kernel that embeds every token.
				if (layout.bigPadToken)
					EXPECT_EQ(HasNode(actual, "EmbedTokensFunction"), hasBFloat);
#endif

				// BF16 keeps three bits fewer than FP16.
				const double tolerance = type == at::kHalf ? 4e-3 : 3e-2;
				EXPECT_LT(RelativeError(actual, expected), tolerance);
				EXPECT_LT(RelativeError(inferred, expected), tolerance);

				const torch::Tensor upstream = torch::randn_like(expected);
				const auto named = model.named_parameters();
				const auto parameters = model.parameters();
				const auto expectedGrads = torch::autograd::grad({expected}, parameters, {upstream});
				const auto actualGrads = torch::autograd::grad({actual}, parameters, {upstream.to(actual.scalar_type())});

				for (size_t i = 0; i < parameters.size(); ++i) {
					torch::Tensor expectedGrad = expectedGrads[i], actualGrad = actualGrads[i];

					// The key bias has no effect, so its gradient is rounding noise in the reference and zero in the kernels.
					if (named[i].key().ends_with("_kv.bias")) {
						const int64_t keys = expectedGrad.size(0) / 2;
						expectedGrad = expectedGrad.slice(0, keys);
						actualGrad = actualGrad.slice(0, keys);
					}

					EXPECT_LT(RelativeError(actualGrad, expectedGrad), tolerance) << named[i].key();
				}
			}
		}
	}
}

TEST(FusedEncoderLayers, GradientsOfGradientsMatchFullPrecision) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device("cuda");
	torch::manual_seed(11);
	const Layout layout{"1v1"};
	Model model("policy", MakeConfig(layout), device);
	const torch::Tensor rows = MakeObservations(layout, LARGE_BATCH, device);
	std::vector<torch::Tensor> activations;
	const torch::Tensor expected = model.ForwardWithActivations(rows, activations);
	torch::Tensor actual;
	{
		AutocastGuard autocast(true, at::kHalf);
		actual = model.Forward(rows);
	}

	const torch::Tensor upstream = torch::randn_like(expected);
	const std::vector<torch::Tensor> parameters = model.parameters();

	// The first parameter embeds the Self token, so its gradient passes through every layer.
	const auto secondGrad = [&](const torch::Tensor& output) {
		const bool retainGraph = true, createGraph = true;
		const torch::Tensor grad =
			torch::autograd::grad({output}, {parameters[0]}, {upstream.to(output.scalar_type())}, retainGraph, createGraph)[0];
		return torch::autograd::grad({grad.square().sum()}, {parameters[0]})[0];
	};
	EXPECT_LT(RelativeError(secondGrad(actual), secondGrad(expected)), 2e-2);
}

TEST(FusedEncoderLayers, FrozenParametersLeaveOtherGradientsUnchanged) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device("cuda");
	torch::manual_seed(23);
	const Layout layout{"1v1"};
	Model model("policy", MakeConfig(layout), device);
	const torch::Tensor rows = MakeObservations(layout, LARGE_BATCH, device);
	const std::vector<torch::Tensor> parameters = model.parameters();
	AutocastGuard autocast(true, at::kHalf);
	const torch::Tensor output = model.Forward(rows), upstream = torch::randn_like(output);
	const auto expected = torch::autograd::grad({output}, parameters, {upstream});

	// The first two parameters embed the Self token, and the rest of these are spread over the layers.
	std::vector<torch::Tensor> trained, expectedTrained;

	for (size_t i = 0; i < parameters.size(); ++i) {
		const bool frozen = i < 2 || i % 5 == 0;
		torch::Tensor parameter = parameters[i];
		parameter.requires_grad_(!frozen);

		if (!frozen) {
			trained.push_back(parameter);
			expectedTrained.push_back(expected[i]);
		}
	}

	const auto actual = torch::autograd::grad({model.Forward(rows)}, trained, {upstream});
	for (size_t i = 0; i < trained.size(); ++i)
		EXPECT_TRUE(torch::equal(actual[i], expectedTrained[i])) << i;

	const bool retainGraph = true, createGraph = true;
	const auto differentiable = torch::autograd::grad({model.Forward(rows)}, trained, {upstream}, retainGraph, createGraph);
	for (size_t i = 0; i < trained.size(); ++i)
		EXPECT_LT(RelativeError(differentiable[i], expectedTrained[i]), 1e-2) << i;
}

// The kernel reads the computed pad token from a table that carries no gradient, so these rows need the plain layers.
TEST(FusedEncoderLayers, BigPadTokenKeepsTheObservationsGradient) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device("cuda");
	torch::manual_seed(31);
	const Layout layout{.label = "big-pad token", .bigPadToken = true};
	Model model("policy", MakeConfig(layout), device);
	const torch::Tensor rows = MakeObservations(layout, SMALL_BATCH, device).nan_to_num().requires_grad_();
	std::vector<torch::Tensor> activations;
	const torch::Tensor expected = model.ForwardWithActivations(rows, activations);
	torch::Tensor actual;
	{
		AutocastGuard autocast(true, at::kHalf);
		actual = model.Forward(rows);
	}

	const torch::Tensor upstream = torch::randn_like(expected);
	const torch::Tensor expectedGrad = torch::autograd::grad({expected}, {rows}, {upstream})[0];
	const torch::Tensor actualGrad = torch::autograd::grad({actual}, {rows}, {upstream.to(actual.scalar_type())})[0];
	EXPECT_LT(RelativeError(actualGrad, expectedGrad), 2e-2);
}

TEST(FusedEncoderLayers, CapturedInferenceFollowsTheWeights) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	const torch::Device device("cuda");
	torch::manual_seed(29);
	const Layout layout{"1v1"};
	NetworkSetConfig config;
	config.policy = MakeConfig(layout);
	config.inference.fp16 = true;
	NetworkSet networks(config, {EntityObsLayout::Width(layout.teamSize), NUM_ACTIONS}, device);
	const torch::Tensor rows = MakeObservations(layout, SMALL_BATCH, device);
	const torch::Tensor masks = torch::ones({SMALL_BATCH, NUM_ACTIONS}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
	const auto infer = [&](bool captured) { return ModelManager::InferPolicyProbsFromModels(networks, rows, masks, 1.f, 0.f, captured); };
	const torch::Tensor before = infer(true).clone();

	// Writing to `data` bumps no version counter, like an optimizer step replayed from a graph.
	for (auto& parameter : networks.Policy().parameters())
		parameter.data().mul_(.5f);

	const torch::Tensor replayed = infer(true).clone();
	EXPECT_GT((replayed - before).abs().max().item<float>(), 1e-2f);

	// The captured pass pads the batch, which can change how the matrix products round.
	EXPECT_LT((replayed - infer(false)).abs().max().item<float>(), 1e-3f);
}

TEST(FusedEncoderLayers, ReducedModelsMatchFullPrecision) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device("cuda");
	torch::NoGradGuard noGrad;

	for (const Layout& layout : LAYOUTS) {
		SCOPED_TRACE(layout.label);
		torch::manual_seed(19);
		Model model("policy", MakeConfig(layout), device);
		const torch::Tensor rows = MakeObservations(layout, SMALL_BATCH, device);
		const torch::Tensor expected = model.Forward(rows);
		model.to(at::kHalf);
		AutocastGuard autocast(true, at::kHalf);
		EXPECT_LT(RelativeError(model.Forward(rows), expected), 4e-3);
	}
}

TEST(FusedEncoderLayers, BackwardCanRunTwice) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device("cuda");
	torch::manual_seed(13);
	const Layout layout{"1v1"};
	Model model("policy", MakeConfig(layout), device);
	const torch::Tensor rows = MakeObservations(layout, LARGE_BATCH, device);
	torch::Tensor output;
	{
		AutocastGuard autocast(true, at::kHalf);
		output = model.Forward(rows);
	}

	const torch::Tensor upstream = torch::randn_like(output);
	const bool retainGraph = true;
	const auto first = torch::autograd::grad({output}, model.parameters(), {upstream}, retainGraph);
	const auto second = torch::autograd::grad({output}, model.parameters(), {upstream});
	for (size_t i = 0; i < first.size(); ++i)
		EXPECT_TRUE(torch::equal(first[i], second[i])) << i;
}

TEST(FusedEncoderLayers, RowsDontDependOnTheRestOfTheBatch) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device("cuda");
	torch::manual_seed(17);
	const Layout layout{"1v1"};
	Model model("policy", MakeConfig(layout), device);
	const torch::Tensor rows = MakeObservations(layout, LARGE_BATCH, device);
	torch::Tensor corrupt = rows.clone();
	corrupt[0][0].fill_(std::numeric_limits<float>::quiet_NaN());

	torch::NoGradGuard noGrad;
	AutocastGuard autocast(true, at::kHalf);
	const torch::Tensor expected = model.Forward(rows), actual = model.Forward(corrupt);
	EXPECT_TRUE(torch::equal(actual.slice(0, 1), expected.slice(0, 1)));
	EXPECT_TRUE(actual[0].isnan().all().item<bool>());
}
#endif
