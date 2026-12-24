#include "TestSupport.h"
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketForgeInference/Networks/Layers/ModelActivation.h>
#include <RocketForgeInference/Networks/Layers/SingleQueryAttention.h>
#include <RocketForgeInference/Networks/Layers/TwiceDifferentiableNorm.h>
#include <RocketForgeInference/Networks/Model.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/cuda.h>
#include <cmath>
#include <functional>
#include <limits>
#include <string>

using namespace RocketForge;
using torch::Tensor;

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
namespace {
	using Layer = std::function<Tensor(const std::vector<Tensor>&)>;

	double RelativeError(const Tensor& actual, const Tensor& expected) {
		const Tensor exact = expected.to(torch::kCPU, torch::kDouble);
		return ((actual.to(torch::kCPU, torch::kDouble) - exact).norm() / exact.norm().clamp_min(1e-30)).item<double>();
	}

	/**
	 * Checks a layer's output and its first two derivatives with respect to every input, and to the gradient of its output,
	 * against the same layer in double precision on the CPU.
	 * The second derivatives use random cotangents for the gradients of the `probed` inputs only,
	 * because a network differentiates the others' gradients only when something before the layer needs it.
	 * `kernelNode` names the autograd node of the layer's second-derivative kernel, or is empty where LibTorch's operators should run.
	 */
	void CheckDerivatives(
		const Layer& layer,
		const Layer& reference,
		const std::vector<Tensor>& values,
		const std::vector<size_t>& probed,
		const std::string& kernelNode
	) {
		constexpr double TOLERANCE = 2e-5;
		const bool retainGraph = true, createGraph = true;
		const torch::Device device = torch::kCUDA;
		std::vector<std::vector<Tensor>> results;
		Tensor upstreamValues;
		std::vector<Tensor> cotangentValues;

		for (const bool fused : {false, true}) {
			const auto place = [&](const Tensor& value) { return fused ? value.to(device, torch::kFloat) : value.to(torch::kDouble); };
			std::vector<Tensor> inputs;
			for (const Tensor& value : values)
				inputs.push_back(place(value).detach().requires_grad_(true));

			const Tensor output = (fused ? layer : reference)(inputs);

			if (!fused) {
				upstreamValues = torch::randn(output.sizes());
				for (const size_t input : probed)
					cotangentValues.push_back(torch::randn(values[input].sizes()));
			}

			std::vector<Tensor>& result = results.emplace_back();
			result.push_back(output);
			for (const Tensor& gradient : torch::autograd::grad({output}, inputs, {place(upstreamValues)}, retainGraph))
				result.push_back(gradient);

			std::vector<Tensor> differentiated = inputs, cotangents;
			std::vector<Tensor> probedInputs;
			for (const size_t input : probed)
				probedInputs.push_back(inputs[input]);

			const Tensor upstream = place(upstreamValues).requires_grad_(true);
			const std::vector<Tensor> gradients = torch::autograd::grad({output}, probedInputs, {upstream}, retainGraph, createGraph);
			differentiated.push_back(upstream);

			if (fused) {
				const std::string node = gradients[0].grad_fn()->name();
				const bool usesKernel = node.find("InputGradient") != std::string::npos;
				EXPECT_EQ(usesKernel, !kernelNode.empty()) << node;
				EXPECT_NE(node.find(kernelNode), std::string::npos) << node;
			}

			for (const Tensor& cotangent : cotangentValues)
				cotangents.push_back(place(cotangent));

			const bool allowUnused = true;
			const std::vector<Tensor> second =
				torch::autograd::grad(gradients, differentiated, cotangents, std::nullopt, /*create_graph=*/false, allowUnused);

			// An input that no gradient depends on has none.
			for (size_t i = 0; i < second.size(); i++)
				result.push_back(second[i].defined() ? second[i] : torch::zeros_like(differentiated[i]));
		}

		ASSERT_EQ(results[0].size(), results[1].size());
		for (size_t i = 0; i < results[0].size(); i++)
			EXPECT_LT(RelativeError(results[1][i], results[0][i]), TOLERANCE) << "result " << i;
	}
}

TEST(TwiceDifferentiableLayers, NormMatchesDoublePrecision) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::manual_seed(3);
	constexpr double EPSILON = 1e-2;

	const auto norm = [](const std::vector<Tensor>& inputs) {
		return inputs.size() > 1 ? NormalizeTwiceDifferentiable(inputs[0], inputs[1], inputs[2], EPSILON)
								 : NormalizeTwiceDifferentiable(inputs[0], {}, {}, EPSILON);
	};
	const auto reference = [](const std::vector<Tensor>& inputs) {
		const Tensor centered = inputs[0] - inputs[0].mean(-1, true);
		const Tensor normalized = centered / (centered.square().mean(-1, true) + EPSILON).sqrt();
		return inputs.size() > 1 ? normalized * inputs[1] + inputs[2] : normalized;
	};

	// Widths on both sides of a whole number of warps, and enough rows to leave some of the scale's row groups empty.
	// The last two are the widest norm the kernel takes and one past it.
	const std::vector<std::vector<int64_t>> shapes = {{1, 8}, {5, 33}, {3, 7, 160}, {8193, 24}, {6, 2048}, {6, 2049}};

	for (const std::vector<int64_t>& shape : shapes) {
		SCOPED_TRACE(torch::IntArrayRef(shape));
		const Tensor input = torch::randn(shape) + 0.5;
		const std::vector<size_t> onlyInput = {0};
		const std::string kernelNode = shape.back() <= 2048 ? "NormInputGradient" : "";
		CheckDerivatives(norm, reference, {input}, onlyInput, kernelNode);
		CheckDerivatives(norm, reference, {input, torch::randn({shape.back()}), torch::randn({shape.back()})}, onlyInput, kernelNode);
	}
}

TEST(TwiceDifferentiableLayers, GateMatchesDoublePrecision) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::manual_seed(5);
	const auto gate = [](const std::vector<Tensor>& inputs) { return ApplySwiGLU(inputs[0]); };
	const auto reference = [](const std::vector<Tensor>& inputs) {
		const std::vector<Tensor> halves = inputs[0].chunk(2, -1);
		return halves[0] * halves[0].sigmoid() * halves[1];
	};
	const std::vector<size_t> onlyInput = {0};
	const float gateRange = 4;

	for (const std::vector<int64_t>& shape : std::vector<std::vector<int64_t>>{{1, 2}, {9, 1, 66}, {300, 2, 512}})
		CheckDerivatives(gate, reference, {torch::randn(shape) * gateRange}, onlyInput, "SwiGLUInputGradient");
}

TEST(TwiceDifferentiableLayers, AttentionMatchesDoublePrecision) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::manual_seed(7);

	struct Case {
		int rows, tokens, heads, headWidth;
	};

	// Up to eight tokens and more than eight take different paths in the first backward pass.
	// The last two are the longest read the second-derivative kernel takes and one past it.
	const Case cases[] = {{1, 1, 1, 8}, {65, 8, 5, 32}, {33, 7, 2, 48}, {17, 37, 4, 20}, {9, 12, 2, 160}, {5, 256, 2, 16}, {5, 257, 2, 16}};

	for (const Case& shape : cases) {
		SCOPED_TRACE(shape.tokens);
		const int width = shape.heads * shape.headWidth;
		const Tensor query = torch::randn({shape.rows, 1, width}), keyValue = torch::randn({shape.rows, shape.tokens, 2 * width});
		Tensor present = torch::rand({shape.rows, shape.tokens}) > 0.3;

		// One row has nothing to read, except where that would leave the whole case empty.
		present[0].fill_(shape.rows == 1);

		const auto read = [&](const std::vector<Tensor>& inputs) {
			return TrySingleQueryAttention(inputs[0], inputs[1], present.to(torch::kCUDA), shape.heads);
		};
		const auto reference = [&](const std::vector<Tensor>& inputs) {
			const Tensor queries = inputs[0].reshape({shape.rows, 1, shape.heads, shape.headWidth});
			const std::vector<Tensor> pair = inputs[1].reshape({shape.rows, shape.tokens, 2, shape.heads, shape.headWidth}).unbind(2);
			const Tensor hidden = present.unsqueeze(-1).logical_not();
			const Tensor scores = (queries * pair[0]).sum(-1) / std::sqrt(double(shape.headWidth));

			// A finite floor keeps the empty row's softmax and both of its derivatives finite.
			const Tensor weights = scores.masked_fill(hidden, -1e30).softmax(1).masked_fill(hidden, 0);
			return (weights.unsqueeze(-1) * pair[1]).sum(1).reshape({shape.rows, 1, width});
		};

		// A readout's query is a parameter, so only its keys and values depend on the layers before it.
		const std::string kernelNode = shape.tokens <= 256 ? "ReadInputGradients" : "";
		for (const std::vector<size_t>& probed : std::vector<std::vector<size_t>>{{0}, {1}, {0, 1}})
			CheckDerivatives(read, reference, {query, keyValue}, probed, kernelNode);
	}
}

TEST(TwiceDifferentiableLayers, NetworkGradientsOfGradientsMatchTheCpu) {
	ROCKETFORGE_REQUIRE_CUDA();
	using namespace RocketForge::Entity;
	torch::manual_seed(9);
	constexpr int ROWS = 48, PLAYERS_PER_TEAM = 2, ACTIONS = 6, WIDTH = 64, HEADS = 2;

	const Block selfReads = {
		CrossAttention{Tokens::Self, Tokens::InputEntitiesAndPads, HEADS},
		FeedForward{Tokens::Self, 96},
		CrossAttention{Tokens::Self, Tokens::InputEntities, HEADS},
		FeedForward{Tokens::Self, 96},
		Normalize{Tokens::Self}
	};
	const Block selfAttention = {SelfAttention{Tokens::All, HEADS}, FeedForward{Tokens::All, 96}, Normalize{Tokens::All}};

	for (const Block& layers : {selfReads, selfAttention}) {
		PartialModelConfig partial;
		partial.layerSizes = {64};
		partial.activationType = ModelActivationType::SWIGLU;
		partial.encoder = EncoderPlan{.input = {.bigPadTokens = true}, .width = WIDTH, .layers = layers, .readout = {SelfToken{}}};

		ModelConfig config(partial);
		config.numInputs = EntityObsLayout::Width(PLAYERS_PER_TEAM);
		config.numOutputs = ACTIONS;

		Model reference("policy", config, torch::kCPU), fused("policy", config, torch::kCUDA);
		{
			torch::NoGradGuard noGrad;
			const std::vector<Tensor> from = reference.parameters(), to = fused.parameters();
			for (size_t i = 0; i < from.size(); i++)
				to[i].copy_(from[i]);
		}

		const Tensor rows = torch::randn({ROWS, config.numInputs}), upstream = torch::randn({ROWS, ACTIONS});

		// The same shape as the Fisher penalty: each hidden channel's product with its gradient, squared.
		const auto penaltyGradients = [&](Model& model) {
			const bool retainGraph = true, createGraph = true;
			std::vector<Tensor> hidden;
			const Tensor output = model.ForwardWithActivations(rows.to(model.device), hidden);
			const std::vector<Tensor> gradients =
				torch::autograd::grad({output}, hidden, {upstream.to(model.device)}, retainGraph, createGraph);
			Tensor penalty = torch::zeros({}, output.options());
			for (size_t i = 0; i < hidden.size(); i++)
				penalty = penalty + (hidden[i] * gradients[i]).square().sum();
			penalty.backward();
			return penalty.detach();
		};

		constexpr double TOLERANCE = 1e-3;
		EXPECT_LT(RelativeError(penaltyGradients(fused), penaltyGradients(reference)), TOLERANCE);

		const std::vector<Tensor> expected = reference.parameters(), actual = fused.parameters();

		for (size_t i = 0; i < expected.size(); i++) {
			ASSERT_EQ(actual[i].grad().defined(), expected[i].grad().defined()) << i;

			// A gradient that is zero in exact arithmetic, such as a key bias's, is only rounding error on both sides.
			if (expected[i].grad().defined() && expected[i].grad().norm().item<double>() > 1e-4)
				EXPECT_LT(RelativeError(actual[i].grad(), expected[i].grad()), TOLERANCE) << i;
		}
	}
}
#endif
