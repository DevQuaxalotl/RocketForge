#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeLearner/Matches/PolicyMatchGraph.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace {
	constexpr int NUM_ACTIONS = 6;

	/** A runtime whose networks take obsSize inputs. The caller keeps networks alive. */
	RocketForge::PolicyMatchRuntime MakeRuntime(RocketForge::NetworkSet& networks, int obsSize) {
		RocketForge::PolicyMatchRuntime runtime;
		runtime.models = &networks;
		runtime.obsSize = obsSize;
		runtime.numActions = NUM_ACTIONS;
		runtime.deterministic = true;
		runtime.useCudaGraph = true;

		return runtime;
	}

	/** The actions one network picks by itself, without a graph. */
	std::vector<int64_t> InferAlone(const RocketForge::PolicyMatchRuntime& runtime, const torch::Tensor& obs, const torch::Tensor& masks) {
		const float temperature = 1.0f;
		const float minActionProbability = 0.0f;
		const bool useCudaGraph = false;
		const bool persistentStorage = false;
		torch::Tensor actions;
		RocketForge::ModelManager::InferActionsFromModelsValidRows(
			*runtime.models,
			obs.to(torch::kCUDA),
			masks.to(torch::kCUDA),
			runtime.deterministic,
			temperature,
			&actions,
			nullptr,
			minActionProbability,
			useCudaGraph,
			RocketForge::CudaGraphBatchPolicy::Exact,
			persistentStorage,
			(int)obs.size(0)
		);

		const torch::Tensor onHost = actions.to(torch::kCPU).to(torch::kInt64).contiguous();

		return {onHost.data_ptr<int64_t>(), onHost.data_ptr<int64_t>() + onHost.numel()};
	}
}

TEST(PolicyMatchGraph, PicksTheActionsEachNetworkPicksAloneAsRowsChange) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	torch::manual_seed(7);

	// More networks than streams, so some of them share one.
	constexpr int NETWORKS = 10;
	std::vector<std::unique_ptr<RocketForge::NetworkSet>> networks;
	std::vector<RocketForge::PolicyMatchRuntime> runtimes;
	RocketForge::PartialModelConfig policy;
	policy.layerSizes = {16};

	for (int i = 0; i < NETWORKS; i++) {
		const int obsSize = 3 + i % 2;
		networks.push_back(std::make_unique<RocketForge::NetworkSet>(
			RocketForge::NetworkSetConfig{.policy = policy},
			RocketForge::NetworkShape{obsSize, NUM_ACTIONS},
			torch::kCUDA
		));
		runtimes.push_back(MakeRuntime(*networks.back(), obsSize));
	}

	struct Case {
		std::string label;
		int firstNetworkRows;
		int otherNetworkRows;
		bool rowsMayGrow;
	};

	const Case cases[] = {
		{"first recording", 40, 5, true},
		{"grows within the headroom", 45, 6, true},
		{"outgrows its rows", 90, 5, true},
		{"a network sits out", 0, 5, false},
		{"far fewer rows", 1, 1, false},
	};

	ASSERT_TRUE(RocketForge::PolicyMatchGraph::Supports(torch::kCUDA, runtimes));
	RocketForge::PolicyMatchGraph graph(torch::kCUDA, runtimes);

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		std::vector<int64_t> rows(NETWORKS, testCase.otherNetworkRows);
		rows[0] = testCase.firstNetworkRows;
		graph.Prepare(rows, testCase.rowsMayGrow);

		// The second run replays the same recording with new inputs.
		for (int run = 0; run < 2; run++) {
			SCOPED_TRACE(run);
			std::vector<std::vector<int64_t>> expected;

			for (int i = 0; i < NETWORKS; i++) {
				const torch::Tensor obs = torch::randn({rows[i], runtimes[i].obsSize});
				torch::Tensor masks = torch::randint(2, {rows[i], NUM_ACTIONS}, torch::kUInt8);
				const int alwaysAllowed = (i + run) % NUM_ACTIONS;
				masks.select(1, alwaysAllowed).fill_(1);

				std::copy_n(obs.data_ptr<float>(), obs.numel(), graph.Obs(i));
				std::copy_n(masks.data_ptr<uint8_t>(), masks.numel(), graph.ActionMasks(i));
				expected.push_back(rows[i] > 0 ? InferAlone(runtimes[i], obs, masks) : std::vector<int64_t>());
			}

			graph.Run();

			for (int i = 0; i < NETWORKS; i++) {
				SCOPED_TRACE(i);
				const std::vector<int64_t> actions(graph.Actions(i), graph.Actions(i) + rows[i]);
				ASSERT_EQ(actions, expected[i]);
			}
		}
	}
}

TEST(PolicyMatchGraph, SupportsOnlyRuntimesItCanRecord) {
	ROCKETFORGE_REQUIRE_CUDA();
	RocketForge::PartialModelConfig policy;
	policy.layerSizes = {4};
	const int obsSize = 2;
	RocketForge::NetworkSet networks({.policy = policy}, {obsSize, NUM_ACTIONS}, torch::kCUDA);
	const RocketForge::PolicyMatchRuntime supported = MakeRuntime(networks, obsSize);

	RocketForge::PolicyMatchRuntime withoutGraph = supported;
	withoutGraph.useCudaGraph = false;

	// Its first actions are sampled and the rest aren't, so one recording can't hold both.
	RocketForge::PolicyMatchRuntime stochasticKickoff = supported;
	stochasticKickoff.stochasticKickoff = true;

	// Recorded random draws come from the device's own generator.
	RocketForge::PolicyMatchRuntime ownGenerator = supported;
	ownGenerator.actionGenerator = torch::make_generator<at::CPUGeneratorImpl>();

	ASSERT_TRUE(RocketForge::PolicyMatchGraph::Supports(torch::kCUDA, {supported, supported}));
	ASSERT_FALSE(RocketForge::PolicyMatchGraph::Supports(torch::kCPU, {supported}));
	ASSERT_FALSE(RocketForge::PolicyMatchGraph::Supports(torch::kCUDA, {supported, withoutGraph}));
	ASSERT_FALSE(RocketForge::PolicyMatchGraph::Supports(torch::kCUDA, {supported, stochasticKickoff}));
	ASSERT_FALSE(RocketForge::PolicyMatchGraph::Supports(torch::kCUDA, {supported, ownGenerator}));
}
