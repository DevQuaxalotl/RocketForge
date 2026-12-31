#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/Inference/RecentPolicyEnsemble.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeLearner/Rollout/GroupStepGraph.h>

#include <torch/cuda.h>

#include <array>
#include <bit>
#include <chrono>
#include <thread>
#include <utility>
#include <vector>

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>

namespace {
	/** The temperature Collect starts with, and the one it changes to at temperatureChangeAt. */
	constexpr float FIRST_TEMPERATURE = 1, CHANGED_TEMPERATURE = 0.7f;

	/** How far a step's recorded entropies may sit from a separate forward's, from float rounding alone. */
	constexpr float ENTROPY_ROUNDING = 1e-5f;

	/** One group's fixed staging and grid storage, with rows that differ every step. */
	struct GroupRollout {
		static constexpr int OBS_SIZE = 37, NUM_ACTIONS = 21, ROWS = 64, STEPS = 6;

		RocketForge::NetworkSet models;
		torch::Tensor hostStates, hostMasks, hostActions, states, masks, gridStates, gridMasks, gridLogProbs, gridEntropies;
		std::vector<torch::Tensor> stepStates;

		explicit GroupRollout(const torch::Device& device) : models(MakeConfig(), {OBS_SIZE, NUM_ACTIONS}, device) {
			const auto pinned = torch::TensorOptions().pinned_memory(true);
			hostStates = torch::zeros({ROWS, OBS_SIZE}, pinned);
			hostMasks = torch::ones({ROWS, NUM_ACTIONS}, pinned.dtype(torch::kUInt8));
			hostActions = torch::zeros({ROWS}, pinned.dtype(torch::kLong));
			states = torch::zeros({ROWS, OBS_SIZE}, torch::TensorOptions().device(device));
			masks = torch::zeros({ROWS, NUM_ACTIONS}, states.options().dtype(torch::kUInt8));
			gridStates = torch::zeros({ROWS, STEPS, OBS_SIZE}, states.options());
			gridMasks = torch::zeros({ROWS, STEPS, NUM_ACTIONS}, masks.options());
			gridLogProbs = torch::zeros({ROWS, STEPS}, states.options());
			gridEntropies = torch::zeros({ROWS, STEPS}, states.options());

			for (int step = 0; step < STEPS; ++step)
				stepStates.push_back(torch::randn({ROWS, OBS_SIZE}));
		}

		static RocketForge::NetworkSetConfig MakeConfig() {
			RocketForge::PartialModelConfig policy;
			policy.layerSizes = {48, 48};
			return {.policy = policy};
		}

		RocketForge::GroupStepInputs Inputs(int64_t step, float temperature) const {
			const bool deterministic = false;
			const float minActionProbability = 0;
			return {
				models,
				deterministic,
				temperature,
				minActionProbability,
				step,
				hostStates,
				hostMasks,
				states,
				masks,
				gridStates,
				gridMasks,
				gridLogProbs,
				gridEntropies,
				hostActions
			};
		}

		/** Writes step's rows the way the collector's workers do, after the previous step's replay finished reading the staging. */
		void Stage(int step) { hostStates.copy_(stepStates[step]); }
	};

	struct RolloutResult {
		torch::Tensor gridStates, gridLogProbs, gridEntropies, nextDraw;
		std::vector<torch::Tensor> actions;
	};

	/**
	 * Collects every step, prelaunching each step after the first when prelaunch is set and staging its rows only after the launch.
	 * cancelAt prelaunches that step and then cancels it, so the step reruns as an ordinary replay;
	 * temperatureChangeAt changes a baked-in setting while that step is prelaunched;
	 * timeoutAt stages that step's rows only after its gate stopped waiting, so the step reruns after its replay.
	 */
	RolloutResult Collect(GroupRollout& rollout, bool prelaunch, int cancelAt, int temperatureChangeAt, int timeoutAt) {
		const uint64_t seed = 812;
		torch::manual_seed(seed);
		RocketForge::GroupStepGraph graph;
		graph.BeginRollout();
		RolloutResult result;

		for (int step = 0; step < GroupRollout::STEPS; ++step) {
			const bool prelaunched = prelaunch && step > 0 && graph.Prelaunch();
			EXPECT_EQ(prelaunched, prelaunch && step > 0) << "step " << step;

			// Long enough for a step that didn't wait for its ticket to finish before its rows exist,
			// or, at timeoutAt, past the gate's one-second limit.
			const auto ungatedStepTime = std::chrono::milliseconds(20);
			const auto pastTimeout = std::chrono::milliseconds(1500);
			if (prelaunched)
				std::this_thread::sleep_for(step == timeoutAt ? pastTimeout : ungatedStepTime);

			rollout.Stage(step);

			if (prelaunched && step == cancelAt)
				EXPECT_TRUE(graph.CancelPrelaunch());

			const float stepTemperature = step >= temperatureChangeAt ? CHANGED_TEMPERATURE : FIRST_TEMPERATURE;
			EXPECT_TRUE(graph.Prepare(rollout.Inputs(step, stepTemperature))) << "step " << step;
			graph.Replay();
			torch::cuda::synchronize();
			EXPECT_EQ(graph.RerunTimedOutStep(), prelaunched && step == timeoutAt) << "step " << step;
			torch::cuda::synchronize();
			result.actions.push_back(rollout.hostActions.clone());
		}

		EXPECT_FALSE(graph.Prelaunch());
		result.gridStates = rollout.gridStates.cpu();
		result.gridLogProbs = rollout.gridLogProbs.cpu();
		result.gridEntropies = rollout.gridEntropies.cpu();
		result.nextDraw = torch::rand({4}, torch::TensorOptions().device(rollout.states.device())).cpu();
		return result;
	}
}

TEST(GroupStepGraph, RecapturesReuseTheirMemory) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	const torch::Device device(torch::kCUDA);
	constexpr int obsSize = 123, numActions = 90, rows = 1000, steps = 4, captures = 6;

	// The first recapture can still reserve one more block, depending on the memory earlier tests left cached.
	// Growth counts from there: memory that isn't reused grows at every capture.
	constexpr int baselineCapture = 1;

	RocketForge::PartialModelConfig policy;
	policy.layerSizes = {1024, 1024};
	RocketForge::NetworkSet models({.policy = policy}, {obsSize, numActions}, device);

	const auto pinned = torch::TensorOptions().pinned_memory(true);
	const auto hostStates = torch::randn({rows, obsSize}, pinned);
	const auto hostMasks = torch::ones({rows, numActions}, pinned.dtype(torch::kUInt8));
	const auto hostActions = torch::zeros({rows}, pinned.dtype(torch::kLong));
	const auto states = torch::zeros({rows, obsSize}, torch::TensorOptions().device(device));
	const auto masks = torch::zeros({rows, numActions}, states.options().dtype(torch::kUInt8));
	const auto gridStates = torch::zeros({rows, steps, obsSize}, states.options());
	const auto gridMasks = torch::zeros({rows, steps, numActions}, masks.options());
	const auto gridLogProbs = torch::zeros({rows, steps}, states.options());
	const auto gridEntropies = torch::zeros({rows, steps}, states.options());

	if (!RocketForge::ModelManager::CanSampleActionsInto(masks))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	const bool deterministic = false;
	const float temperature = 1, minActionProbability = 0;
	const int64_t firstStep = 0;
	const RocketForge::GroupStepInputs inputs{
		models,
		deterministic,
		temperature,
		minActionProbability,
		firstStep,
		hostStates,
		hostMasks,
		states,
		masks,
		gridStates,
		gridMasks,
		gridLogProbs,
		gridEntropies,
		hostActions
	};

	RocketForge::GroupStepGraph graph;
	int64_t baselineReserved = 0;

	// Clearing the graph cache retires every captured graph, so each rollout below captures again.
	for (int capture = 0; capture < captures; ++capture) {
		graph.BeginRollout();
		ASSERT_TRUE(graph.Prepare(inputs));
		graph.Replay();
		torch::cuda::synchronize();
		RocketForge::ModelManager::ClearCudaGraphCache();

		const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(c10::cuda::current_device());
		const int64_t reserved = stats.reserved_bytes[0].current;

		if (capture == baselineCapture)
			baselineReserved = reserved;
		else if (capture > baselineCapture)
			EXPECT_EQ(reserved, baselineReserved) << "capture " << capture;
	}
}

TEST(GroupStepGraph, AFailedCaptureIsTriedAgainInALaterRollout) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	GroupRollout rollout{torch::Device(torch::kCUDA)};
	if (!RocketForge::ModelManager::CanSampleActionsInto(rollout.masks))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	// The capture refuses host actions that aren't contiguous.
	const torch::Tensor contiguousActions = rollout.hostActions;
	const torch::Tensor stridedActions =
		torch::zeros({GroupRollout::ROWS, 2}, torch::TensorOptions().dtype(torch::kLong).pinned_memory(true)).select(1, 0);
	const int firstStep = 0;
	RocketForge::GroupStepGraph graph;

	const auto prepare = [&](const torch::Tensor& hostActions) {
		rollout.hostActions = hostActions;
		return graph.Prepare(rollout.Inputs(firstStep, FIRST_TEMPERATURE));
	};

	testing::internal::CaptureStdout();
	graph.BeginRollout();
	EXPECT_FALSE(prepare(stridedActions));
	EXPECT_FALSE(prepare(contiguousActions)) << "The rest of the rollout collects without a graph";

	graph.BeginRollout();
	EXPECT_FALSE(prepare(stridedActions));

	graph.BeginRollout();
	EXPECT_FALSE(prepare(contiguousActions)) << "The second failure in a row waits two rollouts";

	graph.BeginRollout();
	EXPECT_TRUE(prepare(contiguousActions));

	const std::string log = testing::internal::GetCapturedStdout();
	const std::string warning = "Mismatched step rows";
	EXPECT_NE(log.find(warning), std::string::npos) << log;
	EXPECT_EQ(log.find(warning), log.rfind(warning)) << log;
}

TEST(GroupStepGraph, PrelaunchedStepsWaitForTheirRowsAndMatchOrdinaryReplays) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	const torch::Device device(torch::kCUDA);
	torch::manual_seed(5);
	GroupRollout rollout(device);

	if (!RocketForge::ModelManager::CanSampleActionsInto(rollout.masks))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	{
		RocketForge::GroupStepGraph probe;
		probe.BeginRollout();
		ASSERT_TRUE(probe.Prepare(rollout.Inputs(0, 1)));
		probe.Replay();
		torch::cuda::synchronize();
		if (!probe.Prelaunch())
			GTEST_SKIP() << "The collection step gate is unavailable";
		probe.CancelPrelaunch();
	}

	const int noStep = GroupRollout::STEPS;
	const int cancelAt = 2, temperatureChangeAt = 4, timeoutAt = 3;
	const RolloutResult ordinary = Collect(rollout, false, noStep, temperatureChangeAt, noStep);
	const RolloutResult prelaunched = Collect(rollout, true, cancelAt, temperatureChangeAt, timeoutAt);

	// Each step's grid rows are the rows staged after its launch, so the gate held the step until they were written.
	for (int step = 0; step < GroupRollout::STEPS; ++step)
		EXPECT_TRUE(torch::equal(ordinary.gridStates.select(1, step), rollout.stepStates[step])) << "step " << step;

	// Each step's entropies are its policy's, at the temperature the step ran with.
	for (int step = 0; step < GroupRollout::STEPS; ++step) {
		const float stepTemperature = step >= temperatureChangeAt ? CHANGED_TEMPERATURE : FIRST_TEMPERATURE;
		const auto states = ordinary.gridStates.select(1, step).to(rollout.states.device());
		const auto masks = torch::ones({GroupRollout::ROWS, GroupRollout::NUM_ACTIONS}, rollout.masks.options());
		const float noActionFloor = 0;
		const auto probs =
			RocketForge::ModelManager::InferPolicyProbsFromModels(rollout.models, states, masks, stepTemperature, noActionFloor);
		const auto expected = RocketForge::PolicyEntropy(probs).cpu();
		EXPECT_LT((ordinary.gridEntropies.select(1, step) - expected).abs().max().item<float>(), ENTROPY_ROUNDING) << "step " << step;
	}

	// Committed, cancelled, timed-out and recaptured steps take the same random numbers as ordinary replays,
	// and leave the generator where they did.
	EXPECT_TRUE(torch::equal(prelaunched.gridStates, ordinary.gridStates));
	EXPECT_TRUE(torch::equal(prelaunched.gridLogProbs, ordinary.gridLogProbs));
	EXPECT_TRUE(torch::equal(prelaunched.gridEntropies, ordinary.gridEntropies));
	EXPECT_TRUE(torch::equal(prelaunched.nextDraw, ordinary.nextDraw));

	for (int step = 0; step < GroupRollout::STEPS; ++step)
		EXPECT_TRUE(torch::equal(prelaunched.actions[step], ordinary.actions[step])) << "step " << step;
}

TEST(GroupStepGraph, CancelledPrelaunchPreservesUnrelatedRandomDraws) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	GroupRollout rollout(torch::Device("cuda"));
	if (!RocketForge::ModelManager::CanSampleActionsInto(rollout.masks))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	RocketForge::GroupStepGraph graph;
	graph.BeginRollout();
	ASSERT_TRUE(graph.Prepare(rollout.Inputs(0, 1)));
	graph.Replay();
	torch::cuda::synchronize();

	auto draw = torch::empty({16}, rollout.states.options());
	constexpr uint64_t seed = 192;
	torch::manual_seed(seed);
	const auto expected = draw.uniform_().clone();
	const auto following = draw.uniform_().clone();
	torch::cuda::synchronize();

	torch::manual_seed(seed);
	if (!graph.Prelaunch())
		GTEST_SKIP() << "The collection step gate is unavailable";

	draw.uniform_();
	ASSERT_TRUE(graph.CancelPrelaunch());
	EXPECT_TRUE(draw.equal(expected));
	EXPECT_TRUE(draw.uniform_().equal(following));
}

TEST(GroupStepGraph, RecapturesWhenAnOpponentGainsOrLosesNormalization) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	torch::manual_seed(314);
	GroupRollout rollout(torch::Device("cuda"));
	if (!RocketForge::ModelManager::CanSampleActionsInto(rollout.masks))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	rollout.Stage(0);
	auto normalized = rollout.models.ClonePolicy();
	normalized.Policy().config.standardizedInputs = GroupRollout::OBS_SIZE;
	const auto offset = torch::full({GroupRollout::OBS_SIZE}, 3.f, rollout.states.options());
	normalized.Policy().SetInputAffine(torch::stack({offset, torch::ones_like(offset)}));

	const auto indexed = rollout.states.options().dtype(torch::kLong);
	const auto rows = torch::arange(GroupRollout::ROWS, indexed);
	const auto hostPackedRows =
		torch::arange(GroupRollout::ROWS, rollout.hostActions.options().pinned_memory(true)).view({1, GroupRollout::ROWS});
	const auto packedRows = torch::zeros({1, GroupRollout::ROWS}, indexed);
	const auto hostPackedPos = torch::arange(GroupRollout::ROWS, rollout.hostActions.options().pinned_memory(true));
	const auto packedPos = torch::zeros({GroupRollout::ROWS}, indexed);
	constexpr int slotCount = 1;
	constexpr bool perSlot = true;
	RocketForge::RecentPolicyEnsemble ensemble(slotCount, perSlot);
	const RocketForge::GroupOpponentInputs
		opponents{ensemble, rows, hostPackedRows, packedRows, hostPackedPos, packedPos, 1, GroupRollout::ROWS};
	RocketForge::GroupStepGraph graph;
	graph.BeginRollout();
	torch::Tensor previous;

	for (int step = 0; step < 3; ++step) {
		const auto& source = step == 1 ? rollout.models : normalized;
		ensemble.SetSlot(0, source);
		if (step)
			EXPECT_FALSE(graph.Prelaunch());

		auto inputs = rollout.Inputs(step, 1.f);
		inputs.deterministic = true;
		inputs.opponents = &opponents;
		ASSERT_TRUE(graph.Prepare(inputs));
		graph.Replay();
		torch::cuda::synchronize();
		EXPECT_FALSE(graph.RerunTimedOutStep());

		const auto expected = source.Policy().Forward(rollout.states).argmax(-1).cpu();
		EXPECT_TRUE(rollout.hostActions.equal(expected));
		EXPECT_EQ(rollout.gridLogProbs.select(1, step).count_nonzero().item<int64_t>(), 0);
		if (previous.defined())
			EXPECT_FALSE(expected.equal(previous));
		previous = expected;
	}
}

TEST(GroupStepGraph, ACancelledStepWhoseGateStoppedWaitingNeedsNoRerun) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	const torch::Device device(torch::kCUDA);
	GroupRollout rollout(device);

	if (!RocketForge::ModelManager::CanSampleActionsInto(rollout.masks))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	RocketForge::GroupStepGraph graph;
	graph.BeginRollout();
	ASSERT_TRUE(graph.Prepare(rollout.Inputs(0, 1)));
	graph.Replay();
	torch::cuda::synchronize();

	if (!graph.Prelaunch())
		GTEST_SKIP() << "The collection step gate is unavailable";

	// Past the gate's one-second limit, the step runs without its ticket instead of holding the device.
	// The cancelled step's outputs are rewritten by the step that replaces it, so nothing reruns.
	const auto pastTimeout = std::chrono::milliseconds(1500);
	std::this_thread::sleep_for(pastTimeout);
	EXPECT_TRUE(graph.CancelPrelaunch());
	EXPECT_FALSE(graph.RerunTimedOutStep());
}

TEST(GroupStepGraph, PackedRecentOpponentsMatchSlotPoliciesAndSurviveCapacityGrowth) {
	ROCKETFORGE_REQUIRE_CUDA();
	torch::NoGradGuard noGrad;
	torch::manual_seed(709);
	const torch::Device device(torch::kCUDA);
	GroupRollout rollout(device);

	if (!RocketForge::ModelManager::CanSampleActionsInto(rollout.masks))
		GTEST_SKIP() << "Fused action sampling is unavailable";

	constexpr int slotCount = 3;
	constexpr bool perSlot = true;
	RocketForge::RecentPolicyEnsemble ensemble(slotCount, perSlot);
	std::vector<RocketForge::NetworkSet> slotModels;

	for (int slot = 0; slot < slotCount; ++slot) {
		slotModels.push_back(rollout.models.ClonePolicy());
		for (torch::Tensor& param : slotModels.back().Policy().parameters())
			param.add_(0.25f * static_cast<float>(slot + 1));
		ensemble.SetSlot(slot, slotModels.back());
	}

	const auto deviceLong = rollout.states.options().dtype(torch::kLong);
	const auto hostLong = torch::TensorOptions().dtype(torch::kLong).pinned_memory(true);
	constexpr int64_t oppRows = 32;
	constexpr int64_t maxControlled = 16;
	const torch::Tensor rows = torch::arange(oppRows, deviceLong);
	const torch::Tensor hostPackedRowsStorage = torch::zeros({slotCount * maxControlled}, hostLong);
	const torch::Tensor packedRowsStorage = torch::zeros({slotCount * maxControlled}, deviceLong);
	const torch::Tensor hostPackedPos = torch::full({oppRows}, -1, hostLong);
	const torch::Tensor packedPos = torch::full({oppRows}, -1, deviceLong);

	// Builds one step's packed table and positions from {row, slot} pairs.
	auto stageStep = [&](uint32_t slots, int64_t rowsPerSlot, const std::vector<std::pair<int64_t, int>>& assignments) {
		const int64_t activeSlots = std::popcount(slots);
		int64_t* packedPtr = hostPackedRowsStorage.data_ptr<int64_t>();
		int64_t* posPtr = hostPackedPos.data_ptr<int64_t>();
		std::fill_n(packedPtr, activeSlots * rowsPerSlot, 0);
		std::fill_n(posPtr, oppRows, -1);
		std::array<int64_t, slotCount> cursors = {};

		for (const auto& [row, slot] : assignments) {
			// The slot's slice number is how many set slots are below it.
			const int compact = std::popcount(slots & ((uint32_t{1} << slot) - 1));
			const int64_t flat = static_cast<int64_t>(compact) * rowsPerSlot + cursors[compact]++;
			packedPtr[flat] = row;
			posPtr[row] = flat;
		}

		return RocketForge::GroupOpponentInputs{
			ensemble,
			rows,
			hostPackedRowsStorage.narrow(0, 0, activeSlots * rowsPerSlot).view({activeSlots, rowsPerSlot}),
			packedRowsStorage.narrow(0, 0, activeSlots * rowsPerSlot).view({activeSlots, rowsPerSlot}),
			hostPackedPos,
			packedPos,
			slots,
			rowsPerSlot,
		};
	};

	RocketForge::GroupStepGraph graph;
	graph.BeginRollout();

	// Step 0: sparse slots 0b101, rowsPerSlot=8.
	const std::vector<std::pair<int64_t, int>> step0Assign = {{0, 0}, {1, 0}, {4, 0}, {5, 0}, {8, 2}, {9, 2}, {12, 2}, {13, 2}};
	rollout.Stage(0);
	const RocketForge::GroupOpponentInputs opp0 = stageStep(0b101, 8, step0Assign);
	auto inputs0 = rollout.Inputs(0, 1.f);
	inputs0.deterministic = true;
	inputs0.opponents = &opp0;
	ASSERT_TRUE(graph.Prepare(inputs0));
	graph.Replay();
	torch::cuda::synchronize();

	const torch::Tensor learnerActions0 = rollout.models.Policy().Forward(rollout.states).argmax(-1).cpu();
	const torch::Tensor slot0Actions0 = slotModels[0].Policy().Forward(rollout.states).argmax(-1).cpu();
	const torch::Tensor slot2Actions0 = slotModels[2].Policy().Forward(rollout.states).argmax(-1).cpu();
	torch::Tensor expected0 = learnerActions0.clone();
	for (const auto& [row, slot] : step0Assign)
		expected0[row] = (slot == 0 ? slot0Actions0 : slot2Actions0)[row];
	EXPECT_TRUE(rollout.hostActions.equal(expected0));

	const torch::Tensor logProbs0 = rollout.gridLogProbs.select(1, 0).cpu();
	for (const auto& [row, slot] : step0Assign)
		EXPECT_EQ(logProbs0[row].item<float>(), 0.f) << "controlled row " << row;

	// Step 1: grow rowsPerSlot (8 -> 12) while keeping the exact same slot mask (0b101) to verify rowsPerSlot is part of the graph key.
	const bool gateAvailable = graph.Prelaunch();
	const std::vector<std::pair<int64_t, int>> step1Assign =
		{{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0}, {9, 2}, {10, 2}};
	rollout.Stage(1);
	const RocketForge::GroupOpponentInputs opp1 = stageStep(0b101, 12, step1Assign);
	auto inputs1 = rollout.Inputs(1, 1.f);
	inputs1.deterministic = true;
	inputs1.opponents = &opp1;
	ASSERT_TRUE(graph.Prepare(inputs1));
	graph.Replay();
	torch::cuda::synchronize();

	const torch::Tensor learnerActions1 = rollout.models.Policy().Forward(rollout.states).argmax(-1).cpu();
	const torch::Tensor slot0Actions1 = slotModels[0].Policy().Forward(rollout.states).argmax(-1).cpu();
	const torch::Tensor slot2Actions1 = slotModels[2].Policy().Forward(rollout.states).argmax(-1).cpu();
	torch::Tensor expected1 = learnerActions1.clone();
	for (const auto& [row, slot] : step1Assign)
		expected1[row] = (slot == 0 ? slot0Actions1 : slot2Actions1)[row];
	EXPECT_TRUE(rollout.hostActions.equal(expected1));

	// Step 2: prelaunch the 0b101/rowsPerSlot=12 graph, then expand both activeSlots (0b111) and rowsPerSlot (16).
	EXPECT_EQ(graph.Prelaunch(), gateAvailable);
	const std::vector<std::pair<int64_t, int>> step2Assign =
		{{0, 0}, {1, 0}, {2, 1}, {3, 1}, {4, 1}, {5, 1}, {6, 1}, {7, 1}, {8, 1}, {9, 1}, {10, 1}, {11, 2}, {12, 2}};
	rollout.Stage(2);
	const RocketForge::GroupOpponentInputs opp2 = stageStep(0b111, 16, step2Assign);
	auto inputs2 = rollout.Inputs(2, 1.f);
	inputs2.deterministic = true;
	inputs2.opponents = &opp2;
	ASSERT_TRUE(graph.Prepare(inputs2));
	graph.Replay();
	torch::cuda::synchronize();

	const torch::Tensor learnerActions2 = rollout.models.Policy().Forward(rollout.states).argmax(-1).cpu();
	const torch::Tensor slot0Actions2 = slotModels[0].Policy().Forward(rollout.states).argmax(-1).cpu();
	const torch::Tensor slot1Actions2 = slotModels[1].Policy().Forward(rollout.states).argmax(-1).cpu();
	const torch::Tensor slot2Actions2 = slotModels[2].Policy().Forward(rollout.states).argmax(-1).cpu();
	torch::Tensor expected2 = learnerActions2.clone();
	for (const auto& [row, slot] : step2Assign)
		expected2[row] = (slot == 0 ? slot0Actions2 : (slot == 1 ? slot1Actions2 : slot2Actions2))[row];
	EXPECT_TRUE(rollout.hostActions.equal(expected2));

	if (!gateAvailable)
		GTEST_SKIP() << "The collection step gate is unavailable, so no step was prelaunched";
}
#endif
