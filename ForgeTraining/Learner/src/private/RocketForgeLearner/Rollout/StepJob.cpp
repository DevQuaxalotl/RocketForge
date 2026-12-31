#include "StepJob.h"
#include "GroupStepGraph.h"

#include <RocketForgeLearner/GoalReplay/GoalReplay.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Opponents/RecentRowPacking.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Util/Timer.h>
#include <RocketForgeLearner/Metrics/AvgTracker.h>
#include <RocketForgeLearner/Util/WelfordStat.h>
#include <RocketForgeInference/Inference/ModelManager.h>

#include <ATen/ops/index_select.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RLGymCPP/ThreadPool.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <span>
#include <unordered_map>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAEvent.h>
#include <cuda_runtime_api.h>
#endif

using namespace RLGC;
using RocketSim::Team;
using namespace RocketForge;

namespace {
	constexpr uint64_t CUDA_INFERENCE_TIMING_SAMPLE_INTERVAL = 16;
	constexpr int64_t LEARNER_CUDA_GRAPH_BATCH_QUANTUM = 64;

	// Each player's per-step writes take far less time than handing a job to the thread pool, so a 1v1 with 128 arenas runs serially.
	constexpr int PLAYERS_PER_APPEND_JOB = 256;

	// Goal replay's random stream, apart from the arenas' own streams, which are numbered from zero.
	constexpr uint64_t GOAL_REPLAY_SEED_STREAM = ~0ull;

	int64_t GetCudaGraphBatchBucket(int64_t batchSize) {
		if (batchSize <= LEARNER_CUDA_GRAPH_BATCH_QUANTUM)
			return LEARNER_CUDA_GRAPH_BATCH_QUANTUM;
		if (batchSize > INT64_MAX - (LEARNER_CUDA_GRAPH_BATCH_QUANTUM - 1))
			return batchSize;
		return ((batchSize + LEARNER_CUDA_GRAPH_BATCH_QUANTUM - 1) / LEARNER_CUDA_GRAPH_BATCH_QUANTUM) * LEARNER_CUDA_GRAPH_BATCH_QUANTUM;
	}

	size_t FirstNonFiniteFloat(std::span<const float> values) {
		constexpr size_t GROUP_SIZE = 8;
		constexpr uint32_t EXPONENT_MASK = 0x7f800000u;

		// One branch per group lets the compiler vectorize the exponent checks.
		size_t i = 0;

		for (; values.size() - i >= GROUP_SIZE; i += GROUP_SIZE) {
			uint32_t invalid = 0;
			for (size_t lane = 0; lane < GROUP_SIZE; ++lane)
				invalid |= (std::bit_cast<uint32_t>(values[i + lane]) & EXPONENT_MASK) == EXPONENT_MASK;
			if (invalid)
				break;
		}

		for (; i < values.size(); ++i)
			if ((std::bit_cast<uint32_t>(values[i]) & EXPONENT_MASK) == EXPONENT_MASK)
				break;

		return i;
	}

	template <typename T>
	void AppendDimListRow(std::vector<T>& dest, const DimList2<T>& source, size_t rowIdx) {
		RG_ASSERT(rowIdx < source.size[0]);
		size_t rowSize = source.size[1];
		auto startItr = source.data.begin() + (rowIdx * rowSize);
		dest.insert(dest.end(), startItr, startItr + rowSize);
	}
}

namespace RocketForge {
	using StartGroupFn = std::function<void(const ArenaStepGroup&)>;

	// Staggered collection runs the lead group a step ahead, so the trail group's physics overlaps the lead's next inference.
	constexpr size_t STAGGERED_GROUP_COUNT = 2;
	constexpr size_t LEAD_GROUP = 0;
	constexpr size_t TRAIL_GROUP = 1;

	// The collector owns the pinned inputs and rollout grid for the lifetime of the device replay.
	struct GroupStepRequest {
		const NetworkSet& models;
		const NetworkInferenceSettings& inference;
		int64_t step;
		const ArenaStepGroup& group;
		const torch::Tensor& hostStates;
		const torch::Tensor& hostMasks;
		const RolloutGrid& grid;
		const GroupOpponentInputs* opponents;
		const GroupStaticInputs* statics;
	};

	/** Where the step's policy runs: it moves the staged observations to the policy and hands each group's actions back. */
	class StepDevice {
	public:
		virtual ~StepDevice() = default;

		/** True when the host staging buffers are pinned for asynchronous uploads. */
		virtual bool PinsStaging() const = 0;

		/** True when PreparePolicy infers every learner row in one forward, instead of InferGroup inferring each group. */
		virtual bool InfersWholeBatch() const = 0;

		/** True when each group can sample its recent and static opponents' actions with the fused kernel. */
		virtual bool SupportsGroupOpponents() const { return false; }

		/** True when InferGroup keeps its inputs in fixed buckets, so CUDA graphs replay on the same addresses. */
		virtual bool KeepsGraphInputs() const { return false; }

		/** Sets states and masks to the policy's view of the staged observations and masks. */
		virtual void Upload(
			const torch::Tensor& hostStates,
			const torch::Tensor& hostMasks,
			torch::Tensor& states,
			torch::Tensor& masks
		) = 0;

		virtual void BeginRollout() {}

		virtual void BeginStep() {}

		/** Hands back group index's chosen actions; startPhysics runs now or from FinishDeliveries. */
		virtual void Deliver(
			size_t index,
			const ArenaStepGroup& group,
			const torch::Tensor& chosen,
			IList& actions,
			const StartGroupFn& startPhysics
		) = 0;

		/** Runs after every group's forward was queued, and starts the physics Deliver left waiting. */
		virtual void FinishDeliveries(const std::vector<ArenaStepGroup>&, IList&, const StartGroupFn&) {}

		/** Readies group index's whole-step graph; false, with nothing queued, when it can't run and the caller must infer another way. */
		virtual bool PrepareGroupStep(size_t, const GroupStepRequest&) { return false; }

		/** Queues group index's prepared step, or commits its prelaunched one; FinishDeliveries or AwaitActions hands back its actions. */
		virtual void ReplayGroupStep(size_t) {}

		/**
		 * Launches group index's graph for its next step before the group's rows are staged, so the launch overlaps physics.
		 * The step waits on the device until PrepareGroupStep and ReplayGroupStep commit it or CancelGroupPrelaunches releases it.
		 * False when nothing was launched.
		 */
		virtual bool PrelaunchGroupStep(size_t) { return false; }

		/** Releases and undoes every prelaunched step that won't be committed; see GroupStepGraph::CancelPrelaunch. */
		virtual void CancelGroupPrelaunches() {}

		/** Waits for group index's queued actions alone and copies them into actions, without starting physics. */
		virtual void AwaitActions(size_t, const ArenaStepGroup&, IList&) {}

		/** The inference calls one step makes with this many groups. */
		virtual uint64_t CallsPerStep(size_t groups) const = 0;

		/** Runs once every arena finished the step. */
		virtual void EndStep(size_t groups) {}

		virtual void Report(RocketForge::Report&) const {}
	};
}

namespace {
	/** CPU matrix multiplication and seeded sampling depend on batch shape, so the CPU infers the learner rows in one forward. */
	class HostStepDevice final : public StepDevice {
	public:
		bool PinsStaging() const override { return false; }

		bool InfersWholeBatch() const override { return true; }

		void Upload(const torch::Tensor& hostStates, const torch::Tensor& hostMasks, torch::Tensor& states, torch::Tensor& masks) override {
			states = hostStates;
			masks = hostMasks;
		}

		void Deliver(size_t, const ArenaStepGroup& group, const torch::Tensor& chosen, IList& out, const StartGroupFn& start) override {
			const int count = group.endPlayer - group.firstPlayer;
			if (count)
				std::copy_n(chosen.data_ptr<int64_t>(), count, out.begin() + group.firstPlayer);
			start(group);
		}

		uint64_t CallsPerStep(size_t) const override { return 1; }
	};

#ifdef RG_CUDA_SUPPORT
	/** Queues every group's forward and readback before waiting on the first, since each worker group needs only its own actions. */
	class CudaStepDevice final : public StepDevice {
	public:
		CudaStepDevice(torch::Device device, int64_t players, int64_t obsSize, int64_t numActions, bool cudaGraphs) :
				_cudaGraphs(cudaGraphs) {
			_hostActions = torch::empty({players}, torch::TensorOptions().dtype(torch::kLong).pinned_memory(true));
			_states = torch::empty({players, obsSize}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
			_masks = torch::empty({players, numActions}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
		}

		bool PinsStaging() const override { return true; }

		bool InfersWholeBatch() const override { return false; }

		bool SupportsGroupOpponents() const override { return ModelManager::CanSampleActionsInto(_masks); }

		bool KeepsGraphInputs() const override { return _cudaGraphs; }

		void Upload(const torch::Tensor& hostStates, const torch::Tensor& hostMasks, torch::Tensor& states, torch::Tensor& masks) override {
			const bool asyncCopy = true;
			_states.copy_(hostStates, asyncCopy);
			_masks.copy_(hostMasks, asyncCopy);
			states = _states;
			masks = _masks;
		}

		void BeginRollout() override {
			_calls = _sampledCalls = _groupGraphReplays = _groupPrelaunches = _cancelledPrelaunches = _gateTimeouts = 0;
			_gpuSeconds = 0;

			// Staggered steps aren't timed, since each group's replay is queued at a different time.
			_sampling = false;

			for (const auto& graph : _groupGraphs)
				graph->BeginRollout();
		}

		void BeginStep() override {
			_sampling = _calls % CUDA_INFERENCE_TIMING_SAMPLE_INTERVAL == 0;
			if (_sampling)
				_start.record();
		}

		void Deliver(size_t index, const ArenaStepGroup& group, const torch::Tensor& chosen, IList&, const StartGroupFn&) override {
			const int count = group.endPlayer - group.firstPlayer;

			if (count) {
				const bool asyncCopy = true;
				_hostActions.narrow(0, group.firstPlayer, count).copy_(chosen, asyncCopy);
			}

			RecordActionsQueued(index);
		}

		bool PrepareGroupStep(size_t index, const GroupStepRequest& request) override {
			while (_groupGraphs.size() <= index)
				_groupGraphs.push_back(std::make_unique<GroupStepGraph>());

			const int64_t first = request.group.firstPlayer;
			const int64_t rows = request.group.endPlayer - first;
			const auto groupRows = [&](const torch::Tensor& all) { return all.narrow(0, first, rows); };
			const torch::Tensor hostStates = groupRows(request.hostStates), hostMasks = groupRows(request.hostMasks);
			const torch::Tensor states = groupRows(_states), masks = groupRows(_masks), hostActions = groupRows(_hostActions);
			const torch::Tensor gridStates = groupRows(request.grid.states), gridMasks = groupRows(request.grid.masks);
			const torch::Tensor gridLogProbs = groupRows(request.grid.logProbs), gridEntropies = groupRows(request.grid.entropies);

			const GroupStepInputs inputs{
				.models = request.models,
				.deterministic = request.inference.deterministic,
				.temperature = request.inference.temperature,
				.minActionProbability = request.inference.minActionProbability,
				.step = request.step,
				.hostStates = hostStates,
				.hostMasks = hostMasks,
				.states = states,
				.masks = masks,
				.gridStates = gridStates,
				.gridMasks = gridMasks,
				.gridLogProbs = gridLogProbs,
				.gridEntropies = gridEntropies,
				.hostActions = hostActions,
				.opponents = request.opponents,
				.statics = request.statics,
			};

			return _groupGraphs[index]->Prepare(inputs);
		}

		void ReplayGroupStep(size_t index) override {
			_groupGraphs[index]->Replay();
			RecordActionsQueued(index);
			++_groupGraphReplays;
		}

		bool PrelaunchGroupStep(size_t index) override {
			if (index >= _groupGraphs.size() || !_groupGraphs[index]->Prelaunch())
				return false;

			++_groupPrelaunches;
			return true;
		}

		void CancelGroupPrelaunches() override {
			for (const auto& graph : _groupGraphs)
				_cancelledPrelaunches += graph->CancelPrelaunch();
		}

		void FinishDeliveries(const std::vector<ArenaStepGroup>& groups, IList& actions, const StartGroupFn& startPhysics) override {
			if (_sampling)
				_end.record();

			for (size_t i = 0; i < groups.size(); ++i) {
				AwaitActions(i, groups[i], actions);
				startPhysics(groups[i]);
			}
		}

		void AwaitActions(size_t index, const ArenaStepGroup& group, IList& actions) override {
			const int64_t* host = _hostActions.data_ptr<int64_t>();
			_actionsReady[index].synchronize();

			// A host stalled for over a second while the step waited leaves it run on unstaged rows,
			// so it runs again on the real ones.
			if (index < _groupGraphs.size() && _groupGraphs[index]->RerunTimedOutStep()) {
				RG_LOG("Warning: a prelaunched collection step waited over a second for its observations, "
					   "so it ran again once they were staged.");
				++_gateTimeouts;
				RecordActionsQueued(index);
				_actionsReady[index].synchronize();
			}

			std::copy(host + group.firstPlayer, host + group.endPlayer, actions.begin() + group.firstPlayer);
		}

		uint64_t CallsPerStep(size_t groups) const override { return groups; }

		void EndStep(size_t groups) override {
			_calls += groups;
			if (!_sampling)
				return;

			_end.synchronize();
			_gpuSeconds += _start.elapsed_time(_end) / 1000.0;
			_sampledCalls += groups;
		}

		void Report(RocketForge::Report& report) const override {
			if (_sampledCalls > 0)
				report["Debug/Inference GPU Time Per Call"] = _gpuSeconds / _sampledCalls;
			report["Debug/Policy Inference Group Step Graph Replays"] = static_cast<double>(_groupGraphReplays);
			report["Debug/Policy Inference Group Step Prelaunches"] = static_cast<double>(_groupPrelaunches);
			report["Debug/Policy Inference Group Step Prelaunch Cancels"] = static_cast<double>(_cancelledPrelaunches);
			report["Debug/Policy Inference Group Step Gate Timeouts"] = static_cast<double>(_gateTimeouts);
		}

	private:
		void RecordActionsQueued(size_t index) {
			if (index >= _actionsReady.size())
				_actionsReady.resize(index + 1);

			_actionsReady[index].record();
		}

		std::vector<std::unique_ptr<GroupStepGraph>> _groupGraphs;
		const bool _cudaGraphs;
		torch::Tensor _hostActions, _states, _masks;
		at::cuda::CUDAEvent _start{cudaEventDefault}, _end{cudaEventDefault};
		std::vector<at::cuda::CUDAEvent> _actionsReady;
		uint64_t _calls = 0, _sampledCalls = 0, _groupGraphReplays = 0, _groupPrelaunches = 0, _cancelledPrelaunches = 0, _gateTimeouts = 0;
		double _gpuSeconds = 0;
		bool _sampling = false;
	};
#endif

	std::unique_ptr<StepDevice> MakeStepDevice(
		torch::Device device,
		int64_t players,
		int64_t obsSize,
		int64_t numActions,
		bool cudaGraphs
	) {
		if (device.is_cpu())
			return std::make_unique<HostStepDevice>();
#ifdef RG_CUDA_SUPPORT
		if (device.is_cuda())
			return std::make_unique<CudaStepDevice>(device, players, obsSize, numActions, cudaGraphs);
#endif
		throw std::runtime_error("Rollout collection supports only CPU and CUDA policy devices, and CUDA needs a CUDA build.");
	}
}

struct RocketForge::StepJob::StepTimings {
	double inferenceSeconds = 0, envSeconds = 0;
	uint64_t calls = 0;
};

RocketForge::StepJob::StepJob(Learner& learner, OpponentSlots& opponents) :
		_learner(learner),
		_config(learner.Config()),
		_envSet(learner.Envs()),
		_ppo(learner.TrainingAlgorithm()),
		_opponents(opponents),
		_obsStat(learner.ObsStats()),
		_numPlayers(_envSet.state.numPlayers),
		_obsSize(learner.ObsSize()),
		_numActions(learner.NumActions()),
		_trajectories(_numPlayers),
		_episodeStartRow(_numPlayers),
		_grid(_numPlayers, _obsSize, _numActions, _ppo.device),
		_recordRowKeys((bool)_config.runtime.onRolloutConsumed || (bool)_config.runtime.onRolloutCollected),
		_addOns(learner, opponents, _grid) {
	_concedingTeams.resize(_envSet.arenas.size());
	_stepTerminals.resize(_envSet.arenas.size());
	_arenaEndStates.resize(_envSet.arenas.size());

	_arenaShapesLayout.resize(_envSet.arenas.size());
	for (size_t arena = 0; arena < _envSet.arenas.size(); ++arena)
		_arenaShapesLayout[arena] = ShapesLayout(static_cast<int>(arena));

	_seedPending.resize(_numPlayers);
	_grid.arenaCount = static_cast<int>(_envSet.arenas.size());

	for (int arena = 0; arena < _grid.arenaCount; ++arena) {
		for (const Player& player : _envSet.state.gameStates[arena].players) {
			_grid.columnTeam.push_back(player.team);
			_grid.columnArena.push_back(arena);
		}
	}

	_addOns.DeclareLabels();

	_device = MakeStepDevice(_ppo.device, _numPlayers, _obsSize, _numActions, _config.rollout.useCudaGraphs);
	_groupOpponents = _opponents.SupportsGroupOpponents() && _device->SupportsGroupOpponents();
	_opponents.SetGroupInference(_groupOpponents);

	if (const auto& goalReplay = _config.rollout.useGoalReplay) {
		const uint64_t seed = _config.randomSeed >= 0 ? static_cast<uint64_t>(_config.randomSeed) : std::random_device{}();
		const uint64_t streamSeed = RocketSim::Math::MixSeed(seed, GOAL_REPLAY_SEED_STREAM);
		_goalReplay = std::make_unique<GoalReplay>(_envSet, *goalReplay, _config.tickSkip, streamSeed);
	}

	const int noTick = -1, noEarlyAction = 0;
	_staticTicks.assign(_numPlayers, noTick);
	_earlyActions.assign(_numPlayers, noEarlyAction);

	const bool pinned = _device->PinsStaging();
	_hostStates = torch::empty({_numPlayers, _obsSize}, torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(pinned));
	_hostActionMasks = torch::empty({_numPlayers, _numActions}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(pinned));
}

RocketForge::StepJob::~StepJob() = default;

RocketForge::CollectedRollout RocketForge::StepJob::Collect(Report& report) {
	RG_NO_GRAD;

	_stepsPerColumn = _opponents.StepsPerColumn();
	_actualRows = _evaluatedRows = 0;
	_unexpectedOwnershipChanges = 0;

	_grid.firstStep = _stepsTaken;
	_grid.Begin(_stepsPerColumn, _addOns.Fields(_recordRowKeys));

	StepTimings timing;
	_device->BeginRollout();

	// Rows a failed graph step staged belong to the last rollout.
	for (GroupOpponentBuffers& buffers : _groupOpponentBuffers)
		buffers.staticStaged = false;

	RG_ASSERT(_envSet.state.obs.numel == (size_t)_numPlayers * _obsSize);
	RG_ASSERT(_envSet.state.actionMasks.numel == (size_t)_numPlayers * _numActions);

	// Collect every step: staggered while the groups can run apart, then in lockstep for whatever remains.
	IList actions(_numPlayers);
	const int64_t staggeredSteps = StaggersGroups() ? CollectStaggered(actions, timing, report) : 0;
	CollectInLockstep(staggeredSteps, actions, timing, report);

	// End the rollout: cut running episodes and finish the grid.
	CutColumns();
	const int stepsCollected = static_cast<int>(_grid.Finish());
	_addOns.FinishRollout(_grid.rows, report);

	ReportCollection(timing, staggeredSteps, report);
	return {_grid, stepsCollected};
}

void RocketForge::StepJob::ReportCollection(const StepTimings& timing, int64_t staggeredSteps, Report& report) {
	report["Debug/Policy Inference Learner Evaluated Rows Per Actual Row"] = _actualRows ? double(_evaluatedRows) / _actualRows : 1;
	report["Debug/Policy Inference Staggered Steps"] = static_cast<double>(staggeredSteps);
	report["Debug/Recent Opponents Discarded Partial Trajectories At Reset"] = static_cast<double>(_unexpectedOwnershipChanges.load());
	report["Timing/Inference Time"] = timing.inferenceSeconds;
	report["Debug/Inference Calls"] = static_cast<double>(timing.calls);
	_device->Report(report);
	if (_goalReplay)
		_goalReplay->Report(report);
	report["Timing/Env Step Time"] = timing.envSeconds;

	// Rewards run in parallel per arena, so their CPU time is spread over the pool to estimate their share of Env Step Time.
	report["Timing/Reward Time"] = _envSet.TakeRewardTime() / g_ThreadPool.GetNumThreads();
}

void RocketForge::StepJob::CollectInLockstep(int64_t firstStep, IList& actions, StepTimings& timing, Report& report) {
	IList earlyActions, applyTicks;

	for (int64_t step = firstStep; step < _stepsPerColumn; ++step) {
		// Reset arenas whose episode ended last step.
		Timer resetTimer = {};
		_grid.step = step;
		ResetEndedArenas();
		_opponents.CountExperienceSamples();
		timing.envSeconds += resetTimer.Elapsed();

		// Check, sample and stage this step's observations for the policy.
		CheckObservations(0, _numPlayers);
		SampleObsStats(_envSet.state.obs.data.data());
		StageObservations(0, _numPlayers);

		// Infer the learner's actions and step the arenas.
		if (!TryStepGroupsDuringInference(step, actions, timing))
			AdvanceArenas(step, actions, earlyActions, applyTicks, timing);

		// Per-step bookkeeping: goals, the stage's callback and reward metrics, then the step's row for every player.
		for (int arena = 0; arena < _envSet.arenas.size(); ++arena)
			RecordArenaStep(arena);

		RunStepHooks(report);
		AppendStep(actions);
	}
}

bool RocketForge::StepJob::StaggersGroups() const {
	const bool twoGroups = _opponents.Groups().size() == STAGGERED_GROUP_COUNT;
	const bool groupsInferOpponents = _groupOpponents || !_opponents.UsesOpponentPolicies();
	return _config.rollout.useCudaGraphs && !_device->InfersWholeBatch() && twoGroups && groupsInferOpponents;
}

int64_t RocketForge::StepJob::CollectStaggered(IList& actions, StepTimings& timing, Report& report) {
	// Each step waits on workers that fill every core, and a late wake delays the group's next inference.
	const ScopedThreadPriorityBoost priority;

	// A prelaunched step waits on the device for its rows.
	// Writing a version into the ensemble can allocate device memory, which may wait for it, so a waiting step is released first.
	// Leaving the loop, by returning or throwing, releases one the loop didn't commit.
	struct PrelaunchScope {
		StepDevice& device;
		OpponentSlots& opponents;

		~PrelaunchScope() {
			opponents.SetBeforeEnsembleChange({});

			try {
				device.CancelGroupPrelaunches();
			} catch (...) {
			}
		}
	} prelaunchScope{*_device, _opponents};

	_opponents.SetBeforeEnsembleChange([this] { _device->CancelGroupPrelaunches(); });

	// Copies, since a group's arenas never change; with recent opponents a layout rebuild remakes the groups with the same rows.
	const ArenaStepGroup lead = _opponents.Groups()[LEAD_GROUP];
	const ArenaStepGroup trail = _opponents.Groups()[TRAIL_GROUP];
	const bool keepEndStates = (bool)_learner.StepCallback() || _config.addRewardsToMetrics;
	const int64_t firstStepsTaken = _stepsTaken;
	const std::function<void(int)> observe = GoalObserver();
	std::shared_ptr<EnvSet::PendingStep> leadStep, trailStep;

	// Each arena's worker writes its rows.
	// Unless resets is off, it also resets the arena if its episode ended and stages its next observations.
	const auto startPhysics = [&](const ArenaStepGroup& group, int64_t step, bool resets) {
		const ArenaStepFinish finish{
			.actions = &actions,
			.step = step,
			.stepsTaken = firstStepsTaken + step,
			.resets = resets && step + 1 < _stepsPerColumn,
			.keepEndStates = keepEndStates,
		};
		const auto finishArena = [this, finish](int arena) { FinishArenaStep(arena, finish); };
		const auto* parsers = _opponents.ParserOverrides();
		if (!parsers || !_opponents.UsesStaticOpponents())
			return _envSet.StartPendingStep(group.firstArena, group.endArena, actions, observe, finishArena, parsers);

		// Which arenas wait is decided now, from this step's cadence, before release applies the static timing and advances it.
		const auto appliesEarly = [this](int arena) { return _opponents.AppliesEarlyThisStep(arena); };
		return _envSet.StartPendingStep(
			group.firstArena,
			group.endArena,
			actions,
			observe,
			finishArena,
			parsers,
			&_staticTicks,
			&_earlyActions,
			appliesEarly
		);
	};
	const auto release = [&](size_t index, const ArenaStepGroup& group, const std::shared_ptr<EnvSet::PendingStep>& pending) {
		Timer inferenceTimer = {};
		_device->AwaitActions(index, group, actions);
		ApplyStaticTiming(group, actions);
		_envSet.ReleaseActions(pending);
		timing.inferenceSeconds += inferenceTimer.Elapsed();
	};
	const auto waitForPhysics = [&](const EnvSet::PendingStep& pending) {
		Timer waitTimer = {};
		_envSet.WaitPendingStep(pending);
		timing.envSeconds += waitTimer.Elapsed();
	};

	int64_t step = 0;
	_grid.step = step;
	ResetEndedGroupArenas(lead);
	ResetEndedGroupArenas(trail);

	// Capture warms the model on these rows before recording the first replay.
	CheckObservations(0, _numPlayers);
	StageObservations(0, _numPlayers);
	if (!PrepareGroupGraph(LEAD_GROUP, lead, step) || !PrepareGroupGraph(TRAIL_GROUP, trail, step))
		return step;

	_opponents.CountExperienceSamples();
	SampleObsStats(_hostStates.data_ptr<float>());

	try {
		const bool resets = true;
		ReplayGroup(LEAD_GROUP, timing);
		leadStep = startPhysics(lead, step, resets);
		ReplayGroup(TRAIL_GROUP, timing);
		trailStep = startPhysics(trail, step, resets);
		release(LEAD_GROUP, lead, leadStep);

		// Each group's inference runs during the other group's physics, and the device always has the next group queued.
		// The lead's physics waits for the step hooks, which read every arena's end-of-step state.
		for (;; ++step) {
			const bool lastStep = step + 1 == _stepsPerColumn;

			// The lead's next step queues behind the trail's, so its launch overlaps the trail's inference and the lead's physics.
			if (!lastStep)
				_device->PrelaunchGroupStep(LEAD_GROUP);

			release(TRAIL_GROUP, trail, trailStep);

			waitForPhysics(*leadStep);

			// The trail's workers read the inference layout, so a reset that changes it is applied once they finish.
			// The lead's graph reads opponent assignments, not the layout, so it can launch before then.
			bool rebuildLayout = CompleteGroupStep(lead, !lastStep);

			// The cut reads the last step's rows through the grid's step, so it stays on the last step.
			bool leadLaunched = false;

			if (!lastStep) {
				_grid.step = step + 1;
				leadLaunched = PrepareGroupGraph(LEAD_GROUP, lead, step + 1);
			}

			// The trail's next step queues behind the lead's, overlapping the trail's physics in the same way.
			if (leadLaunched) {
				ReplayGroup(LEAD_GROUP, timing);
				_device->PrelaunchGroupStep(TRAIL_GROUP);
			} else {
				_device->CancelGroupPrelaunches();
			}

			waitForPhysics(*trailStep);
			rebuildLayout = CompleteGroupStep(trail, !lastStep) || rebuildLayout;
			if (std::exchange(_opponentsReassigned, false) || rebuildLayout)
				_opponents.RebuildInferenceLayout();

			// The trail's inference only reads its staged rows, so it queues before the hooks and sampling run.
			const bool trailLaunched = leadLaunched && PrepareGroupGraph(TRAIL_GROUP, trail, step + 1);
			if (trailLaunched)
				ReplayGroup(TRAIL_GROUP, timing);
			else
				_device->CancelGroupPrelaunches();

			RunStepHooks(report);
			_stepsTaken++;
			if (!leadLaunched)
				return step + 1;

			_opponents.CountExperienceSamples();
			SampleObsStats(_hostStates.data_ptr<float>());

			// When the trail steps in lockstep, the lead's arenas are reset and staged with it on the next step.
			leadStep = startPhysics(lead, step + 1, trailLaunched);

			if (!trailLaunched) {
				release(LEAD_GROUP, lead, leadStep);
				return FinishTrailInLockstep(step + 1, lead, trail, *leadStep, actions, timing, report);
			}

			trailStep = startPhysics(trail, step + 1, resets);
			release(LEAD_GROUP, lead, leadStep);
		}
	} catch (...) {
		for (const auto& pending : {leadStep, trailStep})
			if (pending)
				EnvSet::CancelActions(*pending);

		// Worker jobs borrow the action array until every started arena has finished.
		_envSet.FinishStepGroups();
		throw;
	}
}

void RocketForge::StepJob::FinishArenaStep(int arena, const ArenaStepFinish& finish) {
	const int firstPlayer = _envSet.state.arenaPlayerStartIdx[arena];
	const int endPlayer = firstPlayer + static_cast<int>(_envSet.state.gameStates[arena].players.size());

	RecordArenaStep(arena);
	for (int player = firstPlayer; player < endPlayer; ++player)
		AppendPlayerRow(player, *finish.actions, finish.step, finish.stepsTaken);

	const uint8_t terminal = _envSet.state.terminals[arena];
	_stepTerminals[arena] = terminal;

	if (terminal && _addOns.NeedsSegments())
		for (int player = firstPlayer; player < endPlayer; ++player)
			_seedPending[player] = _addOns.CloseSegment(player, _trajectories[player], player * _grid.steps + finish.step);

	// The next rollout resets arenas that end on its last step, before its first observations are checked.
	if (!finish.resets)
		return;

	if (terminal) {
		if (finish.keepEndStates) {
			const std::vector<uint8_t>& trainedPlayers = _envSet.state.trainedPlayers;
			_arenaEndStates[arena] = EndState{
				arena,
				_envSet.state.gameStates[arena],
				_envSet.state.prevGameStates[arena],
				terminal,
				_envSet.stateSetters[arena]->setterType,
				std::vector<uint8_t>(trainedPlayers.begin() + firstPlayer, trainedPlayers.begin() + endPlayer),
			};

			// The copied players still point at the arena's own previous players, which its reset is about to replace.
			// Player buffers keep their addresses through the moves and swaps that follow, so the links stay valid until the hooks run.
			EndState& ended = *_arenaEndStates[arena];
			const bool matched = ended.prevState.players.size() == ended.state.players.size();
			for (size_t i = 0; i < ended.state.players.size(); ++i)
				ended.state.players[i].prev = matched ? &ended.prevState.players[i] : nullptr;
		}

		_envSet.ResetArena(arena);
		_envSet.state.terminals[arena] = 0;
		DiscardInterruptedEpisode(arena, finish.step + 1);
	}

	CheckObservations(firstPlayer, endPlayer);
	StageObservations(firstPlayer, endPlayer);
}

bool RocketForge::StepJob::CompleteGroupStep(const ArenaStepGroup& group, bool workersReset) {
	bool rebuildLayout = false;

	for (int arena = group.firstArena; arena < group.endArena; ++arena) {
		if (!_stepTerminals[arena])
			continue;

		const int firstPlayer = _envSet.state.arenaPlayerStartIdx[arena];
		const int endPlayer = firstPlayer + static_cast<int>(_envSet.state.gameStates[arena].players.size());
		for (int player = firstPlayer; player < endPlayer; ++player)
			if (std::exchange(_seedPending[player], uint8_t{0}))
				_addOns.SeedClosedSegment(_trajectories[player]);

		if (!workersReset)
			continue;

		if (_arenaEndStates[arena]) {
			_endStates.push_back(std::move(*_arenaEndStates[arena]));
			_arenaEndStates[arena].reset();
		}

		rebuildLayout = ResetArenaOpponents(arena) || rebuildLayout;
		_opponentsReassigned = _opponentsReassigned || _opponents.UsesOpponentPolicies();
	}

	return rebuildLayout;
}

int64_t RocketForge::StepJob::FinishTrailInLockstep(
	int64_t step,
	const ArenaStepGroup& lead,
	const ArenaStepGroup& trail,
	const EnvSet::PendingStep& leadStep,
	IList& actions,
	StepTimings& timing,
	Report& report
) {
	// The lead already steps with its actions, so only the trail infers, through the ordinary path when its graph can't run.
	// The lead's workers leave its staged rows alone, so the ordinary path's upload rewrites them with the values its graph used.
	Timer inferenceTimer = {};

	if (PrepareGroupGraph(TRAIL_GROUP, trail, step)) {
		ReplayGroup(TRAIL_GROUP, timing);
	} else {
		StepPolicy policy = PreparePolicy(step);
		const StartGroupFn physicsStartsLater = [](const ArenaStepGroup&) {};
		_device->Deliver(TRAIL_GROUP, trail, InferGroup(TRAIL_GROUP, trail, policy), actions, physicsStartsLater);
		timing.calls++;
	}

	if (_addOns.NeedsSegments())
		for (int player = trail.firstPlayer; player < trail.endPlayer; ++player)
			_addOns.ObservePlayer(player, _trajectories[player]);

	_device->AwaitActions(TRAIL_GROUP, trail, actions);
	ApplyStaticTiming(trail, actions);
	timing.inferenceSeconds += inferenceTimer.Elapsed();

	// Per-player parsers can allocate the env's runtime action storage, which the lead's workers write while they step.
	Timer envTimer = {};
	_envSet.WaitPendingStep(leadStep);

	// Static timing goes through the per-player parsers, which are null while no arena plays a static version.
	const bool scheduled = _opponents.UsesStaticOpponents() && _opponents.ParserOverrides();
	const IList noTicks;
	const IList& earlyActions = scheduled ? _earlyActions : noTicks;
	const IList& applyTicks = scheduled ? _staticTicks : noTicks;
	_envSet.StepGroup(trail.firstArena, trail.endArena, {actions, _opponents.ParserOverrides(), earlyActions, applyTicks});
	_envSet.FinishStepGroups();
	timing.envSeconds += envTimer.Elapsed();

	const bool workersReset = false;
	CompleteGroupStep(lead, workersReset);
	FinishGroupStep(trail, step, actions);
	RunStepHooks(report);
	_stepsTaken++;
	return step + 1;
}

bool RocketForge::StepJob::PrepareGroupGraph(size_t index, const ArenaStepGroup& group, int64_t step) {
	const GroupStepRequest request{
		.models = _ppo.Networks(),
		.inference = _config.networks.inference,
		.step = step,
		.group = group,
		.hostStates = _hostStates,
		.hostMasks = _hostActionMasks,
		.grid = _grid,
		.opponents = GroupOpponents(index, group),
		.statics = GroupStatic(index, group),
	};
	return _device->PrepareGroupStep(index, request);
}

RocketForge::StepJob::GroupOpponentBuffers& RocketForge::StepJob::OpponentBuffers(size_t index, const ArenaStepGroup& group) {
	if (_groupOpponentBuffers.size() <= index)
		_groupOpponentBuffers.resize(index + 1);

	GroupOpponentBuffers& buffers = _groupOpponentBuffers[index];

	if (!buffers.rows.defined()) {
		buffers.hostRows = _opponents.OpponentArenaRows(group);
		buffers.recentOwners.resize(buffers.hostRows.size());
		buffers.rows = torch::tensor(buffers.hostRows, torch::TensorOptions().dtype(torch::kLong)).to(_ppo.device);
	}

	return buffers;
}

RocketForge::GroupOpponentInputs* RocketForge::StepJob::GroupOpponents(size_t index, const ArenaStepGroup& group) {
	if (!_groupOpponents || !_opponents.RecentEnsemble())
		return nullptr;

	GroupOpponentBuffers& buffers = OpponentBuffers(index, group);
	if (buffers.rows.numel() == 0)
		return nullptr;

	RecentPolicyEnsemble& ensemble = *_opponents.RecentEnsemble();

	if (!buffers.inputs) {
		buffers.maxControlledRows = _opponents.MaxRecentControlledRows(group);
		if (buffers.maxControlledRows <= 0)
			return nullptr;

		const auto rowOptions = torch::TensorOptions().dtype(torch::kLong);
		const int64_t maxPackedEntries = static_cast<int64_t>(ensemble.SlotCount()) * buffers.maxControlledRows;

		// Zero-initialized once so a cancelled prelaunch always sees valid group-local row indices.
		buffers.hostPackedRowsStorage = torch::zeros({maxPackedEntries}, rowOptions.pinned_memory(_device->PinsStaging()));
		buffers.packedRowsStorage = torch::zeros({maxPackedEntries}, rowOptions.device(_ppo.device));
		buffers.hostPackedPos = torch::full({buffers.rows.numel()}, -1, rowOptions.pinned_memory(_device->PinsStaging()));
		buffers.packedPos = torch::full({buffers.rows.numel()}, -1, rowOptions.device(_ppo.device));
		buffers.inputs = std::make_unique<GroupOpponentInputs>(GroupOpponentInputs{
			ensemble,
			buffers.rows,
			buffers.hostPackedRowsStorage,
			buffers.packedRowsStorage,
			buffers.hostPackedPos,
			buffers.packedPos,
		});
	}

	// Find which recent version controls each row; slots has one bit per version in use.
	const uint32_t slots = _opponents.WriteRecentOwners(group, buffers.recentOwners.data(), buffers.controlledRows);

	// Another set of slots needs a new capture anyway, so its capacity starts afresh.
	const int64_t previousCapacity = slots == buffers.lastRecentSlots ? buffers.lastRowsPerSlot : 0;
	buffers.lastRecentSlots = slots;
	if (!slots)
		return nullptr;

	// Pack straight into the pinned tensors' memory.
	const auto entries = [](torch::Tensor& tensor) {
		return std::span<int64_t>(tensor.data_ptr<int64_t>(), static_cast<size_t>(tensor.numel()));
	};
	const int64_t rowsPerSlot = PackRecentRows(
		{buffers.hostRows, buffers.recentOwners, slots},
		buffers.maxControlledRows,
		previousCapacity,
		entries(buffers.hostPackedRowsStorage),
		entries(buffers.hostPackedPos)
	);
	buffers.lastRowsPerSlot = rowsPerSlot;

	// The storage fits the largest possible table, so each step uses a view of the front of it.
	const int64_t activeSlots = std::popcount(slots);
	const auto table = [&](const torch::Tensor& storage) {
		return storage.narrow(0, 0, activeSlots * rowsPerSlot).view({activeSlots, rowsPerSlot});
	};
	buffers.inputs->hostPackedRows = table(buffers.hostPackedRowsStorage);
	buffers.inputs->packedRows = table(buffers.packedRowsStorage);
	buffers.inputs->slots = slots;
	buffers.inputs->rowsPerSlot = rowsPerSlot;
	return buffers.inputs.get();
}

RocketForge::GroupStaticInputs* RocketForge::StepJob::GroupStatic(size_t index, const ArenaStepGroup& group) {
	if (!_groupOpponents || !_opponents.UsesStaticOpponents())
		return nullptr;

	GroupOpponentBuffers& buffers = OpponentBuffers(index, group);
	const int64_t rows = buffers.rows.numel();
	const std::vector<PolicyVersion>& versions = _opponents.StaticVersions();
	if (rows == 0 || versions.empty())
		return nullptr;

	// Every version's buffers exist before the first step, since a pinned allocation would wait on an early-launched one.
	if (buffers.staticVersions != versions.data()) {
		const bool pinned = _device->PinsStaging();
		const auto host = [&](torch::ScalarType type) { return torch::TensorOptions().dtype(type).pinned_memory(pinned); };
		const auto device = [&](torch::ScalarType type) { return torch::TensorOptions().dtype(type).device(_ppo.device); };
		buffers.hostStaticOwners = torch::empty({rows}, host(torch::kLong));
		buffers.staticOwners = torch::empty({rows}, device(torch::kLong));
		buffers.hostStaticObs.clear();
		buffers.hostStaticMasks.clear();
		buffers.staticObs.clear();
		buffers.staticMasks.clear();

		// Rows a version doesn't decide still run through it, so they start as valid inputs that allow every action.
		for (const PolicyVersion& version : versions) {
			buffers.hostStaticObs.push_back(torch::zeros({rows, version.inferenceObsSize}, host(torch::kFloat32)));
			buffers.hostStaticMasks.push_back(torch::ones({rows, version.inferenceNumActions}, host(torch::kUInt8)));
			buffers.staticObs.push_back(torch::zeros({rows, version.inferenceObsSize}, device(torch::kFloat32)));
			buffers.staticMasks.push_back(torch::ones({rows, version.inferenceNumActions}, device(torch::kUInt8)));
		}

		buffers.staticVersions = versions.data();
		buffers.staticSlots = 0;
		buffers.statics.reset();
		buffers.staticStaged = false;
	}

	if (!buffers.staticStaged) {
		OpponentSlots::StaticRowTargets targets;

		for (size_t version = 0; version < versions.size(); ++version) {
			targets.obs.push_back(buffers.hostStaticObs[version].data_ptr<float>());
			targets.masks.push_back(buffers.hostStaticMasks[version].data_ptr<uint8_t>());
		}

		int64_t* owners = buffers.hostStaticOwners.data_ptr<int64_t>();
		const OpponentSlots::StaticRowCounts counts = _opponents.WriteStaticRows(group, owners, targets);
		buffers.staticControlledRows = counts.controlled;
		buffers.staticStaged = true;

		// A version that left the cohort gives up its slot, since every slot costs a forward pass each step.
		const uint32_t slotVersions = counts.versions | (buffers.staticSlots & _opponents.StaticVersionsInPlay());

		if (slotVersions != buffers.staticSlots) {
			buffers.staticSlots = slotVersions;
			std::vector<GroupStaticSlot> slots;

			for (uint32_t remaining = buffers.staticSlots; remaining; remaining &= remaining - 1) {
				const int version = std::countr_zero(remaining);
				slots.push_back({
					.models = &versions[version].models,
					.deterministic = versions[version].inferenceDeterministic || _config.networks.inference.deterministic,
					.hostObs = buffers.hostStaticObs[version],
					.hostMasks = buffers.hostStaticMasks[version],
					.obs = buffers.staticObs[version],
					.masks = buffers.staticMasks[version],
				});
			}

			buffers.statics = std::make_unique<GroupStaticInputs>(
				GroupStaticInputs{buffers.rows, buffers.hostStaticOwners, buffers.staticOwners, std::move(slots)}
			);
		}

		// The graph's slots hold only the versions in staticSlots, so each owner becomes its version's slot.
		for (int64_t row = 0; row < rows; ++row)
			if (owners[row] >= 0)
				owners[row] = std::popcount(buffers.staticSlots & ((uint32_t{1} << owners[row]) - 1));
	}

	return buffers.statics.get();
}

void RocketForge::StepJob::CountGroupStatic(size_t index) {
	if (index >= _groupOpponentBuffers.size() || !_groupOpponentBuffers[index].staticStaged)
		return;

	GroupOpponentBuffers& buffers = _groupOpponentBuffers[index];
	buffers.staticStaged = false;

	// The learner's rows for these players were inferred too, but their actions are replaced.
	_actualRows -= buffers.staticControlledRows;
	if (buffers.statics)
		_opponents.CountStaticInference(buffers.staticSlots, buffers.rows.numel());
}

void RocketForge::StepJob::CountGroupOpponentRows(size_t index) {
	if (index >= _groupOpponentBuffers.size())
		return;

	const auto& buffers = _groupOpponentBuffers[index];
	if (!buffers.controlledRows)
		return;

	const uint32_t slots = buffers.inputs->slots;

	// Per-slot inference runs only the used slots; batched inference runs every slot up to the highest used one.
	const int forwards = buffers.inputs->ensemble.UsesPerSlotInference() ? std::popcount(slots) : std::bit_width(slots);
	_actualRows -= buffers.controlledRows;
	_opponents.CountRecentInferenceRows(buffers.controlledRows, buffers.inputs->rowsPerSlot * forwards);
}

void RocketForge::StepJob::ReplayGroup(size_t index, StepTimings& timing) {
	Timer inferenceTimer = {};
	_device->ReplayGroupStep(index);

	const auto& group = _opponents.Groups()[index];
	_actualRows += group.endPlayer - group.firstPlayer;
	_evaluatedRows += group.endPlayer - group.firstPlayer;
	CountGroupOpponentRows(index);
	CountGroupStatic(index);

	const size_t replayedGroups = 1;
	_device->EndStep(replayedGroups);
	timing.calls += replayedGroups;
	timing.inferenceSeconds += inferenceTimer.Elapsed();
}

void RocketForge::StepJob::ApplyStaticTiming(const ArenaStepGroup& group, IList& actions) {
	if (!_opponents.UsesStaticOpponents())
		return;

	const int noTick = -1;
	std::fill(_staticTicks.begin() + group.firstPlayer, _staticTicks.begin() + group.endPlayer, noTick);
	_opponents.ScheduleLateStaticActions(_staticTicks, group.firstArena, group.endArena);
	_opponents.ApplyStaticCadence(actions, group.firstArena, group.endArena, &_earlyActions, &_staticTicks);
}

std::function<void(int)> RocketForge::StepJob::GoalObserver() {
	if (!_addOns.NeedsSegments())
		return {};

	return [this](int arena) {
		const int first = _envSet.state.arenaPlayerStartIdx[arena];
		const int end = first + static_cast<int>(_envSet.state.gameStates[arena].players.size());
		for (int player = first; player < end; ++player)
			_addOns.ObservePlayer(player, _trajectories[player]);
	};
}

void RocketForge::StepJob::FinishGroupStep(const ArenaStepGroup& group, int64_t step, const IList& actions) {
	_grid.step = step;

	for (int arena = group.firstArena; arena < group.endArena; ++arena)
		RecordArenaStep(arena);

	const bool parallel = true;
	AppendRows(actions, group.firstPlayer, group.endPlayer, parallel);
	FinishSegments(group.firstPlayer, group.endPlayer);
}

void RocketForge::StepJob::RecordArenaStep(int arena) {
	_concedingTeams[arena] = _opponents.RecordGoal(arena);

	if (_goalReplay) {
		const bool terminal = _envSet.state.terminals[arena] != 0;
		_goalReplay->ObserveStep(arena, _concedingTeams[arena], terminal, _opponents.HasOpponent(arena));
	}
}

void RocketForge::StepJob::RunStepHooks(Report& report) {
	if (_goalReplay)
		_goalReplay->Commit(_learner.TotalTimesteps());

	// Workers reset ended arenas before the hooks run, so the hooks see those arenas' end-of-step states for the duration of the call.
	const auto swapEndStates = [this] {
		for (EndState& ended : _endStates) {
			std::swap(_envSet.state.gameStates[ended.arena], ended.state);
			std::swap(_envSet.state.prevGameStates[ended.arena], ended.prevState);
			std::swap(_envSet.state.terminals[ended.arena], ended.terminal);
			std::swap(_envSet.stateSetters[ended.arena]->setterType, ended.setterType);

			const auto firstTrained = _envSet.state.trainedPlayers.begin() + _envSet.state.arenaPlayerStartIdx[ended.arena];
			std::swap_ranges(ended.trainedPlayers.begin(), ended.trainedPlayers.end(), firstTrained);
		}
	};

	swapEndStates();

	if (const StepCallbackFn& stepCallback = _learner.StepCallback())
		stepCallback(&_learner, _envSet.state.gameStates, report);

	if (_config.addRewardsToMetrics && (RocketSim::Math::RandInt(0, _config.rewardSampleRandInterval) == 0))
		SampleRewardMetrics(report);

	swapEndStates();
	_endStates.clear();
}

void RocketForge::StepJob::CheckObservations(int firstPlayer, int endPlayer) const {
	const std::span<const float> observations(
		_envSet.state.obs.data.data() + (size_t)firstPlayer * _obsSize,
		(size_t)(endPlayer - firstPlayer) * _obsSize
	);

	const size_t invalid = FirstNonFiniteFloat(observations);
	if (invalid == observations.size())
		return;

	const int row = firstPlayer + static_cast<int>(invalid / _obsSize);
	const auto& starts = _envSet.state.arenaPlayerStartIdx;
	const int arena = static_cast<int>(std::upper_bound(starts.begin(), starts.end(), row) - starts.begin()) - 1;
	const int player = row - starts[arena];
	const size_t feature = invalid % _obsSize;
	RG_ERR_CLOSE("Obs builder produced a NaN/inf value at arena " << arena << ", player " << player << ", feature " << feature);
}

bool RocketForge::StepJob::TryStepGroupsDuringInference(int64_t step, IList& actions, StepTimings& timing) {
	const bool wholeBatchOpponents = !_groupOpponents && _opponents.UsesOpponentPolicies();
	const bool unsupported = wholeBatchOpponents || _opponents.ParserOverrides() || _opponents.UsesStaticOpponents();
	if (!_config.rollout.useCudaGraphs || _device->InfersWholeBatch() || unsupported)
		return false;

	Timer stepTimer = {};
	const auto& groups = _opponents.Groups();

	for (size_t i = 0; i < groups.size(); ++i)
		if (!PrepareGroupGraph(i, groups[i], step))
			return false;

	_actualRows += _numPlayers;
	_evaluatedRows += _numPlayers;
	std::function<void(int)> observe;
	std::future<void> goalsRecorded;

	// Goals are recorded from the pre-step states.
	// With delay ticks, each arena's worker records them before advancing the arena.
	// Without them, one worker records them all during inference, which costs fewer wake-ups than a pass over every arena.
	if (_addOns.NeedsSegments() && !_config.actionDelay)
		goalsRecorded = StartGoalRecording();
	else
		observe = GoalObserver();

	std::vector<std::shared_ptr<EnvSet::PendingStep>> pending;
	pending.reserve(groups.size());
	double inferenceSeconds = 0;

	try {
		Timer inferenceTimer = {};
		_device->BeginStep();

		// Each group's delay ticks run while the device chooses its actions and the next group's.
		for (size_t i = 0; i < groups.size(); ++i) {
			_device->ReplayGroupStep(i);
			CountGroupOpponentRows(i);
			pending.push_back(_envSet.StartPendingStep(groups[i].firstArena, groups[i].endArena, actions, observe));
		}

		// The first group's physics starts as soon as its actions arrive, while the device still infers the next.
		const StartGroupFn release = [&](const ArenaStepGroup& group) {
			if (goalsRecorded.valid())
				goalsRecorded.get();
			_envSet.ReleaseActions(pending[&group - groups.data()]);
		};
		_device->FinishDeliveries(groups, actions, release);
		_device->EndStep(groups.size());
		inferenceSeconds = inferenceTimer.Elapsed();
	} catch (...) {
		if (goalsRecorded.valid())
			goalsRecorded.wait();

		for (const auto& group : pending)
			EnvSet::CancelActions(*group);

		// Worker jobs borrow the action array until every started arena has finished.
		_envSet.FinishStepGroups();
		throw;
	}

	_envSet.FinishStepGroups();

	timing.calls += groups.size();
	timing.inferenceSeconds += inferenceSeconds;
	timing.envSeconds += stepTimer.Elapsed() - inferenceSeconds;
	return true;
}

void RocketForge::StepJob::AdvanceArenas(int64_t step, IList& actions, IList& earlyActions, IList& applyTicks, StepTimings& timing) {
	_device->BeginStep();

	Timer inferTimer = {};

	std::future<void> goalsRecorded = StartGoalRecording();

	try {
		StepPolicy policy = PreparePolicy(step);
		_opponents.Prepare(policy.states, policy.masks, policy.opponentActions, earlyActions, applyTicks);

		const EnvSet::StepInputs physics{actions, _opponents.ParserOverrides(), earlyActions, applyTicks};

		// Inference only reads the pre-step state. The first physics group must wait before overwriting any of it.
		const StartGroupFn startPhysics = [&](const ArenaStepGroup& group) {
			if (goalsRecorded.valid())
				goalsRecorded.get();
			StartPhysics(group, actions, earlyActions, applyTicks, physics);
		};

		const auto& groups = _opponents.Groups();

		for (size_t i = 0; i < groups.size(); ++i)
			_device->Deliver(i, groups[i], InferGroup(i, groups[i], policy), actions, startPhysics);

		timing.calls += _device->CallsPerStep(groups.size());
		_device->FinishDeliveries(groups, actions, startPhysics);
		if (goalsRecorded.valid())
			goalsRecorded.get();
	} catch (...) {
		if (goalsRecorded.valid())
			goalsRecorded.wait();

		// Worker jobs borrow the action and parser arrays until every submitted arena has finished.
		_envSet.FinishStepGroups();
		throw;
	}

	timing.inferenceSeconds += inferTimer.Elapsed();

	Timer waitTimer = {};
	_envSet.FinishStepGroups();
	timing.envSeconds += waitTimer.Elapsed();

	_device->EndStep(_opponents.Groups().size());
}

void RocketForge::StepJob::StageObservations(int firstPlayer, int endPlayer) {
	// Arena workers overwrite observations and masks as soon as their group starts physics.
	const size_t players = endPlayer - firstPlayer;
	std::memcpy(
		_hostStates.data_ptr<float>() + (size_t)firstPlayer * _obsSize,
		_envSet.state.obs.data.data() + (size_t)firstPlayer * _obsSize,
		players * _obsSize * sizeof(float)
	);
	std::memcpy(
		_hostActionMasks.data_ptr<uint8_t>() + (size_t)firstPlayer * _numActions,
		_envSet.state.actionMasks.data.data() + (size_t)firstPlayer * _numActions,
		players * _numActions * sizeof(uint8_t)
	);
}

std::future<void> RocketForge::StepJob::StartGoalRecording() {
	if (!_addOns.NeedsSegments())
		return {};

	return g_ThreadPool.Pool().enqueue([this] {
		for (int player = 0; player < _numPlayers; ++player)
			_addOns.ObservePlayer(player, _trajectories[player]);
	});
}

RocketForge::StepJob::StepPolicy RocketForge::StepJob::PreparePolicy(int64_t step) {
	StepPolicy policy;

	_device->Upload(_hostStates, _hostActionMasks, policy.states, policy.masks);

	const torch::Tensor& learners = _opponents.LearnerRows();
	const bool mixed = !_groupOpponents && learners.defined();
	policy.logProbs = _grid.logProbs.select(1, step);
	policy.entropies = _grid.entropies.select(1, step);

	if (mixed) {
		policy.opponentActions = torch::zeros({_numPlayers}, policy.states.options().dtype(torch::kLong));
		policy.logProbs.zero_();
	}

	_grid.states.select(1, step).copy_(policy.states);
	_grid.masks.select(1, step).copy_(policy.masks);

	if (_device->InfersWholeBatch()) {
		// Preserve learner-column order, since the batch's shape decides the sampled actions.
		const auto& inference = _config.networks.inference;
		const bool useCudaGraph = false, persistentInputs = false;
		ModelManager::InferActionsFromModels(
			_ppo.Networks(),
			mixed ? policy.states.index_select(0, learners) : policy.states,
			mixed ? policy.masks.index_select(0, learners) : policy.masks,
			inference.deterministic,
			inference.temperature,
			&policy.cpuActions,
			&policy.cpuLogProbs,
			inference.minActionProbability,
			useCudaGraph,
			CudaGraphBatchPolicy::PowerOfTwo,
			persistentInputs,
			std::nullopt,
			&policy.cpuEntropies
		);
	}

	return policy;
}

void RocketForge::StepJob::StartPhysics(
	const ArenaStepGroup& group,
	IList& actions,
	IList& earlyActions,
	IList& applyTicks,
	const EnvSet::StepInputs& inputs
) {
	// Without static timing this step, Prepare leaves both lists empty.
	const bool scheduled = !applyTicks.empty();
	_opponents.ApplyStaticCadence(
		actions,
		group.firstArena,
		group.endArena,
		scheduled ? &earlyActions : nullptr,
		scheduled ? &applyTicks : nullptr
	);
	_envSet.StepGroup(group.firstArena, group.endArena, inputs);
}

void RocketForge::StepJob::CutColumns() {
	RolloutTrajectory& rows = _grid.rows;

	for (int playerIdx = 0; playerIdx < _numPlayers; playerIdx++) {
		RolloutTrajectory& column = _trajectories[playerIdx];
		const int64_t last = _grid.Row(playerIdx);

		if (!rows.terminals[last]) {
			rows.terminals[last] = RLGC::TerminalType::TRUNCATED;
			rows.cuts[last] = 1;
			if (rows.valid[last])
				AppendBootstrapObs(column, playerIdx);
		}
	}

	if (_addOns.NeedsSegments())
		_addOns.CutSegments(_trajectories, rows);

	for (int playerIdx = 0; playerIdx < _numPlayers; playerIdx++) {
		RolloutTrajectory& column = _trajectories[playerIdx];

		// The grid holds every per-step field; only sparse cut observations need staging here, and the add-ons stage their own.
		rows.nextStates += column.nextStates;

		column.Clear();
		_episodeStartRow[playerIdx] = 0;
	}
}

void RocketForge::StepJob::ResetEndedArenas() {
	const auto& terminals = _envSet.state.terminals;
	if (std::none_of(terminals.begin(), terminals.end(), [](uint8_t ending) { return ending != 0; }))
		return;

	_terminalsBeforeReset = terminals;
	bool rebuildLayout =
		_opponents.UsesOpponentPolicies() || _opponents.ParserOverrides() || _opponents.ExperiencePlayers().size() != _numPlayers;
	_envSet.Reset();

	for (int arenaIdx = 0; arenaIdx < (int)_terminalsBeforeReset.size(); arenaIdx++)
		if (_terminalsBeforeReset[arenaIdx])
			rebuildLayout = FinishArenaReset(arenaIdx) || rebuildLayout;

	if (rebuildLayout)
		_opponents.RebuildInferenceLayout();
}

void RocketForge::StepJob::ResetEndedGroupArenas(const ArenaStepGroup& group) {
	bool rebuildLayout = false;

	for (int arena = group.firstArena; arena < group.endArena; ++arena) {
		if (!_envSet.state.terminals[arena])
			continue;

		_envSet.ResetArena(arena);
		_envSet.state.terminals[arena] = 0;
		rebuildLayout = FinishArenaReset(arena) || _opponents.UsesOpponentPolicies() || rebuildLayout;
	}

	if (rebuildLayout)
		_opponents.RebuildInferenceLayout();
}

bool RocketForge::StepJob::FinishArenaReset(int arena) {
	DiscardInterruptedEpisode(arena, _grid.step);
	return ResetArenaOpponents(arena);
}

bool RocketForge::StepJob::ResetArenaOpponents(int arena) {
	_opponents.ResetArena(arena);

	// The layout changes when this reset selects a focus car or a per-tick parser, and when the last one did.
	const bool shapesLayout = ShapesLayout(arena);
	const bool shapedLayout = std::exchange(_arenaShapesLayout[arena], shapesLayout);
	return shapesLayout || shapedLayout;
}

bool RocketForge::StepJob::ShapesLayout(int arena) const {
	return _envSet.stateSetters[arena]->trainingFocusCarId >= 0 || _envSet.actionParsers[arena]->HasRuntimeActionOverride();
}

void RocketForge::StepJob::DiscardInterruptedEpisode(int arena, int64_t step) {
	const int playerStartIdx = _envSet.state.arenaPlayerStartIdx[arena];
	const int playerCount = (int)_envSet.state.gameStates[arena].players.size();

	for (int playerIdx = 0; playerIdx < playerCount; playerIdx++) {
		const int globalPlayerIdx = playerStartIdx + playerIdx;
		const size_t episodeStartRow = _episodeStartRow[globalPlayerIdx];
		if (static_cast<size_t>(step) <= episodeStartRow)
			continue;

		// Only reachable after outside state manipulation.
		// A trajectory never spans an interval that another policy controlled, so the unfinished episode's rows don't train.
		_unexpectedOwnershipChanges++;

		std::fill_n(_grid.rows.valid.begin() + globalPlayerIdx * _grid.steps + episodeStartRow, step - episodeStartRow, uint8_t{0});
	}
}

void RocketForge::StepJob::SampleObsStats(const float* observations) {
	if (!_obsStat)
		return;

	const std::vector<int>& experiencePlayers = _opponents.ExperiencePlayers();
	const int eligibleRows = (int)experiencePlayers.size();
	const int numSamples = std::min(eligibleRows, _config.obsStandardization.maxSamples);
	const int countedWidth = _config.networks.StandardizedWidth(_obsSize);

	for (int i = 0; i < numSamples; i++) {
		const int idx = experiencePlayers[RocketSim::Math::RandInt(0, eligibleRows)];
		_obsStat->IncrementRow(observations + (size_t)idx * _obsSize, countedWidth);
	}
}

template <typename AppendFn>
void RocketForge::StepJob::ForEachPlayer(int firstPlayer, int endPlayer, bool parallel, AppendFn&& appendPlayer) {
	const int players = endPlayer - firstPlayer;

	if (!parallel || players <= PLAYERS_PER_APPEND_JOB) {
		for (int player = firstPlayer; player < endPlayer; ++player)
			appendPlayer(player);
		return;
	}

	const int jobs = (players + PLAYERS_PER_APPEND_JOB - 1) / PLAYERS_PER_APPEND_JOB;
	RunJobsAndRethrow(
		[&](int job) {
			const int first = firstPlayer + job * PLAYERS_PER_APPEND_JOB;
			const int end = std::min(first + PLAYERS_PER_APPEND_JOB, endPlayer);
			for (int player = first; player < end; ++player)
				appendPlayer(player);
		},
		jobs
	);
}

void RocketForge::StepJob::SampleRewardMetrics(Report& report) const {
	const int numSamples = RS_MIN(_envSet.arenas.size(), _config.maxRewardSamples);
	std::unordered_map<std::string, AvgTracker> avgRewards = {};

	for (int i = 0; i < numSamples; i++) {
		const int arenaIdx = RocketSim::Math::RandInt(0, _envSet.arenas.size());
		const FList& prevRewards = _envSet.state.lastRewards[arenaIdx];

		// An arena whose step ended on invalid physics has no samples.
		if (prevRewards.size() != _envSet.rewards[arenaIdx].size())
			continue;

		const bool normalGameplay = IsNormalGameplayEpisode(_envSet.stateSetters[arenaIdx]->setterType);
		const std::string metricCategory = normalGameplay ? "Rewards/" : "State Setter Rewards/";

		// Each team size's rewards only reach W&B with debug metrics on: a stage can have dozens of rewards.
		const std::string debugCategory = normalGameplay ? "Debug/Rewards " : "Debug/State Setter Rewards ";
		const std::string mode = " " + TeamSizeLabel(static_cast<int>(_envSet.state.gameStates[arenaIdx].players.size()));

		for (int j = 0; j < _envSet.rewards[arenaIdx].size(); j++) {
			const std::string rewardName = _envSet.rewards[arenaIdx][j].reward->GetName();
			avgRewards[metricCategory + rewardName] += prevRewards[j];
			avgRewards[debugCategory + rewardName + mode] += prevRewards[j];
		}
	}

	for (auto& [name, tracker] : avgRewards)
		report.AddAvg(name, Report::Avg{tracker.total, tracker.count});
}

void RocketForge::StepJob::AppendStep(const IList& actions) {
	const bool parallel = true;
	AppendRows(actions, 0, _numPlayers, parallel);
	FinishSegments(0, _numPlayers);
	_stepsTaken++;
}

void RocketForge::StepJob::AppendRows(const IList& actions, int firstPlayer, int endPlayer, bool parallel) {
	ForEachPlayer(firstPlayer, endPlayer, parallel, [&](int player) { AppendPlayerRow(player, actions, _grid.step, _stepsTaken); });
}

void RocketForge::StepJob::AppendPlayerRow(int playerIdx, const IList& actions, int64_t step, int64_t stepsTaken) {
	const bool storeArenaIndices = _addOns.NeedsArenaIndices();
	const bool writeAddOnRows = _addOns.WritesRows();
	RolloutTrajectory& trajectory = _grid.rows;

	const size_t row = playerIdx * _grid.steps + step;
	const int arena = _opponents.ArenaForPlayer(playerIdx);
	const bool valid = _opponents.IsExperiencePlayer(playerIdx);
	auto store = [&](auto& field, auto value) { field[row] = value; };

	store(trajectory.actions, actions[playerIdx]);
	store(trajectory.rewards, _envSet.state.rewards[playerIdx]);
	if (writeAddOnRows)
		_addOns.WriteRow(arena, playerIdx, row, _stepsPerColumn, _concedingTeams[arena], trajectory);
	store(trajectory.valid, valid);

	if (_envSet.rewardHeadLayout) {
		const auto& heads = _envSet.state.headRewards;
		const auto width = heads.size[1];
		std::copy_n(heads.data.data() + playerIdx * width, width, trajectory.headRewards.data() + row * width);
	}

	const int8_t terminalType = _envSet.state.terminals[arena];
	store(trajectory.terminals, terminalType);
	store(trajectory.cuts, 0);
	store(trajectory.playerCounts, (int8_t)_envSet.state.gameStates[arena].players.size());
	if (storeArenaIndices)
		store(trajectory.arenaIndices, arena);

	if (_recordRowKeys) {
		store(trajectory.rowSteps, stepsTaken);
		store(trajectory.rowPlayers, playerIdx);
	}

	// The critic values the obs after a truncation as the trajectory's bootstrap; a row that doesn't train is never valued.
	if (valid && terminalType == RLGC::TerminalType::TRUNCATED)
		AppendBootstrapObs(_trajectories[playerIdx], playerIdx);

	if (terminalType)
		_episodeStartRow[playerIdx] = step + 1;
}

void RocketForge::StepJob::FinishSegments(int firstPlayer, int endPlayer) {
	if (!_addOns.NeedsSegments())
		return;

	for (int player = firstPlayer; player < endPlayer; ++player)
		if (_envSet.state.terminals[_opponents.ArenaForPlayer(player)])
			_addOns.FinishSegment(player, _trajectories[player]);
}

void RocketForge::StepJob::AppendBootstrapObs(RolloutTrajectory& trajectory, int playerIdx) const {
	AppendDimListRow(trajectory.nextStates, _envSet.state.obs, playerIdx);
}

torch::Tensor RocketForge::StepJob::InferGroup(size_t index, const ArenaStepGroup& group, StepPolicy& policy) {
	const int64_t count = group.learnerRows.defined() ? group.learnerRows.numel() : group.endPlayer - group.firstPlayer;
	const int groupSize = group.endPlayer - group.firstPlayer;
	if (count == 0)
		return policy.opponentActions.defined() ? policy.opponentActions.narrow(0, group.firstPlayer, groupSize) : torch::Tensor{};

	torch::Tensor chosen, likelihood, entropy;
	const auto& inference = _config.networks.inference;

	if (policy.cpuActions.defined()) {
		chosen = policy.cpuActions.narrow(0, group.firstLearner, count);
		likelihood = policy.cpuLogProbs.narrow(0, group.firstLearner, count);
		entropy = policy.cpuEntropies.narrow(0, group.firstLearner, count);
		_evaluatedRows += count;
	} else {
		const torch::Tensor& states = policy.states;
		const torch::Tensor& masks = policy.masks;
		const bool persistent = _device->KeepsGraphInputs();
		torch::Tensor obs, allowed;

		if (!group.learnerRows.defined()) {
			obs = states.narrow(0, group.firstPlayer, count);
			allowed = masks.narrow(0, group.firstPlayer, count);
		} else if (persistent) {
			const int64_t capacity = GetCudaGraphBatchBucket(count);
			auto& bucket = _learnerInputBuckets[capacity];

			if (!bucket.states.defined()) {
				bucket.states = torch::zeros({capacity, _obsSize}, states.options());
				bucket.actionMasks = torch::ones({capacity, _numActions}, masks.options());
			}

			auto activeObs = bucket.states.narrow(0, 0, count);
			auto activeMasks = bucket.actionMasks.narrow(0, 0, count);
			at::index_select_out(activeObs, states, 0, group.learnerRows);
			at::index_select_out(activeMasks, masks, 0, group.learnerRows);
			obs = bucket.states;
			allowed = bucket.actionMasks;
		} else {
			obs = states.index_select(0, group.learnerRows);
			allowed = masks.index_select(0, group.learnerRows);
		}

		ModelManager::InferActionsFromModels(
			_ppo.Networks(),
			obs,
			allowed,
			inference.deterministic,
			inference.temperature,
			&chosen,
			&likelihood,
			inference.minActionProbability,
			_config.rollout.useCudaGraphs,
			CudaGraphBatchPolicy::Exact,
			persistent,
			std::nullopt,
			&entropy
		);

		_evaluatedRows += obs.size(0);
	}

	chosen = chosen.narrow(0, 0, count);
	likelihood = likelihood.narrow(0, 0, count);
	entropy = entropy.narrow(0, 0, count);
	_actualRows += count;

	// The same work as the group's step graph, so lockstep steps draw the graph's random numbers.
	if (GroupOpponentInputs* opponents = GroupOpponents(index, group)) {
		const bool asyncCopy = true;
		chosen = chosen.clone();
		likelihood = likelihood.clone();
		opponents->packedRows.copy_(opponents->hostPackedRows, asyncCopy);
		opponents->packedPos.copy_(opponents->hostPackedPos, asyncCopy);
		SampleRecentOpponents(
			*opponents,
			policy.states.narrow(0, group.firstPlayer, count),
			policy.masks.narrow(0, group.firstPlayer, count),
			inference.deterministic,
			inference.temperature,
			chosen,
			likelihood
		);
		CountGroupOpponentRows(index);
	}

	if (GroupStaticInputs* statics = GroupStatic(index, group)) {
		const bool asyncCopy = true;
		chosen = chosen.clone();
		likelihood = likelihood.clone();
		statics->owners.copy_(statics->hostOwners, asyncCopy);
		std::vector<torch::Tensor> slotActions;

		for (const GroupStaticSlot& slot : statics->slots) {
			slot.obs.copy_(slot.hostObs, asyncCopy);
			slot.masks.copy_(slot.hostMasks, asyncCopy);
			slotActions.push_back(SampleStaticSlot(slot, inference.temperature));
		}

		MergeStaticOpponents(*statics, slotActions, chosen, likelihood);
		CountGroupStatic(index);
	}

	if (!group.learnerRows.defined()) {
		policy.logProbs.narrow(0, group.firstPlayer, count).copy_(likelihood);
		policy.entropies.narrow(0, group.firstPlayer, count).copy_(entropy);
		return chosen;
	}

	policy.opponentActions.index_copy_(0, group.learnerRows, chosen);
	policy.logProbs.index_copy_(0, group.learnerRows, likelihood);
	policy.entropies.index_copy_(0, group.learnerRows, entropy);
	return policy.opponentActions.narrow(0, group.firstPlayer, groupSize);
}
