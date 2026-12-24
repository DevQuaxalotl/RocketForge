#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>

#include "PolicyMatchCudaOomRecovery.h"
#include "PolicyMatchGraph.h"

#include <RocketForgeInference/Inference/CudaCapture.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RLGymCPP/Math.h>
#include <RLGymCPP/StateSetters/FuzzedKickoffState.h>
#include <RLGymCPP/StateSetters/RandomState.h>
#include <RLGymCPP/EnvSet/EnvSet.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDAException.h>
#include <c10/util/Exception.h>
#include <cuda_runtime_api.h>
#endif

namespace RocketForge {
	namespace {
		using PolicyMatchRunnerInternal::CudaOomRecoveryState;
		using PolicyMatchRunnerInternal::RunWithOneCudaOomRetry;

		/** One runtime's cars this step. Each slot records which batch and row every one of its players has. */
		struct SlotModelBatch {
			int runtimeIndex = 0;
			bool stochasticKickoff = false;
			int rows = 0;
			std::vector<float> obs;
			std::vector<uint8_t> actionMasks;
			std::vector<int> actionIndices;
		};

		struct ScopedCudaGraphCacheCleanup {
			bool enabled = false;

			void Cleanup() noexcept {
				if (!enabled)
					return;
				enabled = false;

				try {
					ModelManager::ClearCudaGraphCache();

					// Each capture took memory pools of its own, which stay reserved after its graph is gone.
					ModelManager::FreeDestroyedCudaGraphPools();
				} catch (...) {
				}
			}

			~ScopedCudaGraphCacheCleanup() noexcept { Cleanup(); }
		};

		bool AnyRuntimeUsesCudaGraph(const std::vector<PolicyMatchRuntime>& runtimes) {
			return std::any_of(runtimes.begin(), runtimes.end(), [](const PolicyMatchRuntime& runtime) { return runtime.useCudaGraph; });
		}

		void CopyCudaGraphStats(PolicyMatchTiming& timing) {
			const CudaGraphStats stats = ModelManager::GetCudaGraphStats();
			timing.cudaGraphEntries = stats.cacheEntries;
			timing.cudaGraphCaptures = stats.captures;
			timing.cudaGraphReplays = stats.replays;
			timing.cudaGraphFallbacks = stats.fallbacks;
			timing.cudaGraphVariantLimitFallbacks = stats.variantLimitFallbacks;
			timing.cudaGraphCaptureFailures = stats.captureFailures;
		}

		void CopyCudaGraphStats(PolicyMatchRunnerStatus& status) {
			const CudaGraphStats stats = ModelManager::GetCudaGraphStats();
			status.cudaGraphEntries = stats.cacheEntries;
			status.cudaGraphCaptures = stats.captures;
			status.cudaGraphReplays = stats.replays;
			status.cudaGraphFallbacks = stats.fallbacks;
			status.cudaGraphVariantLimitFallbacks = stats.variantLimitFallbacks;
			status.cudaGraphCaptureFailures = stats.captureFailures;
		}

		struct PolicyMatchSlot : PolicyMatchTask {
			bool active = false;
			bool ballTouched = false;
			int steps = 0;
			int arenaTeamSize = 0;
			int arenaBlueKey = -1;
			int arenaOrangeKey = -1;
			std::shared_ptr<void> userInfo;
			std::array<int, 2> sideRuntimeGroups = {-1, -1};
			std::array<RLGC::ObsBuilder*, 2> sideObsBuilders = {nullptr, nullptr};
			std::array<RLGC::ActionParser*, 2> sideActionParsers = {nullptr, nullptr};
			std::array<bool, 2> sideUsesRuntimeActionOverride = {false, false};
			bool usesRuntimeActionOverride = false;
			std::map<int, PolicyMatchRuntimeComponents> runtimeComponentsByGroup;
			std::unique_ptr<RocketSim::Arena> arena;
			std::vector<std::unique_ptr<RLGC::Reward>> ownedRewards;
			std::vector<std::unique_ptr<RLGC::TerminalCondition>> ownedTerminalConditions;
			std::unique_ptr<RLGC::StateSetter> ownedStateSetter;
			std::unique_ptr<RocketSim::GameEventTracker> eventTracker;
			RLGC::GameState state = {};
			RLGC::GameState prevState = {};

			// Variable-timing matches need side-specific observation windows so slow
			// models do not lose touch/event history to faster opponents' updates.
			std::array<RLGC::GameState, 2> sideObsStates = {};
			std::array<RLGC::GameState, 2> sidePrevObsStates = {};
			std::array<std::vector<RLGC::PlayerEventState>, 2> sideEventStates = {};
			std::vector<RLGC::Action> actions;
			std::vector<RLGC::Action> obsActions;
			RLGC::EnvSet::MacroWindow macroWindow;
			std::vector<RLGC::ActionParser*> playerParsers;
			std::vector<RLGC::Action> delayActions;
			std::vector<RLGC::Action> pendingActions;
			std::vector<std::vector<RLGC::ActionMacro>> actionMacros;
			std::vector<std::vector<RLGC::ActionMacro>> pendingActionMacros;
			std::vector<std::vector<RLGC::ActionMacro>> activeActionMacros;
			std::vector<int> activeMacroIndices;
			std::vector<int> activeMacroNextTicks;
			std::vector<int> playerBatchIndices;
			std::vector<int> playerBatchRows;
			std::array<int, 2> sideNextDecisionTicks = {0, 0};
			std::array<int, 2> sidePendingApplyTicks = {-1, -1};
			int physicsTicks = 0;
			RLGC::FList obsScratch;

			/** What the game's random draws come from, such as shuffled car slots, so they don't depend on the thread that runs it. */
			std::default_random_engine random;
		};

		void UpdateBallTouched(PolicyMatchSlot& slot) {
			if (slot.ballTouched)
				return;

			// Read the arena to include contacts during action delay; latch until slot reuse.
			for (RocketSim::Car* car : slot.arena->_cars) {
				if (car->GetState().ballHitInfo.isValid) {
					slot.ballTouched = true;
					return;
				}
			}
		}

		double SecondsSince(std::chrono::steady_clock::time_point start) {
			return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		}

		std::vector<RocketSim::Car*> SortedCars(RocketSim::Arena* arena) {
			std::vector<RocketSim::Car*> cars(arena->_cars.begin(), arena->_cars.end());
			std::sort(cars.begin(), cars.end(), [](const RocketSim::Car* a, const RocketSim::Car* b) {
				if (a->team != b->team)
					return (int)a->team < (int)b->team;
				return a->id < b->id;
			});
			return cars;
		}

		void CanonicalizeKickoffAssignments(RocketSim::Arena* arena) {
			std::map<RocketSim::Team, std::vector<RocketSim::CarState>> statesByTeam;
			for (RocketSim::Car* car : arena->_cars)
				statesByTeam[car->team].push_back(car->GetState());

			auto stateLess = [](const RocketSim::CarState& a, const RocketSim::CarState& b) {
				for (int axis = 0; axis < 3; axis++) {
					if (a.pos[axis] != b.pos[axis])
						return a.pos[axis] < b.pos[axis];
				}

				return a.boost < b.boost;
			};
			for (auto& [team, states] : statesByTeam)
				std::sort(states.begin(), states.end(), stateLess);

			std::map<RocketSim::Team, int> nextByTeam;
			for (RocketSim::Car* car : SortedCars(arena))
				car->SetState(statesByTeam[car->team][nextByTeam[car->team]++]);
		}

		RocketSim::Vec RandomUnitVector() {
			return RLGC::Math::RandVec(RocketSim::Vec(-1, -1, -1), RocketSim::Vec(1, 1, 1)).Normalized();
		}

		void ResetToSeededFuzzedKickoff(RocketSim::Arena* arena, int kickoffSeed) {
			arena->ResetToRandomKickoff(kickoffSeed);
			CanonicalizeKickoffAssignments(arena);

			// Fuzz is assigned after canonicalization so each sorted car receives the
			// same random draws even when RocketSim's pointer-order storage changes.
			for (RocketSim::Car* car : SortedCars(arena)) {
				RocketSim::CarState state = car->GetState();

				for (int axis = 0; axis < 3; axis++) {
					state.pos[axis] +=
						RocketSim::Math::RandFloat(-RLGC::FuzzedKickoffState::FUZZ_POS_RANGE, RLGC::FuzzedKickoffState::FUZZ_POS_RANGE);
				}

				car->SetState(state);
			}
		}

		void ResetToSeededRandomState(RocketSim::Arena* arena, int kickoffSeed) {
			// This explicit seed keeps the setup/reset portion independent from the
			// caller RNG. All sampled states below are assigned in stable car order.
			arena->ResetToRandomKickoff(kickoffSeed);

			constexpr float X_MAX = 3500, Y_MAX = 4000, Z_MAX = 1820, CAR_Z_MIN = 150, PITCH_MAX = M_PI / 2, YAW_MAX = M_PI,
							ROLL_MAX = M_PI, ANGVEL_MAX = 5.5f;

			RocketSim::BallState ballState = {};
			ballState.pos =
				RLGC::Math::RandVec(RocketSim::Vec(-X_MAX, -Y_MAX, RLGC::CommonValues::BALL_RADIUS), RocketSim::Vec(X_MAX, Y_MAX, Z_MAX));
			ballState.vel = RandomUnitVector() * RocketSim::Math::RandFloat(0, 4000);
			ballState.angVel = RLGC::Math::RandVec(RocketSim::Vec(-4, -4, -4), RocketSim::Vec(4, 4, 4));
			arena->ball->SetState(ballState);

			for (RocketSim::Car* car : SortedCars(arena)) {
				RocketSim::CarState carState = {};
				carState.pos = RLGC::Math::RandVec(RocketSim::Vec(-X_MAX, -Y_MAX, CAR_Z_MIN), RocketSim::Vec(X_MAX, Y_MAX, Z_MAX));
				carState.vel = RandomUnitVector() * RocketSim::Math::RandFloat(0, RocketSim::RLConst::CAR_MAX_SPEED);
				carState.angVel = RandomUnitVector() * ANGVEL_MAX;

				RocketSim::Angle angle(
					RocketSim::Math::RandFloat(-YAW_MAX, YAW_MAX),
					RocketSim::Math::RandFloat(-PITCH_MAX, PITCH_MAX),
					RocketSim::Math::RandFloat(-ROLL_MAX, ROLL_MAX)
				);
				const bool onGround = RocketSim::Math::RandFloat() > 0.5f;

				if (onGround) {
					carState.pos.z = 17;
					angle.pitch = angle.roll = 0;
					carState.vel.z = 0;
					carState.angVel = {};
				}

				// A default car state is on the ground, which the observation and the action mask of the first step would show.
				carState.isOnGround = carState.obsOnGround = carState.wasOnGroundDuringStep = onGround;

				carState.rotMat = angle.ToRotMat();
				carState.boost = RocketSim::Math::RandFloat(0, 100);
				car->SetState(carState);
			}
		}

		template <typename T>
		void TensorToVecInto(torch::Tensor tensor, std::vector<T>& out) {
			assert(tensor.dim() == 1);
			tensor = tensor.contiguous().cpu().detach().to(torch::CppTypeToScalarType<T>());
			const int64_t size = tensor.size(0);
			out.resize((size_t)size);
			if (size <= 0)
				return;
			T* data = tensor.data_ptr<T>();
			std::copy(data, data + size, out.begin());
		}

		void RecoverCudaMemoryAfterOom() noexcept {
#ifdef RG_CUDA_SUPPORT
		// Drop captured graph pools before flushing allocator blocks. Keeping the
		// order is important because graph-owned blocks are not reusable by eager inference.
		C10_CUDA_CLEAR_ERROR();
		try {
			ModelManager::ClearCudaGraphCache();
		} catch (...) {
		}
		try {
			ModelManager::FreeDestroyedCudaGraphPools();
		} catch (...) {
		}
		C10_CUDA_CLEAR_ERROR();
#endif
		}

	void InferModelBatch(
		const PolicyMatchRunnerParams& params,
		const PolicyMatchRuntime& runtime,
		SlotModelBatch& batch,
		PolicyMatchTiming& timing,
		CudaOomRecoveryState& recoveryState) {
		auto attempt = [&](bool useCudaGraph) {
			auto transferStart = std::chrono::steady_clock::now();
			torch::Tensor tObsCpu =
				torch::from_blob(batch.obs.data(), {(int64_t)batch.rows, runtime.obsSize}, torch::TensorOptions().dtype(torch::kFloat32));
			torch::Tensor tMasksCpu = torch::from_blob(
				batch.actionMasks.data(),
				{(int64_t)batch.rows, runtime.numActions},
				torch::TensorOptions().dtype(torch::kUInt8)
			);
			torch::Tensor tObs = tObsCpu.to(*params.device, true);
			torch::Tensor tMasks = tMasksCpu.to(*params.device, true);
			timing.gpuTransferSeconds += SecondsSince(transferStart);

			auto inferenceStart = std::chrono::steady_clock::now();
			const bool inputsHavePersistentStorage = false;
			torch::Tensor tActions;
			ModelManager::InferActionsFromModelsValidRows(
				*runtime.models,
				tObs,
				tMasks,
				batch.stochasticKickoff ? false : runtime.deterministic,
				batch.stochasticKickoff ? runtime.kickoffTemperature : runtime.policyTemperature,
				&tActions,
				nullptr,
				runtime.minActionProbability,
				useCudaGraph,
				CudaGraphBatchPolicy::PowerOfTwo,
				inputsHavePersistentStorage,
				batch.rows,
				runtime.actionGenerator
			);

			TensorToVecInto(tActions, batch.actionIndices);
			if (batch.actionIndices.size() != (size_t)batch.rows)
				throw std::runtime_error("PolicyMatchRunner: inference returned an unexpected action count.");
			timing.inferenceSeconds += SecondsSince(inferenceStart);
		};

		const bool recovered =
			RunWithOneCudaOomRetry(params.device->is_cuda(), runtime.useCudaGraph, recoveryState, attempt, RecoverCudaMemoryAfterOom);
		if (recovered) {
			timing.cudaOomRecoveries++;
			timing.cudaGraphsDisabledAfterOom = true;
		}
	}

	/**
	 * Makes room in the shared graph for this step's rows, and returns whether the step can use it.
	 * When it can't be recorded, logs why and frees it, so this step and the rest of the run infer each batch by itself.
	 * Throws when the device itself failed.
	 */
	bool PrepareSharedGraph(std::unique_ptr<PolicyMatchGraph>& graph, const std::vector<SlotModelBatch>& batches, bool rowsMayGrow) {
		if (!graph)
			return false;

		std::vector<int64_t> rows;
		for (const SlotModelBatch& batch : batches)
			rows.push_back(batch.rows);

		try {
			graph->Prepare(rows, rowsMayGrow);
			return true;
		} catch (const std::exception& error) {
#ifdef RG_CUDA_SUPPORT
			if (IsCudaDeviceError(error))
				throw;
#endif

			RG_LOG("PolicyMatchRunner: running each network by itself, because their shared graph failed to record: " << error.what());
			graph.reset();
			RecoverCudaMemoryAfterOom();
			return false;
		}
	}

	void ValidateParams(const PolicyMatchRunnerParams& params) {
		if (params.runtimes.empty())
			throw std::invalid_argument("PolicyMatchRunner: at least one runtime is required.");
		if (!params.device)
			throw std::invalid_argument("PolicyMatchRunner: device is required.");
		if (params.numSlots <= 0)
			throw std::invalid_argument("PolicyMatchRunner: numSlots must be positive.");
		if (params.tickSkip <= 0)
			throw std::invalid_argument("PolicyMatchRunner: tickSkip must be positive.");
		if (params.actionDelay < 0 || params.actionDelay > params.tickSkip)
			throw std::invalid_argument("PolicyMatchRunner: actionDelay must be between 0 and tickSkip.");
		if (params.noGoalSteps <= 0)
			throw std::invalid_argument("PolicyMatchRunner: noGoalSteps must be positive.");
		if (!params.makeArena)
			throw std::invalid_argument("PolicyMatchRunner: makeArena callback is required.");
		if (!params.fillPendingTasks)
			throw std::invalid_argument("PolicyMatchRunner: fillPendingTasks callback is required.");
		if (!params.isSchedulingComplete)
			throw std::invalid_argument("PolicyMatchRunner: isSchedulingComplete callback is required.");
		if (!params.onFinished)
			throw std::invalid_argument("PolicyMatchRunner: onFinished callback is required.");

		for (int i = 0; i < (int)params.runtimes.size(); i++) {
			const PolicyMatchRuntime& runtime = params.runtimes[i];
			if (runtime.stochasticKickoff
				&& (!std::isfinite(runtime.kickoffTemperature) || runtime.kickoffTemperature <= 0.0f))
				throw std::invalid_argument("PolicyMatchRunner: kickoff temperature must be positive and finite.");

			if (!runtime.models)
				throw std::invalid_argument("PolicyMatchRunner: runtime " + std::to_string(i) + " has no model set.");
			if (runtime.obsSize <= 0 || runtime.numActions <= 0)
				throw std::invalid_argument("PolicyMatchRunner: runtime " + std::to_string(i) + " has invalid tensor shape.");
			if (runtime.tickSkip <= 0)
				throw std::invalid_argument("PolicyMatchRunner: runtime " + std::to_string(i) + " has invalid tick skip.");
			if (runtime.actionDelay < 0 || runtime.actionDelay > runtime.tickSkip)
				throw std::invalid_argument("PolicyMatchRunner: runtime " + std::to_string(i) + " has invalid action delay.");
			if (!runtime.makeRuntimeComponents)
				throw std::invalid_argument("PolicyMatchRunner: runtime " + std::to_string(i) + " is missing runtime factories.");
		}
	}

	void EnsureTaskValid(const PolicyMatchRunnerParams& params, const PolicyMatchTask& task) {
		if (task.blueModel < 0 || task.blueModel >= (int)params.runtimes.size()
			|| task.orangeModel < 0 || task.orangeModel >= (int)params.runtimes.size()) {
			throw std::runtime_error("PolicyMatchRunner: task references an invalid model index.");
		}
		if (task.teamSize <= 0)
			throw std::runtime_error("PolicyMatchRunner: task team size must be positive.");
	}

	int TaskBlueArenaKey(const PolicyMatchTask& task) {
		return task.blueArenaKey >= 0 ? task.blueArenaKey : task.blueModel;
	}

	int TaskOrangeArenaKey(const PolicyMatchTask& task) {
		return task.orangeArenaKey >= 0 ? task.orangeArenaKey : task.orangeModel;
	}

	bool TaskUsesArenaLayout(
		const PolicyMatchTask& task,
		int teamSize,
		int blueArenaKey,
		int orangeArenaKey) {
		return task.teamSize == teamSize
			&& TaskBlueArenaKey(task) == blueArenaKey
			&& TaskOrangeArenaKey(task) == orangeArenaKey;
	}

	int SideIndex(RocketSim::Team team) {
		return team == RocketSim::Team::BLUE ? 0 : 1;
	}

	RocketSim::Team SideTeam(int sideIdx) {
		return sideIdx == 0 ? RocketSim::Team::BLUE : RocketSim::Team::ORANGE;
	}

	int SideModelIndex(const PolicyMatchSlot& slot, int sideIdx) {
		return sideIdx == 0 ? slot.blueModel : slot.orangeModel;
	}

	bool IsPlayerOnSide(const RLGC::Player& player, int sideIdx) {
		return player.team == SideTeam(sideIdx);
	}

	void ApplySlotControls(PolicyMatchSlot& slot);
	void StepRuntimeActionDelay(PolicyMatchSlot& slot, int tickCount);

	std::vector<RLGC::ActionMacro> BuildActionMacros(
		RLGC::ActionParser& actionParser,
		int actionIdx,
		const RLGC::Player& player,
		const RLGC::GameState& state,
		int tickCount) {
		if (tickCount <= 0)
			return { { actionParser.ParseAction(actionIdx, player, state), 0 } };

		std::vector<RLGC::ActionMacro> macros;
		actionParser.ParseActionMacros(actionIdx, player, state, tickCount, macros);
		if (macros.empty())
			macros.push_back({ actionParser.ParseAction(actionIdx, player, state), tickCount });

		int macroTicks = 0;
		for (const RLGC::ActionMacro& macro : macros) {
			if (macro.ticks < 0)
				throw std::runtime_error("PolicyMatchRunner: action parser returned a macro with negative ticks.");
			macroTicks += macro.ticks;
		}
		if (macroTicks != tickCount)
			throw std::runtime_error("PolicyMatchRunner: action parser returned macros that do not match the action window.");

		return macros;
	}

	/**
	 * Fills each batch's observation and mask rows, infers every batch that has rows,
	 * and hands each chosen action to onAction(slot, playerIdx, sideIdx, obsState, actionIndex) on the thread pool, one job per slot.
	 * obsStateOf(slot, sideIdx) is the state that side's observations and masks read.
	 * With a shared graph, which holds batch i's rows as runtime i, the batches are inferred together; rowsMayGrow is for its Prepare.
	 * Batch preparation is timed from prepStart, which the caller takes before assigning rows.
	 */
	template <class ObsStateOf, class OnAction>
	void InferSlotBatches(
		const PolicyMatchRunnerParams& params,
		std::vector<PolicyMatchSlot>& slots,
		const std::vector<int>& activeIterationSlots,
		std::vector<SlotModelBatch>& modelBatches,
		std::unique_ptr<PolicyMatchGraph>& sharedGraph,
		bool rowsMayGrow,
		std::chrono::steady_clock::time_point prepStart,
		PolicyMatchTiming& timing,
		CudaOomRecoveryState& cudaOomRecovery,
		ObsStateOf&& obsStateOf,
		OnAction&& onAction
	) {
		struct RowStorage {
			float* obs = nullptr;
			uint8_t* actionMasks = nullptr;
		};

		const bool shared = PrepareSharedGraph(sharedGraph, modelBatches, rowsMayGrow);
		std::vector<RowStorage> rowStorage(modelBatches.size());

		for (size_t batchIdx = 0; batchIdx < modelBatches.size(); batchIdx++) {
			SlotModelBatch& batch = modelBatches[batchIdx];
			if (batch.rows == 0)
				continue;

			if (shared) {
				rowStorage[batchIdx] = {sharedGraph->Obs(batchIdx), sharedGraph->ActionMasks(batchIdx)};
				continue;
			}

			const PolicyMatchRuntime& runtime = params.runtimes[batch.runtimeIndex];
			batch.obs.resize((size_t)batch.rows * runtime.obsSize);
			const size_t maskSize = (size_t)batch.rows * runtime.numActions;
			if (runtime.usesActionMask)
				batch.actionMasks.resize(maskSize);
			else if (batch.actionMasks.size() != maskSize)
				batch.actionMasks.assign(maskSize, true);
			rowStorage[batchIdx] = {batch.obs.data(), batch.actionMasks.data()};
		}

		timing.batchPrepSeconds += SecondsSince(prepStart);

		std::atomic<int> batchBuildError = 0;
		auto bucketStart = std::chrono::steady_clock::now();
		auto buildSlotBatchRows = [&](int activeIdx) {
			if (batchBuildError.load(std::memory_order_relaxed) != 0)
				return;
			PolicyMatchSlot& slot = slots[activeIterationSlots[activeIdx]];
			const RocketSim::Math::ScopedRandEngine gameRandom(slot.random);

			for (int playerIdx = 0; playerIdx < (int)slot.state.players.size(); playerIdx++) {
				const int batchIdx = slot.playerBatchIndices[playerIdx];
				const int batchRow = slot.playerBatchRows[playerIdx];
				if (batchIdx < 0 || batchRow < 0)
					continue;

				const int sideIdx = SideIndex(slot.state.players[playerIdx].team);
				const RLGC::GameState& obsState = obsStateOf(slot, sideIdx);
				const RLGC::Player& player = obsState.players[playerIdx];
				const RowStorage& storage = rowStorage[batchIdx];
				const PolicyMatchRuntime& runtime = params.runtimes[modelBatches[batchIdx].runtimeIndex];
				slot.sideObsBuilders[sideIdx]->BuildObsInto(player, obsState, slot.obsScratch);

				if ((int)slot.obsScratch.size() != runtime.obsSize) {
					batchBuildError.store(1, std::memory_order_relaxed);
					return;
				}

				std::copy(slot.obsScratch.begin(), slot.obsScratch.end(), storage.obs + (size_t)batchRow * runtime.obsSize);

				if (runtime.usesActionMask) {
					const std::vector<uint8_t> mask = slot.sideActionParsers[sideIdx]->GetActionMask(player, obsState);

					if ((int)mask.size() != runtime.numActions) {
						batchBuildError.store(2, std::memory_order_relaxed);
						return;
					}

					std::copy(mask.begin(), mask.end(), storage.actionMasks + (size_t)batchRow * runtime.numActions);
				}
			}
		};

		RLGC::RunJobsAndRethrow(buildSlotBatchRows, (int)activeIterationSlots.size());
		const int buildError = batchBuildError.load(std::memory_order_relaxed);
		if (buildError == 1)
			throw std::runtime_error("PolicyMatchRunner: obs builder produced an unexpected observation size.");
		if (buildError == 2)
			throw std::runtime_error("PolicyMatchRunner: action parser produced an unexpected mask size.");
		timing.obsMaskSeconds += SecondsSince(bucketStart);

		if (shared) {
			bucketStart = std::chrono::steady_clock::now();
			sharedGraph->Run();

			for (size_t batchIdx = 0; batchIdx < modelBatches.size(); batchIdx++) {
				SlotModelBatch& batch = modelBatches[batchIdx];
				const int32_t* actions = sharedGraph->Actions(batchIdx);
				batch.actionIndices.assign(actions, actions + batch.rows);
			}

			timing.inferenceSeconds += SecondsSince(bucketStart);
		} else {
			for (SlotModelBatch& batch : modelBatches)
				if (batch.rows > 0)
					InferModelBatch(params, params.runtimes[batch.runtimeIndex], batch, timing, cudaOomRecovery);
		}

		bucketStart = std::chrono::steady_clock::now();
		auto applySlotActions = [&](int activeIdx) {
			PolicyMatchSlot& slot = slots[activeIterationSlots[activeIdx]];
			const RocketSim::Math::ScopedRandEngine gameRandom(slot.random);

			for (int playerIdx = 0; playerIdx < (int)slot.state.players.size(); playerIdx++) {
				const int batchIdx = slot.playerBatchIndices[playerIdx];
				const int batchRow = slot.playerBatchRows[playerIdx];
				if (batchIdx < 0 || batchRow < 0)
					continue;

				const int sideIdx = SideIndex(slot.state.players[playerIdx].team);
				onAction(slot, playerIdx, sideIdx, obsStateOf(slot, sideIdx), modelBatches[batchIdx].actionIndices[batchRow]);
			}
		};
		RLGC::RunJobsAndRethrow(applySlotActions, (int)activeIterationSlots.size());
		timing.actionParseSeconds += SecondsSince(bucketStart);
	}

	bool HasSegmentedMacro(const std::vector<RLGC::ActionMacro>& macros, int tickCount) {
		return macros.size() != 1 || (!macros.empty() && macros.front().ticks != tickCount);
	}

	bool RequiresPerTickActionOverride(PolicyMatchSlot& slot, const RLGC::GameState& state) {
		if (!slot.usesRuntimeActionOverride)
			return false;

		bool required = false;
		for (int playerIdx = 0; playerIdx < (int)state.players.size(); playerIdx++) {
			const int sideIdx = SideIndex(state.players[playerIdx].team);
			if (!slot.sideUsesRuntimeActionOverride[sideIdx])
				continue;
			RLGC::ActionParser* parser = slot.sideActionParsers[sideIdx];
			required = parser->RequiresPerTickActionOverride(state.players[playerIdx], state) || required;
		}
		return required;
	}

	/** Steps the ticks after the action delay, as training does. */
	void StepSlotActionWindow(PolicyMatchSlot& slot, int tickSkip, int actionDelay) {
		const int windowTicks = tickSkip - actionDelay;
		const bool hasSegmentedMacro = std::any_of(slot.actionMacros.begin(), slot.actionMacros.end(), [&](const auto& macros) {
			return HasSegmentedMacro(macros, windowTicks);
		});

		slot.playerParsers.clear();

		if (slot.usesRuntimeActionOverride) {
			for (const RLGC::Player& player : slot.state.players)
				slot.playerParsers.push_back(slot.sideActionParsers[SideIndex(player.team)]);
		}

		RLGC::EnvSet::StepActionWindow(
			*slot.arena,
			slot.state,
			slot.userInfo.get(),
			{tickSkip, actionDelay},
			slot.actionMacros,
			hasSegmentedMacro,
			slot.playerParsers,
			slot.macroWindow,
			slot.delayActions,
			slot.obsActions
		);
	}

	void AdvancePlayerMacroToTick(PolicyMatchSlot& slot, int playerIdx) {
		while (playerIdx >= 0
			&& playerIdx < (int)slot.activeActionMacros.size()
			&& slot.activeMacroNextTicks[playerIdx] >= 0
			&& slot.activeMacroNextTicks[playerIdx] <= slot.physicsTicks) {
			const int nextIdx = slot.activeMacroIndices[playerIdx] + 1;
			if (nextIdx >= (int)slot.activeActionMacros[playerIdx].size()) {
				slot.activeActionMacros[playerIdx].clear();
				slot.activeMacroIndices[playerIdx] = 0;
				slot.activeMacroNextTicks[playerIdx] = -1;
				return;
			}

			const int nextStartTick = slot.activeMacroNextTicks[playerIdx];
			slot.activeMacroIndices[playerIdx] = nextIdx;
			const RLGC::ActionMacro& macro = slot.activeActionMacros[playerIdx][nextIdx];
			slot.actions[playerIdx] = macro.action;
			slot.activeMacroNextTicks[playerIdx] = nextStartTick + macro.ticks;
		}
	}

	void SetSideControlsFromPending(PolicyMatchSlot& slot, int sideIdx) {
		for (int playerIdx = 0; playerIdx < (int)slot.state.players.size(); playerIdx++) {
			if (!IsPlayerOnSide(slot.state.players[playerIdx], sideIdx))
				continue;

			std::vector<RLGC::ActionMacro>& pendingMacros = slot.pendingActionMacros[playerIdx];
			if (!pendingMacros.empty()) {
				slot.activeActionMacros[playerIdx] = std::move(pendingMacros);
				pendingMacros.clear();
				slot.activeMacroIndices[playerIdx] = 0;
				slot.actions[playerIdx] = slot.activeActionMacros[playerIdx].front().action;
				slot.obsActions[playerIdx] = slot.activeActionMacros[playerIdx].back().action;
				slot.state.players[playerIdx].prevAction = slot.obsActions[playerIdx];
				slot.activeMacroNextTicks[playerIdx] =
					slot.physicsTicks + slot.activeActionMacros[playerIdx].front().ticks;
				AdvancePlayerMacroToTick(slot, playerIdx);
			} else {
				slot.actions[playerIdx] = slot.pendingActions[playerIdx];
				slot.obsActions[playerIdx] = slot.pendingActions[playerIdx];
				slot.state.players[playerIdx].prevAction = slot.obsActions[playerIdx];
				slot.activeActionMacros[playerIdx].clear();
				slot.activeMacroIndices[playerIdx] = 0;
				slot.activeMacroNextTicks[playerIdx] = -1;
			}
		}
	}

	/** Each player's current policy action, the same on every tick of a window. */
	auto SlotActionAt(const PolicyMatchSlot& slot) {
		return [&slot](int player, int) -> const RLGC::Action& { return slot.actions[player]; };
	}

	/** The player's side parser when that side overrides runtime actions, otherwise null. */
	auto SlotOverrideParser(const PolicyMatchSlot& slot) {
		return [&slot](int player) -> RLGC::ActionParser* {
			const int sideIdx = SideIndex(slot.state.players[player].team);
			return slot.sideUsesRuntimeActionOverride[sideIdx] ? slot.sideActionParsers[sideIdx] : nullptr;
		};
	}

	void ApplySlotControls(PolicyMatchSlot& slot) {
		auto carItr = slot.arena->_cars.begin();
		if (!slot.usesRuntimeActionOverride) {
			for (int i = 0; i < (int)slot.state.players.size(); i++, carItr++)
				(*carItr)->controls = (RocketSim::CarControls)slot.actions[i];
			return;
		}

		// Players without an override keep their observed action, which for a macro is its last segment rather than its first.
		auto store = [&](int player, const RLGC::Action& controls) {
			if (slot.sideUsesRuntimeActionOverride[SideIndex(slot.state.players[player].team)])
				slot.obsActions[player] = controls;
		};
		RLGC::EnvSet::SetOverriddenControls(*slot.arena, slot.state, 0, SlotActionAt(slot), SlotOverrideParser(slot), store);
	}

	void StepRuntimeActionDelay(PolicyMatchSlot& slot, int tickCount) {
		if (tickCount <= 0)
			return;

		const auto policyActionOf = [&slot](int player) -> const RLGC::Action& { return slot.actions[player]; };

		if (!RLGC::EnvSet::ReadyDelayControls(*slot.arena, slot.state, policyActionOf, SlotOverrideParser(slot))) {
			slot.arena->Step(tickCount);
			return;
		}

		RLGC::EnvSet::StepOverriddenTicks(
			*slot.arena,
			slot.state,
			slot.userInfo.get(),
			tickCount,
			SlotActionAt(slot),
			SlotOverrideParser(slot),
			slot.obsActions
		);
	}

	void MergePlayerEventState(RLGC::PlayerEventState& dst, const RLGC::PlayerEventState& src) {
		dst.goal = dst.goal || src.goal;
		dst.save = dst.save || src.save;
		dst.assist = dst.assist || src.assist;
		dst.shot = dst.shot || src.shot;
		dst.shotPass = dst.shotPass || src.shotPass;
		dst.bump = dst.bump || src.bump;
		dst.bumped = dst.bumped || src.bumped;
		dst.demo = dst.demo || src.demo;
		dst.demoed = dst.demoed || src.demoed;
	}

	void AccumulateSlotEvents(PolicyMatchSlot& slot) {
		for (int sideIdx = 0; sideIdx < 2; sideIdx++) {
			if (slot.sideEventStates[sideIdx].size() != slot.state.players.size())
				slot.sideEventStates[sideIdx].assign(slot.state.players.size(), RLGC::PlayerEventState{});
			for (int playerIdx = 0; playerIdx < (int)slot.state.players.size(); playerIdx++)
				MergePlayerEventState(slot.sideEventStates[sideIdx][playerIdx], slot.state.players[playerIdx].eventState);
		}
	}

	void RefreshSideObsState(PolicyMatchSlot& slot, int sideIdx) {
		RLGC::GameState& obsState = slot.sideObsStates[sideIdx];
		if (obsState.lastTickCount != slot.arena->tickCount) {
			slot.sidePrevObsStates[sideIdx] = obsState;
			obsState.ResetBeforeStep();
			obsState.UpdateFromArena(slot.arena.get(), slot.obsActions, &slot.sidePrevObsStates[sideIdx]);
			obsState.userInfo = slot.userInfo.get();
		}

		if (slot.sideEventStates[sideIdx].size() == obsState.players.size()) {
			for (int playerIdx = 0; playerIdx < (int)obsState.players.size(); playerIdx++)
				obsState.players[playerIdx].eventState = slot.sideEventStates[sideIdx][playerIdx];
			std::fill(
				slot.sideEventStates[sideIdx].begin(),
				slot.sideEventStates[sideIdx].end(),
				RLGC::PlayerEventState{});
		}
	}

	void EnsureRocketSimInitialized(RocketSim::EngineId engine, RocketSim::GameMode gameMode) {
		RocketSim::RequireEngine(engine);
		if (RocketSim::GetStage() != RocketSim::RocketSimStage::INITIALIZED) {
			RocketSim::Init(RocketSim::CollisionMeshesFolder(), true);
		}

		if (!RocketSim::HasCollisionMeshes(engine, gameMode)) {
			throw std::runtime_error(
				"PolicyMatchRunner: " + RocketSim::GetEngineInfo(engine).displayName + " can't run " +
				RocketSim::GAMEMODE_STRS[static_cast<int>(gameMode)] + ": what it needs for that mode isn't loaded."
			);
		}
	}
	}

	std::unique_ptr<RocketSim::Arena> MakePolicyMatchArena(
		int teamSize,
		const RocketSim::CarConfig& blueCarConfig,
		const RocketSim::CarConfig& orangeCarConfig,
		RocketSim::EngineId engine,
		RocketSim::GameMode gameMode
	) {
		EnsureRocketSimInitialized(engine, gameMode);
		RocketSim::ArenaConfig arenaConfig = {};
		arenaConfig.engine = engine;
		std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(gameMode, arenaConfig));
		for (int i = 0; i < teamSize; i++)
			arena->AddCar(RocketSim::Team::BLUE, blueCarConfig);
		for (int i = 0; i < teamSize; i++)
			arena->AddCar(RocketSim::Team::ORANGE, orangeCarConfig);
		return arena;
	}

PolicyMatchSnapshot CapturePolicyMatchSnapshot(RocketSim::Arena* arena) {
	PolicyMatchSnapshot snapshot = {};
	snapshot.ball = arena->ball->GetState();
	if (arena->gameMode == RocketSim::GameMode::DROPSHOT)
		snapshot.dropshotTiles = std::make_shared<const RocketSim::DropshotTilesState>(arena->GetDropshotTilesState());

	for (RocketSim::Car* car : SortedCars(arena))
		snapshot.cars.push_back({ car->team, car->GetState() });
	return snapshot;
}

/**
 * A seed that follows from the start's positions alone, so a repeated game repeats its respawns.
 * On v3, both games of a side-swapped pair also draw the same ones.
 */
static int KickoffSeedFor(const PolicyMatchSnapshot& snapshot) {
	uint64_t seed = 0;

	auto mixPosition = [&seed](const RocketSim::Vec& pos) {
		for (int axis = 0; axis < 3; axis++)
			seed = RocketSim::Math::MixSeed(seed, std::bit_cast<uint32_t>(pos[axis]));
	};

	mixPosition(snapshot.ball.pos);
	for (const PolicyMatchCarSnapshot& car : snapshot.cars)
		mixPosition(car.state.pos);

	return static_cast<int>(seed % (std::numeric_limits<int>::max)());
}

void ApplyPolicyMatchSnapshot(RocketSim::Arena* arena, const PolicyMatchSnapshot& snapshot) {
	if ((arena->gameMode == RocketSim::GameMode::DROPSHOT) != static_cast<bool>(snapshot.dropshotTiles))
		throw std::runtime_error("PolicyMatchRunner: snapshot and arena disagree on the Dropshot floor.");

	// The snapshot supplies the actual spawns.
	// The reset restarts the clock that Hoops and Dropshot launch the ball by, and on v3 seeds where demolished cars respawn,
	// both of which a reused arena would otherwise carry over from its last game.
	arena->ResetToRandomKickoff(KickoffSeedFor(snapshot));

	if (snapshot.dropshotTiles)
		arena->SetDropshotTilesState(*snapshot.dropshotTiles);

	arena->ball->SetState(snapshot.ball);
	std::vector<RocketSim::Car*> cars = SortedCars(arena);
	if (cars.size() != snapshot.cars.size())
		throw std::runtime_error("PolicyMatchRunner: snapshot car count does not match arena car count.");

	std::map<RocketSim::Team, std::vector<const PolicyMatchCarSnapshot*>> sourceByTeam;
	for (const PolicyMatchCarSnapshot& car : snapshot.cars)
		sourceByTeam[car.team].push_back(&car);

	std::map<RocketSim::Team, int> nextByTeam;
	for (RocketSim::Car* car : cars) {
		int& next = nextByTeam[car->team];
		auto& source = sourceByTeam[car->team];
		if (next >= (int)source.size())
			throw std::runtime_error("PolicyMatchRunner: snapshot team layout does not match arena team layout.");
		car->SetState(source[next++]->state);
		// NOTE: CarState excludes live controls. Reused arenas must not carry the
		// previous episode's input through the new episode's action-delay window.
		car->controls = {};
	}

	for (RocketSim::BoostPad* pad : arena->_boostPads)
		pad->SetState(RocketSim::BoostPadState());
}

PolicyMatchSnapshot SamplePolicyMatchStartState(
	PolicyMatchStartType startType,
	int teamSize,
	const RocketSim::CarConfig& carConfig,
	RocketSim::EngineId engine,
	RocketSim::GameMode gameMode
) {
	std::unique_ptr<RocketSim::Arena> arena = MakePolicyMatchArena(teamSize, carConfig, carConfig, engine, gameMode);
	if (startType == PolicyMatchStartType::Kickoff) {
		RLGC::FuzzedKickoffState setter;
		setter.ResetArena(arena.get());
	} else {
		const bool randBallSpeed = true;
		const bool randCarSpeed = true;
		const bool carsOnGround = false;
		RLGC::RandomState setter(randBallSpeed, randCarSpeed, carsOnGround);
		setter.ResetArena(arena.get());
	}
	return CapturePolicyMatchSnapshot(arena.get());
}

PolicyMatchSnapshot SamplePolicyMatchStartState(
	PolicyMatchStartType startType,
	int teamSize,
	const RocketSim::CarConfig& carConfig,
	uint64_t seed,
	RocketSim::EngineId engine,
	RocketSim::GameMode gameMode
) {
	std::default_random_engine& randEngine = RocketSim::Math::GetRandEngine();
	const std::default_random_engine savedRandEngine = randEngine;
	std::seed_seq seedSequence{
		(uint32_t)(seed & 0xffffffffULL),
		(uint32_t)(seed >> 32)
	};
	randEngine.seed(seedSequence);
	try {
		std::unique_ptr<RocketSim::Arena> arena = MakePolicyMatchArena(teamSize, carConfig, carConfig, engine, gameMode);
		const int kickoffSeed = (int)(randEngine() % (std::numeric_limits<int>::max)());
		if (startType == PolicyMatchStartType::Kickoff)
			ResetToSeededFuzzedKickoff(arena.get(), kickoffSeed);
		else
			ResetToSeededRandomState(arena.get(), kickoffSeed);
		PolicyMatchSnapshot snapshot = CapturePolicyMatchSnapshot(arena.get());
		randEngine = savedRandEngine;
		return snapshot;
	} catch (...) {
		randEngine = savedRandEngine;
		throw;
	}
}

std::vector<PolicyMatchSnapshot> SamplePolicyMatchStartStates(
	PolicyMatchStartType startType,
	int teamSize,
	const RocketSim::CarConfig& carConfig,
	const std::vector<uint64_t>& seeds,
	RocketSim::EngineId engine,
	RocketSim::GameMode gameMode
) {
	// Initialization isn't safe to race, so it happens here before the jobs build arenas.
	EnsureRocketSimInitialized(engine, gameMode);

	// A seeded sample reseeds only the running thread's engine and restores it, so samples don't depend on their thread.
	std::vector<PolicyMatchSnapshot> snapshots(seeds.size());
	auto sample = [&](int seedIdx) {
		snapshots[seedIdx] = SamplePolicyMatchStartState(startType, teamSize, carConfig, seeds[seedIdx], engine, gameMode);
	};
	RLGC::RunJobsAndRethrow(sample, (int)seeds.size());
	return snapshots;
}

namespace {
	// Slot states keep their addresses while EnvSet callbacks are attached to their arenas.
	class MatchSchedule {
	public:
		MatchSchedule(const PolicyMatchRunnerParams& params, PolicyMatchRunnerResult& result, bool variableTiming) :
				_params(params),
				_result(result),
				_timing(result.timing),
				_numSlots(std::max(1, params.numSlots)),
				_slots(_numSlots),
				_taskCreateBatchSize(std::min(_numSlots, std::max(1, RLGC::g_ThreadPool.GetNumThreads() * 2))),
				_taskQueueTarget(params.useSharedCudaGraph ? _numSlots : _taskCreateBatchSize),
				_variableTiming(variableTiming) {
			_assignedSlotIndices.reserve(_numSlots);
		}

		std::vector<PolicyMatchSlot>& Slots() { return _slots; }

		int ActiveSlots() const { return _activeSlots; }

		bool StopRequested() const { return _stopRequested; }

	private:
		const PolicyMatchRunnerParams& _params;
		PolicyMatchRunnerResult& _result;
		PolicyMatchTiming& _timing;
		const int _numSlots;

		std::vector<PolicyMatchSlot> _slots;
		int _activeSlots = 0;
		bool _stopRequested = false;
		const int _taskCreateBatchSize;
		int _taskQueueTarget;
		const bool _variableTiming;
		std::vector<int> _assignedSlotIndices;
		std::vector<PolicyMatchTask> _pendingTasks;
		std::map<int, int> _activeSlotsByTeamSize;

		enum class SlotAssignMode { CompatibleArena, EmptyArena, TerminalLayout };

		void EmitStatus() {
			if (!_params.onStatus)
				return;

			PolicyMatchRunnerStatus status = {};
			status.totalSlots = _numSlots;
			status.activeSlots = _activeSlots;
			status.pendingTasks = (int)_pendingTasks.size();

			status.slotArenaCreates = _timing.slotArenaCreates;
			status.slotArenaRebuilds = _timing.slotArenaRebuilds;
			status.slotArenaReuses = _timing.slotArenaReuses;
			status.cudaOomRecoveries = _timing.cudaOomRecoveries;
			status.cudaGraphsDisabledAfterOom = _timing.cudaGraphsDisabledAfterOom;

			CopyCudaGraphStats(status);
			status.activeSlotsByTeamSize.assign(_activeSlotsByTeamSize.begin(), _activeSlotsByTeamSize.end());
			_params.onStatus(status);
		}

		void EnsureSlotSideRuntime(PolicyMatchSlot& slot, int sideIdx, int modelIdx) {
			const PolicyMatchRuntime& runtime = _params.runtimes[modelIdx];
			const int runtimeGroup = runtime.runtimeGroup;

			if (slot.sideRuntimeGroups[sideIdx] == runtimeGroup && slot.sideObsBuilders[sideIdx] && slot.sideActionParsers[sideIdx]) {
				return;
			}

			PolicyMatchRuntimeComponents& components = slot.runtimeComponentsByGroup[runtimeGroup];
			if (!components.obsBuilder || !components.actionParser)
				components = runtime.makeRuntimeComponents();
			if (!components.obsBuilder || !components.actionParser)
				throw std::runtime_error("PolicyMatchRunner: runtime factory returned null.");

			slot.sideRuntimeGroups[sideIdx] = runtimeGroup;
			slot.sideObsBuilders[sideIdx] = components.obsBuilder.get();
			slot.sideActionParsers[sideIdx] = components.actionParser.get();
			slot.sideUsesRuntimeActionOverride[sideIdx] = components.actionParser->HasRuntimeActionOverride();
			slot.usesRuntimeActionOverride = slot.sideUsesRuntimeActionOverride[0] || slot.sideUsesRuntimeActionOverride[1];
		}

		void EnsureSlotArena(PolicyMatchSlot& slot) {
			if (slot.arena && slot.arenaTeamSize == slot.teamSize && slot.arenaBlueKey == TaskBlueArenaKey(slot) &&
				slot.arenaOrangeKey == TaskOrangeArenaKey(slot)) {
				return;
			}

			PolicyMatchArena created = _params.makeArena(slot);
			if (!created.arena)
				throw std::runtime_error("PolicyMatchRunner: makeArena returned null.");
			if ((created.runtimeComponents.obsBuilder && !created.runtimeComponents.actionParser) ||
				(!created.runtimeComponents.obsBuilder && created.runtimeComponents.actionParser)) {
				throw std::runtime_error("PolicyMatchRunner: makeArena returned partial runtime components.");
			}

			slot.sideRuntimeGroups = {-1, -1};
			slot.sideObsBuilders = {nullptr, nullptr};
			slot.sideActionParsers = {nullptr, nullptr};
			slot.sideUsesRuntimeActionOverride = {false, false};
			slot.usesRuntimeActionOverride = false;
			slot.arena = std::move(created.arena);
			slot.ownedRewards = std::move(created.ownedRewards);
			slot.ownedTerminalConditions = std::move(created.ownedTerminalConditions);
			slot.ownedStateSetter = std::move(created.ownedStateSetter);
			slot.userInfo = std::move(created.userInfo);

			if (created.runtimeComponents.obsBuilder)
				slot.runtimeComponentsByGroup[created.runtimeGroup] = std::move(created.runtimeComponents);
			slot.eventTracker = std::make_unique<RocketSim::GameEventTracker>();
			RLGC::EnvSet::BindArenaEvents(*slot.arena, slot.state, slot.eventTracker.get());

			slot.arenaTeamSize = slot.teamSize;
			slot.arenaBlueKey = TaskBlueArenaKey(slot);
			slot.arenaOrangeKey = TaskOrangeArenaKey(slot);
		}

		void FillPendingTasksTimed(int targetQueueSize) {
			targetQueueSize = std::clamp(targetQueueSize, 1, _numSlots);
			auto timingStart = std::chrono::steady_clock::now();
			const size_t pendingBefore = _pendingTasks.size();
			while (!_stopRequested && !_result.cancelled && !_params.isSchedulingComplete() &&
				   (int)(_pendingTasks.size() + _activeSlots) < targetQueueSize) {
				if (_params.isCancelled && _params.isCancelled()) {
					_result.cancelled = true;
					EmitStatus();
					return;
				}

				const size_t before = _pendingTasks.size();
				_params.fillPendingTasks(_pendingTasks, _activeSlots, targetQueueSize);
				for (size_t taskIdx = before; taskIdx < _pendingTasks.size(); taskIdx++)
					EnsureTaskValid(_params, _pendingTasks[taskIdx]);
				if (_pendingTasks.size() == before)
					break;
			}

			_timing.schedulerSeconds += SecondsSince(timingStart);
			if (_pendingTasks.size() != pendingBefore)
				EmitStatus();
		}

		int PendingTaskIndexForSlot(const PolicyMatchSlot& slot, bool requireCompatible) {
			if (_pendingTasks.empty())
				return -1;

			if (slot.arena) {
				for (int taskIdx = (int)_pendingTasks.size() - 1; taskIdx >= 0; taskIdx--) {
					const PolicyMatchTask& task = _pendingTasks[taskIdx];
					if (slot.arenaTeamSize == task.teamSize && slot.arenaBlueKey == TaskBlueArenaKey(task) &&
						slot.arenaOrangeKey == TaskOrangeArenaKey(task)) {
						return taskIdx;
					}
				}
			}

			return requireCompatible ? -1 : (int)_pendingTasks.size() - 1;
		}

		void FillPendingTasksForIdleArenaLayoutsTimed() {
			if (!_params.fillPendingTasksForArenaLayouts || _stopRequested || _result.cancelled || _params.isSchedulingComplete()) {
				return;
			}

			std::set<std::tuple<int, int, int>> pendingLayouts;

			for (const PolicyMatchTask& task : _pendingTasks) {
				pendingLayouts.emplace(task.teamSize, TaskBlueArenaKey(task), TaskOrangeArenaKey(task));
			}

			std::vector<PolicyMatchArenaLayoutDemand> demands;

			for (const PolicyMatchSlot& slot : _slots) {
				if (slot.active || !slot.arena)
					continue;
				if (_params.isArenaLayoutComplete &&
					_params.isArenaLayoutComplete(slot.arenaTeamSize, slot.arenaBlueKey, slot.arenaOrangeKey)) {
					continue;
				}

				const auto layout = std::make_tuple(slot.arenaTeamSize, slot.arenaBlueKey, slot.arenaOrangeKey);
				if (pendingLayouts.count(layout) > 0)
					continue;

				auto demandItr = std::find_if(demands.begin(), demands.end(), [&](const PolicyMatchArenaLayoutDemand& demand) {
					return demand.teamSize == slot.arenaTeamSize
						&& demand.blueArenaKey == slot.arenaBlueKey
						&& demand.orangeArenaKey == slot.arenaOrangeKey;
				});

				if (demandItr == demands.end()) {
					demands.push_back({slot.arenaTeamSize, slot.arenaBlueKey, slot.arenaOrangeKey, 1});
				} else {
					demandItr->idleSlots++;
				}
			}

			if (demands.empty())
				return;

			auto timingStart = std::chrono::steady_clock::now();
			const size_t pendingBefore = _pendingTasks.size();
			_params.fillPendingTasksForArenaLayouts(_pendingTasks, demands);
			for (size_t taskIdx = pendingBefore; taskIdx < _pendingTasks.size(); taskIdx++)
				EnsureTaskValid(_params, _pendingTasks[taskIdx]);
			_timing.schedulerSeconds += SecondsSince(timingStart);
			if (_pendingTasks.size() != pendingBefore)
				EmitStatus();
		}

		int PendingTaskIndexForAssignMode(const PolicyMatchSlot& slot, SlotAssignMode mode) {
			if (mode == SlotAssignMode::EmptyArena)
				return slot.arena ? -1 : PendingTaskIndexForSlot(slot, false);
			if (mode == SlotAssignMode::CompatibleArena)
				return PendingTaskIndexForSlot(slot, true);

			if (mode == SlotAssignMode::TerminalLayout) {
				if (!slot.arena || !_params.isArenaLayoutComplete ||
					!_params.isArenaLayoutComplete(slot.arenaTeamSize, slot.arenaBlueKey, slot.arenaOrangeKey)) {
					return -1;
				}
			}

			return PendingTaskIndexForSlot(slot, false);
		}

		void AssignPendingTask(int slotIdx, int taskIdx) {
			auto assignStart = std::chrono::steady_clock::now();
			PolicyMatchSlot& slot = _slots[slotIdx];
			static_cast<PolicyMatchTask&>(slot) = std::move(_pendingTasks[taskIdx]);
			if (taskIdx != (int)_pendingTasks.size() - 1)
				_pendingTasks[taskIdx] = std::move(_pendingTasks.back());
			_pendingTasks.pop_back();

			// Reserve the slot immediately so later assignment passes do not reuse it before setup finishes.
			slot.active = true;
			_assignedSlotIndices.push_back(slotIdx);
			_timing.slotAssignSeconds += SecondsSince(assignStart);
		}

		void AssignSlot(int slotIdx, SlotAssignMode mode) {
			int taskIdx = PendingTaskIndexForAssignMode(_slots[slotIdx], mode);
			if (taskIdx >= 0)
				AssignPendingTask(slotIdx, taskIdx);
		}

		void AssignIdleSlots(SlotAssignMode mode) {
			for (int slotIdx = 0; slotIdx < _numSlots && !_pendingTasks.empty(); ++slotIdx)
				if (!_slots[slotIdx].active)
					AssignSlot(slotIdx, mode);
		}

		void AssignStarvationFallbackBatch() {
			if (_pendingTasks.empty())
				return;

			const PolicyMatchTask& targetTask = _pendingTasks.back();
			const int targetTeamSize = targetTask.teamSize;
			const int targetBlueArenaKey = TaskBlueArenaKey(targetTask);
			const int targetOrangeArenaKey = TaskOrangeArenaKey(targetTask);
			int activeTargetSlots = 0;

			for (const PolicyMatchSlot& slot : _slots) {
				if (slot.active && slot.arena && slot.arenaTeamSize == targetTeamSize && slot.arenaBlueKey == targetBlueArenaKey &&
					slot.arenaOrangeKey == targetOrangeArenaKey) {
					activeTargetSlots++;
				}
			}

			// NOTE: Rebuild at most one setup batch and retain at least half of the
			// existing arena layouts. The rebuilt slots all target one layout so the
			// unavoidable fallback cost creates useful parallel capacity.
			const int rebuildLimit = std::min(_taskCreateBatchSize, std::max(1, _numSlots / 2));
			const int availableRebuilds = rebuildLimit - activeTargetSlots;
			if (availableRebuilds <= 0)
				return;
			int assigned = 0;

			for (int slotIdx = 0; slotIdx < _numSlots && assigned < availableRebuilds; slotIdx++) {
				if (_slots[slotIdx].active)
					continue;

				int taskIdx = -1;

				for (int pendingIdx = (int)_pendingTasks.size() - 1; pendingIdx >= 0; pendingIdx--) {
					if (TaskUsesArenaLayout(_pendingTasks[pendingIdx], targetTeamSize, targetBlueArenaKey, targetOrangeArenaKey)) {
						taskIdx = pendingIdx;
						break;
					}
				}

				if (taskIdx < 0)
					break;
				AssignPendingTask(slotIdx, taskIdx);
				assigned++;
			}
		}

		void PrepareAssignedSlots() {
			if (_assignedSlotIndices.empty())
				return;

			auto assignStart = std::chrono::steady_clock::now();
			auto componentStart = std::chrono::steady_clock::now();

			for (int slotIdx : _assignedSlotIndices) {
				const PolicyMatchSlot& slot = _slots[slotIdx];
				if (slot.arena && slot.arenaTeamSize == slot.teamSize && slot.arenaBlueKey == TaskBlueArenaKey(slot) &&
					slot.arenaOrangeKey == TaskOrangeArenaKey(slot)) {
					_timing.slotArenaReuses++;
				} else if (slot.arena) {
					_timing.slotArenaRebuilds++;
				} else {
					_timing.slotArenaCreates++;
				}
			}

			auto setupArena = [&](int assignedIdx) { EnsureSlotArena(_slots[_assignedSlotIndices[assignedIdx]]); };
			RLGC::RunJobsAndRethrow(setupArena, (int)_assignedSlotIndices.size());
			_timing.slotArenaSetupSeconds += SecondsSince(componentStart);

			componentStart = std::chrono::steady_clock::now();

			for (int slotIdx : _assignedSlotIndices) {
				PolicyMatchSlot& slot = _slots[slotIdx];
				EnsureSlotSideRuntime(slot, 0, slot.blueModel);
				EnsureSlotSideRuntime(slot, 1, slot.orangeModel);
			}

			_timing.slotSideRuntimeSeconds += SecondsSince(componentStart);

			componentStart = std::chrono::steady_clock::now();
			auto applySnapshot = [&](int assignedIdx) {
				PolicyMatchSlot& slot = _slots[_assignedSlotIndices[assignedIdx]];
				ApplyPolicyMatchSnapshot(slot.arena.get(), slot.snapshot);

				// The start already follows the run's seed, and the game's id sets it apart from other games with the same start.
				slot.random.seed(static_cast<uint32_t>(RocketSim::Math::MixSeed(KickoffSeedFor(slot.snapshot), slot.gameId)));
			};
			RLGC::RunJobsAndRethrow(applySnapshot, (int)_assignedSlotIndices.size());
			_timing.slotSnapshotSeconds += SecondsSince(componentStart);

			componentStart = std::chrono::steady_clock::now();
			auto initState = [&](int assignedIdx) {
				PolicyMatchSlot& slot = _slots[_assignedSlotIndices[assignedIdx]];
				slot.state = RLGC::GameState(slot.arena.get());
				slot.state.userInfo = slot.userInfo.get();
				slot.prevState.MakeEmpty();
				slot.ballTouched = false;
				slot.actions.assign(slot.state.players.size(), RLGC::Action{});
				slot.obsActions.assign(slot.state.players.size(), RLGC::Action{});

				if (_variableTiming) {
					slot.sideObsStates[0] = slot.state;
					slot.sideObsStates[1] = slot.state;

					slot.sidePrevObsStates[0].MakeEmpty();
					slot.sidePrevObsStates[1].MakeEmpty();
					slot.sideEventStates[0].assign(slot.state.players.size(), RLGC::PlayerEventState{});
					slot.sideEventStates[1].assign(slot.state.players.size(), RLGC::PlayerEventState{});

					slot.pendingActions.assign(slot.state.players.size(), RLGC::Action{});
					slot.pendingActionMacros.assign(slot.state.players.size(), {});
					slot.activeActionMacros.assign(slot.state.players.size(), {});
					slot.activeMacroIndices.assign(slot.state.players.size(), 0);
					slot.activeMacroNextTicks.assign(slot.state.players.size(), -1);

					slot.physicsTicks = slot.resumeSteps;
					slot.sideNextDecisionTicks = {slot.physicsTicks, slot.physicsTicks};
					slot.sidePendingApplyTicks = {-1, -1};
				} else {
					slot.actionMacros.assign(slot.state.players.size(), {});
				}

				slot.playerBatchIndices.assign(slot.state.players.size(), -1);
				slot.playerBatchRows.assign(slot.state.players.size(), -1);
				slot.obsScratch.reserve(std::max(_params.runtimes[slot.blueModel].obsSize, _params.runtimes[slot.orangeModel].obsSize));
				slot.steps = slot.resumeSteps;
			};
			RLGC::RunJobsAndRethrow(initState, (int)_assignedSlotIndices.size());
			_timing.slotStateInitSeconds += SecondsSince(componentStart);

			componentStart = std::chrono::steady_clock::now();
			auto resetRuntime = [&](int assignedIdx) {
				PolicyMatchSlot& slot = _slots[_assignedSlotIndices[assignedIdx]];
				const RocketSim::Math::ScopedRandEngine gameRandom(slot.random);

				if (slot.eventTracker)
					slot.eventTracker->ResetPersistentInfo();

				// Sides in the same runtime group share their components, which are reset once, as an EnvSet resets its own.
				const bool sidesShareComponents = slot.sideObsBuilders[0] == slot.sideObsBuilders[1];
				const int sidesToReset = sidesShareComponents ? 1 : 2;

				for (int sideIdx = 0; sideIdx < sidesToReset; sideIdx++) {
					slot.sideObsBuilders[sideIdx]->Reset(slot.state);
					if (slot.sideUsesRuntimeActionOverride[sideIdx])
						slot.sideActionParsers[sideIdx]->ResetRuntimeActionOverride();
				}
			};
			RLGC::RunJobsAndRethrow(resetRuntime, (int)_assignedSlotIndices.size());
			_timing.slotBuilderResetSeconds += SecondsSince(componentStart);

			for (int slotIdx : _assignedSlotIndices)
				_activeSlotsByTeamSize[_slots[slotIdx].teamSize]++;
			_activeSlots += (int)_assignedSlotIndices.size();
			_timing.slotAssignSeconds += SecondsSince(assignStart);
			_assignedSlotIndices.clear();
			EmitStatus();
		}

	public:
		/**
		 * Tears down every slot's arena and environment on the thread pool, in the order a slot's destructor would.
		 * An arena takes milliseconds to destroy, so hundreds of slots take seconds on one thread.
		 * The schedule can't run games afterwards.
		 */
		void ReleaseSlots() {
			auto releaseSlot = [&](int slotIdx) {
				PolicyMatchSlot& slot = _slots[slotIdx];
				slot.eventTracker.reset();
				slot.ownedStateSetter.reset();
				slot.ownedTerminalConditions.clear();
				slot.ownedRewards.clear();
				slot.arena.reset();
				slot.sideObsBuilders = {nullptr, nullptr};
				slot.sideActionParsers = {nullptr, nullptr};
				slot.playerParsers.clear();
				slot.runtimeComponentsByGroup.clear();
				slot.userInfo.reset();
			};
			RLGC::RunJobsAndRethrow(releaseSlot, (int)_slots.size());
		}

		void Start() {
			FillPendingTasksTimed(_taskQueueTarget);
			AssignIdleSlots(SlotAssignMode::EmptyArena);
			PrepareAssignedSlots();
		}

		void Refill() {
			_taskQueueTarget = std::min(_numSlots, _taskQueueTarget + _taskCreateBatchSize);
			FillPendingTasksTimed(_taskQueueTarget);
		}

		bool PrepareNext() {
			while ((_activeSlots > 0 || !_pendingTasks.empty() || !_params.isSchedulingComplete()) && !_result.cancelled && !_stopRequested
			) {
				if (_params.isCancelled && _params.isCancelled()) {
					_result.cancelled = true;
					return false;
				}

				AssignIdleSlots(SlotAssignMode::CompatibleArena);
				FillPendingTasksForIdleArenaLayoutsTimed();
				AssignIdleSlots(SlotAssignMode::CompatibleArena);
				AssignIdleSlots(SlotAssignMode::EmptyArena);
				AssignIdleSlots(SlotAssignMode::TerminalLayout);
				PrepareAssignedSlots();

				if (_activeSlots <= 0 && !_pendingTasks.empty()) {
					AssignStarvationFallbackBatch();
					PrepareAssignedSlots();
				}

				if (_activeSlots <= 0) {
					Refill();
					continue;
				}

				return true;
			}

			return false;
		}

		void Finish(const std::vector<int>& finishedSlots) {
			for (int slotIdx : finishedSlots) {
				PolicyMatchSlot& slot = _slots[slotIdx];
				slot.active = false;
				_activeSlots--;
				auto countItr = _activeSlotsByTeamSize.find(slot.teamSize);
				assert(countItr != _activeSlotsByTeamSize.end() && countItr->second > 0);
				if (--countItr->second == 0)
					_activeSlotsByTeamSize.erase(countItr);
			}

			if (!finishedSlots.empty())
				EmitStatus();

			for (int slotIdx : finishedSlots) {
				PolicyMatchSlot& slot = _slots[slotIdx];
				PolicyMatchFinish finish = {slot, slot.state, slot.steps, slot.state.goalScored, RocketSim::Team::BLUE, -1};

				if (slot.state.goalScored) {
					RocketSim::Team concededTeam = RS_TEAM_FROM_Y(slot.state.ball.pos.y);
					finish.scoringTeam = RS_OPPOSITE_TEAM(concededTeam);
					finish.winningModel = finish.scoringTeam == RocketSim::Team::BLUE ? slot.blueModel : slot.orangeModel;
				}

				_stopRequested = _params.onFinished(finish) || _stopRequested;
			}
		}
	};
}

PolicyMatchRunnerResult RunPolicyMatchSlots(const PolicyMatchRunnerParams& params) {
	ValidateParams(params);
	RG_NO_GRAD;

	ScopedCudaGraphCacheCleanup graphCleanup{params.device->is_cuda() && AnyRuntimeUsesCudaGraph(params.runtimes)};
	ModelManager::ResetCudaGraphStats();

	PolicyMatchRunnerResult result = {};
	PolicyMatchTiming& timing = result.timing;
	CudaOomRecoveryState cudaOomRecovery;
	const int numSlots = std::max(1, params.numSlots);
	MatchSchedule schedule(params, result, false);
	auto& slots = schedule.Slots();
	const int numModels = (int)params.runtimes.size();
	const bool stochasticKickoff = std::any_of(params.runtimes.begin(), params.runtimes.end(), [](const PolicyMatchRuntime& runtime) {
		return runtime.stochasticKickoff;
	});

	std::unique_ptr<PolicyMatchGraph> sharedGraph;
	if (params.useSharedCudaGraph && PolicyMatchGraph::Supports(*params.device, params.runtimes))
		sharedGraph = std::make_unique<PolicyMatchGraph>(*params.device, params.runtimes);

	// A model can serve opening and post-touch decisions in the same iteration.
	std::vector<SlotModelBatch> modelBatches(numModels * (stochasticKickoff ? 2 : 1));
	std::vector<int> activeIterationSlots;
	activeIterationSlots.reserve(numSlots);
	std::vector<int> finishedSlots;
	finishedSlots.reserve(numSlots);

	const int maxRowsPerModel = numSlots * 3;

	for (int batchIdx = 0; batchIdx < (int)modelBatches.size(); batchIdx++) {
		SlotModelBatch& batch = modelBatches[batchIdx];
		batch.runtimeIndex = batchIdx % numModels;
		batch.stochasticKickoff = batchIdx >= numModels;
		const PolicyMatchRuntime& runtime = params.runtimes[batch.runtimeIndex];
		batch.obs.reserve((size_t)maxRowsPerModel * runtime.obsSize);
		batch.actionMasks.reserve((size_t)maxRowsPerModel * runtime.numActions);
		batch.actionIndices.reserve(maxRowsPerModel);
	}

	schedule.Start();

	while (schedule.PrepareNext()) {
		activeIterationSlots.clear();
		for (int slotIdx = 0; slotIdx < (int)slots.size(); slotIdx++)
			if (slots[slotIdx].active)
				activeIterationSlots.push_back(slotIdx);

		auto bucketStart = std::chrono::steady_clock::now();
		auto stepFirstHalf = [&](int activeIdx) {
			PolicyMatchSlot& slot = slots[activeIterationSlots[activeIdx]];
			const RocketSim::Math::ScopedRandEngine gameRandom(slot.random);
			RLGC::EnvSet::BeginArenaStep(*slot.arena, slot.state, slot.prevState);

			if (slot.usesRuntimeActionOverride)
				StepRuntimeActionDelay(slot, params.actionDelay);
			else
				slot.arena->Step(params.actionDelay);
		};
		RLGC::RunJobsAndRethrow(stepFirstHalf, (int)activeIterationSlots.size());
		timing.physicsSeconds += SecondsSince(bucketStart);

		bucketStart = std::chrono::steady_clock::now();
		for (SlotModelBatch& batch : modelBatches)
			batch.rows = 0;

		for (int slotIdx : activeIterationSlots) {
			PolicyMatchSlot& slot = slots[slotIdx];
			if (stochasticKickoff)
				UpdateBallTouched(slot);

			for (int playerIdx = 0; playerIdx < (int)slot.state.players.size(); playerIdx++) {
				const RLGC::Player& player = slot.state.players[playerIdx];
				int modelIdx = player.team == RocketSim::Team::BLUE ? slot.blueModel : slot.orangeModel;
				const int batchIdx = modelIdx + ((!slot.ballTouched && params.runtimes[modelIdx].stochasticKickoff) ? numModels : 0);
				slot.playerBatchIndices[playerIdx] = batchIdx;
				slot.playerBatchRows[playerIdx] = modelBatches[batchIdx].rows++;
			}
		}

		auto obsStateOf = [](PolicyMatchSlot& slot, int) -> const RLGC::GameState& { return slot.state; };
		auto onAction = [&](PolicyMatchSlot& slot, int playerIdx, int sideIdx, const RLGC::GameState& obsState, int actionIndex) {
			const RLGC::Player& player = obsState.players[playerIdx];
			RLGC::ActionParser* actionParser = slot.sideActionParsers[sideIdx];
			const int windowTicks = params.tickSkip - params.actionDelay;

			if (params.actionDelay != 0 && actionParser->IsMacroAction(actionIndex, player, obsState))
				throw std::runtime_error("PolicyMatchRunner: action macros require actionDelay == 0.");

			slot.actionMacros[playerIdx] = BuildActionMacros(*actionParser, actionIndex, player, obsState, windowTicks);

			if (params.actionDelay != 0 && HasSegmentedMacro(slot.actionMacros[playerIdx], windowTicks))
				throw std::runtime_error("PolicyMatchRunner: action macros require actionDelay == 0.");

			slot.actions[playerIdx] = slot.actionMacros[playerIdx].front().action;
			slot.obsActions[playerIdx] = slot.actionMacros[playerIdx].back().action;
		};

		const bool rowsMayGrow = sharedGraph && !params.isSchedulingComplete();
		InferSlotBatches(
			params,
			slots,
			activeIterationSlots,
			modelBatches,
			sharedGraph,
			rowsMayGrow,
			bucketStart,
			timing,
			cudaOomRecovery,
			obsStateOf,
			onAction
		);

		bucketStart = std::chrono::steady_clock::now();
		auto stepSecondHalf = [&](int activeIdx) {
			PolicyMatchSlot& slot = slots[activeIterationSlots[activeIdx]];
			const RocketSim::Math::ScopedRandEngine gameRandom(slot.random);
			StepSlotActionWindow(slot, params.tickSkip, params.actionDelay);
			RLGC::EnvSet::FinishArenaStep(*slot.arena, slot.eventTracker.get(), slot.state, slot.obsActions, slot.prevState);
			slot.state.userInfo = slot.userInfo.get();
			slot.steps++;

			if (params.onStepParallel)
				params.onStepParallel(
					{ slot, slot.state, slot.prevState, slot.steps, params.tickSkip / 120.f, activeIterationSlots[activeIdx] });
		};
		RLGC::RunJobsAndRethrow(stepSecondHalf, (int)activeIterationSlots.size());
		timing.actionStepSeconds += SecondsSince(bucketStart);

		bucketStart = std::chrono::steady_clock::now();
		finishedSlots.clear();
		for (int slotIdx : activeIterationSlots) {
			PolicyMatchSlot& slot = slots[slotIdx];
			if (params.onStep)
				params.onStep({ slot, slot.state, slot.prevState, slot.steps, params.tickSkip / 120.f, slotIdx });

			if (slot.state.goalScored || slot.steps >= params.noGoalSteps)
				finishedSlots.push_back(slotIdx);
		}

		schedule.Finish(finishedSlots);
		timing.finishSeconds += SecondsSince(bucketStart);

		schedule.Refill();
	}

	schedule.ReleaseSlots();
	sharedGraph.reset();
	graphCleanup.Cleanup();
	CopyCudaGraphStats(timing);
	return result;
}

PolicyMatchRunnerResult RunPolicyMatchVariableTimingSlots(const PolicyMatchRunnerParams& params) {
	ValidateParams(params);
	RG_NO_GRAD;

	ScopedCudaGraphCacheCleanup graphCleanup{params.device->is_cuda() && AnyRuntimeUsesCudaGraph(params.runtimes)};
	ModelManager::ResetCudaGraphStats();
	PolicyMatchRunnerResult result = {};
	PolicyMatchTiming& timing = result.timing;
	CudaOomRecoveryState cudaOomRecovery;
	const int numSlots = std::max(1, params.numSlots);
	const int noGoalTicks = params.noGoalTicks > 0
		? params.noGoalTicks
		: std::max(1, params.noGoalSteps * std::max(1, params.tickSkip));
	MatchSchedule schedule(params, result, true);
	auto& slots = schedule.Slots();
	const int numModels = (int)params.runtimes.size();
	const bool stochasticKickoff = std::any_of(params.runtimes.begin(), params.runtimes.end(),
		[](const PolicyMatchRuntime& runtime) { return runtime.stochasticKickoff; });

	// Only the runtimes due to act infer in a step, so their rows change too often for a shared graph.
	std::unique_ptr<PolicyMatchGraph> sharedGraph;

	// A model can serve opening and post-touch decisions in the same iteration.
	std::vector<SlotModelBatch> modelBatches(numModels * (stochasticKickoff ? 2 : 1));
	std::vector<int> activeIterationSlots;
	activeIterationSlots.reserve(numSlots);
	std::vector<int> finishedSlots;
	finishedSlots.reserve(numSlots);

	const int maxRowsPerModel = numSlots * 3;
	for (int batchIdx = 0; batchIdx < (int)modelBatches.size(); batchIdx++) {
		SlotModelBatch& batch = modelBatches[batchIdx];
		batch.runtimeIndex = batchIdx % numModels;
		batch.stochasticKickoff = batchIdx >= numModels;
		const PolicyMatchRuntime& runtime = params.runtimes[batch.runtimeIndex];
		batch.obs.reserve((size_t)maxRowsPerModel * runtime.obsSize);
		batch.actionMasks.reserve((size_t)maxRowsPerModel * runtime.numActions);
		batch.actionIndices.reserve(maxRowsPerModel);
	}

	auto refreshActiveIterationSlots = [&]() {
		activeIterationSlots.clear();
		for (int slotIdx = 0; slotIdx < (int)slots.size(); slotIdx++)
			if (slots[slotIdx].active)
				activeIterationSlots.push_back(slotIdx);
	};

	auto applyDueControls = [&]() {
		auto bucketStart = std::chrono::steady_clock::now();
		for (int slotIdx : activeIterationSlots) {
			PolicyMatchSlot& slot = slots[slotIdx];
			for (int sideIdx = 0; sideIdx < 2; sideIdx++) {
				if (slot.sidePendingApplyTicks[sideIdx] >= 0 && slot.sidePendingApplyTicks[sideIdx] <= slot.physicsTicks) {
					SetSideControlsFromPending(slot, sideIdx);
					slot.sidePendingApplyTicks[sideIdx] = -1;
				}
			}

			for (int playerIdx = 0; playerIdx < (int)slot.state.players.size(); playerIdx++)
				AdvancePlayerMacroToTick(slot, playerIdx);
		}

		timing.actionStepSeconds += SecondsSince(bucketStart);
	};

	struct DueDecision {
		int slotIdx = 0;
		int sideIdx = 0;
	};

	std::vector<DueDecision> dueDecisions;
	dueDecisions.reserve(2 * slots.size());
	auto runDueDecisions = [&]() {
		dueDecisions.clear();
		for (int slotIdx : activeIterationSlots) {
			PolicyMatchSlot& slot = slots[slotIdx];
			for (int sideIdx = 0; sideIdx < 2; sideIdx++) {
				if (slot.sideNextDecisionTicks[sideIdx] <= slot.physicsTicks)
					dueDecisions.push_back({ slotIdx, sideIdx });
			}
		}
		if (dueDecisions.empty())
			return;

		auto bucketStart = std::chrono::steady_clock::now();
		for (SlotModelBatch& batch : modelBatches)
			batch.rows = 0;

		for (const DueDecision& decision : dueDecisions) {
			PolicyMatchSlot& slot = slots[decision.slotIdx];
			if (stochasticKickoff)
				UpdateBallTouched(slot);

			RefreshSideObsState(slot, decision.sideIdx);
			const int modelIdx = SideModelIndex(slot, decision.sideIdx);
			const RLGC::GameState& obsState = slot.sideObsStates[decision.sideIdx];
			for (int playerIdx = 0; playerIdx < (int)obsState.players.size(); playerIdx++) {
				const RLGC::Player& player = obsState.players[playerIdx];
				if (!IsPlayerOnSide(player, decision.sideIdx))
					continue;
				const int batchIdx = modelIdx + ((!slot.ballTouched && params.runtimes[modelIdx].stochasticKickoff) ? numModels : 0);
				slot.playerBatchIndices[playerIdx] = batchIdx;
				slot.playerBatchRows[playerIdx] = modelBatches[batchIdx].rows++;
			}
		}

		auto obsStateOf = [](PolicyMatchSlot& slot, int sideIdx) -> const RLGC::GameState& { return slot.sideObsStates[sideIdx]; };
		auto onAction = [&](PolicyMatchSlot& slot, int playerIdx, int sideIdx, const RLGC::GameState& obsState, int actionIndex) {
			const RLGC::Player& player = obsState.players[playerIdx];
			const PolicyMatchRuntime& targetRuntime = params.runtimes[SideModelIndex(slot, sideIdx)];
			RLGC::ActionParser* actionParser = slot.sideActionParsers[sideIdx];
			const int windowTicks = targetRuntime.tickSkip - targetRuntime.actionDelay;

			if (targetRuntime.actionDelay != 0 && actionParser->IsMacroAction(actionIndex, player, obsState))
				throw std::runtime_error("PolicyMatchRunner: action macros require actionDelay == 0.");

			slot.pendingActionMacros[playerIdx] = BuildActionMacros(*actionParser, actionIndex, player, obsState, windowTicks);

			if (targetRuntime.actionDelay != 0 && HasSegmentedMacro(slot.pendingActionMacros[playerIdx], windowTicks))
				throw std::runtime_error("PolicyMatchRunner: action macros require actionDelay == 0.");

			slot.pendingActions[playerIdx] = slot.pendingActionMacros[playerIdx].front().action;
		};

		const bool rowsMayGrow = false;
		InferSlotBatches(
			params,
			slots,
			activeIterationSlots,
			modelBatches,
			sharedGraph,
			rowsMayGrow,
			bucketStart,
			timing,
			cudaOomRecovery,
			obsStateOf,
			onAction
		);

		bucketStart = std::chrono::steady_clock::now();
		for (const DueDecision& decision : dueDecisions) {
			PolicyMatchSlot& slot = slots[decision.slotIdx];
			const PolicyMatchRuntime& runtime = params.runtimes[SideModelIndex(slot, decision.sideIdx)];
			slot.sidePendingApplyTicks[decision.sideIdx] = slot.physicsTicks + runtime.actionDelay;
			do {
				slot.sideNextDecisionTicks[decision.sideIdx] += runtime.tickSkip;
			} while (slot.sideNextDecisionTicks[decision.sideIdx] <= slot.physicsTicks);

			if (slot.sidePendingApplyTicks[decision.sideIdx] <= slot.physicsTicks) {
				SetSideControlsFromPending(slot, decision.sideIdx);
				slot.sidePendingApplyTicks[decision.sideIdx] = -1;
			}
		}
		timing.actionStepSeconds += SecondsSince(bucketStart);

		for (int slotIdx : activeIterationSlots) {
			PolicyMatchSlot& slot = slots[slotIdx];
			std::fill(slot.playerBatchIndices.begin(), slot.playerBatchIndices.end(), -1);
			std::fill(slot.playerBatchRows.begin(), slot.playerBatchRows.end(), -1);
		}
	};

	auto nextSlotEventDeltaTicks = [&](PolicyMatchSlot& slot) {
		int bestDelta = std::numeric_limits<int>::max();
		if (RequiresPerTickActionOverride(slot, slot.state))
			bestDelta = 1;
		auto considerTick = [&](int tick) {
			if (tick > slot.physicsTicks)
				bestDelta = std::min(bestDelta, tick - slot.physicsTicks);
		};
		for (int sideIdx = 0; sideIdx < 2; sideIdx++) {
			considerTick(slot.sideNextDecisionTicks[sideIdx]);
			if (slot.sidePendingApplyTicks[sideIdx] >= 0)
				considerTick(slot.sidePendingApplyTicks[sideIdx]);
		}

		for (int tick : slot.activeMacroNextTicks)
			if (tick >= 0)
				considerTick(tick);

		considerTick(noGoalTicks);

		return bestDelta == std::numeric_limits<int>::max() ? 1 : bestDelta;
	};

	std::vector<int> slotStepTicks(numSlots);

	auto finishSlotsIfNeeded = [&]() {
		finishedSlots.clear();
		for (int slotIdx : activeIterationSlots) {
			PolicyMatchSlot& slot = slots[slotIdx];
			if (slot.state.goalScored || slot.physicsTicks >= noGoalTicks)
				finishedSlots.push_back(slotIdx);
		}

		schedule.Finish(finishedSlots);
	};

	schedule.Start();

	while (schedule.PrepareNext()) {
		refreshActiveIterationSlots();
		applyDueControls();
		runDueDecisions();
		finishSlotsIfNeeded();

		if (schedule.ActiveSlots() <= 0 || result.cancelled || schedule.StopRequested()) {
			schedule.Refill();
			continue;
		}

		refreshActiveIterationSlots();

		int commonDelta = std::numeric_limits<int>::max();
		for (int slotIdx : activeIterationSlots) {
			int delta = std::max(1, nextSlotEventDeltaTicks(slots[slotIdx]));
			if (params.maxPhysicsStepTicks > 0)
				delta = std::min(delta, params.maxPhysicsStepTicks);

			slotStepTicks[slotIdx] = delta;
			commonDelta = std::min(commonDelta, delta);
		}

		if (!params.independentSlotTiming)
			for (int slotIdx : activeIterationSlots)
				slotStepTicks[slotIdx] = commonDelta;

		auto bucketStart = std::chrono::steady_clock::now();
		auto stepSlots = [&](int activeIdx) {
			const int slotIdx = activeIterationSlots[activeIdx];
			PolicyMatchSlot& slot = slots[slotIdx];
			const int stepDeltaTicks = slotStepTicks[slotIdx];
			const RocketSim::Math::ScopedRandEngine gameRandom(slot.random);
			ApplySlotControls(slot);
			RLGC::EnvSet::BeginArenaStep(*slot.arena, slot.state, slot.prevState);
			slot.arena->Step(stepDeltaTicks);
			RLGC::EnvSet::FinishArenaStep(*slot.arena, slot.eventTracker.get(), slot.state, slot.obsActions, slot.prevState);
			slot.state.userInfo = slot.userInfo.get();
			AccumulateSlotEvents(slot);
			slot.physicsTicks += stepDeltaTicks;
			slot.steps = slot.physicsTicks;

			if (params.onStepParallel)
				params.onStepParallel({ slot, slot.state, slot.prevState, slot.physicsTicks, stepDeltaTicks / 120.f, slotIdx });
		};
		RLGC::RunJobsAndRethrow(stepSlots, (int)activeIterationSlots.size());
		timing.physicsSeconds += SecondsSince(bucketStart);

		bucketStart = std::chrono::steady_clock::now();
		for (int slotIdx : activeIterationSlots) {
			PolicyMatchSlot& slot = slots[slotIdx];
			if (params.onStep) {
				params.onStep({
					slot,
					slot.state,
					slot.prevState,
					slot.physicsTicks,
					slotStepTicks[slotIdx] / 120.0f,
					slotIdx
				});
			}
		}
		finishSlotsIfNeeded();
		timing.finishSeconds += SecondsSince(bucketStart);

		schedule.Refill();
	}

	schedule.ReleaseSlots();
	graphCleanup.Cleanup();
	CopyCudaGraphStats(timing);
	return result;
}
}
