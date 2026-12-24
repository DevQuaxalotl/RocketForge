#include "EnvSet.h"
#include  "../Rewards/ZeroSumReward.h"
#include "../StateSetters/ArenaSnapshot.h"
#include "../TypeName.h"
#include <bit>
#include <chrono>
#include <utility>

template<bool RLGC::PlayerEventState::* DATA_VAR>
void IncPlayerCounter(Car* car, void* userInfoPtr) {
	if (!car)
		return;

	auto& gs = *static_cast<RLGC::GameState*>(userInfoPtr);
	for (auto& player : gs.players)
		if (player.carId == car->id)
			(player.eventState.*DATA_VAR) = true;
}

static void OnShot(Arena* arena, Car* shooter, Car* passer, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::shot>(shooter, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::shotPass>(passer, userInfo);
}

static void OnGoal(Arena* arena, Car* scorer, Car* passer, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::goal>(scorer, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::assist>(passer, userInfo);
}

static void OnSave(Arena* arena, Car* saver, void* userInfo) {
	IncPlayerCounter<&RLGC::PlayerEventState::save>(saver, userInfo);
}

static void OnCarBump(Arena* arena, Car* bumper, Car* victim, bool isDemo, void* userInfo) {
	if (!bumper || !victim || bumper->team == victim->team)
		return;

	IncPlayerCounter<&RLGC::PlayerEventState::bump>(bumper, userInfo);
	IncPlayerCounter<&RLGC::PlayerEventState::bumped>(victim, userInfo);

	if (isDemo) {
		IncPlayerCounter<&RLGC::PlayerEventState::demo>(bumper, userInfo);
		IncPlayerCounter<&RLGC::PlayerEventState::demoed>(victim, userInfo);
	}
}

void RLGC::EnvSet::BindArenaEvents(Arena& arena, GameState& state, GameEventTracker* tracker) {
	arena.SetCarBumpCallback(OnCarBump, &state);

	if (tracker) {
		tracker->SetShotCallback(OnShot, &state);
		tracker->SetGoalCallback(OnGoal, &state);
		tracker->SetSaveCallback(OnSave, &state);
	}
}

void RLGC::EnvSet::FinishArenaStep(
	Arena& arena,
	GameEventTracker* tracker,
	GameState& current,
	const std::vector<Action>& actions,
	GameState& previous
) {
	if (tracker)
		tracker->Update(&arena);
	current.UpdateFromArena(&arena, actions, previous.IsEmpty() ? nullptr : &previous);
}

void RLGC::EnvSet::BeginArenaStep(Arena& arena, GameState& current, GameState& previous) {
	previous = current;
	current.ResetBeforeStep();
	for (Car* car : arena._cars)
		car->ResetStepContactState();
}

namespace {
	// Tests the exponent bits so the check survives fast-math builds, where std::isfinite may fold to true.
	bool IsFiniteFloat(float value) {
		return (std::bit_cast<uint32_t>(value) & 0x7f800000u) != 0x7f800000u;
	}

	bool IsFiniteVec(const Vec& vec) {
		return IsFiniteFloat(vec.x) && IsFiniteFloat(vec.y) && IsFiniteFloat(vec.z);
	}

	bool IsFinitePhys(const PhysState& phys) {
		return IsFiniteVec(phys.pos) && IsFiniteVec(phys.vel) && IsFiniteVec(phys.angVel)
			&& IsFiniteVec(phys.rotMat.forward) && IsFiniteVec(phys.rotMat.right) && IsFiniteVec(phys.rotMat.up);
	}
}

bool RLGC::EnvSet::IsFiniteState(const GameState& state) {
	if (!IsFinitePhys(state.ball))
		return false;

	for (const Player& player : state.players)
		if (!IsFinitePhys(player) || !IsFiniteFloat(player.boost))
			return false;

	return true;
}

/////////////////////////////

RLGC::EnvSet::EnvSet(const EnvSetConfig& config) : config(config) {

	RG_ASSERT(config.tickSkip > 0);
	RG_ASSERT(config.actionDelay >= 0 && config.actionDelay <= config.tickSkip);

	arenas.resize(config.numArenas);
	eventTrackers.resize(config.numArenas);
	state.gameStates.resize(config.numArenas);
	userInfos.resize(config.numArenas);
	_userInfoResets.resize(config.numArenas);
	rewards.resize(config.numArenas);
	terminalConditions.resize(config.numArenas);
	obsBuilders.resize(config.numArenas);
	actionParsers.resize(config.numArenas);
	stateSetters.resize(config.numArenas);

	std::random_device entropy;
	const uint64_t baseSeed = config.randomSeed >= 0 ? (uint64_t)config.randomSeed : ((uint64_t)entropy() << 32) | entropy();

	// Every per-arena job below scopes its draws to its arena's engine, so results don't depend on which thread runs the arena.
	arenaRandEngines.resize(config.numArenas);
	for (int i = 0; i < config.numArenas; i++)
		arenaRandEngines[i].seed((std::default_random_engine::result_type)RocketSim::Math::MixSeed(baseSeed, i));

	auto fnCreateArenas = [&](int idx) {
		RocketSim::Math::ScopedRandEngine arenaRandom(arenaRandEngines[idx]);
		auto createResult = config.envCreateFn(idx, config.envCreateCfg);
		auto arena = createResult.arena;

		arenas[idx] = arena;

		eventTrackers[idx] = new GameEventTracker({});
		BindArenaEvents(*arena, state.gameStates[idx], eventTrackers[idx]);

		userInfos[idx] = createResult.userInfo;
		_userInfoResets[idx] = std::move(createResult.resetUserInfo);

		rewards[idx] = createResult.rewards;
		terminalConditions[idx] = createResult.terminalConditions;
		obsBuilders[idx] = createResult.obsBuilder;
		actionParsers[idx] = createResult.actionParser;
		stateSetters[idx] = createResult.stateSetter;
	};
	RunJobsAndRethrow(fnCreateArenas, config.numArenas);

	state.Resize(arenas);
	_rewardTimes.resize(config.numArenas);
	_rewardScratch.resize(config.numArenas);
	_arenaScratch.resize(config.numArenas);

	// Determine obs size and action amount, initialize arrays accordingly
	{
		RocketSim::Math::ScopedRandEngine arenaRandom(arenaRandEngines[0]);
		stateSetters[0]->ResetArena(arenas[0]);
		CheckFocusDeclaration(*stateSetters[0], *arenas[0]);
		GameState testState = GameState(arenas[0]);
		testState.userInfo = userInfos[0];
		obsBuilders[0]->Reset(testState);
		FList obsScratch;
		obsBuilders[0]->BuildObsInto(testState.players[0], testState, obsScratch);
		obsSize = obsScratch.size();
		state.obs = DimList2<float>(state.numPlayers, obsSize);

		// Cache the runtime interface widths so callers can validate compatibility.
		numActions = actionParsers[0]->GetActionAmount();
		state.actionMasks = DimList2<uint8_t>(state.numPlayers, numActions);
	}

	// Build the per-(reward, team-size) tracking state and apply the initial clamped weights before collection begins.
	{
		std::vector<AdaptiveRewardWeightController::ArenaTeamSizes> teamSizes(arenas.size());
		for (int i = 0; i < (int)arenas.size(); i++) {
			for (Car* car : arenas[i]->_cars)
				(car->team == RocketSim::Team::BLUE ? teamSizes[i].blue : teamSizes[i].orange)++;
		}
		adaptiveWeightController.Init(rewards, teamSizes);
	}

	// Reset all arenas initially
	RunJobsAndRethrow([this](int arena) { ResetArena(arena); }, config.numArenas);
}

void RLGC::EnvSet::EnsureRuntimeActionStorage() {
	if (!policyActions.empty())
		return;

	policyActions.resize(arenas.size());
	for (int arenaIdx = 0; arenaIdx < (int)arenas.size(); arenaIdx++) {
		policyActions[arenaIdx].reserve(arenas[arenaIdx]->_cars.size());
		for (Car* car : arenas[arenaIdx]->_cars)
			policyActions[arenaIdx].emplace_back(car->controls);
	}
}

double RLGC::EnvSet::TakeRewardTime() {
	double total = 0;
	for (double& arenaRewardTime : _rewardTimes) {
		total += arenaRewardTime;
		arenaRewardTime = 0;
	}

	return total;
}

void RLGC::EnvSet::EndNonFiniteEpisode(int arenaIdx) {
	const int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];
	const int playerCount = (int)state.gameStates[arenaIdx].players.size();

	if (_rewardObserver)
		_rewardObserver->ClearPlayers(playerStartIdx, playerCount);

	// This step computed no rewards, so reward sampling skips the arena until a valid step fills its samples again.
	state.lastRewards[arenaIdx].clear();

	for (int i = 0; i < playerCount; i++) {
		const int playerIdx = playerStartIdx + i;
		state.rewards[playerIdx] = 0;
		std::fill_n(&state.obs.At(playerIdx, 0), state.obs.size[1], 0.f);

		if (rewardHeadLayout)
			std::fill_n(&state.headRewards.At(playerIdx, 0), state.headRewards.size[1], 0.f);
	}

	state.terminals[arenaIdx] = TerminalType::NORMAL;
}

void RLGC::EnvSet::StepDelay(int arenaIdx, const std::vector<ActionParser*>* parsers, const IList* actions, const IList* ticks) {
	RocketSim::Math::ScopedRandEngine arenaRandom(arenaRandEngines[arenaIdx]);
	const int delay = parsers && !episodeTimings.empty() ? episodeTimings[arenaIdx].actionDelay : config.actionDelay;
	if (!delay)
		return;

	Arena* arena = arenas[arenaIdx];
	auto& gs = state.gameStates[arenaIdx];
	BeginArenaStep(*arena, gs, state.prevGameStates[arenaIdx]);

	if (!parsers) {
		arena->Step(delay);
		return;
	}

	const int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];
	auto policyActionOf = [&](int player) -> const Action& { return policyActions[arenaIdx][player]; };
	auto parserOf = [&](int player) -> ActionParser* {
		ActionParser* parser = (*parsers)[playerStartIdx + player];
		RG_ASSERT(parser != nullptr);

		return parser->HasRuntimeActionOverride() ? parser : nullptr;
	};
	bool needsPerTickStep = ReadyDelayControls(*arena, gs, policyActionOf, parserOf);

	for (int i = 0; i < (int)gs.players.size(); ++i) {
		// Ticks after the delay belong to StepActions, which holds those players' previous actions.
		const int applyTick = ticks ? (*ticks)[playerStartIdx + i] : -1;
		needsPerTickStep = (applyTick >= 0 && applyTick < delay) || needsPerTickStep;
	}

	if (!needsPerTickStep) {
		arena->Step(delay);
		return;
	}

	// A scheduled action replaces the player's policy action from its tick on.
	auto actionAt = [&](int player, int tick) -> const Action& {
		const int globalPlayerIdx = playerStartIdx + player;

		if (ticks && (*ticks)[globalPlayerIdx] == tick) {
			ActionParser* parser = (*parsers)[globalPlayerIdx];
			const int actionIndex = (*actions)[globalPlayerIdx];
			if (parser->IsMacroAction(actionIndex, gs.players[player], gs))
				RG_ERR_CLOSE("Scheduled native-timing actions cannot be macros");

			policyActions[arenaIdx][player] = parser->ParseAction(actionIndex, gs.players[player], gs);
		}

		return policyActions[arenaIdx][player];
	};

	StepOverriddenTicks(*arena, gs, userInfos[arenaIdx], delay, actionAt, parserOf, _arenaScratch[arenaIdx].appliedActions);
}

void RLGC::EnvSet::StepFirstHalf(bool async) {
	if (config.actionDelay > 0)
		StartArenaJobs([this](int arena) { StepDelay(arena, nullptr, nullptr, nullptr); }, async);
}

void RLGC::EnvSet::StepFirstHalf(bool async, const std::vector<ActionParser*>& parsers) {
	RG_ASSERT(parsers.size() == state.numPlayers);
	if (episodeTimings.empty() && config.actionDelay == 0)
		return;

	EnsureRuntimeActionStorage();
	StartArenaJobs([this, &parsers](int arena) { StepDelay(arena, &parsers, nullptr, nullptr); }, async);
}

void RLGC::EnvSet::StepFirstHalf(bool async, const std::vector<ActionParser*>& parsers, const IList& actions, const IList& ticks) {
	RG_ASSERT(parsers.size() == state.numPlayers && actions.size() == state.numPlayers && ticks.size() == state.numPlayers);
	if (episodeTimings.empty() && config.actionDelay == 0)
		return;

	EnsureRuntimeActionStorage();
	StartArenaJobs([this, &parsers, &actions, &ticks](int arena) { StepDelay(arena, &parsers, &actions, &ticks); }, async);
}

void RLGC::EnvSet::StepGroup(int firstArena, int endArena, const StepInputs& inputs) {
	RG_ASSERT(0 <= firstArena && firstArena <= endArena && endArena <= arenas.size());
	RG_ASSERT(inputs.actions.size() == state.numPlayers);
	RG_ASSERT(!inputs.parsers || inputs.parsers->size() == state.numPlayers);

	RG_ASSERT(
		inputs.applyTicks.empty() ||
		(inputs.parsers && inputs.applyTicks.size() == state.numPlayers && inputs.earlyActions.size() == state.numPlayers)
	);

	if (inputs.parsers)
		EnsureRuntimeActionStorage();

	const bool async = true;
	g_ThreadPool.StartBatchedJobs(
		[this, inputs, firstArena](int offset) {
			const int arena = firstArena + offset;

			try {
				StepDelay(arena, inputs.parsers, &inputs.earlyActions, inputs.applyTicks.empty() ? nullptr : &inputs.applyTicks);
				if (inputs.parsers)
					StepActions<true>(arena, inputs.actions, inputs.parsers, inputs.applyTicks.empty() ? nullptr : &inputs.applyTicks);
				else
					StepActions<false>(arena, inputs.actions, nullptr);
			} catch (...) {
				RecordStepError();
			}
		},
		endArena - firstArena,
		async
	);
}

struct RLGC::EnvSet::PendingStep {
	enum class ArenaState : uint8_t { STEPPING, WAITING, CLAIMED };
	enum class Status : uint8_t { PENDING, READY, CANCELLED };

	int firstArena = 0, endArena = 0;
	const IList* actions = nullptr;
	const std::vector<ActionParser*>* parsers = nullptr;
	const IList *applyTicks = nullptr, *earlyActions = nullptr;
	std::function<void(int)> observe, finish;
	std::vector<std::atomic<ArenaState>> arenas;

	/** Arenas whose delay ticks didn't run ahead, so ApplyReleasedActions observes and runs them. */
	std::vector<uint8_t> delayed;
	std::atomic<Status> status = Status::PENDING;

	/** Arenas not yet finished; a failed arena counts as finished. */
	std::atomic<int> remaining = 0;
};

std::shared_ptr<RLGC::EnvSet::PendingStep> RLGC::EnvSet::StartPendingStep(
	int firstArena,
	int endArena,
	const IList& actions,
	std::function<void(int)> observe,
	std::function<void(int)> finish,
	const std::vector<ActionParser*>* parsers,
	const IList* applyTicks,
	const IList* earlyActions,
	const std::function<bool(int)>& waitsForActions
) {
	RG_ASSERT(0 <= firstArena && firstArena <= endArena && endArena <= arenas.size());
	RG_ASSERT(actions.size() == state.numPlayers);
	RG_ASSERT(!parsers || parsers->size() == state.numPlayers);
	RG_ASSERT(!applyTicks || (parsers && applyTicks->size() == state.numPlayers));
	RG_ASSERT(!waitsForActions || (applyTicks && earlyActions && earlyActions->size() == state.numPlayers));

	// Callers start the first step with parsers while no other group's workers are stepping, since this allocates what they write.
	if (parsers)
		EnsureRuntimeActionStorage();

	auto step = std::make_shared<PendingStep>();
	const int count = endArena - firstArena;
	step->firstArena = firstArena;
	step->endArena = endArena;
	step->actions = &actions;
	step->parsers = parsers;
	step->applyTicks = applyTicks;
	step->earlyActions = earlyActions;
	step->observe = std::move(observe);
	step->finish = std::move(finish);
	step->arenas = std::vector<std::atomic<PendingStep::ArenaState>>(count);
	step->remaining.store(count);

	// Without delay ticks, every arena is ready for its actions at once, and observing early wouldn't save a dispatch.
	const bool runsAhead = config.actionDelay > 0;
	step->delayed.assign(count, !runsAhead);

	if (runsAhead && waitsForActions)
		for (int i = 0; i < count; ++i)
			step->delayed[i] = waitsForActions(firstArena + i);

	for (int i = 0; i < count; ++i)
		step->arenas[i].store(
			step->delayed[i] ? PendingStep::ArenaState::WAITING : PendingStep::ArenaState::STEPPING,
			std::memory_order_relaxed
		);

	if (!runsAhead)
		return step;

	const bool async = true;
	g_ThreadPool.StartBatchedJobs(
		[this, step](int offset) {
			const int arena = step->firstArena + offset;

			if (step->delayed[offset])
				return;

			try {
				if (step->status.load() == PendingStep::Status::CANCELLED)
					return;

				if (step->observe)
					step->observe(arena);
				StepDelay(arena, step->parsers, nullptr, nullptr);
			} catch (...) {
				step->arenas[offset].store(PendingStep::ArenaState::CLAIMED);
				RecordStepError();
				FinishPendingArena(*step);
				return;
			}

			// Whichever of this worker and ReleaseActions claims a waiting arena applies its actions.
			step->arenas[offset].store(PendingStep::ArenaState::WAITING);
			if (step->status.load() == PendingStep::Status::READY)
				ApplyReleasedActions(*step, offset);
		},
		count,
		async
	);
	return step;
}

void RLGC::EnvSet::ReleaseActions(const std::shared_ptr<PendingStep>& step) {
	step->status.store(PendingStep::Status::READY);

	const bool async = true;
	g_ThreadPool
		.StartBatchedJobs([this, step](int offset) { ApplyReleasedActions(*step, offset); }, step->endArena - step->firstArena, async);
}

void RLGC::EnvSet::CancelActions(PendingStep& step) {
	step.status.store(PendingStep::Status::CANCELLED);
}

void RLGC::EnvSet::WaitPendingStep(const PendingStep& step) {
	for (int left; (left = step.remaining.load()) > 0;)
		step.remaining.wait(left);

	std::lock_guard lock(_stepErrorMutex);
	if (_stepError)
		std::rethrow_exception(std::exchange(_stepError, {}));
}

void RLGC::EnvSet::ApplyReleasedActions(PendingStep& step, int offset) {
	auto expected = PendingStep::ArenaState::WAITING;
	if (!step.arenas[offset].compare_exchange_strong(expected, PendingStep::ArenaState::CLAIMED))
		return;

	try {
		const int arena = step.firstArena + offset;

		if (step.delayed[offset]) {
			if (step.observe)
				step.observe(arena);

			// Without configured delay ticks, every arena waits here and has none to run.
			if (config.actionDelay > 0)
				StepDelay(arena, step.parsers, step.earlyActions, step.applyTicks);
		}

		if (step.parsers)
			StepActions<true>(arena, *step.actions, step.parsers, step.applyTicks);
		else
			StepActions<false>(arena, *step.actions, nullptr);

		if (step.finish)
			step.finish(arena);
	} catch (...) {
		RecordStepError();
	}

	FinishPendingArena(step);
}

void RLGC::EnvSet::FinishPendingArena(PendingStep& step) {
	if (step.remaining.fetch_sub(1) == 1)
		step.remaining.notify_all();
}

void RLGC::EnvSet::RecordStepError() {
	std::lock_guard lock(_stepErrorMutex);
	if (!_stepError)
		_stepError = std::current_exception();
}

void RLGC::EnvSet::StartArenaJobs(std::function<void(int)> job, bool async) {
	g_ThreadPool.StartBatchedJobs(
		[this, job = std::move(job)](int arena) {
			try {
				job(arena);
			} catch (...) {
				RecordStepError();
			}
		},
		(int)arenas.size(),
		async
	);

	if (!async)
		Sync();
}

void RLGC::EnvSet::Sync() {
	g_ThreadPool.WaitUntilDone();

	if (_stepError)
		std::rethrow_exception(std::exchange(_stepError, {}));
}

void RLGC::EnvSet::StepSecondHalf(const IList& actionIndices, bool async) {
	StepSecondHalfImpl<false>(actionIndices, nullptr, async);
}

void RLGC::EnvSet::StepSecondHalf(
	const IList& actionIndices,
	const std::vector<ActionParser*>& actionParsersByPlayer,
	bool async)
{
	RG_ASSERT(actionParsersByPlayer.size() == state.numPlayers);
	EnsureRuntimeActionStorage();
	StepSecondHalfImpl<true>(actionIndices, &actionParsersByPlayer, async);
}

template<bool USE_PLAYER_PARSERS>
void RLGC::EnvSet::StepSecondHalfImpl(
	const IList& actionIndices,
	const std::vector<ActionParser*>* actionParsersByPlayer,
	bool async)
{
	StartArenaJobs(
		[this, &actionIndices, actionParsersByPlayer](int arena) {
			StepActions<USE_PLAYER_PARSERS>(arena, actionIndices, actionParsersByPlayer);
		},
		async
	);
}

void RLGC::EnvSet::StepActionWindow(
	Arena& arena,
	GameState& stateBeforeDelay,
	void* userInfo,
	DecisionTiming timing,
	const std::vector<std::vector<ActionMacro>>& macros,
	bool hasMacroAction,
	std::span<ActionParser* const> parsers,
	MacroWindow& macroWindow,
	std::vector<Action>& delayActions,
	std::vector<Action>& actions
) {
	const int actionTicks = timing.tickSkip - timing.actionDelay;

	std::optional<GameState> controlState;
	bool perTickOverride = false;

	for (size_t i = 0; i < parsers.size(); ++i) {
		if (!parsers[i]->HasRuntimeActionOverride())
			continue;

		// Only stateful parsers need a snapshot of the world after the delay.
		if (!controlState) {
			controlState.emplace(stateBeforeDelay);

			if (timing.actionDelay > 0) {
				delayActions.resize(parsers.size());
				auto car = arena._cars.begin();
				for (Action& action : delayActions)
					action = Action((*(car++))->controls);
				controlState->UpdateFromArena(&arena, delayActions, &stateBeforeDelay);
				controlState->userInfo = userInfo;
			}
		}

		perTickOverride = parsers[i]->RequiresPerTickActionOverride(controlState->players[i], *controlState) || perTickOverride;
	}

	// No tick runs here to apply an override, but the action these players hold into the next decision still includes it.
	if (actionTicks == 0 && perTickOverride) {
		const int ticksElapsed = 0;

		for (size_t i = 0; i < parsers.size(); ++i) {
			if (parsers[i]->HasRuntimeActionOverride())
				actions[i] = parsers[i]->OverrideRuntimeAction(actions[i], controlState->players[i], *controlState, ticksElapsed);
		}
	}

	if (actionTicks == 0 || (!hasMacroAction && !perTickOverride)) {
		auto car = arena._cars.begin();
		for (const Action& action : actions)
			(*(car++))->controls = (CarControls)action;
		arena.Step(actionTicks);
		return;
	}

	macroWindow.Step(arena, actionTicks, macros, parsers, controlState ? &*controlState : nullptr, actions);
}

void RLGC::EnvSet::MacroWindow::Step(
	Arena& arena,
	int ticks,
	const std::vector<std::vector<ActionMacro>>& macrosByPlayer,
	std::span<ActionParser* const> parsers,
	GameState* controlState,
	std::vector<Action>& actions
) {
	const int count = static_cast<int>(macrosByPlayer.size());
	void* userInfo = controlState ? controlState->userInfo : nullptr;
	indices.assign(count, 0);
	ticksLeft.resize(count);
	for (int i = 0; i < count; ++i)
		ticksLeft[i] = macrosByPlayer[i].front().ticks;

	GameState previousControlState;

	for (int tick = 0; tick < ticks; ++tick) {
		auto car = arena._cars.begin();

		for (int i = 0; i < count; ++i, ++car) {
			const auto& macros = macrosByPlayer[i];

			while (ticksLeft[i] == 0 && indices[i] + 1 < macros.size()) {
				++indices[i];
				ticksLeft[i] = macros[indices[i]].ticks;
			}

			actions[i] = macros[indices[i]].action;

			if (controlState) {
				ActionParser* parser = parsers[i];
				if (parser->HasRuntimeActionOverride())
					actions[i] = parser->OverrideRuntimeAction(actions[i], controlState->players[i], *controlState, 1);
			}

			(*car)->controls = (CarControls)actions[i];
			--ticksLeft[i];
		}

		arena.Step(1);

		if (controlState && tick + 1 < ticks) {
			previousControlState = *controlState;
			controlState->ResetBeforeStep();
			controlState->UpdateFromArena(&arena, actions, &previousControlState);
			controlState->userInfo = userInfo;
		}
	}
}

template <bool USE_PLAYER_PARSERS>
void RLGC::EnvSet::StepActions(
	int arenaIdx,
	const IList& actionIndices,
	const std::vector<ActionParser*>* actionParsersByPlayer,
	const IList* lateTicks
) {
	RocketSim::Math::ScopedRandEngine arenaRandom(arenaRandEngines[arenaIdx]);

	DecisionTiming timing{config.tickSkip, config.actionDelay};

	if constexpr (USE_PLAYER_PARSERS) {
		if (!episodeTimings.empty())
			timing = episodeTimings[arenaIdx];
	}

	Arena* arena = arenas[arenaIdx];
	auto& gs = state.gameStates[arenaIdx];
	int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];

	if (timing.actionDelay == 0) {
		BeginArenaStep(*arena, gs, state.prevGameStates[arenaIdx]);
	}

	const int actionTicks = timing.tickSkip - timing.actionDelay;
	ArenaScratch& scratch = _arenaScratch[arenaIdx];
	std::vector<Action>& actions = scratch.actions;
	auto& actionMacros = scratch.actionMacros;
	actions.resize(gs.players.size());
	actionMacros.resize(gs.players.size());
	bool hasMacroAction = false;

	for (int i = 0; i < gs.players.size(); i++) {
		auto& player = gs.players[i];
		auto& macros = actionMacros[i];

		// The buffer is reused, and custom parsers may append without clearing it first.
		macros.clear();
		const int globalPlayerIdx = playerStartIdx + i;
		const int actionIndex = actionIndices[globalPlayerIdx];
		ActionParser* parser = actionParsers[arenaIdx];

		if constexpr (USE_PLAYER_PARSERS) {
			parser = (*actionParsersByPlayer)[globalPlayerIdx];
			RG_ASSERT(parser != nullptr);
		}

		if (timing.actionDelay != 0 && parser->IsMacroAction(actionIndex, player, gs)) {
			RG_ERR_CLOSE(
				"Action macros require actionDelay == 0 "
				<< "(tickSkip=" << timing.tickSkip << ", actionDelay=" << timing.actionDelay << ")"
			);
		}

		parser->ParseActionMacros(actionIndex, player, gs, actionTicks, macros);

		if (macros.empty())
			macros.push_back({parser->ParseAction(actionIndex, player, gs), actionTicks});

		int macroTicks = 0;

		for (const ActionMacro& macro : macros) {
			RG_ASSERT(macro.ticks >= 0);
			macroTicks += macro.ticks;
		}

		RG_ASSERT(macroTicks == actionTicks);

		// A player whose action lands after the delay, such as an opponent with a longer native delay,
		// keeps its previous action until then.
		const int applyTick = lateTicks ? (*lateTicks)[globalPlayerIdx] : -1;
		const int heldTicks = applyTick - timing.actionDelay;

		if (heldTicks > 0) {
			RG_ASSERT(applyTick < timing.tickSkip && !policyActions.empty());
			if (macros.size() != 1)
				RG_ERR_CLOSE("Actions applied after the learner's delay cannot be macros");

			macros.front().ticks -= heldTicks;
			macros.insert(macros.begin(), {policyActions[arenaIdx][i], heldTicks});
		}

		actions[i] = macros.back().action;
		if (macros.size() != 1 || macros.front().ticks != actionTicks)
			hasMacroAction = true;
		if (!policyActions.empty())
			policyActions[arenaIdx][i] = actions[i];
	}

	const std::span<ActionParser* const> arenaParsers = actionParsersByPlayer
		? std::span<ActionParser* const>(*actionParsersByPlayer).subspan(playerStartIdx, gs.players.size())
		: std::span<ActionParser* const>{};
	StepActionWindow(
		*arena,
		gs,
		userInfos[arenaIdx],
		timing,
		actionMacros,
		hasMacroAction,
		arenaParsers,
		scratch.macroWindow,
		scratch.appliedActions,
		actions
	);

	FinishArenaStep(*arena, eventTrackers[arenaIdx], gs, actions, state.prevGameStates[arenaIdx]);

	// Rewards and adaptive weights would carry the bad values forward, so stop before either sees them
	if (!IsFiniteState(gs)) {
		EndNonFiniteEpisode(arenaIdx);
		return;
	}

	// Update terminal
	uint8_t terminalType = TerminalType::NOT_TERMINAL;

	for (auto cond : terminalConditions[arenaIdx]) {
		if (cond->IsTerminal(gs)) {
			bool isTrunc = cond->IsTruncation();
			uint8_t curTerminalType = isTrunc ? TerminalType::TRUNCATED : TerminalType::NORMAL;

			if (terminalType == TerminalType::NOT_TERMINAL) {
				terminalType = curTerminalType;
			} else {
				// We already know this state is terminal
				// However, if we only know it is a truncated terminal, we should let normal terminals take priority
				// (Normal terminals are better information than truncations)
				if (curTerminalType == TerminalType::NORMAL)
					terminalType = curTerminalType;
			}

			// NOTE: We can't break since terminal conditions are guaranteed to be called once per step
		}
	}

	// The setter's episode cap is only a truncation, so a terminal the conditions already reported takes priority
	if (terminalType == TerminalType::NOT_TERMINAL && stateSetters[arenaIdx]->EpisodeCapElapsed(gs))
		terminalType = TerminalType::TRUNCATED;

	state.terminals[arenaIdx] = terminalType;

	// Pre-step rewards
	const std::chrono::steady_clock::time_point rewardStart = std::chrono::steady_clock::now();
	for (auto& weighted : rewards[arenaIdx])
		weighted.reward->PreStep(gs);

	// Update rewards
	{
		RewardScratch& scratch = _rewardScratch[arenaIdx];
		FList& allRewards = scratch.totals;
		allRewards.assign(gs.players.size(), 0.f);
		if (_rewardObserver)
			_rewardObserver->ClearPlayers(playerStartIdx, (int)gs.players.size());

		// Adaptive-weight collection samples only episodes whose setter gives a representative signal:
		// kickoffs (a real game start) and random states (noise that doesn't consistently bias the mean).
		// Bespoke scenario drills are excluded so they don't skew the target.
		const bool collectFromEpisode = IsNormalGameplayEpisode(stateSetters[arenaIdx]->setterType);

		for (int rewardIdx = 0; rewardIdx < rewards[arenaIdx].size(); rewardIdx++) {
			auto& weightedReward = rewards[arenaIdx][rewardIdx];
			FList& output = scratch.output;
			weightedReward.reward->GetAllRewardsInto(gs, terminalType, output);
			RG_ASSERT(output.size() == gs.players.size());

			// A nonfinite reward would poison the returns, their statistics and then the weights, so it stops the run and names the reward.
			for (int i = 0; i < gs.players.size(); i++) {
				if (!IsFiniteFloat(output[i]))
					RG_ERR_CLOSE(
						"Reward " << weightedReward.reward->GetName() << " returned " << output[i] << " for player " << i << " in arena "
								  << arenaIdx
					);

				allRewards[i] += output[i] * weightedReward.weight;
			}

			if (_rewardObserver)
				_rewardObserver->ObserveReward(playerStartIdx, weightedReward, output);

			if (rewardHeadLayout) {
				const int headIdx = rewardHeadLayout->GetHeadIndex(arenaIdx, rewardIdx);
				for (int i = 0; i < gs.players.size(); i++)
					state.headRewards.At(playerStartIdx + i, headIdx) = output[i];
			}

			// Zero-sum rewards redistribute value between players.
			// Both the adaptive-weight tracker and the reward-save path below want the pre-redistribution value.
			ZeroSumReward* zeroSum = dynamic_cast<ZeroSumReward*>(weightedReward.reward);

			// Track absolute per-player usage for the adaptive weight controller.
			// Uses the pre-zero-sum-wrapper value so redistribution doesn't skew the signal.
			if (collectFromEpisode && adaptiveWeightController.IsCollecting(arenaIdx, rewardIdx)) {
				for (int i = 0; i < gs.players.size(); i++) {
					// An opponent's play says nothing about how often the policy earns the reward.
					if (!state.IsTrained(playerStartIdx + i))
						continue;

					const float rawReward = zeroSum ? zeroSum->_lastRewards[i] : output[i];
					adaptiveWeightController.Accumulate(arenaIdx, rewardIdx, i, std::fabs(rawReward));
				}
			}

			// Save the reward
			if (config.saveRewards) {
				const int playerSampleIndex = ChooseRewardSamplePlayer(arenaIdx);
				float rewardToSave = output[playerSampleIndex];

				// Save training rewards (post-wrapper) for arena 0 only — used by the debug collector
				if (arenaIdx == 0) {
					if (state.lastTrainingRewards.empty())
						state.lastTrainingRewards.resize(rewards[arenaIdx].size());
					state.lastTrainingRewards[rewardIdx] = rewardToSave;
				}

				// If zero-sum, use the inner (pre-wrapper) reward for earned display
				if (zeroSum)
					rewardToSave = zeroSum->_lastRewards[playerSampleIndex];

				// If needed, initialize last rewards
				if (state.lastRewards[arenaIdx].empty())
					state.lastRewards[arenaIdx].resize(rewards[arenaIdx].size());

				state.lastRewards[arenaIdx][rewardIdx] = rewardToSave;
			}
		}

		for (int i = 0; i < gs.players.size(); i++) {
			if (!IsFiniteFloat(allRewards[i]))
				RG_ERR_CLOSE(
					"The weighted reward sum is " << allRewards[i] << " for player " << i << " in arena " << arenaIdx
												  << "; check the reward weights"
				);

			state.rewards[playerStartIdx + i] = allRewards[i];
		}
	}

	_rewardTimes[arenaIdx] += std::chrono::duration<double>(std::chrono::steady_clock::now() - rewardStart).count();

	BuildArenaObs(arenaIdx);
}

int RLGC::EnvSet::ChooseRewardSamplePlayer(int arenaIdx) const {
	const std::vector<Player>& players = state.gameStates[arenaIdx].players;
	const int firstPlayer = state.arenaPlayerStartIdx[arenaIdx];
	const int playerCount = (int)players.size();

	if (config.rewardSamplePlayerOverride >= 0 && config.rewardSamplePlayerOverride < playerCount)
		return config.rewardSamplePlayerOverride;

	int trainedCount = 0;
	int lowestIdPlayer = -1;

	for (int i = 0; i < playerCount; i++) {
		if (!state.IsTrained(firstPlayer + i))
			continue;

		trainedCount++;
		if (lowestIdPlayer < 0 || players[i].carId < players[lowestIdPlayer].carId)
			lowestIdPlayer = i;
	}

	RG_ASSERT(trainedCount > 0);
	if (!config.shuffleRewardSampling)
		return lowestIdPlayer;

	int skipped = Math::RandInt(0, trainedCount);

	for (int i = 0; i < playerCount; i++)
		if (state.IsTrained(firstPlayer + i) && skipped-- == 0)
			return i;

	return lowestIdPlayer;
}

void RLGC::EnvSet::SetRewardHeadLayout(RewardHeadLayout layout) {
	RG_ASSERT(layout.Matches(rewards));

	// Absent heads are never written by the step loop, so they rely on this zero fill.
	state.headRewards = DimList2<float>(state.numPlayers, layout.GetNumHeads());
	rewardHeadLayout = std::move(layout);
}

void RLGC::EnvSet::ResetArena(int index) {
	RocketSim::Math::ScopedRandEngine arenaRandom(arenaRandEngines[index]);
	stateSetters[index]->ResetArena(arenas[index]);
	CheckFocusDeclaration(*stateSetters[index], *arenas[index]);

	// State setters replace CarState, but live controls are stored separately on Car.
	// Clear them before the next action-delay window so the prior episode cannot jump,
	// boost, or steer a newly reassigned player at its reset spawn.
	// A restored snapshot brings back the controls its cars held, which belong to the same episode.
	const ArenaSnapshot* snapshot = stateSetters[index]->RestoredSnapshot();
	if (!snapshot)
		for (RocketSim::Car* car : arenas[index]->_cars)
			car->controls = {};

	GameState newState = GameState(arenas[index]);
	newState.userInfo = userInfos[index];
	if (!policyActions.empty())
		policyActions[index].assign(newState.players.size(), Action{});

	if (snapshot)
		snapshot->RestoreStepState(*arenas[index], newState, policyActions.empty() ? nullptr : &policyActions[index]);
	state.gameStates[index] = newState;

	// The new episode can start on the tick the last one ended on, so values cached by tick would still look current.
	if (_userInfoResets[index])
		_userInfoResets[index]();

	// Update event tracker
	if (eventTrackers[index])
		eventTrackers[index]->ResetPersistentInfo();

	// Reset all the other stuff
	actionParsers[index]->ResetRuntimeActionOverride();
	obsBuilders[index]->Reset(newState);
	for (auto& cond : terminalConditions[index])
		cond->Reset(newState);
	for (auto& weightedReward : rewards[index])
		weightedReward.reward->Reset(newState);

	BuildArenaObs(index);

	// Remove previous state
	state.prevGameStates[index].MakeEmpty();
}

void RLGC::EnvSet::CheckFocusDeclaration(const StateSetter& setter, Arena& arena) {
	const bool namesFocusCar = setter.trainingFocusCarId >= 0;
	const StateSetter& resetSetter = setter.LastResetSetter();
	if (resetSetter.UsesFocusCar() != namesFocusCar) {
		RG_ERR_CLOSE("State setter " << StableTypeName(typeid(resetSetter))
			<< (namesFocusCar ? " named a focus car without declaring UsesFocusCar()" : " declares UsesFocusCar() but named no focus car"));
	}

	if (!namesFocusCar)
		return;

	for (const RocketSim::Car* car : arena.GetCars()) {
		if ((int)car->id == setter.trainingFocusCarId)
			return;
	}

	RG_ERR_CLOSE("State setter " << StableTypeName(typeid(resetSetter)) << " named focus car " << setter.trainingFocusCarId << ", which isn't in the arena");
}

void RLGC::EnvSet::BuildArenaObs(int arenaIdx) {
	RocketSim::Math::ScopedRandEngine arenaRandom(arenaRandEngines[arenaIdx]);
	const GameState& gs = state.gameStates[arenaIdx];
	const int playerStartIdx = state.arenaPlayerStartIdx[arenaIdx];

	FList& obsScratch = _arenaScratch[arenaIdx].obs;
	obsScratch.clear();
	for (int i = 0; i < gs.players.size(); i++) {
		obsBuilders[arenaIdx]->BuildObsInto(gs.players[i], gs, obsScratch);
		// The obs table has one fixed width, measured on the first arena, so a builder whose size follows the
		// player count (such as AdvancedObs) fails here as soon as arenas with different team sizes are mixed.
		if ((int)obsScratch.size() != obsSize) {
			RG_ERR_CLOSE(
				"EnvSet::BuildArenaObs(): the obs builder produced " << obsScratch.size() << " values for a "
				<< gs.players.size() << "-player arena but " << obsSize << " for the first arena. "
				"Its size must not depend on the player count; use a padded builder such as DefaultObsPadded "
				"when a stage mixes team sizes"
			);
		}
		state.obs.Set(playerStartIdx + i, obsScratch);
	}

	for (int i = 0; i < gs.players.size(); i++)
		state.actionMasks.Set(playerStartIdx + i, actionParsers[arenaIdx]->LegalActions(gs.players[i], gs));
}

void RLGC::EnvSet::Reset() {
	std::vector<int> endedArenas;
	for (int i = 0; i < arenas.size(); i++)
		if (state.terminals[i])
			endedArenas.push_back(i);

	RunJobsAndRethrow([&](int i) { ResetArena(endedArenas[i]); }, (int)endedArenas.size());
	std::fill(state.terminals.begin(), state.terminals.end(), 0);
}
