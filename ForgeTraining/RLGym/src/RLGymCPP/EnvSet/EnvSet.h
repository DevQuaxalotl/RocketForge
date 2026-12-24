
#pragma once
#include "../Gamestates/GameState.h"
#include "../BasicTypes/Action.h"
#include "../TerminalConditions/TerminalCondition.h"
#include "../Rewards/Reward.h"
#include "../ObsBuilders/ObsBuilder.h"
#include "../ActionParsers/ActionParser.h"
#include "../StateSetters/StateSetter.h"
#include "../ThreadPool.h"
#include "AdaptiveRewardWeightController.h"
#include "RewardHeadLayout.h"
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <RLGymCPP/Rewards/Reward.h>

namespace RLGC {

	struct EnvCreateResult {
		Arena* arena;
		std::vector<WeightedReward> rewards;
		std::vector<TerminalCondition*> terminalConditions;
		ObsBuilder* obsBuilder;
		ActionParser* actionParser;
		StateSetter* stateSetter;

		void* userInfo; // Optional userinfo pointer if you want to track some data per-env

		/** Optional; called on every reset of the arena, before anything reads the new episode's state. */
		std::function<void()> resetUserInfo;

		/** Optional; frees userInfo early, for an arena that is discarded before whatever created it. Call it at most once. */
		std::function<void()> releaseUserInfo;
	};

	struct EnvCreateConfig {
		int numArenas = 1;
		RocketSim::GameMode mode = RocketSim::GameMode::SOCCAR;
		int teamSizeOverride = 0;
		int maxTeamSize = 0;
		RocketSim::EngineId engine = RocketSim::EngineId::V2;

		/** Gives focus-car scenarios their own arenas; set only for the learner's training envs. */
		bool splitFocusArenas = false;

		EnvCreateConfig() {}
		EnvCreateConfig(const int numArenas, uint8_t gameMode) : numArenas(numArenas), mode(RocketSim::GameMode(gameMode)) { }
	};

	typedef std::function<EnvCreateResult(const int index, const EnvCreateConfig& config)> EnvCreateFn;

	struct EnvSetConfig {
		EnvCreateFn envCreateFn;
		EnvCreateConfig envCreateCfg;
		int numArenas;
		int tickSkip;
		int actionDelay;
		bool saveRewards;
		bool shuffleRewardSampling = true;
		int rewardSamplePlayerOverride = -1; // When >= 0, use this player index for reward sampling instead of random/lowest

		/**
		 * Seeds each arena's random engine, which state setters, obs builders, rewards and kickoffs draw from.
		 * The same seed gives the same env randomness whatever the thread count. -1 picks a random seed.
		 */
		int64_t randomSeed = -1;
	};

	struct EnvState {
		int numPlayers;
		std::vector<GameState> gameStates;
		std::vector<GameState> prevGameStates;
		DimList2<float> obs;
		DimList2<uint8_t> actionMasks;
		std::vector<float> rewards;

		/** [players × value heads] unweighted, post-zero-sum reward per head. Empty until a reward head layout is set. */
		DimList2<float> headRewards;

		std::vector<std::vector<float>> lastRewards;  // Pre-wrapper (earned) rewards, one entry per arena
		std::vector<float> lastTrainingRewards;       // Post-wrapper (training) rewards, debug only (arena 0)
		std::vector<uint8_t> terminals;

		std::vector<int> arenaPlayerStartIdx = {};

		/** 1 for each player whose steps the learner trains on in its arena's current episode; empty when every player's are. */
		std::vector<uint8_t> trainedPlayers;

		/** False for a frozen opponent's cars and a focus arena's other cars. */
		bool IsTrained(int player) const { return trainedPlayers.empty() || trainedPlayers[player] != 0; }

		void Resize(std::vector<Arena*>& arenas) {
			numPlayers = 0;
			for (int i = 0; i < arenas.size(); i++) {
				arenaPlayerStartIdx.push_back(numPlayers);
				numPlayers += arenas[i]->_cars.size();
			}

			gameStates.resize(arenas.size());
			prevGameStates.resize(arenas.size());
			rewards.resize(numPlayers);
			lastRewards.resize(arenas.size());
			terminals.resize(arenas.size());
		}
	};

	/**
	 * Sees each weighted reward's per-player output while an arena's rewards are computed.
	 * Calls come from that arena's step thread, so an observer writes only the arena's own players.
	 */
	class RewardObserver {
	public:
		virtual ~RewardObserver() = default;

		/** The arena's players start a step's rewards, or end an episode without any. */
		virtual void ClearPlayers(int firstPlayer, int playerCount) = 0;

		/** output holds the reward's unweighted value for each of the arena's players, after any zero-sum wrapper. */
		virtual void ObserveReward(int firstPlayer, const WeightedReward& reward, const FList& output) = 0;
	};

	struct EnvSet {
		/** Per-arena cursors reused while advancing a segmented action window. */
		struct MacroWindow {
			IList indices;
			IList ticksLeft;

			/**
			 * Steps the arena one tick at a time, moving each player to its next macro when the current one runs out.
			 * A non-null controlState gets each parser's runtime override applied and is kept current between ticks.
			 */
			void Step(
				Arena& arena,
				int ticks,
				const std::vector<std::vector<ActionMacro>>& macrosByPlayer,
				std::span<ActionParser* const> parsers,
				GameState* controlState,
				std::vector<Action>& actions
			);
		};

		/** The state must retain its address while the arena can deliver player events. */
		static void BindArenaEvents(Arena& arena, GameState& state, GameEventTracker* tracker);

		/** Copies current into previous and clears per-step state, before the arena advances. */
		static void BeginArenaStep(Arena& arena, GameState& current, GameState& previous);

		/** Updates the event tracker, then rebuilds current from the arena. */
		static void FinishArenaStep(
			Arena& arena,
			GameEventTracker* tracker,
			GameState& current,
			const std::vector<Action>& actions,
			GameState& previous
		);

		/**
		 * Sets each car's controls to actionAt(player, tick), passed through the runtime override of parserOf(player) when that isn't null,
		 * and hands each player's controls to store(player, controls).
		 */
		template <class ActionAt, class ParserOf, class Store>
		static void SetOverriddenControls(
			Arena& arena,
			const GameState& state,
			int tick,
			ActionAt&& actionAt,
			ParserOf&& parserOf,
			Store&& store
		) {
			auto car = arena._cars.begin();

			for (int i = 0; i < (int)state.players.size(); i++, car++) {
				Action controls = actionAt(i, tick);
				if (ActionParser* parser = parserOf(i))
					controls = parser->OverrideRuntimeAction(controls, state.players[i], state, 1);

				(*car)->controls = (CarControls)controls;
				store(i, controls);
			}
		}

		/**
		 * Gets each car's controls ready for the ticks before a decision's action applies.
		 * The last tick's controls can still hold a runtime override that has ended, so its player gets policyActionOf(player) back.
		 * Returns whether an override of a parserOf(player) that isn't null needs those ticks stepped one at a time.
		 */
		template <class PolicyActionOf, class ParserOf>
		static bool ReadyDelayControls(Arena& arena, const GameState& state, PolicyActionOf&& policyActionOf, ParserOf&& parserOf) {
			bool needsPerTickStep = false;
			auto car = arena._cars.begin();

			for (int i = 0; i < (int)state.players.size(); i++, car++) {
				ActionParser* parser = parserOf(i);
				if (!parser)
					continue;

				if (parser->RequiresPerTickActionOverride(state.players[i], state))
					needsPerTickStep = true;
				else
					(*car)->controls = (CarControls)policyActionOf(i);
			}

			return needsPerTickStep;
		}

		/**
		 * Steps arena one tick at a time for tickCount ticks, setting controls as SetOverriddenControls does,
		 * against a state that follows the arena from start; applied receives the last tick's controls.
		 */
		template <class ActionAt, class ParserOf>
		static void StepOverriddenTicks(
			Arena& arena,
			const GameState& start,
			void* userInfo,
			int tickCount,
			ActionAt&& actionAt,
			ParserOf&& parserOf,
			std::vector<Action>& applied
		) {
			GameState controlState = start;
			GameState previousControlState;
			applied.resize(start.players.size());
			auto store = [&](int player, const Action& controls) { applied[player] = controls; };

			for (int tick = 0; tick < tickCount; tick++) {
				SetOverriddenControls(arena, controlState, tick, actionAt, parserOf, store);
				arena.Step(1);

				if (tick + 1 < tickCount) {
					previousControlState = controlState;
					controlState.ResetBeforeStep();
					controlState.UpdateFromArena(&arena, applied, &previousControlState);
					controlState.userInfo = userInfo;
				}
			}
		}

		std::vector<Arena*> arenas;
		std::vector<GameEventTracker*> eventTrackers;

		std::vector<void*> userInfos;

		EnvSetConfig config;

		struct DecisionTiming {
			int tickSkip, actionDelay;
		};

		/**
		 * Steps arena through the ticks of a decision that follow its action delay.
		 * actions holds each player's action; hasMacroAction says whether macros moves any player through more than one.
		 * A parser with a runtime override sees the world as it is after the delay, and actions then receives the last tick's controls.
		 * parsers holds one parser per player, or none when no player has an override. delayActions is scratch storage.
		 */
		static void StepActionWindow(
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
		);

		/** Optional controller timing for whole-arena self-play, used by the per-player parser step path. */
		std::vector<DecisionTiming> episodeTimings;

		int obsSize = 0;
		int numActions = 0;

		std::vector<std::vector<WeightedReward>> rewards;
		std::vector<std::vector<TerminalCondition*>> terminalConditions;
		std::vector<ObsBuilder*> obsBuilders;
		std::vector<ActionParser*> actionParsers;
		std::vector<StateSetter*> stateSetters;

		/** One per arena, seeded from config.randomSeed; per-arena work draws from it through RocketSim::Math::ScopedRandEngine. */
		std::vector<std::default_random_engine> arenaRandEngines;
		std::vector<std::vector<Action>> policyActions;

		EnvState state = {};

		AdaptiveRewardWeightController adaptiveWeightController;

		/** Set only when per-head rewards are wanted; see SetRewardHeadLayout(). */
		std::optional<RewardHeadLayout> rewardHeadLayout = std::nullopt;

		EnvSet(const EnvSetConfig& config);

		RG_NO_COPY(EnvSet);

		~EnvSet() {
			for (Arena* arena : arenas)
				delete arena;

			for (auto& eventTracker : eventTrackers)
				delete eventTracker;
		}

		////////////////////

		struct StepInputs {
			/** Player-indexed actions for the end of the delay window. */
			const IList& actions;

			/** Null selects each arena's default parser for every player. */
			const std::vector<ActionParser*>* parsers;

			/** Optional player-indexed actions applied at the matching tick in applyTicks. */
			const IList& earlyActions;

			/**
			 * Empty applies every action at the end of the delay. Otherwise each player's entry is the tick its action applies at:
			 * -1 for the end of the delay, an earlier tick for its entry in earlyActions,
			 * or a later tick for its entry in actions, the player holding its previous action until then.
			 */
			const IList& applyTicks;
		};

		/**
		 * Starts the jobs that step arenas [firstArena, endArena) without waiting for them.
		 * Jobs borrow inputs until FinishStepGroups. Each arena belongs to exactly one group.
		 */
		void StepGroup(int firstArena, int endArena, const StepInputs& inputs);

		/** A group of arenas whose step started before its new actions were chosen. */
		struct PendingStep;

		/**
		 * Starts stepping arenas [firstArena, endArena) before their actions are ready.
		 * Workers call observe on each arena, then run its delay ticks with the previous controls.
		 * The rest of each arena's step waits for ReleaseActions, and whichever worker applies its actions then calls finish on it.
		 * Without delay ticks, nothing runs before ReleaseActions, and observe runs just before the arena's actions.
		 * Null parsers selects each arena's default parser; otherwise applyTicks and earlyActions schedule actions
		 * as StepInputs does, and are read once actions are released.
		 * An arena for which waitsForActions returns true has an action due inside its delay,
		 * so its delay ticks also wait for ReleaseActions.
		 * waitsForActions is called here, on the caller's thread.
		 * Jobs borrow actions, parsers, applyTicks, earlyActions and the callbacks until FinishStepGroups.
		 * Each arena belongs to exactly one group.
		 */
		std::shared_ptr<PendingStep> StartPendingStep(
			int firstArena,
			int endArena,
			const IList& actions,
			std::function<void(int)> observe,
			std::function<void(int)> finish = {},
			const std::vector<ActionParser*>* parsers = nullptr,
			const IList* applyTicks = nullptr,
			const IList* earlyActions = nullptr,
			const std::function<bool(int)>& waitsForActions = {}
		);

		/** Lets the pending step apply actions, which must hold its arenas' players' actions from now on. */
		void ReleaseActions(const std::shared_ptr<PendingStep>& step);

		/** Stops the pending step before its actions are applied, for a failure before ReleaseActions. Then call FinishStepGroups. */
		static void CancelActions(PendingStep& step);

		/**
		 * Waits until every arena of a released step has finished, then rethrows the first exception any job raised.
		 * Other groups' jobs may still run; FinishStepGroups waits for them.
		 */
		void WaitPendingStep(const PendingStep& step);

		/**
		 * Whether the ball's and every player's motion and boost are finite.
		 * A step into a state that isn't ends the episode without evaluating rewards.
		 */
		static bool IsFiniteState(const GameState& state);

		/** Waits for every started group, then rethrows the first exception a job raised. */
		void FinishStepGroups() { Sync(); }

		/**
		 * The half steps below run every arena.
		 * Without async they return once all arenas are done, rethrowing the first exception one raised.
		 * With async, Sync waits for them and rethrows it.
		 */
		void StepFirstHalf(bool async);
		void StepFirstHalf(
			bool async,
			const std::vector<ActionParser*>& actionParsersByPlayer);
		/**
		 * Applies selected per-player actions at exact ticks inside the action-delay
		 * window. A negative apply tick leaves that player's current action unchanged.
		 */
		void StepFirstHalf(
			bool async,
			const std::vector<ActionParser*>& actionParsersByPlayer,
			const IList& scheduledActionIndices,
			const IList& scheduledActionApplyTicks);
		void StepSecondHalf(const IList& actionIndices, bool async);
		/**
		 * Steps with a parser selected per global player index.
		 * This supports frozen opponents whose action table differs from the learner.
		 */
		void StepSecondHalf(
			const IList& actionIndices,
			const std::vector<ActionParser*>& actionParsersByPlayer,
			bool async);

		/** Waits for every started step job, then rethrows the first exception one raised. */
		void Sync();

		void ResetArena(int index);

		/** Fails unless the setter's last reset named a car in the arena exactly when the setter declares a focus car. */
		static void CheckFocusDeclaration(const StateSetter& setter, Arena& arena);

		/** Resets every arena whose episode ended, then rethrows the first exception a reset raised. */
		void Reset();

		/** observer sees every arena's rewards from the next step on; null stops it. The EnvSet doesn't own it. */
		void SetRewardObserver(RewardObserver* observer) { _rewardObserver = observer; }

		/** Starts writing state.headRewards each step. The layout must have been built from this EnvSet's rewards. */
		void SetRewardHeadLayout(RewardHeadLayout layout);

		/** Rebuilds state.obs and state.actionMasks rows for every player in the arena from its current game state. */
		void BuildArenaObs(int arenaIdx);

		/** Returns the CPU seconds spent in reward PreStep/GetAllRewards across all arenas since the last call, and clears it. */
		double TakeRewardTime();

	private:
		/**
		 * Ends the arena's episode as a normal terminal with zero reward.
		 * The step's observation rows are zeroed; the next Reset() replaces them.
		 */
		void EndNonFiniteEpisode(int arenaIdx);

		/**
		 * The arena's player whose rewards the step saves: rewardSamplePlayerOverride when it names one,
		 * otherwise a random trained player, or with shuffleRewardSampling off the trained player with the lowest car id.
		 */
		int ChooseRewardSamplePlayer(int arenaIdx) const;

		/** One per arena; each is written only by the job stepping that arena. */
		std::vector<double> _rewardTimes;

		RewardObserver* _rewardObserver = nullptr;

		/** Per-arena storage reused by its stepping job; totals are cleared before every step. */
		struct RewardScratch {
			FList totals;
			FList output;
		};
		std::vector<RewardScratch> _rewardScratch;

		/**
		 * One entry per arena, accessed only by that arena's current job.
		 * Capacity survives steps and resets; contents are replaced before use.
		 * Observation and action storage stay separate because stepping rebuilds observations.
		 */
		struct ArenaScratch {
			FList obs;
			std::vector<Action> actions;
			std::vector<Action> appliedActions;
			std::vector<std::vector<ActionMacro>> actionMacros;
			MacroWindow macroWindow;
		};
		std::vector<ArenaScratch> _arenaScratch;

		/** One per arena, each EnvCreateResult::resetUserInfo; empty where the environment gave none. */
		std::vector<std::function<void()>> _userInfoResets;

		/** The first exception a step job raised; Sync rethrows and clears it. */
		std::exception_ptr _stepError;
		std::mutex _stepErrorMutex;

		/** Runs job on every arena, keeping the first exception for Sync, which a call without async makes itself. */
		void StartArenaJobs(std::function<void(int)> job, bool async);

		void EnsureRuntimeActionStorage();
		void StepDelay(int arenaIdx, const std::vector<ActionParser*>* parsers, const IList* actions, const IList* ticks);
		/** lateTicks, when given, holds each player whose entry falls after the delay on its previous action until that tick. */
		template <bool USE_PLAYER_PARSERS>
		void StepActions(int arenaIdx, const IList& actions, const std::vector<ActionParser*>* parsers, const IList* lateTicks = nullptr);

		/** Applies a pending step's actions to the arena at offset, unless a worker or the release already did. */
		void ApplyReleasedActions(PendingStep& step, int offset);

		static void FinishPendingArena(PendingStep& step);

		/** Keeps the exception being handled for the caller, unless a job already failed. */
		void RecordStepError();
		template<bool USE_PLAYER_PARSERS>
		void StepSecondHalfImpl(
			const IList& actionIndices,
			const std::vector<ActionParser*>* actionParsersByPlayer,
			bool async);
	};
}
