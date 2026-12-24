#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/EnvSet/RewardHeadLayout.h>
#include <RLGymCPP/Rewards/ZeroSumReward.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <RLGymCPP/StateSetters/CombinedState.h>
#include <RLGymCPP/StateSetters/StateSetter.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>
#include <RocketForgeLearner/AddOns/Reachability/ReachGate.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <thread>

namespace {
	struct TinyObsBuilder : RLGC::ObsBuilder {
		RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override {
			return { player.team == RocketSim::Team::BLUE ? 0.f : 1.f };
		}
	};

	struct TinyActionParser : RLGC::ActionParser {
		RLGC::Action ParseAction(int actionIdx, const RLGC::Player& player, const RLGC::GameState& state) override {
			return {};
		}

		int GetActionAmount() override {
			return 1;
		}
	};

	struct ForwardActionParser : RLGC::ActionParser {
		RLGC::Action ParseAction(int actionIdx, const RLGC::Player&, const RLGC::GameState&) override {
			return { 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
		}

		int GetActionAmount() override {
			return 1;
		}
	};

	struct ResetProbeActionParser : TinyActionParser {
		int resetCount = 0;
		bool retainedEpisodeState = true;

		void ResetRuntimeActionOverride() override {
			resetCount++;
			retainedEpisodeState = false;
		}
	};

	struct ScheduledActionProbeParser : RLGC::ActionParser {
		std::vector<uint64_t> parsedAtTicks;

		RLGC::Action ParseAction(int, const RLGC::Player&, const RLGC::GameState& state) override {
			parsedAtTicks.push_back(state.lastArena->tickCount);
			return { 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
		}

		int GetActionAmount() override {
			return 1;
		}
	};

	struct RuntimeOverrideProbeParser : RLGC::ActionParser {
		mutable int capabilityChecks = 0;
		int requirementChecks = 0;
		bool active = true;
		int overrides = 0;

		RLGC::Action ParseAction(int, const RLGC::Player&, const RLGC::GameState&) override {
			return {};
		}

		bool HasRuntimeActionOverride() const override {
			capabilityChecks++;
			return true;
		}

		bool RequiresPerTickActionOverride(const RLGC::Player&, const RLGC::GameState&) override {
			requirementChecks++;
			return active;
		}

		RLGC::Action OverrideRuntimeAction(
			const RLGC::Action&,
			const RLGC::Player&,
			const RLGC::GameState&,
			int) override {
			overrides++;
			return { 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
		}

		int GetActionAmount() override {
			return 1;
		}
	};

	struct MacroActionParser : RLGC::ActionParser {
		RLGC::Action firstAction = { 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
		RLGC::Action secondAction = { -1.f, 1.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f };

		RLGC::Action ParseAction(int actionIdx, const RLGC::Player& player, const RLGC::GameState& state) override {
			return firstAction;
		}

		void ParseActionMacros(int actionIdx, const RLGC::Player& player, const RLGC::GameState& state, int tickCount, std::vector<RLGC::ActionMacro>& out) override {
			out.clear();
			out.push_back({ firstAction, 4 });
			out.push_back({ secondAction, tickCount - 4 });
		}

		int GetActionAmount() override {
			return 1;
		}
	};

	struct NoOpStateSetter : RLGC::StateSetter {
		void ResetArena(RocketSim::Arena* arena) override {}
	};

	struct CappedStateSetter : RLGC::StateSetter {
		explicit CappedStateSetter(float capSeconds) {
			maxEpisodeSeconds = capSeconds;
		}

		void ResetArena(RocketSim::Arena* arena) override {}
	};

	struct AlwaysTerminalCondition : RLGC::TerminalCondition {
		bool IsTerminal(const RLGC::GameState& currentState) override {
			return true;
		}

		bool IsTruncation() override {
			return false;
		}
	};

	// Spins rather than sleeps so every call is guaranteed to take at least the given time.
	struct SlowReward : RLGC::Reward {
		std::chrono::microseconds callDuration;

		explicit SlowReward(std::chrono::microseconds callDuration) : callDuration(callDuration) {}

		float GetReward(const RLGC::Player&, const RLGC::GameState&, bool) override {
			const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now() + callDuration;
			while (std::chrono::steady_clock::now() < end) {}
			return 0.f;
		}
	};

	// Distinct per-player values so a misrouted player row or head column changes the sums.
	struct NamedPlayerReward : RLGC::Reward {
		std::string name;
		float baseValue;

		NamedPlayerReward(std::string name, float baseValue) : name(std::move(name)), baseValue(baseValue) {}

		float GetReward(const RLGC::Player& player, const RLGC::GameState&, bool) override {
			const float teamOffset = player.team == RocketSim::Team::BLUE ? 0.f : 1.f;
			return baseValue + teamOffset + 0.01f * (float)player.carId;
		}

		std::string GetName() override {
			return name;
		}
	};

	void* UserInfoForIndex(int index) {
		return reinterpret_cast<void*>(static_cast<intptr_t>(index + 1));
	}
}

TEST(EnvSet, ArenaJobsFinishTheBatchBeforeRethrowing) {
	std::atomic<int> completed = 0;
	EXPECT_THROW(
		RLGC::RunJobsAndRethrow(
			[&](int index) {
				if (index == 1)
					throw std::runtime_error("arena job failed");
				++completed;
			},
			48
		),
		std::runtime_error
	);
	EXPECT_EQ(completed.load(), 47);
}

TEST(EnvSet, ParallelArenaCreationKeepsCallbackMetadataAligned) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 4;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int index, const RLGC::EnvCreateConfig& createConfig) {
		std::this_thread::sleep_for(std::chrono::milliseconds((createConfig.numArenas - index) * 5));

		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.arena->AddCar(RocketSim::Team::ORANGE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();
		result.userInfo = UserInfoForIndex(index);
		return result;
	};

	RLGC::EnvSet envSet(config);

	for (int i = 0; i < config.numArenas; i++) {
		ASSERT_TRUE(envSet.arenas[i] != nullptr);
		ASSERT_TRUE(envSet.userInfos[i] == UserInfoForIndex(i));
		ASSERT_TRUE(envSet.state.gameStates[i].lastArena == envSet.arenas[i]);
		ASSERT_TRUE(envSet.state.gameStates[i].userInfo == UserInfoForIndex(i));
	}

	RocketSim::Car* bumper = nullptr;
	RocketSim::Car* victim = nullptr;
	for (RocketSim::Car* car : envSet.arenas[2]->_cars) {
		if (car->team == RocketSim::Team::BLUE)
			bumper = car;
		else
			victim = car;
	}
	ASSERT_TRUE(bumper != nullptr);
	ASSERT_TRUE(victim != nullptr);
	const auto& callback = envSet.arenas[2]->_bumpCallback;
	ASSERT_TRUE(callback.func);
	callback.func(envSet.arenas[2], bumper, victim, true, callback.userInfo);

	for (const RLGC::Player& player : envSet.state.gameStates[0].players) {
		ASSERT_FALSE(player.eventState.bump);
		ASSERT_FALSE(player.eventState.demo);
		ASSERT_FALSE(player.eventState.bumped);
		ASSERT_FALSE(player.eventState.demoed);
	}

	const RLGC::Player* bumperPlayer = nullptr;
	const RLGC::Player* victimPlayer = nullptr;
	for (const RLGC::Player& player : envSet.state.gameStates[2].players) {
		if (player.carId == bumper->id)
			bumperPlayer = &player;
		else if (player.carId == victim->id)
			victimPlayer = &player;
	}

	ASSERT_TRUE(bumperPlayer != nullptr);
	ASSERT_TRUE(victimPlayer != nullptr);
	ASSERT_TRUE(bumperPlayer->eventState.bump);
	ASSERT_TRUE(bumperPlayer->eventState.demo);
	ASSERT_TRUE(victimPlayer->eventState.bumped);
	ASSERT_TRUE(victimPlayer->eventState.demoed);
}

TEST(EnvSet, SavesRewardSamplesOnlyFromTrainedPlayers) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	constexpr int players = 4;

	for (const bool shuffle : {true, false}) {
		SCOPED_TRACE(shuffle ? "random player" : "lowest id");
		RLGC::EnvSetConfig config = {};
		config.numArenas = 1;
		config.tickSkip = 1;
		config.actionDelay = 0;
		config.saveRewards = true;
		config.shuffleRewardSampling = shuffle;
		config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
		config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
			RLGC::EnvCreateResult result = {};
			result.arena = RocketSim::Arena::Create(createConfig.mode);
			for (int car = 0; car < players; car++)
				result.arena->AddCar(car % 2 ? RocketSim::Team::ORANGE : RocketSim::Team::BLUE);

			result.obsBuilder = new TinyObsBuilder();
			result.actionParser = new TinyActionParser();
			result.stateSetter = new NoOpStateSetter();
			const float baseValue = 0;
			result.rewards = {{new NamedPlayerReward("Named", baseValue), 1.f}};
			return result;
		};

		RLGC::EnvSet envSet(config);
		const std::vector<RLGC::Player>& cars = envSet.state.gameStates[0].players;
		NamedPlayerReward expected("Expected", 0);

		for (int trained = 0; trained < players; trained++) {
			SCOPED_TRACE(testing::Message() << "trained player " << trained);
			envSet.state.trainedPlayers.assign(players, 0);
			envSet.state.trainedPlayers[trained] = 1;
			const int steps = 8;
			const bool async = false, isFinal = false;

			for (int step = 0; step < steps; step++) {
				envSet.StepSecondHalf(RLGC::IList(players, 0), async);
				ASSERT_EQ(envSet.state.lastRewards[0].size(), 1u);
				EXPECT_EQ(envSet.state.lastRewards[0][0], expected.GetReward(cars[trained], envSet.state.gameStates[0], isFinal));
			}
		}
	}
}

TEST(EnvSet, ResetArenaClearsLiveCarControlsBeforeActionDelay) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 3;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(
		config.numArenas,
		(uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	RocketSim::Car* car = *envSet.arenas[0]->_cars.begin();
	car->controls.throttle = 1.f;
	car->controls.steer = -1.f;
	car->controls.jump = true;
	car->controls.boost = true;
	car->controls.handbrake = true;

	envSet.ResetArena(0);

	ASSERT_EQ(car->controls.throttle, 0.f);
	ASSERT_EQ(car->controls.steer, 0.f);
	ASSERT_FALSE(car->controls.jump);
	ASSERT_FALSE(car->controls.boost);
	ASSERT_FALSE(car->controls.handbrake);
}

TEST(EnvSet, ResetArenaClearsActionParserEpisodeState) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 2;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new ResetProbeActionParser();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	auto* first = dynamic_cast<ResetProbeActionParser*>(envSet.actionParsers[0]);
	auto* second = dynamic_cast<ResetProbeActionParser*>(envSet.actionParsers[1]);
	ASSERT_NE(first, nullptr);
	ASSERT_NE(second, nullptr);
	EXPECT_EQ(first->resetCount, 1);
	EXPECT_EQ(second->resetCount, 1);
	EXPECT_FALSE(first->retainedEpisodeState);
	EXPECT_FALSE(second->retainedEpisodeState);

	first->retainedEpisodeState = true;
	second->retainedEpisodeState = true;
	envSet.ResetArena(0);

	EXPECT_EQ(first->resetCount, 2);
	EXPECT_FALSE(first->retainedEpisodeState);
	EXPECT_EQ(second->resetCount, 1);
	EXPECT_TRUE(second->retainedEpisodeState);

	first->retainedEpisodeState = true;
	envSet.state.terminals[0] = (uint8_t)RLGC::TerminalType::NORMAL;
	envSet.state.terminals[1] = (uint8_t)RLGC::TerminalType::TRUNCATED;
	envSet.Reset();

	EXPECT_EQ(first->resetCount, 3);
	EXPECT_EQ(second->resetCount, 2);
	EXPECT_FALSE(first->retainedEpisodeState);
	EXPECT_FALSE(second->retainedEpisodeState);
}

TEST(EnvSet, MacroActionParserAppliesControlsWithinTickSkip) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int index, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new MacroActionParser();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	envSet.StepSecondHalf(RLGC::IList{ 0 }, false);

	RocketSim::Car* car = *envSet.arenas[0]->_cars.begin();
	ASSERT_EQ(car->controls.throttle, -1.f);
	ASSERT_EQ(car->controls.steer, 1.f);
	ASSERT_EQ(car->controls.yaw, 1.f);
	ASSERT_TRUE(car->controls.handbrake);

	// prevAction reflects the LAST sub-action applied within the tick skip, matching RLBot
	// inference (which sets prevAction from the macro's back()). The next observation is taken
	// after the final macro segment ran, so "previous action" is secondAction, not firstAction.
	const RLGC::Action& prevAction = envSet.state.gameStates[0].players[0].prevAction;
	ASSERT_EQ(prevAction.throttle, -1.f);
	ASSERT_EQ(prevAction.steer, 1.f);
	ASSERT_EQ(prevAction.yaw, 1.f);
	ASSERT_EQ(prevAction.handbrake, 1.f);
	ASSERT_EQ(prevAction.jump, 0.f);
	ASSERT_EQ(envSet.arenas[0]->tickCount, (uint64_t)8);
}

TEST(EnvSet, PerPlayerActionParsersSupportHeterogeneousOpponents) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 7;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(
		config.numArenas,
		(uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.arena->AddCar(RocketSim::Team::ORANGE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	ForwardActionParser opponentParser;
	std::vector<RLGC::ActionParser*> parsers = {
		envSet.actionParsers[0],
		&opponentParser
	};

	envSet.StepFirstHalf(false);
	envSet.StepSecondHalf(RLGC::IList{ 0, 0 }, parsers, false);

	const auto& players = envSet.state.gameStates[0].players;
	ASSERT_EQ(players[0].prevAction.throttle, 0.f);
	ASSERT_EQ(players[1].prevAction.throttle, 1.f);
}

TEST(EnvSet, PerPlayerRuntimeOverrideCoversActionDelayAndActionWindow) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 7;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(
		config.numArenas,
		(uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.arena->AddCar(RocketSim::Team::ORANGE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	RuntimeOverrideProbeParser opponentParser;
	std::vector<RLGC::ActionParser*> parsers = {
		envSet.actionParsers[0],
		&opponentParser
	};

	envSet.StepFirstHalf(false, parsers);
	envSet.StepSecondHalf(RLGC::IList{ 0, 0 }, parsers, false);

	ASSERT_EQ(opponentParser.overrides, 8);
	ASSERT_EQ(envSet.arenas[0]->tickCount, (uint64_t)8);
	ASSERT_EQ(envSet.state.gameStates[0].players[1].prevAction.throttle, 1.f);

	RLGC::EnvSet grouped(config);
	RuntimeOverrideProbeParser groupedOpponent;
	const std::vector<RLGC::ActionParser*> groupedParsers = {grouped.actionParsers[0], &groupedOpponent};

	const RLGC::IList actions = {0, 0}, noSchedule;
	const RLGC::EnvSet::StepInputs inputs{actions, &groupedParsers, noSchedule, noSchedule};

	grouped.StepGroup(0, 1, inputs);
	grouped.FinishStepGroups();

	EXPECT_EQ(groupedOpponent.overrides, opponentParser.overrides);
	EXPECT_EQ(grouped.arenas[0]->tickCount, envSet.arenas[0]->tickCount);
	for (size_t i = 0; i < 2; ++i)
		EXPECT_EQ(grouped.state.gameStates[0].players[i].prevAction.throttle, envSet.state.gameStates[0].players[i].prevAction.throttle);

	opponentParser.active = false;
	const bool async = false;
	envSet.StepFirstHalf(async, parsers);
	EXPECT_EQ((*std::next(envSet.arenas[0]->_cars.begin()))->controls.throttle, 0.f);
	EXPECT_EQ(opponentParser.overrides, 8);
}

TEST(EnvSet, GroupFailureReachesCallerAfterOtherArenasFinish) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct RejectAction : TinyActionParser {
		RLGC::Action ParseAction(int action, const RLGC::Player&, const RLGC::GameState&) override {
			if (action)
				throw std::runtime_error("rejected action");
			return {};
		}
	};

	RLGC::EnvSetConfig config = {};
	config.numArenas = 2;
	config.tickSkip = 4;
	config.actionDelay = 0;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](int, const RLGC::EnvCreateConfig& create) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(create.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.actionParser = new RejectAction();
		result.obsBuilder = new TinyObsBuilder();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	RLGC::IList actions{1, 0};
	const RLGC::IList noSchedule;
	const RLGC::EnvSet::StepInputs inputs{actions, nullptr, noSchedule, noSchedule};
	envSet.StepGroup(0, 1, inputs);
	envSet.StepGroup(1, 2, inputs);
	EXPECT_THROW(envSet.FinishStepGroups(), std::runtime_error);
	EXPECT_EQ(envSet.arenas[1]->tickCount, 4u);

	envSet.ResetArena(0);
	actions[0] = 0;
	envSet.StepGroup(0, 2, inputs);
	EXPECT_NO_THROW(envSet.FinishStepGroups());
	EXPECT_EQ(envSet.arenas[1]->tickCount, 8u);
}

TEST(EnvSet, ScheduledActionAppliesAtExactNativeTick) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 4;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(
		config.numArenas,
		(uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.arena->AddCar(RocketSim::Team::ORANGE);
		result.arena->AddCar(RocketSim::Team::ORANGE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	envSet.episodeTimings = {{4, 3}};
	ScheduledActionProbeParser zeroDelayParser;
	ScheduledActionProbeParser twoTickDelayParser;
	std::vector<RLGC::ActionParser*> parsers = {
		envSet.actionParsers[0],
		&zeroDelayParser,
		&twoTickDelayParser
	};

	envSet.StepFirstHalf(
		false,
		parsers,
		RLGC::IList{ 0, 0, 0 },
		RLGC::IList{ -1, 0, 2 });

	ASSERT_EQ(zeroDelayParser.parsedAtTicks, std::vector<uint64_t>{0});
	ASSERT_EQ(twoTickDelayParser.parsedAtTicks, std::vector<uint64_t>{2});
	ASSERT_EQ(envSet.arenas[0]->tickCount, (uint64_t)3);
	ASSERT_EQ((*std::next(envSet.arenas[0]->_cars.begin()))->controls.throttle, 1.f);

	RLGC::EnvSet grouped(config);
	grouped.episodeTimings = envSet.episodeTimings;

	ScheduledActionProbeParser first, second;
	std::vector<RLGC::ActionParser*> groupParsers = {grouped.actionParsers[0], &first, &second};
	const RLGC::IList actions{0, 0, 0}, applyTicks{-1, 0, 2};
	const RLGC::EnvSet::StepInputs inputs{actions, &groupParsers, actions, applyTicks};

	grouped.StepGroup(0, 1, inputs);
	grouped.FinishStepGroups();

	const bool async = false;
	envSet.StepSecondHalf(actions, parsers, async);

	EXPECT_EQ(first.parsedAtTicks, zeroDelayParser.parsedAtTicks);
	EXPECT_EQ(second.parsedAtTicks, twoTickDelayParser.parsedAtTicks);
	EXPECT_EQ(grouped.state.obs.data, envSet.state.obs.data);
	EXPECT_EQ(grouped.arenas[0]->tickCount, envSet.arenas[0]->tickCount);
}

TEST(EnvSet, LateScheduledActionHoldsPreviousActionUntilItsTick) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.arena->AddCar(RocketSim::Team::ORANGE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	ForwardActionParser forward;
	std::vector<RLGC::ActionParser*> parsers = {envSet.actionParsers[0], &forward};
	const int lateTick = 5;
	const RLGC::IList actions{0, 0}, earlyActions{0, 0}, applyTicks{-1, lateTick};
	const RLGC::EnvSet::StepInputs inputs{actions, &parsers, earlyActions, applyTicks};

	// Kickoff spots are random, so both references start from this arena's exact state.
	const auto copyStart = [&envSet](RLGC::EnvSet& copy) {
		copy.arenas[0]->ball->SetState(envSet.arenas[0]->ball->GetState());
		auto source = envSet.arenas[0]->_cars.begin();
		for (RocketSim::Car* car : copy.arenas[0]->_cars)
			car->SetState((*(source++))->GetState());
	};

	// The reference steps the same start by hand: the orange car idles until its tick, then drives.
	RLGC::EnvSet reference(config);
	copyStart(reference);
	RocketSim::Car* referenceCar = *std::next(reference.arenas[0]->_cars.begin());
	referenceCar->controls = {};
	reference.arenas[0]->Step(lateTick);
	referenceCar->controls.throttle = 1.f;
	reference.arenas[0]->Step(config.tickSkip - lateTick);

	// Driving from the first tick ends somewhere else, so the comparison below can tell the two apart.
	RLGC::EnvSet immediate(config);
	copyStart(immediate);
	RocketSim::Car* immediateCar = *std::next(immediate.arenas[0]->_cars.begin());
	immediateCar->controls = {};
	immediateCar->controls.throttle = 1.f;
	immediate.arenas[0]->Step(config.tickSkip);

	envSet.StepGroup(0, 1, inputs);
	envSet.FinishStepGroups();

	const auto sameMotion = [](const RocketSim::CarState& a, const RocketSim::CarState& b) {
		return a.pos.x == b.pos.x && a.pos.y == b.pos.y && a.pos.z == b.pos.z && a.vel.x == b.vel.x && a.vel.y == b.vel.y &&
			a.vel.z == b.vel.z;
	};
	RocketSim::Car* car = *std::next(envSet.arenas[0]->_cars.begin());
	EXPECT_EQ(envSet.arenas[0]->tickCount, reference.arenas[0]->tickCount);
	EXPECT_TRUE(sameMotion(car->GetState(), referenceCar->GetState()));
	EXPECT_FALSE(sameMotion(immediateCar->GetState(), referenceCar->GetState()));
	EXPECT_EQ(car->controls.throttle, 1.f);
}

TEST(EnvSet, EpisodeTimeAccumulatesAndResetsWithArena) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(
		config.numArenas,
		(uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();
		return result;
	};

	RLGC::EnvSet envSet(config);
	ASSERT_EQ(envSet.state.gameStates[0].episodeTime, 0.f);

	const float stepSeconds = config.tickSkip / 120.f;
	envSet.StepSecondHalf(RLGC::IList{ 0 }, false);
	ASSERT_TRUE(std::fabs(envSet.state.gameStates[0].episodeTime - stepSeconds) < 1e-5f);
	envSet.StepSecondHalf(RLGC::IList{ 0 }, false);
	ASSERT_TRUE(std::fabs(envSet.state.gameStates[0].episodeTime - 2.f * stepSeconds) < 1e-5f);

	envSet.ResetArena(0);
	ASSERT_EQ(envSet.state.gameStates[0].episodeTime, 0.f);
}

TEST(CombinedState, ForwardsChosenChildEpisodeCap) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	NoOpStateSetter child;
	child.maxEpisodeSeconds = 3.f;
	RLGC::CombinedState combined({ { &child, 1.f } });
	ASSERT_FALSE(combined.maxEpisodeSeconds > 0.f);

	RocketSim::Arena* arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
	combined.ResetArena(arena);
	delete arena;

	ASSERT_EQ(combined.maxEpisodeSeconds, 3.f);

	RLGC::GameState capped;
	capped.episodeTime = 3.f;
	ASSERT_TRUE(combined.EpisodeCapElapsed(capped));
	capped.episodeTime = 2.9f;
	ASSERT_FALSE(combined.EpisodeCapElapsed(capped));
	ASSERT_FALSE(child.EpisodeCapElapsed(capped));

	NoOpStateSetter uncapped;
	capped.episodeTime = 1000.f;
	ASSERT_FALSE(uncapped.EpisodeCapElapsed(capped));
}

TEST(EnvSet, SetterEpisodeCapTruncatesOnceElapsed) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(
		config.numArenas,
		(uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();

		// 8 ticks per step is 0.0667 s, so the cap elapses on the third step
		result.stateSetter = new CappedStateSetter(0.15f);
		return result;
	};

	RLGC::EnvSet envSet(config);

	envSet.StepSecondHalf(RLGC::IList{ 0 }, false);
	ASSERT_EQ((int)envSet.state.terminals[0], (int)RLGC::TerminalType::NOT_TERMINAL);
	envSet.StepSecondHalf(RLGC::IList{ 0 }, false);
	ASSERT_EQ((int)envSet.state.terminals[0], (int)RLGC::TerminalType::NOT_TERMINAL);
	envSet.StepSecondHalf(RLGC::IList{ 0 }, false);
	ASSERT_EQ((int)envSet.state.terminals[0], (int)RLGC::TerminalType::TRUNCATED);
}

TEST(EnvSet, NormalTerminalTakesPriorityOverEpisodeCap) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(
		config.numArenas,
		(uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new CappedStateSetter(0.01f);
		result.terminalConditions = { new AlwaysTerminalCondition() };
		return result;
	};

	RLGC::EnvSet envSet(config);

	envSet.StepSecondHalf(RLGC::IList{ 0 }, false);
	ASSERT_EQ((int)envSet.state.terminals[0], (int)RLGC::TerminalType::NORMAL);
}

namespace {
	struct CountingReward : RLGC::Reward {
		int calls = 0;

		float GetReward(const RLGC::Player&, const RLGC::GameState&, bool) override {
			calls++;
			return 1.f;
		}
	};
}

TEST(EnvSet, NonFiniteGameStateEndsEpisodeBeforeRewards) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	CountingReward* reward = nullptr;
	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [&reward](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.arena->AddCar(RocketSim::Team::ORANGE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();

		reward = new CountingReward();
		result.rewards = { RLGC::WeightedReward(reward, 1.f) };
		return result;
	};
	RLGC::EnvSet envSet(config);
	const bool async = false;

	RocketSim::BallState ballState = envSet.arenas[0]->ball->GetState();
	ballState.vel = RocketSim::Vec(NAN, 0, 0);
	envSet.arenas[0]->ball->SetState(ballState);

	envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);
	ASSERT_EQ((int)envSet.state.terminals[0], (int)RLGC::TerminalType::NORMAL);
	ASSERT_EQ(reward->calls, 0);

	for (int playerIdx = 0; playerIdx < envSet.state.numPlayers; playerIdx++) {
		ASSERT_EQ(envSet.state.rewards[playerIdx], 0.f);
		for (int obsIdx = 0; obsIdx < (int)envSet.state.obs.size[1]; obsIdx++)
			ASSERT_EQ(envSet.state.obs.At(playerIdx, obsIdx), 0.f);
	}
}

namespace {
	struct NanReward : RLGC::Reward {
		float GetReward(const RLGC::Player&, const RLGC::GameState&, bool) override { return NAN; }
	};

	/** One soccar arena with a car per team, scoring only reward. */
	RLGC::EnvSetConfig OneArenaConfig(RLGC::Reward* reward, bool saveRewards) {
		RLGC::EnvSetConfig config = {};
		config.numArenas = 1;
		config.tickSkip = 8;
		config.actionDelay = 0;
		config.saveRewards = saveRewards;
		config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
		config.envCreateFn = [reward](const int, const RLGC::EnvCreateConfig& createConfig) {
			RLGC::EnvCreateResult result = {};
			result.arena = RocketSim::Arena::Create(createConfig.mode);
			result.arena->AddCar(RocketSim::Team::BLUE);
			result.arena->AddCar(RocketSim::Team::ORANGE);
			result.obsBuilder = new TinyObsBuilder();
			result.actionParser = new TinyActionParser();
			result.stateSetter = new NoOpStateSetter();
			result.rewards = {RLGC::WeightedReward(reward, 1.f)};
			return result;
		};
		return config;
	}
}

TEST(EnvSet, NonFiniteRewardStopsTheRunAndNamesTheReward) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	auto* reward = new NanReward();
	RLGC::EnvSet envSet(OneArenaConfig(reward, false));
	const bool async = false;

	try {
		envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);
		FAIL() << "a NaN reward reached the rollout";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find(reward->GetName()), std::string::npos) << error.what();
	}
}

TEST(EnvSet, InvalidStepLeavesNoRewardSamples) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSet envSet(OneArenaConfig(new CountingReward(), true));
	const bool async = false;

	envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);
	ASSERT_EQ(envSet.state.lastRewards[0].size(), envSet.rewards[0].size());

	RocketSim::BallState ballState = envSet.arenas[0]->ball->GetState();
	ballState.vel = RocketSim::Vec(NAN, 0, 0);
	envSet.arenas[0]->ball->SetState(ballState);

	// Sampling would otherwise read the previous step's values, or past the end of a list the first step never filled.
	envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);
	EXPECT_TRUE(envSet.state.lastRewards[0].empty());
}

namespace {
	/** Masks out every action but the last. */
	std::vector<uint8_t> OnlyLastAction(int actions) {
		std::vector<uint8_t> mask(actions, false);
		mask.back() = true;
		return mask;
	}

	struct ReturnedMaskParser : TinyActionParser {
		int GetActionAmount() override { return 3; }

		std::vector<uint8_t> GetActionMask(const RLGC::Player&, const RLGC::GameState&) override {
			return OnlyLastAction(GetActionAmount());
		}
	};

	struct WrittenMaskParser : TinyActionParser {
		int GetActionAmount() override { return 3; }

		void GetActionMaskInto(const RLGC::Player&, const RLGC::GameState&, std::vector<uint8_t>& out) override {
			out = OnlyLastAction(GetActionAmount());
		}
	};

	struct DisabledMaskParser : ReturnedMaskParser {
		bool UsesActionMask() override { return false; }
	};

	struct ReturnedDefaultActionMask : RLGC::DefaultAction {
		std::vector<uint8_t> GetActionMask(const RLGC::Player&, const RLGC::GameState&) override {
			return OnlyLastAction(GetActionAmount());
		}
	};

	/** Builds on the stock mask through both functions, as DefaultAction itself does. */
	struct WrittenDefaultActionMask : RLGC::DefaultAction {
		std::vector<uint8_t> GetActionMask(const RLGC::Player& player, const RLGC::GameState& state) override {
			std::vector<uint8_t> mask;
			GetActionMaskInto(player, state, mask);
			return mask;
		}

		void GetActionMaskInto(const RLGC::Player& player, const RLGC::GameState& state, std::vector<uint8_t>& out) override {
			RLGC::DefaultAction::GetActionMaskInto(player, state, out);
			out = OnlyLastAction((int)out.size());
		}
	};

	/**
	 * Throws on every thread but caller, since the pool only logs what a job throws on its own threads.
	 * With one pool thread the caller can run every job itself, so there it throws as well.
	 */
	void FailOffThread(std::thread::id caller) {
		if (std::this_thread::get_id() != caller || RLGC::g_ThreadPool.GetNumThreads() == 1)
			throw std::runtime_error("custom code failed");

		// Leaves the pool's workers time to take the other arenas.
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}

	/** Which of an arena's custom parts fails; tests change it between calls. */
	enum class FailingPart { NONE, CREATION, SETTER, OBS, PARSER };

	struct FailingSetter : RLGC::StateSetter {
		const FailingPart& failing;
		std::thread::id caller;

		FailingSetter(const FailingPart& failing, std::thread::id caller) : failing(failing), caller(caller) {}

		void ResetArena(RocketSim::Arena*) override {
			if (failing == FailingPart::SETTER)
				FailOffThread(caller);
		}
	};

	struct FailingObs : TinyObsBuilder {
		const FailingPart& failing;
		std::thread::id caller;

		FailingObs(const FailingPart& failing, std::thread::id caller) : failing(failing), caller(caller) {}

		void Reset(const RLGC::GameState&) override {
			if (failing == FailingPart::OBS)
				FailOffThread(caller);
		}
	};

	struct FailingParser : TinyActionParser {
		const FailingPart& failing;
		std::thread::id caller;

		FailingParser(const FailingPart& failing, std::thread::id caller) : failing(failing), caller(caller) {}

		RLGC::Action ParseAction(int, const RLGC::Player&, const RLGC::GameState&) override {
			if (failing == FailingPart::PARSER)
				FailOffThread(caller);
			return {};
		}
	};

	/** Many one-car arenas whose parts throw on the pool's threads while failing names them. */
	RLGC::EnvSetConfig FailingArenasConfig(const FailingPart& failing) {
		RLGC::EnvSetConfig config = {};
		config.numArenas = 48;
		config.tickSkip = 2;
		config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
		config.envCreateFn = [&failing, caller = std::this_thread::get_id()](int, const RLGC::EnvCreateConfig& createConfig) {
			if (failing == FailingPart::CREATION)
				FailOffThread(caller);

			RLGC::EnvCreateResult result = {};
			result.arena = RocketSim::Arena::Create(createConfig.mode);
			result.arena->AddCar(RocketSim::Team::BLUE);
			result.obsBuilder = new FailingObs(failing, caller);
			result.actionParser = new FailingParser(failing, caller);
			result.stateSetter = new FailingSetter(failing, caller);
			return result;
		};
		return config;
	}
}

TEST(EnvSet, OverridingOneMaskFunctionMasksEverywhere) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct Case {
		const char* name;
		std::function<RLGC::ActionParser*()> make;
		bool masks;
	};

	const std::vector<Case> cases = {
		{"returned mask", [] { return new ReturnedMaskParser; }, true},
		{"written mask", [] { return new WrittenMaskParser; }, true},
		{"mask turned off", [] { return new DisabledMaskParser; }, false},
		{"returned mask over DefaultAction", [] { return new ReturnedDefaultActionMask; }, true},
		{"written mask over DefaultAction", [] { return new WrittenDefaultActionMask; }, true},
		{"no mask", [] { return new TinyActionParser; }, false},
	};

	const bool saveRewards = false;

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.name);
		RLGC::ActionParser* parser = testCase.make();
		RLGC::EnvSetConfig config = OneArenaConfig(new NanReward(), saveRewards);
		config.envCreateFn = [parser](int, const RLGC::EnvCreateConfig& createConfig) {
			RLGC::EnvCreateResult result = {};
			result.arena = RocketSim::Arena::Create(createConfig.mode);
			result.arena->AddCar(RocketSim::Team::BLUE);
			result.obsBuilder = new TinyObsBuilder();
			result.actionParser = parser;
			result.stateSetter = new NoOpStateSetter();
			return result;
		};

		const RLGC::EnvSet envSet(config);
		const RLGC::GameState& state = envSet.state.gameStates[0];
		const int actions = parser->GetActionAmount();
		const std::vector<uint8_t> expected = testCase.masks ? OnlyLastAction(actions) : std::vector<uint8_t>(actions, true);

		// The rollout's masks, and the ones opponents and RLBot ask the parser for.
		EXPECT_EQ(envSet.state.actionMasks.GetRow(0), expected);
		EXPECT_EQ(parser->LegalActions(state.players[0], state), expected);
	}
}

TEST(EnvSet, CustomCodeFailingOnAPoolThreadStopsTheCaller) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	for (FailingPart part : {FailingPart::CREATION, FailingPart::SETTER, FailingPart::OBS}) {
		SCOPED_TRACE(testing::Message() << "part " << (int)part);
		FailingPart failing = part;
		EXPECT_THROW(RLGC::EnvSet{FailingArenasConfig(failing)}, std::runtime_error);
	}

	FailingPart failing = FailingPart::NONE;
	RLGC::EnvSet envSet(FailingArenasConfig(failing));
	const RLGC::IList actions(envSet.state.numPlayers, 0);

	for (FailingPart part : {FailingPart::SETTER, FailingPart::OBS}) {
		SCOPED_TRACE(testing::Message() << "reset, part " << (int)part);
		std::fill(envSet.state.terminals.begin(), envSet.state.terminals.end(), (uint8_t)RLGC::TerminalType::NORMAL);
		failing = part;
		EXPECT_THROW(envSet.Reset(), std::runtime_error);

		failing = FailingPart::NONE;
		EXPECT_NO_THROW(envSet.Reset());
	}

	for (bool async : {false, true}) {
		SCOPED_TRACE(async ? "asynchronous step" : "synchronous step");
		failing = FailingPart::PARSER;
		const auto step = [&] {
			envSet.StepSecondHalf(actions, async);
			envSet.Sync();
		};
		EXPECT_THROW(step(), std::runtime_error);

		// The error was reported once, so it doesn't stop the next step.
		failing = FailingPart::NONE;
		EXPECT_NO_THROW(step());
	}
}

TEST(EnvSet, ResetsUserInfoBeforeTheEpisodesPartsReadIt) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct ResetProbeReward : RLGC::Reward {
		void Reset(const RLGC::GameState& state) override { seen.push_back(*static_cast<const int*>(state.userInfo)); }

		float GetReward(const RLGC::Player&, const RLGC::GameState&, bool) override { return 0; }

		std::vector<int> seen;
	};

	int resets = 0;
	ResetProbeReward* reward = new ResetProbeReward;
	const bool saveRewards = false;
	RLGC::EnvSetConfig config = OneArenaConfig(reward, saveRewards);
	config.envCreateFn = [&resets, create = config.envCreateFn](int index, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = create(index, createConfig);
		result.userInfo = &resets;
		result.resetUserInfo = [&resets] { resets++; };
		return result;
	};

	RLGC::EnvSet envSet(config);
	envSet.ResetArena(0);
	EXPECT_EQ(reward->seen, (std::vector<int>{1, 2}));
}

TEST(EnvSet, TakeRewardTimeAccumulatesRewardCpuTimeAndClears) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::chrono::microseconds rewardCallDuration(200);
	RLGC::EnvSetConfig config = {};
	config.numArenas = 4;
	config.tickSkip = 8;
	config.actionDelay = 0;
	config.saveRewards = false;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
	config.envCreateFn = [rewardCallDuration](const int, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(createConfig.mode);
		result.arena->AddCar(RocketSim::Team::BLUE);
		result.obsBuilder = new TinyObsBuilder();
		result.actionParser = new TinyActionParser();
		result.stateSetter = new NoOpStateSetter();
		result.rewards = { RLGC::WeightedReward(new SlowReward(rewardCallDuration), 1.f) };
		return result;
	};

	RLGC::EnvSet envSet(config);

	const int numSteps = 3;
	const bool async = false;
	for (int step = 0; step < numSteps; step++)
		envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);

	// One car per arena, so every arena-step makes exactly one slow reward call.
	const double minRewardSeconds = numSteps * config.numArenas * std::chrono::duration<double>(rewardCallDuration).count();
	ASSERT_TRUE(envSet.TakeRewardTime() >= minRewardSeconds);
	ASSERT_EQ(envSet.TakeRewardTime(), 0.0);
}

namespace {
	// Arena 0 is 1v1 with { Alpha, Beta }; arena 1 is 2v2 with { Beta, zero-sum Gamma }.
	RLGC::EnvSetConfig MakeMixedRewardEnvConfig() {
		RLGC::EnvSetConfig config = {};
		config.numArenas = 2;
		config.tickSkip = 8;
		config.actionDelay = 0;
		config.saveRewards = false;
		config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
		config.envCreateFn = [](const int index, const RLGC::EnvCreateConfig& createConfig) {
			RLGC::EnvCreateResult result = {};
			result.arena = RocketSim::Arena::Create(createConfig.mode);

			const int teamSize = index == 0 ? 1 : 2;
			for (int i = 0; i < teamSize; i++) {
				result.arena->AddCar(RocketSim::Team::BLUE);
				result.arena->AddCar(RocketSim::Team::ORANGE);
			}

			result.obsBuilder = new TinyObsBuilder();
			result.actionParser = new TinyActionParser();
			result.stateSetter = new NoOpStateSetter();

			if (index == 0) {
				result.rewards = {
					RLGC::WeightedReward(new NamedPlayerReward("Alpha", 0.25f), 2.f),
					RLGC::WeightedReward(new NamedPlayerReward("Beta", 0.5f), 3.f),
				};
			} else {
				const float teamSpirit = 0.5f;
				result.rewards = {
					RLGC::WeightedReward(new NamedPlayerReward("Beta", 0.5f), 5.f),
					RLGC::WeightedReward(new RLGC::ZeroSumReward(new NamedPlayerReward("Gamma", 0.75f), teamSpirit), 7.f),
				};
			}
			return result;
		};
		return config;
	}
}

TEST(EnvSet, PendingStepMatchesGroupStep) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	for (const int delay : {0, 7}) {
		SCOPED_TRACE(testing::Message() << "action delay " << delay);
		auto config = MakeMixedRewardEnvConfig();
		config.actionDelay = delay;
		RLGC::EnvSet pending(config), grouped(config);
		const int arenas = static_cast<int>(pending.arenas.size());
		const int split = arenas / 2;
		RLGC::IList actions(pending.state.numPlayers, 0);

		for (int step = 0; step < 4; ++step) {
			for (size_t player = 0; player < actions.size(); ++player)
				actions[player] = static_cast<int>((player * 7 + step * 3) % pending.actionParsers[0]->GetActionAmount());

			// Actions arrive after the steps start, and the second group's after the first group's.
			RLGC::IList delivered(actions.size(), 0);
			std::atomic<int> observed{0};
			const auto observe = [&](int) { ++observed; };
			const auto first = pending.StartPendingStep(0, split, delivered, observe);
			const auto second = pending.StartPendingStep(split, arenas, delivered, observe);
			delivered = actions;
			pending.ReleaseActions(first);
			pending.ReleaseActions(second);
			pending.FinishStepGroups();
			EXPECT_EQ(observed.load(), arenas);

			const RLGC::IList noEarlyActions, noApplyTicks;
			const RLGC::EnvSet::StepInputs inputs{actions, nullptr, noEarlyActions, noApplyTicks};
			grouped.StepGroup(0, split, inputs);
			grouped.StepGroup(split, arenas, inputs);
			grouped.FinishStepGroups();

			EXPECT_EQ(pending.state.obs.data, grouped.state.obs.data);
			EXPECT_EQ(pending.state.rewards, grouped.state.rewards);
		}
	}
}

TEST(EnvSet, PendingStepWaitsForEarlyActionsInsideTheDelay) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	auto config = MakeMixedRewardEnvConfig();
	config.actionDelay = config.tickSkip - 1;
	RLGC::EnvSet pending(config), grouped(config);
	const int arenas = static_cast<int>(pending.arenas.size());

	// Kickoff spots are random, so the reference starts from the same states.
	for (int arena = 0; arena < arenas; ++arena) {
		grouped.arenas[arena]->ball->SetState(pending.arenas[arena]->ball->GetState());
		auto source = pending.arenas[arena]->_cars.begin();
		for (RocketSim::Car* car : grouped.arenas[arena]->_cars)
			car->SetState((*(source++))->GetState());
	}

	// Arena 0's orange car switches to driving forward at tick 3, inside the 7-tick delay.
	ForwardActionParser forward;
	const int earlyPlayer = 1, earlyTick = 3, noTick = -1;
	std::vector<RLGC::ActionParser*> pendingParsers, groupedParsers;
	for (int player = 0; player < pending.state.numPlayers; ++player) {
		const int arena = player < 2 ? 0 : 1;
		pendingParsers.push_back(player == earlyPlayer ? &forward : pending.actionParsers[arena]);
		groupedParsers.push_back(player == earlyPlayer ? &forward : grouped.actionParsers[arena]);
	}

	const RLGC::IList actions(pending.state.numPlayers, 0);
	RLGC::IList applyTicks(actions.size(), noTick), earlyActions(actions.size(), 0);
	std::atomic<int> observed{0};
	const auto observe = [&](int) { ++observed; };
	const auto waitsForActions = [](int arena) { return arena == 0; };
	const auto step =
		pending.StartPendingStep(0, arenas, actions, observe, {}, &pendingParsers, &applyTicks, &earlyActions, waitsForActions);

	// Arena 1 runs ahead, so once it's observed, a worker that ignored the wait would have started arena 0 too.
	const auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(5);
	while (observed.load() < 1 && std::chrono::steady_clock::now() < timeout)
		std::this_thread::yield();

	const auto settle = std::chrono::milliseconds(50);
	std::this_thread::sleep_for(settle);
	EXPECT_EQ(observed.load(), 1) << "arena 0 started its delay ticks before its actions were released";

	// The schedule arrives with the actions, so arena 0 only steps correctly if its delay ticks waited for it.
	applyTicks[earlyPlayer] = earlyTick;
	pending.ReleaseActions(step);
	pending.FinishStepGroups();
	EXPECT_EQ(observed.load(), arenas);

	const RLGC::EnvSet::StepInputs inputs{actions, &groupedParsers, earlyActions, applyTicks};
	grouped.StepGroup(0, arenas, inputs);
	grouped.FinishStepGroups();
	EXPECT_EQ(pending.state.obs.data, grouped.state.obs.data);

	// A step cancelled while an arena waits still joins its workers.
	const auto cancelled =
		pending.StartPendingStep(0, arenas, actions, {}, {}, &pendingParsers, &applyTicks, &earlyActions, waitsForActions);
	RLGC::EnvSet::CancelActions(*cancelled);
	EXPECT_NO_THROW(pending.FinishStepGroups());
}

TEST(EnvSet, PendingStepJoinsWorkersOnCancelOrObservationFailure) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	auto config = MakeMixedRewardEnvConfig();
	config.actionDelay = config.tickSkip - 1;
	RLGC::EnvSet env(config);
	const int arenas = static_cast<int>(env.arenas.size());
	RLGC::IList actions(env.state.numPlayers, 0);

	const auto cancelled = env.StartPendingStep(0, arenas, actions, {});
	RLGC::EnvSet::CancelActions(*cancelled);
	EXPECT_NO_THROW(env.FinishStepGroups());

	const auto failObservation = [](int) { throw std::runtime_error("observation failed"); };
	env.ReleaseActions(env.StartPendingStep(0, arenas, actions, failObservation));
	EXPECT_THROW(env.FinishStepGroups(), std::runtime_error);
}

TEST(EnvSet, HeadRewardsAreEmptyWithoutLayout) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSet envSet(MakeMixedRewardEnvConfig());
	const bool async = false;
	envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);

	ASSERT_FALSE(envSet.rewardHeadLayout.has_value());
	ASSERT_TRUE(envSet.state.headRewards.data.empty());
}

TEST(EnvSet, WeightedHeadRewardsSumToPlayerReward) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSet envSet(MakeMixedRewardEnvConfig());
	envSet.SetRewardHeadLayout(RLGC::RewardHeadLayout::Build(envSet.rewards));

	const bool async = false;
	envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);

	const RLGC::RewardHeadLayout& layout = *envSet.rewardHeadLayout;
	RLGC::DimList2<float> weights = layout.BuildWeightTable(envSet.rewards);
	ASSERT_EQ(layout.GetNumHeads(), 3);
	ASSERT_EQ(envSet.state.headRewards.size[0], (size_t)envSet.state.numPlayers);
	ASSERT_EQ(envSet.state.headRewards.size[1], (size_t)3);

	for (int arenaIdx = 0; arenaIdx < (int)envSet.arenas.size(); arenaIdx++) {
		const int playerStartIdx = envSet.state.arenaPlayerStartIdx[arenaIdx];
		const int numArenaPlayers = (int)envSet.state.gameStates[arenaIdx].players.size();

		for (int playerIdx = playerStartIdx; playerIdx < playerStartIdx + numArenaPlayers; playerIdx++) {
			float weightedSum = 0.f;
			for (int headIdx = 0; headIdx < layout.GetNumHeads(); headIdx++)
				weightedSum += weights.At(arenaIdx, headIdx) * envSet.state.headRewards.At(playerIdx, headIdx);

			ASSERT_TRUE(std::fabs(weightedSum - envSet.state.rewards[playerIdx]) < 1e-5f);
		}
	}
}

TEST(ReachGate, ScalarBucketUsesCurrentWeightsAndPostWrapperRewardsForEachArena) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	auto config = MakeMixedRewardEnvConfig();
	auto make = config.envCreateFn;
	config.envCreateFn = [make](int index, const RLGC::EnvCreateConfig& cfg) {
		auto result = make(index, cfg);
		result.rewards.back().reachGated = true;
		return result;
	};
	RLGC::EnvSet env(config);
	env.SetRewardHeadLayout(RLGC::RewardHeadLayout::Build(env.rewards));
	RocketForge::ReachRewardMass mass(env.state.numPlayers);
	env.SetRewardObserver(&mass);
	const bool async = false;

	for (float weight : {2.f, -3.f, 0.f}) {
		for (auto& rewards : env.rewards)
			rewards.back().weight = weight;
		env.StepSecondHalf(RLGC::IList(env.state.numPlayers, 0), async);

		for (int arena = 0; arena < config.numArenas; ++arena) {
			const int marked = env.rewardHeadLayout->GetHeadIndex(arena, 1);

			for (int i = 0; i < env.state.gameStates[arena].players.size(); ++i) {
				const int row = env.state.arenaPlayerStartIdx[arena] + i;
				ASSERT_FLOAT_EQ(mass.Positive(row), std::max(0.f, weight * env.state.headRewards.At(row, marked)));
			}
		}
	}
}

TEST(EnvSet, AbsentHeadRewardsStayZero) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSet envSet(MakeMixedRewardEnvConfig());
	envSet.SetRewardHeadLayout(RLGC::RewardHeadLayout::Build(envSet.rewards));

	const bool async = false;
	for (int step = 0; step < 3; step++)
		envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);

	// "Gamma" (head 2) is only listed in arena 1, so arena 0's two players never receive it.
	const int gammaHead = 2;
	ASSERT_EQ(envSet.rewardHeadLayout->GetHeadNames()[gammaHead], std::string("Gamma"));
	ASSERT_EQ(envSet.state.headRewards.At(0, gammaHead), 0.f);
	ASSERT_EQ(envSet.state.headRewards.At(1, gammaHead), 0.f);
	ASSERT_TRUE(envSet.state.headRewards.At(2, gammaHead) != 0.f);
}

namespace {
	struct BufferProbeReward : RLGC::Reward {
		int step = 0;
		float* storage = nullptr;
		bool reused = true;
		int evaluations = 0;
		std::string name;

		explicit BufferProbeReward(std::string name) : name(std::move(name)) {}

		void Reset(const RLGC::GameState&) override { step = 0; }

		void PreStep(const RLGC::GameState&) override { step++; }

		std::string GetName() override { return name; }

		float GetReward(const RLGC::Player& player, const RLGC::GameState&, bool) override {
			return (float)(step + player.index);
		}

		void GetAllRewardsInto(const RLGC::GameState& state, bool final, std::vector<float>& out) override {
			out.resize(state.players.size());
			if (storage && storage != out.data())
				reused = false;

			storage = out.data();
			evaluations++;
			for (size_t i = 0; i < state.players.size(); i++)
				out[i] = GetReward(state.players[i], state, final);
		}
	};
}

TEST(EnvSet, RewardBuffersAreReusedPerArenaWithoutStaleTotalsOrDebugValues) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RLGC::EnvSetConfig config = MakeMixedRewardEnvConfig();
	RLGC::EnvCreateFn create = config.envCreateFn;
	config.saveRewards = true;
	config.rewardSamplePlayerOverride = 0;
	config.envCreateFn = [create](int index, const RLGC::EnvCreateConfig& createConfig) {
		RLGC::EnvCreateResult result = create(index, createConfig);
		for (RLGC::WeightedReward& weighted : result.rewards)
			delete weighted.reward;

		result.rewards = {
			RLGC::WeightedReward(new BufferProbeReward("Plain"), 2.f),
			RLGC::WeightedReward(new RLGC::ZeroSumReward(new BufferProbeReward("Wrapped"), 0.5f), 3.f)
		};
		return result;
	};

	RLGC::EnvSet envSet(config);
	envSet.SetRewardHeadLayout(RLGC::RewardHeadLayout::Build(envSet.rewards));

	const bool async = false;
	const bool isFinal = false;
	for (int iteration = 0; iteration < 6; iteration++) {
		if (iteration == 3) {
			envSet.ResetArena(0);
			envSet.ResetArena(1);
		}

		envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);
		const int step = iteration % 3 + 1;

		for (int arena = 0; arena < 2; arena++) {
			const RLGC::GameState& state = envSet.state.gameStates[arena];
			auto* plain = static_cast<BufferProbeReward*>(envSet.rewards[arena][0].reward);
			auto* wrapped = static_cast<RLGC::ZeroSumReward*>(envSet.rewards[arena][1].reward);
			auto* child = static_cast<BufferProbeReward*>(wrapped->child);
			ASSERT_TRUE(plain->reused);
			ASSERT_TRUE(child->reused);
			ASSERT_EQ(plain->storage, child->storage);
			ASSERT_EQ(plain->evaluations, iteration + 1);

			std::vector<float> raw = plain->GetAllRewards(state, isFinal);
			BufferProbeReward* referenceChild = new BufferProbeReward("Reference");
			referenceChild->step = step;
			RLGC::ZeroSumReward reference(referenceChild, 0.5f);
			std::vector<float> post = static_cast<RLGC::Reward&>(reference).GetAllRewards(state, isFinal);

			for (int player = 0; player < (int)state.players.size(); player++) {
				const int row = envSet.state.arenaPlayerStartIdx[arena] + player;
				EXPECT_FLOAT_EQ(raw[player], step + state.players[player].index);
				EXPECT_FLOAT_EQ(envSet.state.headRewards.At(row, 0), raw[player]);
				EXPECT_FLOAT_EQ(envSet.state.headRewards.At(row, 1), post[player]);
				EXPECT_FLOAT_EQ(envSet.state.rewards[row], raw[player] * 2.f + post[player] * 3.f);
				EXPECT_FLOAT_EQ(wrapped->_lastRewards[player], raw[player]);
			}

			EXPECT_FLOAT_EQ(envSet.state.lastRewards[arena][1], raw[0]);
			if (arena == 0)
				EXPECT_FLOAT_EQ(envSet.state.lastTrainingRewards[1], post[0]);
		}

		const auto* first = static_cast<BufferProbeReward*>(envSet.rewards[0][0].reward);
		const auto* second = static_cast<BufferProbeReward*>(envSet.rewards[1][0].reward);
		EXPECT_NE(first->storage, second->storage);
	}
}
