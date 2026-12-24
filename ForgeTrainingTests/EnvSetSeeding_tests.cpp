#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/CombinedState.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/StateSetters/RandomState.h>
#include <RocketSim/Math.h>

#include <memory>
#include <vector>

using RocketSim::EngineId;

namespace {
	constexpr int STEPS = 24;
	constexpr int STEPS_PER_EPISODE = 6;

	// Draws from the env's random engine, so the obs shows whether obs builders follow the arena seed.
	struct RandomDrawObsBuilder : RLGC::ObsBuilder {
		RLGC::FList BuildObs(const RLGC::Player&, const RLGC::GameState&) override {
			return { RocketSim::Math::RandFloat() };
		}
	};

	struct ThrottleActionParser : RLGC::ActionParser {
		RLGC::Action ParseAction(int index, const RLGC::Player&, const RLGC::GameState&) override {
			return {index == 0 ? 1.f : -1.f, 0.3f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f};
		}

		int GetActionAmount() override { return 2; }
	};

	std::unique_ptr<RLGC::EnvSet> MakeEnvSet(EngineId engine, int numArenas, int64_t seed) {
		RLGC::EnvSetConfig config = {};
		config.numArenas = numArenas;
		config.tickSkip = 8;
		config.actionDelay = 7;
		config.saveRewards = false;
		config.randomSeed = seed;
		config.envCreateCfg = RLGC::EnvCreateConfig(numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
		config.envCreateCfg.engine = engine;
		config.envCreateFn = [](const int, const RLGC::EnvCreateConfig& createConfig) {
			RocketSim::ArenaConfig arenaConfig = {};
			arenaConfig.engine = createConfig.engine;

			RLGC::EnvCreateResult result = {};
			result.arena = RocketSim::Arena::Create(createConfig.mode, arenaConfig);
			result.arena->AddCar(RocketSim::Team::BLUE);
			result.arena->AddCar(RocketSim::Team::ORANGE);
			result.obsBuilder = new RandomDrawObsBuilder();
			result.actionParser = new ThrottleActionParser();
			result.rewards = {{new RLGC::VelocityPlayerToBallReward, 1.f}};

			const bool randBallSpeed = true, randCarSpeed = true, carsOnGround = false;
			result.stateSetter = new RLGC::CombinedState({
				{ new RLGC::KickoffState(), 1.f },
				{ new RLGC::RandomState(randBallSpeed, randCarSpeed, carsOnGround), 1.f },
			});
			return result;
		};

		return std::make_unique<RLGC::EnvSet>(config);
	}

	/**
	 * Every arena's ball, car, obs, reward and action-mask values after each step, with alternating actions.
	 * Sampling every step, before any reset, keeps a matching kickoff from hiding a different action or physics step.
	 * With grouped, it steps the arenas as two StepGroup jobs instead of StepFirstHalf and StepSecondHalf.
	 */
	std::vector<std::vector<float>> RunAndSnapshot(RLGC::EnvSet& envSet, bool grouped = false) {
		std::vector<std::vector<float>> arenas(envSet.arenas.size());
		RLGC::IList actions(envSet.state.numPlayers);
		const bool async = false;

		for (int step = 0; step < STEPS; step++) {
			for (int player = 0; player < envSet.state.numPlayers; ++player)
				actions[player] = (step + player) % 2;

			if (grouped) {
				const RLGC::IList noSchedule;
				const RLGC::EnvSet::StepInputs inputs{actions, nullptr, noSchedule, noSchedule};
				const int end = static_cast<int>(envSet.arenas.size());
				const int middle = (end + 1) / 2;
				envSet.StepGroup(0, middle, inputs);
				envSet.StepGroup(middle, end, inputs);
				envSet.FinishStepGroups();
			} else {
				envSet.StepFirstHalf(async);
				envSet.StepSecondHalf(actions, async);
			}

			for (size_t arenaIdx = 0; arenaIdx < envSet.arenas.size(); arenaIdx++) {
				auto& values = arenas[arenaIdx];
				const RLGC::GameState& state = envSet.state.gameStates[arenaIdx];
				for (float coordinate : {state.ball.pos.x, state.ball.pos.y, state.ball.pos.z, state.ball.vel.x})
					values.push_back(coordinate);

				for (const RLGC::Player& player : state.players) {
					for (float value : {player.pos.x, player.pos.y, player.pos.z, player.boost})
						values.push_back(value);
				}

				const int playerStart = envSet.state.arenaPlayerStartIdx[arenaIdx];

				for (int player = playerStart; player < playerStart + static_cast<int>(state.players.size()); ++player) {
					values.push_back(envSet.state.obs.At(player, 0));
					values.push_back(envSet.state.rewards[player]);
					for (int action = 0; action < envSet.state.actionMasks.size[1]; ++action)
						values.push_back(envSet.state.actionMasks.At(player, action));
				}
			}

			if (step % STEPS_PER_EPISODE == STEPS_PER_EPISODE - 1) {
				std::fill(envSet.state.terminals.begin(), envSet.state.terminals.end(), 1);
				envSet.Reset();
			}
		}

		return arenas;
	}

	class EnvSetSeeding : public ::testing::TestWithParam<EngineId> {
	protected:
		void SetUp() override {
			ROCKETFORGE_REQUIRE_ROCKETSIM();
			ROCKETFORGE_REQUIRE_ENGINE(GetParam());
		}
	};
}

TEST_P(EnvSetSeeding, SameSeedGivesSameStates) {
	const std::unique_ptr<RLGC::EnvSet> first = MakeEnvSet(GetParam(), 16, 7);
	const std::unique_ptr<RLGC::EnvSet> second = MakeEnvSet(GetParam(), 16, 7);

	EXPECT_EQ(RunAndSnapshot(*first), RunAndSnapshot(*second));
}

TEST_P(EnvSetSeeding, GroupedPhysicsMatchesSplitStepsAtEveryDelay) {
	for (int delay = 0; delay <= 8; ++delay) {
		SCOPED_TRACE(delay);
		auto split = MakeEnvSet(GetParam(), 3, 7);
		auto grouped = MakeEnvSet(GetParam(), 3, 7);
		split->config.actionDelay = grouped->config.actionDelay = delay;
		const bool useGroups = true;
		EXPECT_EQ(RunAndSnapshot(*split), RunAndSnapshot(*grouped, useGroups));
	}
}

TEST_P(EnvSetSeeding, DifferentSeedsGiveDifferentStates) {
	const std::unique_ptr<RLGC::EnvSet> first = MakeEnvSet(GetParam(), 16, 7);
	const std::unique_ptr<RLGC::EnvSet> second = MakeEnvSet(GetParam(), 16, 8);

	EXPECT_NE(RunAndSnapshot(*first), RunAndSnapshot(*second));
}

// Arenas run on whichever pool thread is free, and a smaller set spreads differently across threads,
// so a match here also shows that an arena's randomness doesn't depend on which thread ran it.
TEST_P(EnvSetSeeding, ArenaStreamsDoNotDependOnOtherArenas) {
	const std::unique_ptr<RLGC::EnvSet> small = MakeEnvSet(GetParam(), 4, 7);
	const std::unique_ptr<RLGC::EnvSet> large = MakeEnvSet(GetParam(), 16, 7);

	const std::vector<std::vector<float>> smallArenas = RunAndSnapshot(*small);
	const std::vector<std::vector<float>> largeArenas = RunAndSnapshot(*large);

	for (size_t arenaIdx = 0; arenaIdx < smallArenas.size(); arenaIdx++) {
		SCOPED_TRACE(arenaIdx);
		EXPECT_EQ(smallArenas[arenaIdx], largeArenas[arenaIdx]);
	}
}

INSTANTIATE_TEST_SUITE_P(Engines, EnvSetSeeding, ::testing::Values(EngineId::V2, EngineId::V3),
	[](const auto& info) { return info.param == EngineId::V2 ? "V2" : "V3"; });

TEST(ScopedRandEngine, RoutesDrawsAndRestoresTheThreadEngineWhenNested) {
	std::default_random_engine& threadEngine = RocketSim::Math::GetRandEngine();
	std::default_random_engine outer(1), inner(2);

	{
		RocketSim::Math::ScopedRandEngine outerScope(outer);
		EXPECT_EQ(&RocketSim::Math::GetRandEngine(), &outer);

		{
			RocketSim::Math::ScopedRandEngine innerScope(inner);
			EXPECT_EQ(&RocketSim::Math::GetRandEngine(), &inner);
		}

		EXPECT_EQ(&RocketSim::Math::GetRandEngine(), &outer);
	}

	EXPECT_EQ(&RocketSim::Math::GetRandEngine(), &threadEngine);
}

// An airborne car flagged as grounded would get the wrong observation and action mask on its first step.
TEST(RandomState, FlagsOnlyGroundedCarsAsOnTheGround) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR));
	arena->AddCar(RocketSim::Team::BLUE);
	arena->AddCar(RocketSim::Team::ORANGE);

	const bool randBallSpeed = true, randCarSpeed = true, carsOnGround = false;
	RLGC::RandomState setter(randBallSpeed, randCarSpeed, carsOnGround);

	// The lowest an airborne start can be is 150.
	const float groundedHeight = 100;
	const int numResets = 20;
	int airborne = 0;

	for (int i = 0; i < numResets; ++i) {
		setter.ResetArena(arena.get());

		for (RocketSim::Car* car : arena->GetCars()) {
			const RocketSim::CarState state = car->GetState();
			const bool onGround = state.pos.z < groundedHeight;
			airborne += !onGround;
			EXPECT_EQ(state.isOnGround, onGround);
			EXPECT_EQ(state.obsOnGround, onGround);
		}
	}

	EXPECT_GT(airborne, 0);
}
