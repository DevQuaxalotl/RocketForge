#include <gtest/gtest.h>
#include "TestSupport.h"

#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/Gamestates/StateUtil.h>
#include <RLGymCPP/ObsBuilders/AdvancedObsPadded.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketSim/Arena.h>

#include <memory>
#include <random>
#include <set>

namespace {
	using RocketForge::EntityObsLayout::CAR;
	using RocketForge::EntityObsLayout::CARS_BEGIN;

	/** Arena with the given team sizes; cars are spread out so their encodings differ. */
	std::unique_ptr<RocketSim::Arena> MakeArena(int blueSize, int orangeSize) {
		std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR));
		for (int i = 0; i < blueSize; i++)
			arena->AddCar(RocketSim::Team::BLUE);
		for (int i = 0; i < orangeSize; i++)
			arena->AddCar(RocketSim::Team::ORANGE);

		const int kickoffSeed = 7;
		arena->ResetToRandomKickoff(kickoffSeed);
		return arena;
	}

	RLGC::FList Slice(const RLGC::FList& obs, size_t begin, size_t size) {
		return RLGC::FList(obs.begin() + begin, obs.begin() + begin + size);
	}

	size_t EntityPresenceBegin(int maxTeamSize) {
		return CARS_BEGIN + (2 * maxTeamSize - 1) * CAR;
	}

	/** Each opponent slot's record, from EntityObs's car section. */
	std::vector<RLGC::FList> EntityOpponentSlots(const RLGC::FList& obs, int maxTeamSize) {
		std::vector<RLGC::FList> slots;
		for (int slot = maxTeamSize - 1; slot < 2 * maxTeamSize - 1; slot++)
			slots.push_back(Slice(obs, CARS_BEGIN + slot * CAR, CAR));

		return slots;
	}
}

TEST(CarSlots, EntityObsShufflesSlotsEachEpisodeAndKeepsPresenceWithTheirCars) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxTeamSize = 3;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(2, 2);
	RLGC::GameState state(arena.get());
	RocketForge::EntityObs builder(maxTeamSize);

	const RLGC::FList first = builder.BuildObs(state.players[0], state);
	const std::vector<RLGC::FList> firstOpponents = EntityOpponentSlots(first, maxTeamSize);
	const std::multiset<RLGC::FList> opponentRecords(firstOpponents.begin(), firstOpponents.end());
	const size_t presence = EntityPresenceBegin(maxTeamSize);
	std::set<int> emptyOpponentSlots;
	std::set<RLGC::FList> firstOpponentSlot;

	for (int episode = 0; episode < 200; episode++) {
		builder.Reset(state);
		const RLGC::FList obs = builder.BuildObs(state.players[0], state);
		ASSERT_EQ(obs.size(), first.size());

		// The order holds for the rest of the episode.
		EXPECT_EQ(builder.BuildObs(state.players[0], state), obs);

		// Everything before the cars stays in place.
		EXPECT_EQ(Slice(obs, 0, CARS_BEGIN), Slice(first, 0, CARS_BEGIN));

		const std::vector<RLGC::FList> opponents = EntityOpponentSlots(obs, maxTeamSize);
		EXPECT_EQ(std::multiset<RLGC::FList>(opponents.begin(), opponents.end()), opponentRecords);
		firstOpponentSlot.insert(opponents[0]);

		for (int i = 0; i < maxTeamSize; i++) {
			const bool present = obs[presence + maxTeamSize - 1 + i] == 1.f;
			const bool empty = opponents[i] == RLGC::FList(CAR, 0.f);
			EXPECT_NE(present, empty) << "presence bit must follow its car";
			if (empty)
				emptyOpponentSlots.insert(i);
		}
	}

	// Across episodes, both opponents and the empty slot visit every position.
	EXPECT_EQ(firstOpponentSlot.size(), size_t(maxTeamSize));
	EXPECT_EQ(emptyOpponentSlots.size(), size_t(maxTeamSize));
}

TEST(CarSlots, ShuffleFollowsTheScopedRandomEngine) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxTeamSize = 3;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(3, 3);
	RLGC::GameState state(arena.get());
	RocketForge::EntityObs builder(maxTeamSize);

	auto buildSeries = [&](unsigned seed) {
		std::default_random_engine engine(seed);
		RocketSim::Math::ScopedRandEngine scoped(engine);
		std::vector<RLGC::FList> series;

		for (int episode = 0; episode < 10; episode++) {
			builder.Reset(state);
			series.push_back(builder.BuildObs(state.players[0], state));
		}

		return series;
	};

	// An environment scopes the engine to each arena, so a seeded run builds the same observations.
	const unsigned seed = 42;
	EXPECT_EQ(buildSeries(seed), buildSeries(seed));
}

TEST(CarSlots, EntityObsZeroesDemolishedCarsExceptTheirTimer) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxTeamSize = 2;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(2, 2);
	RLGC::GameState state(arena.get());
	RLGC::Player& demolished = state.players[3];
	demolished.isDemoed = true;
	demolished.demoRespawnTimer = 1.5f;
	RocketForge::EntityObs builder(maxTeamSize);

	// The demolished car is an opponent: zero except its timer and its teammate flag of 0.
	RLGC::FList expected(CAR, 0.f);
	expected[RLGC::AdvancedObs::PLAYER_DEMO_INDEX] = 0.5f;
	const RLGC::FList obs = builder.BuildObs(state.players[0], state);
	const std::vector<RLGC::FList> opponents = EntityOpponentSlots(obs, maxTeamSize);
	EXPECT_EQ(std::count(opponents.begin(), opponents.end(), expected), 1);

	// It is still present.
	const size_t presence = EntityPresenceBegin(maxTeamSize);
	EXPECT_EQ(Slice(obs, presence, 2 * maxTeamSize - 1), RLGC::FList(2 * maxTeamSize - 1, 1.f));

	// Its own view zeroes its car features but keeps its controls, pads and the ball.
	const RLGC::FList own = builder.BuildObs(demolished, state);
	RLGC::FList ownExpected(RLGC::AdvancedObs::PLAYER_FEATURES, 0.f);
	ownExpected[RLGC::AdvancedObs::PLAYER_DEMO_INDEX] = 0.5f;
	EXPECT_EQ(Slice(own, 0, RLGC::AdvancedObs::PLAYER_FEATURES), ownExpected);

	demolished.isDemoed = false;
	const RLGC::FList onField = builder.BuildObs(demolished, state);
	const size_t afterCar = RLGC::AdvancedObs::PLAYER_FEATURES;
	EXPECT_EQ(Slice(own, afterCar, CARS_BEGIN - afterCar), Slice(onField, afterCar, CARS_BEGIN - afterCar));
}

TEST(CarSlots, AdvancedObsPaddedVersion1KeepsGameOrder) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxPlayers = 3;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(3, 2);
	RLGC::GameState state(arena.get());
	RLGC::AdvancedObsPaddedV1 builder(maxPlayers);
	const RLGC::Player& self = state.players[0];

	// Teammates fill their slots, then opponents fill theirs, each in state.players order with empty slots last.
	const bool inverted = self.team == RocketSim::Team::ORANGE;
	const RocketSim::PhysState ball = RLGC::InvertPhys(state.ball, inverted);
	const size_t block = RLGC::AdvancedObs::PLAYER_FEATURES;
	RLGC::FList teammates;
	RLGC::FList opponents;

	for (const RLGC::Player& other : state.players) {
		if (other.carId != self.carId)
			builder.AddPlayerToObs(other.team == self.team ? teammates : opponents, other, inverted, ball);
	}

	ASSERT_NE(Slice(teammates, 0, block), Slice(teammates, block, block));
	ASSERT_NE(Slice(opponents, 0, block), Slice(opponents, block, block));
	teammates.resize((maxPlayers - 1) * block, 0.f);
	opponents.resize(maxPlayers * block, 0.f);

	const RLGC::FList first = builder.BuildObs(self, state);
	const size_t opponentsBegin = first.size() - opponents.size();
	EXPECT_EQ(Slice(first, opponentsBegin - teammates.size(), teammates.size()), teammates);
	EXPECT_EQ(Slice(first, opponentsBegin, opponents.size()), opponents);

	for (int episode = 0; episode < 10; episode++) {
		builder.Reset(state);
		EXPECT_EQ(builder.BuildObs(self, state), first);
	}
}

TEST(CarSlots, AdvancedObsPaddedShufflesWholeCarBlocks) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxPlayers = 3;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(3, 2);
	RLGC::GameState state(arena.get());
	RLGC::AdvancedObsPadded builder(maxPlayers);

	const RLGC::FList first = builder.BuildObs(state.players[0], state);
	const size_t block = RLGC::AdvancedObs::PLAYER_FEATURES;
	const size_t carsBegin = first.size() - (2 * maxPlayers - 1) * block;

	auto blocks = [&](const RLGC::FList& obs, int firstSlot, int count) {
		std::multiset<RLGC::FList> result;
		for (int slot = firstSlot; slot < firstSlot + count; slot++)
			result.insert(Slice(obs, carsBegin + slot * block, block));

		return result;
	};

	std::set<RLGC::FList> firstTeammateSlot;

	for (int episode = 0; episode < 100; episode++) {
		builder.Reset(state);
		const RLGC::FList obs = builder.BuildObs(state.players[0], state);
		EXPECT_EQ(builder.BuildObs(state.players[0], state), obs);
		EXPECT_EQ(Slice(obs, 0, carsBegin), Slice(first, 0, carsBegin));
		EXPECT_EQ(blocks(obs, 0, maxPlayers - 1), blocks(first, 0, maxPlayers - 1));
		EXPECT_EQ(blocks(obs, maxPlayers - 1, maxPlayers), blocks(first, maxPlayers - 1, maxPlayers));
		firstTeammateSlot.insert(Slice(obs, carsBegin, block));
	}

	EXPECT_EQ(firstTeammateSlot.size(), size_t(maxPlayers - 1));
}

TEST(CarSlots, PaddedBuildersVersion1KeepDemolishedCars) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxPlayers = 1;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(1, 1);
	RLGC::GameState state(arena.get());
	state.players[1].isDemoed = true;
	state.players[1].demoRespawnTimer = 3.f;
	const size_t advancedBlock = RLGC::AdvancedObs::PLAYER_FEATURES;
	const size_t defaultBlock = RLGC::DefaultObs::PLAYER_FEATURES;
	const RLGC::FList advancedZeroed(advancedBlock, 0.f);
	const RLGC::FList defaultZeroed(defaultBlock, 0.f);

	RLGC::AdvancedObsPaddedV1 advanced(maxPlayers);
	const RLGC::FList advancedObs = advanced.BuildObs(state.players[0], state);
	RLGC::FList advancedOpponent = Slice(advancedObs, advancedObs.size() - advancedBlock, advancedBlock);
	advancedOpponent[RLGC::AdvancedObs::PLAYER_DEMO_INDEX] = 0.f;
	EXPECT_NE(advancedOpponent, advancedZeroed);

	RLGC::DefaultObsPaddedV1 defaultPadded(maxPlayers);
	const RLGC::FList defaultObs = defaultPadded.BuildObs(state.players[0], state);
	RLGC::FList defaultOpponent = Slice(defaultObs, defaultObs.size() - defaultBlock, defaultBlock);
	defaultOpponent[RLGC::DefaultObs::PLAYER_DEMO_INDEX] = 0.f;
	EXPECT_NE(defaultOpponent, defaultZeroed);
}

TEST(CarSlots, PaddedBuildersZeroDemolishedCars) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxPlayers = 1;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(1, 1);
	RLGC::GameState state(arena.get());
	state.players[1].isDemoed = true;
	state.players[1].demoRespawnTimer = 3.f;

	RLGC::AdvancedObsPadded advanced(maxPlayers);
	const RLGC::FList advancedObs = advanced.BuildObs(state.players[0], state);
	RLGC::FList advancedExpected(RLGC::AdvancedObs::PLAYER_FEATURES, 0.f);
	advancedExpected[RLGC::AdvancedObs::PLAYER_DEMO_INDEX] = 1.f;
	EXPECT_EQ(Slice(advancedObs, advancedObs.size() - advancedExpected.size(), advancedExpected.size()), advancedExpected);

	RLGC::DefaultObsPadded defaultPadded(maxPlayers);
	const RLGC::FList defaultObs = defaultPadded.BuildObs(state.players[0], state);
	RLGC::FList defaultExpected(RLGC::DefaultObs::PLAYER_FEATURES, 0.f);
	defaultExpected[RLGC::DefaultObs::PLAYER_DEMO_INDEX] = 1.f;
	EXPECT_EQ(Slice(defaultObs, defaultObs.size() - defaultExpected.size(), defaultExpected.size()), defaultExpected);
}

TEST(CarSlots, DefaultObsPaddedVersion1ShufflesEveryStep) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxPlayers = 3;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(3, 3);
	RLGC::GameState state(arena.get());
	RLGC::DefaultObsPaddedV1 builder(maxPlayers);
	builder.Reset(state);

	const size_t block = RLGC::DefaultObs::PLAYER_FEATURES;
	std::set<RLGC::FList> firstOpponentSlot;

	for (int step = 0; step < 100; step++) {
		const RLGC::FList obs = builder.BuildObs(state.players[0], state);
		firstOpponentSlot.insert(Slice(obs, obs.size() - maxPlayers * block, block));
	}

	EXPECT_EQ(firstOpponentSlot.size(), size_t(maxPlayers));
}

TEST(CarSlots, DefaultObsPaddedKeepsItsOrderWithinAnEpisode) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxPlayers = 3;
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(3, 3);
	RLGC::GameState state(arena.get());
	RLGC::DefaultObsPadded builder(maxPlayers);

	const size_t block = RLGC::DefaultObs::PLAYER_FEATURES;
	std::set<RLGC::FList> firstOpponentSlot;

	for (int episode = 0; episode < 100; episode++) {
		builder.Reset(state);
		const RLGC::FList obs = builder.BuildObs(state.players[0], state);
		EXPECT_EQ(builder.BuildObs(state.players[0], state), obs);
		firstOpponentSlot.insert(Slice(obs, obs.size() - maxPlayers * block, block));
	}

	EXPECT_EQ(firstOpponentSlot.size(), size_t(maxPlayers));
}
