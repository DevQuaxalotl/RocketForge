#include <gtest/gtest.h>
#include "TestSupport.h"

#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/ObsBuilders/AdvancedObs.h>
#include <RLGymCPP/ObsBuilders/AdvancedObsPadded.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RocketSim/Arena.h>

#include <functional>
#include <memory>
#include <stdexcept>

namespace {
	/** Arena with the given team sizes; cars are spread out so their encodings differ. */
	std::unique_ptr<RocketSim::Arena> MakeArena(int blueSize, int orangeSize) {
		std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR));
		for (int i = 0; i < blueSize; i++)
			arena->AddCar(RocketSim::Team::BLUE);
		for (int i = 0; i < orangeSize; i++)
			arena->AddCar(RocketSim::Team::ORANGE);
		arena->ResetToRandomKickoff(7);
		return arena;
	}

	size_t PaddedObsSize(int maxPlayers, int blueSize, int orangeSize) {
		std::unique_ptr<RocketSim::Arena> arena = MakeArena(blueSize, orangeSize);
		RLGC::GameState state(arena.get());
		RLGC::AdvancedObsPadded obs(maxPlayers);
		return obs.BuildObs(state.players[0], state).size();
	}
}

TEST(AdvancedObsPadded, OneVOneMatchesAdvancedObs) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(1, 1);
	RLGC::GameState state(arena.get());

	RLGC::AdvancedObs advanced;
	RLGC::AdvancedObsPadded padded(1);
	for (const RLGC::Player& player : state.players) {
		const RLGC::FList expected = advanced.BuildObs(player, state);
		const RLGC::FList actual = padded.BuildObs(player, state);
		ASSERT_EQ(actual.size(), expected.size());
		for (size_t i = 0; i < expected.size(); i++)
			EXPECT_FLOAT_EQ(actual[i], expected[i]) << "index " << i;
	}
}

TEST(AdvancedObsPadded, SizeIsConstantAcrossTeamSizes) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int maxPlayers = 3;
	const size_t oneVOne = PaddedObsSize(maxPlayers, 1, 1);
	EXPECT_EQ(PaddedObsSize(maxPlayers, 2, 2), oneVOne);
	EXPECT_EQ(PaddedObsSize(maxPlayers, 3, 3), oneVOne);
	EXPECT_EQ(PaddedObsSize(maxPlayers, 1, 2), oneVOne);
}

TEST(AdvancedObsPadded, TooManyPlayersFails) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(2, 2);
	RLGC::GameState state(arena.get());
	RLGC::AdvancedObsPadded obs(1);
	EXPECT_ANY_THROW(obs.BuildObs(state.players[0], state));
}

TEST(AdvancedObsPadded, NonPositiveMaxPlayersFails) {
	EXPECT_ANY_THROW(RLGC::AdvancedObsPadded(0));
}

TEST(AdvancedObsPadded, BuildObsIntoMatchesBuildObs) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	std::unique_ptr<RocketSim::Arena> arena = MakeArena(2, 2);
	RLGC::GameState state(arena.get());
	RLGC::AdvancedObsPadded obs(3);

	const RLGC::FList expected = obs.BuildObs(state.players[1], state);
	RLGC::FList actual = { 99.f };
	obs.BuildObsInto(state.players[1], state, actual);
	ASSERT_EQ(actual, expected);
}

TEST(StockObsBuilders, RefuseHoopsAndMismatchedPadCounts) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_HOOPS_MESHES();

	std::unique_ptr<RocketSim::Arena> hoopsArena(RocketSim::Arena::Create(RocketSim::GameMode::HOOPS));
	hoopsArena->AddCar(RocketSim::Team::BLUE);
	hoopsArena->AddCar(RocketSim::Team::ORANGE);
	hoopsArena->ResetToRandomKickoff(7);
	const RLGC::GameState hoopsState(hoopsArena.get());

	std::unique_ptr<RocketSim::Arena> soccarArena = MakeArena(1, 1);
	RLGC::GameState truncatedSoccarState(soccarArena.get());
	truncatedSoccarState.boostPads.resize(10);
	truncatedSoccarState.boostPadsInv.resize(10);

	RLGC::GameState dropshotState(soccarArena.get());
	dropshotState.gameMode = RocketSim::GameMode::DROPSHOT;
	dropshotState.boostPads.clear();
	dropshotState.boostPadsInv.clear();
	dropshotState.boostPadTimers.clear();
	dropshotState.boostPadTimersInv.clear();

	struct BuilderCase {
		const char* label;
		std::function<std::unique_ptr<RLGC::ObsBuilder>()> make;
	};

	const BuilderCase builders[] = {
		{"DefaultObs", [] { return std::make_unique<RLGC::DefaultObs>(); }},
		{"DefaultObsPaddedV1", [] { return std::make_unique<RLGC::DefaultObsPaddedV1>(2); }},
		{"DefaultObsPadded", [] { return std::make_unique<RLGC::DefaultObsPadded>(2); }},
		{"AdvancedObs", [] { return std::make_unique<RLGC::AdvancedObs>(); }},
		{"AdvancedObsPaddedV1", [] { return std::make_unique<RLGC::AdvancedObsPaddedV1>(2); }},
		{"AdvancedObsPadded", [] { return std::make_unique<RLGC::AdvancedObsPadded>(2); }},
	};

	const struct StateCase {
		const char* label;
		const RLGC::GameState* state;
	} states[] = {
		{"hoops", &hoopsState},
		{"dropshot", &dropshotState},
		{"truncated soccar", &truncatedSoccarState},
	};

	for (const BuilderCase& builderCase : builders) {
		for (const StateCase& stateCase : states) {
			SCOPED_TRACE(std::string(builderCase.label) + " / " + stateCase.label);
			std::unique_ptr<RLGC::ObsBuilder> obs = builderCase.make();
			RLGC::FList buffer;

			EXPECT_THROW(obs->BuildObs(stateCase.state->players[0], *stateCase.state), std::runtime_error);
			EXPECT_THROW(obs->BuildObsInto(stateCase.state->players[0], *stateCase.state, buffer), std::runtime_error);
		}
	}

	// EntityObs supports Hoops (20 pads zero-padded to 34) and still refuses Dropshot and truncated pad vectors.
	RLGC::GameState truncatedHoopsState = hoopsState;
	truncatedHoopsState.boostPads.resize(10);
	truncatedHoopsState.boostPadsInv.resize(10);

	const StateCase entityRefused[] = {
		{"dropshot", &dropshotState},
		{"truncated soccar", &truncatedSoccarState},
		{"truncated hoops", &truncatedHoopsState},
	};

	for (const StateCase& stateCase : entityRefused) {
		SCOPED_TRACE(std::string("EntityObs / ") + stateCase.label);
		RocketForge::EntityObs obs(2);
		RLGC::FList buffer;

		EXPECT_THROW(obs.BuildObs(stateCase.state->players[0], *stateCase.state), std::runtime_error);
		EXPECT_THROW(obs.BuildObsInto(stateCase.state->players[0], *stateCase.state, buffer), std::runtime_error);
	}
}

TEST(EntityObs, BuildsFixedWidthHoopsObservationsWithMirroredPadsAndZeroPadding) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_HOOPS_MESHES();

	constexpr int MAX_TEAM_SIZE = 2;
	constexpr int HOOPS_PADS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT_HOOPS;
	constexpr int SOCCAR_PADS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT;
	constexpr int PADS_OFFSET = RocketForge::EntityObsLayout::SELF - SOCCAR_PADS;

	std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::HOOPS));
	arena->AddCar(RocketSim::Team::BLUE);
	arena->AddCar(RocketSim::Team::ORANGE);
	arena->ResetToRandomKickoff(7);

	const std::vector<RocketSim::BoostPad*>& pads = arena->GetBoostPads();
	ASSERT_EQ(pads.size(), static_cast<size_t>(HOOPS_PADS));

	for (int i = 0; i < HOOPS_PADS; i++) {
		RocketSim::BoostPadState padState;
		padState.isActive = (i % 2 == 0);
		padState.cooldown = padState.isActive ? 0.f : 0.15f * static_cast<float>(i + 1);
		pads[i]->SetState(padState);
	}

	const RLGC::GameState state(arena.get());
	RocketForge::EntityObs obs(MAX_TEAM_SIZE);
	obs.Reset(state);

	for (const RLGC::Player& player : state.players) {
		SCOPED_TRACE(player.team == RocketSim::Team::BLUE ? "blue" : "orange");
		const bool invert = player.team == RocketSim::Team::ORANGE;
		const RLGC::FList row = obs.BuildObs(player, state);
		RLGC::FList into = {99.f};
		obs.BuildObsInto(player, state, into);

		ASSERT_EQ(row, into);
		ASSERT_EQ(row.size(), static_cast<size_t>(RocketForge::EntityObsLayout::Width(MAX_TEAM_SIZE)));

		const std::vector<bool>& active = state.GetBoostPads(invert);
		const std::vector<float>& timers = state.GetBoostPadTimers(invert);

		for (int i = 0; i < HOOPS_PADS; i++) {
			const float expected = active[i] ? 1.f : 1.f / (1.f + timers[i]);
			EXPECT_NEAR(row[PADS_OFFSET + i], expected, 1e-5f) << "pad " << i;
		}

		for (int i = HOOPS_PADS; i < SOCCAR_PADS; i++)
			EXPECT_FLOAT_EQ(row[PADS_OFFSET + i], 0.f) << "padding slot " << i;
	}
}
