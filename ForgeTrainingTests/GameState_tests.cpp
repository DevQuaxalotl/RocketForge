#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RLGymCPP/Gamestates/DropshotTileLayout.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RocketSim/Includes.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace RocketSim;
using RLGC::DropshotTileLayout::GetEngineTile;
using RLGC::DropshotTileLayout::GetTileLocation;
using RLGC::DropshotTileLayout::TILE_AMOUNT;

TEST(DropshotTileLayout, IsSortedByYThenXAndMirrorsThroughTheCenter) {
	// Tiles in one row share a y; the rows are hundreds of units apart.
	const float sameRowY = 1;
	const float mirrorTolerance = 0.01f;
	std::set<std::pair<int, int>> engineTiles;

	for (int i = 0; i < TILE_AMOUNT; i++) {
		SCOPED_TRACE(i);
		const Vec location = GetTileLocation(i);
		const Vec mirror = GetTileLocation(TILE_AMOUNT - 1 - i);

		EXPECT_NEAR(location.x, -mirror.x, mirrorTolerance);
		EXPECT_NEAR(location.y, -mirror.y, mirrorTolerance);
		EXPECT_EQ(location.y < 0, i < TILE_AMOUNT / 2);

		if (i > 0) {
			const Vec previous = GetTileLocation(i - 1);
			const bool sameRow = std::abs(location.y - previous.y) < sameRowY;
			EXPECT_TRUE(sameRow ? location.x > previous.x : location.y > previous.y);
		}

		engineTiles.insert({GetEngineTile(i).team, GetEngineTile(i).index});
	}

	EXPECT_EQ(engineTiles.size(), (size_t)TILE_AMOUNT);
}

TEST(CommonValues, HoopsBoostLocationsAreSortedByYThenXAndMirrorThroughTheCenter) {
	constexpr int PAD_AMOUNT = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT_HOOPS;
	const float sameRowY = 1.f;
	const float mirrorTolerance = 0.02f;

	for (int i = 0; i < PAD_AMOUNT; i++) {
		SCOPED_TRACE(i);
		const Vec location = RLGC::CommonValues::BOOST_LOCATIONS_HOOPS[i];
		const Vec mirror = RLGC::CommonValues::BOOST_LOCATIONS_HOOPS[PAD_AMOUNT - 1 - i];

		EXPECT_NEAR(location.x, -mirror.x, mirrorTolerance);
		EXPECT_NEAR(location.y, -mirror.y, mirrorTolerance);
		EXPECT_FLOAT_EQ(location.z, mirror.z);

		if (i > 0) {
			const Vec previous = RLGC::CommonValues::BOOST_LOCATIONS_HOOPS[i - 1];
			const bool sameRow = std::abs(location.y - previous.y) < sameRowY;
			EXPECT_TRUE(sameRow ? location.x > previous.x : location.y > previous.y);
			EXPECT_GT(location.y * 100.f + location.x, previous.y * 100.f + previous.x);
		}
	}
}

class GameStateModes : public ::testing::TestWithParam<EngineId> {
protected:
	void SetUp() override {
		ROCKETFORGE_REQUIRE_ROCKETSIM();
		ROCKETFORGE_REQUIRE_ENGINE(GetParam());
	}

	std::unique_ptr<Arena> MakeOneVsOne(GameMode mode) {
		ArenaConfig config;
		config.engine = GetParam();
		std::unique_ptr<Arena> arena(Arena::Create(mode, config));
		arena->AddCar(Team::BLUE);
		arena->AddCar(Team::ORANGE);
		arena->ResetToRandomKickoff();
		return arena;
	}
};

TEST_P(GameStateModes, DropshotStateHasNoBoostPads) {
	ROCKETFORGE_REQUIRE_DROPSHOT_MESHES();
	std::unique_ptr<Arena> arena = MakeOneVsOne(GameMode::DROPSHOT);

	RLGC::GameState state(arena.get());
	arena->Step(8);
	RLGC::GameState next = state;
	next.UpdateFromArena(arena.get(), std::vector<RLGC::Action>(arena->_cars.size()), &state);

	EXPECT_EQ(next.gameMode, GameMode::DROPSHOT);
	EXPECT_EQ(next.GetBoostLocationAmount(), 0);
	EXPECT_TRUE(next.boostPads.empty());
	EXPECT_TRUE(next.boostPadTimersInv.empty());
	EXPECT_EQ(next.players.size(), 2u);
}

TEST_P(GameStateModes, DropshotTilesFollowTheEngineAndMirrorForOrange) {
	ROCKETFORGE_REQUIRE_DROPSHOT_MESHES();
	std::unique_ptr<Arena> arena = MakeOneVsOne(GameMode::DROPSHOT);

	// Every tile gets a state that depends on its engine team and index, so a misplaced tile shows.
	const int stateAmount = 3;
	DropshotTilesState tiles;

	for (int team = 0; team < RLConst::Dropshot::TEAM_AMOUNT; team++)
		for (int index = 0; index < RLConst::Dropshot::NUM_TILES_PER_TEAM; index++)
			tiles.states[team][index].damageState = (uint8_t)((team + index) % stateAmount);

	arena->SetDropshotTilesState(tiles);
	const RLGC::GameState state(arena.get());

	ASSERT_EQ(state.dropshotTiles.size(), (size_t)TILE_AMOUNT);
	ASSERT_EQ(state.dropshotTilesInv.size(), (size_t)TILE_AMOUNT);

	for (int i = 0; i < TILE_AMOUNT; i++) {
		SCOPED_TRACE(i);
		const RLGC::DropshotTileLayout::EngineTile engineTile = GetEngineTile(i);

		EXPECT_EQ(state.dropshotTiles[i], tiles.states[engineTile.team][engineTile.index].damageState);
		EXPECT_EQ(state.GetDropshotTiles(true)[i], state.dropshotTiles[TILE_AMOUNT - 1 - i]);
	}
}

TEST_P(GameStateModes, BallDroppedOnATileLocationDamagesThatTile) {
	ROCKETFORGE_REQUIRE_DROPSHOT_MESHES();
	ArenaConfig config;
	config.engine = GetParam();
	std::unique_ptr<Arena> arena(Arena::Create(GameMode::DROPSHOT, config));

	// An uncharged ball falling fast enough damages only the tile it lands on.
	// v3 damages only the side opposite the ball's last touch, so the ball carries a touch from the other team.
	// It lands off the tile's center, toward x = 0, so the corner tiles' drops clear the corner walls.
	const float dropHeight = 300, dropSpeed = 1000, inwardOffset = 100;
	const int fallTicks = 30;

	for (int i = 0; i < TILE_AMOUNT; i++) {
		SCOPED_TRACE(i);
		arena->SetDropshotTilesState({});

		const Vec location = GetTileLocation(i);
		const float towardCenterX = location.x > 0 ? -1.f : 1.f;

		BallState ball;
		ball.pos = location + Vec(towardCenterX * inwardOffset, 0, dropHeight);
		ball.vel = Vec(0, 0, -dropSpeed);
		ball.dsInfo.yTargetDir = location.y > 0 ? 1.f : -1.f;
		arena->ball->SetState(ball);
		arena->Step(fallTicks);

		const RLGC::GameState state(arena.get());

		for (int tile = 0; tile < TILE_AMOUNT; tile++) {
			const uint8_t expected = tile == i ? DropshotTileState::STATE_DAMAGED : DropshotTileState::STATE_FULL;
			ASSERT_EQ(state.dropshotTiles[tile], expected) << "tile " << tile;
		}
	}
}

TEST_P(GameStateModes, GoalCountsWhenTheBallLeavesItBeforeTheStepEnds) {
	std::unique_ptr<Arena> arena = MakeOneVsOne(GameMode::SOCCAR);
	BallState shot;
	shot.pos = Vec(0, 4900, 300);
	shot.vel = Vec(0, 4000, 0);
	arena->ball->SetState(shot);

	const std::vector<RLGC::Action> actions(arena->_cars.size());
	RLGC::GameState start(arena.get());
	EXPECT_FALSE(start.goalScored);

	const int stepTicks = 240;
	arena->Step(stepTicks);
	ASSERT_FALSE(arena->IsBallScored());

	RLGC::GameState scored = start;
	scored.UpdateFromArena(arena.get(), actions, &start);
	EXPECT_TRUE(scored.goalScored);

	// The next step starts after the goal, and a state built from the arena alone only sees the ball now.
	arena->Step(1);
	RLGC::GameState after = scored;
	after.UpdateFromArena(arena.get(), actions, &scored);
	EXPECT_FALSE(after.goalScored);
	EXPECT_FALSE(RLGC::GameState(arena.get()).goalScored);
}

TEST_P(GameStateModes, LastTouchIsTheLatestOneWhicheverCarComesFirst) {
	const int stepTicks = 8;

	for (const int latestCar : {0, 1}) {
		SCOPED_TRACE(latestCar);
		std::unique_ptr<Arena> arena = MakeOneVsOne(GameMode::SOCCAR);
		RLGC::GameState before(arena.get());
		arena->Step(stepTicks);
		const std::vector<Car*> cars(arena->_cars.begin(), arena->_cars.end());

		for (int i = 0; i < static_cast<int>(cars.size()); i++) {
			CarState state = cars[i]->GetState();
			state.ballHitInfo.isValid = true;
			state.ballHitInfo.tickCountWhenHit = arena->tickCount - (i == latestCar ? 1 : 4);
			cars[i]->SetState(state);
		}

		RLGC::GameState after = before;
		after.UpdateFromArena(arena.get(), std::vector<RLGC::Action>(cars.size()), &before);
		EXPECT_EQ(after.lastTouchCarID, static_cast<int>(cars[latestCar]->id));
	}
}

/** Checks the field helpers against where v3 stops a ball, so a mode can't be given another mode's field. */
TEST(GameStateField, WallsAndCeilingAreWhereTheSimulatorStopsTheBall) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_ENGINE(EngineId::V3);
	ROCKETFORGE_REQUIRE_DROPSHOT_MESHES();
	ROCKETFORGE_REQUIRE_HOOPS_MESHES();

	struct Case {
		GameMode mode;

		// backStart is off the center line, clear of goals and hoops.
		Vec sideStart, backStart;
	};

	const Case cases[] = {
		{GameMode::SOCCAR, Vec(0, 0, 1000), Vec(2000, 0, 1000)},
		{GameMode::HEATSEEKER, Vec(0, 0, 1000), Vec(2000, 0, 1000)},
		{GameMode::HOOPS, Vec(0, 0, 1000), Vec(1800, 0, 1000)},
		{GameMode::DROPSHOT, Vec(0, 0, 1000), Vec(0, 0, 1000)},
	};

	const float speed = 2000;
	const int ticks = 400;
	const float tolerance = 25; // More than the ball moves in one tick at this speed

	for (const Case& testCase : cases) {
		SCOPED_TRACE(GAMEMODE_STRS[static_cast<int>(testCase.mode)]);
		ArenaConfig config;
		config.engine = EngineId::V3;
		const std::unique_ptr<Arena> arena(Arena::Create(testCase.mode, config));
		const RLGC::GameState state(arena.get());
		const float radius = arena->GetMutatorConfig().ballRadius;

		const auto farthest = [&](const Vec& from, const Vec& direction) {
			BallState ball;
			ball.pos = from;
			ball.vel = direction * speed;
			arena->ball->SetState(ball);
			float reach = 0;

			for (int tick = 0; tick < ticks; tick++) {
				arena->Step(1);
				reach = std::max(reach, arena->ball->GetState().pos.Dot(direction));
			}

			return reach + radius;
		};

		EXPECT_NEAR(farthest(testCase.sideStart, Vec(1, 0, 0)), state.GetXWall(), tolerance);
		EXPECT_NEAR(farthest(testCase.backStart, Vec(0, 1, 0)), state.GetYWall(), tolerance);
		EXPECT_NEAR(farthest(testCase.sideStart, Vec(0, 0, 1)), state.GetCeiling(), tolerance);
	}
}

TEST(GameStateField, GoalPositionsAreWhereTheBallScores) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_ENGINE(EngineId::V3);
	ROCKETFORGE_REQUIRE_HOOPS_MESHES();

	for (GameMode mode : {GameMode::SOCCAR, GameMode::HEATSEEKER, GameMode::SNOWDAY, GameMode::HOOPS}) {
		for (Team team : {Team::BLUE, Team::ORANGE}) {
			SCOPED_TRACE(std::string(GAMEMODE_STRS[static_cast<int>(mode)]) + (team == Team::BLUE ? " blue" : " orange"));
			ArenaConfig config;
			config.engine = EngineId::V3;
			const std::unique_ptr<Arena> arena(Arena::Create(mode, config));

			// Hoops scores a ball falling through the hoop, the others one that crosses the line below the crossbar.
			const Vec goal = RLGC::GameState(arena.get()).GetGoalPos(team);
			const float towardGoal = team == Team::BLUE ? -1.f : 1.f;
			const bool fallsIn = mode == GameMode::HOOPS;
			const float startDistance = 300;

			BallState ball;
			ball.pos = fallsIn ? goal + Vec(0, 0, startDistance) : goal - Vec(0, towardGoal * startDistance, 0);
			ball.vel = fallsIn ? Vec(0, 0, -1000) : Vec(0, towardGoal * 2000, 0);
			arena->ball->SetState(ball);
			ASSERT_FALSE(arena->IsBallScored());

			const int maxTicks = 120;
			for (int tick = 0; tick < maxTicks && !arena->IsBallScored(); tick++)
				arena->Step(1);

			EXPECT_TRUE(arena->IsBallScored());
			EXPECT_EQ(RS_TEAM_FROM_Y(arena->ball->GetState().pos.y), team);
		}
	}
}

TEST(GameStateField, ModesWithoutGoalsOrWallsRefuseInsteadOfUsingSoccars) {
	RLGC::GameState state;
	state.gameMode = GameMode::DROPSHOT;
	EXPECT_THROW(state.GetGoalPos(Team::BLUE), std::logic_error);

	state.gameMode = GameMode::THE_VOID;
	EXPECT_THROW(state.GetGoalPos(Team::BLUE), std::logic_error);
	EXPECT_THROW(state.GetXWall(), std::logic_error);
	EXPECT_THROW(state.GetYWall(), std::logic_error);
	EXPECT_THROW(state.GetCeiling(), std::logic_error);
}

TEST_P(GameStateModes, SoccarStateHasNoDropshotTiles) {
	std::unique_ptr<Arena> arena = MakeOneVsOne(GameMode::SOCCAR);
	const RLGC::GameState state(arena.get());

	EXPECT_TRUE(state.dropshotTiles.empty());
	EXPECT_TRUE(state.GetDropshotTiles(true).empty());
}

TEST_P(GameStateModes, HoopsBoostPadsFollowTheEngineAndMirrorForOrange) {
	ROCKETFORGE_REQUIRE_HOOPS_MESHES();
	constexpr int PAD_AMOUNT = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT_HOOPS;
	constexpr float SAME_PLACE_DIST_SQ = 10.f;

	std::unique_ptr<Arena> arena = MakeOneVsOne(GameMode::HOOPS);
	const std::vector<BoostPad*>& enginePads = arena->GetBoostPads();
	ASSERT_EQ(enginePads.size(), static_cast<size_t>(PAD_AMOUNT));

	// Assign a unique cooldown to every pad so any misordered or mismatched orange-mirror index is caught.
	std::vector<bool> expectedActive(PAD_AMOUNT, true);
	std::vector<float> expectedCooldown(PAD_AMOUNT, 0.f);

	for (int i = 0; i < PAD_AMOUNT; i++) {
		const Vec target = RLGC::CommonValues::BOOST_LOCATIONS_HOOPS[i];
		BoostPad* matched = nullptr;

		for (BoostPad* candidate : enginePads) {
			if (candidate->config.pos.DistSq2D(target) < SAME_PLACE_DIST_SQ) {
				matched = candidate;
				break;
			}
		}

		ASSERT_NE(matched, nullptr) << "pad " << i;
		expectedActive[i] = (i % 3 == 0);

		// Stay under a small pad's 4-second respawn limit so both engines keep each pad's cooldown distinct.
		expectedCooldown[i] = expectedActive[i] ? 0.f : 0.15f * static_cast<float>(i + 1);

		BoostPadState padState;
		padState.isActive = expectedActive[i];
		padState.cooldown = expectedCooldown[i];
		matched->SetState(padState);
	}

	const RLGC::GameState state(arena.get());
	const bool blueView = false;
	const bool orangeView = true;

	ASSERT_EQ(state.GetBoostLocationAmount(), PAD_AMOUNT);
	ASSERT_EQ(state.GetBoostPads(blueView).size(), static_cast<size_t>(PAD_AMOUNT));
	ASSERT_EQ(state.GetBoostPads(orangeView).size(), static_cast<size_t>(PAD_AMOUNT));
	ASSERT_EQ(state.GetBoostPadTimers(blueView).size(), static_cast<size_t>(PAD_AMOUNT));
	ASSERT_EQ(state.GetBoostPadTimers(orangeView).size(), static_cast<size_t>(PAD_AMOUNT));

	for (int i = 0; i < PAD_AMOUNT; i++) {
		SCOPED_TRACE(i);
		const int mirrored = PAD_AMOUNT - 1 - i;

		EXPECT_EQ(state.GetBoostPads(blueView)[i], expectedActive[i]);
		EXPECT_NEAR(state.GetBoostPadTimers(blueView)[i], expectedCooldown[i], 1e-4f);
		EXPECT_EQ(state.GetBoostPads(orangeView)[i], expectedActive[mirrored]);
		EXPECT_NEAR(state.GetBoostPadTimers(orangeView)[i], expectedCooldown[mirrored], 1e-4f);
	}
}

INSTANTIATE_TEST_SUITE_P(Engines, GameStateModes, ::testing::Values(EngineId::V2, EngineId::V3),
	[](const auto& info) { return info.param == EngineId::V2 ? "V2" : "V3"; });
