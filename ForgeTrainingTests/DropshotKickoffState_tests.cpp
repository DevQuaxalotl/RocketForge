#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RLGymCPP/StateSetters/DropshotKickoffState.h>
#include <RocketSim/Includes.h>
#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

using namespace RocketSim;
using RLGC::DropshotKickoffState;

namespace {
	DropshotTilesState SideStates(uint8_t blue, uint8_t orange) {
		DropshotTilesState tiles;

		for (int tile = 0; tile < RLConst::Dropshot::NUM_TILES_PER_TEAM; tile++) {
			tiles.states[(int)Team::BLUE][tile].damageState = blue;
			tiles.states[(int)Team::ORANGE][tile].damageState = orange;
		}

		return tiles;
	}

	/** Every tile of `team` has the given state. */
	bool SideIs(const DropshotTilesState& tiles, Team team, uint8_t state) {
		for (const DropshotTileState& tile : tiles.states[(int)team])
			if (tile.damageState != state)
				return false;

		return true;
	}

	/** Drops the ball through `conceding`'s floor, which must already be broken, and steps until the goal. */
	bool ScoreAgainst(Arena& arena, Team conceding) {
		const float sideY = conceding == Team::BLUE ? -2500.f : 2500.f;
		const float dropHeight = 400, dropSpeed = 1000;
		const int maxTicks = 240;

		BallState ball;
		ball.pos = Vec(0, sideY, dropHeight);
		ball.vel = Vec(0, 0, -dropSpeed);
		arena.ball->SetState(ball);

		for (int tick = 0; tick < maxTicks && !arena.IsBallScored(); tick++)
			arena.Step(1);

		return arena.IsBallScored();
	}
}

class DropshotKickoffStateEngines : public ::testing::TestWithParam<EngineId> {
protected:
	void SetUp() override {
		ROCKETFORGE_REQUIRE_ROCKETSIM();
		ROCKETFORGE_REQUIRE_DROPSHOT_MESHES();
		ROCKETFORGE_REQUIRE_ENGINE(GetParam());
	}

	std::unique_ptr<Arena> MakeOneVsOne() {
		ArenaConfig config;
		config.engine = GetParam();
		std::unique_ptr<Arena> arena(Arena::Create(GameMode::DROPSHOT, config));
		arena->AddCar(Team::BLUE);
		arena->AddCar(Team::ORANGE);
		arena->ResetToRandomKickoff();
		return arena;
	}

	/** After a reset, the ball waits at the center for the kickoff. */
	void ExpectKickoff(Arena& arena) {
		const float centerTolerance = 1;
		const BallState ball = arena.ball->GetState();

		EXPECT_FALSE(arena.IsBallScored());
		EXPECT_NEAR(ball.pos.x, 0, centerTolerance);
		EXPECT_NEAR(ball.pos.y, 0, centerTolerance);
	}
};

TEST_P(DropshotKickoffStateEngines, GoalRepairsOnlyTheConcedingFloor) {
	const float neverNewMatch = 0;

	for (Team conceding : {Team::BLUE, Team::ORANGE}) {
		SCOPED_TRACE((int)conceding);
		const Team scoring = conceding == Team::BLUE ? Team::ORANGE : Team::BLUE;
		std::unique_ptr<Arena> arena = MakeOneVsOne();
		DropshotKickoffState setter(neverNewMatch);

		// The conceding floor is open so the ball can fall through; the scoring team's floor is damaged.
		DropshotTilesState tiles = SideStates(DropshotTileState::STATE_DAMAGED, DropshotTileState::STATE_DAMAGED);

		for (DropshotTileState& tile : tiles.states[(int)conceding])
			tile.damageState = DropshotTileState::STATE_BROKEN;

		arena->SetDropshotTilesState(tiles);
		ASSERT_TRUE(ScoreAgainst(*arena, conceding));

		setter.ResetArena(arena.get());
		const DropshotTilesState after = arena->GetDropshotTilesState();

		EXPECT_TRUE(SideIs(after, conceding, DropshotTileState::STATE_FULL));
		EXPECT_TRUE(SideIs(after, scoring, DropshotTileState::STATE_DAMAGED));
		ExpectKickoff(*arena);
	}
}

TEST_P(DropshotKickoffStateEngines, NewMatchRepairsBothFloors) {
	const float alwaysNewMatch = 1;
	std::unique_ptr<Arena> arena = MakeOneVsOne();
	DropshotKickoffState setter(alwaysNewMatch);

	arena->SetDropshotTilesState(SideStates(DropshotTileState::STATE_BROKEN, DropshotTileState::STATE_DAMAGED));
	ASSERT_TRUE(ScoreAgainst(*arena, Team::BLUE));

	setter.ResetArena(arena.get());
	const DropshotTilesState after = arena->GetDropshotTilesState();

	EXPECT_TRUE(SideIs(after, Team::BLUE, DropshotTileState::STATE_FULL));
	EXPECT_TRUE(SideIs(after, Team::ORANGE, DropshotTileState::STATE_FULL));
	ExpectKickoff(*arena);
}

TEST_P(DropshotKickoffStateEngines, EpisodeWithoutAGoalKeepsBothFloors) {
	const float alwaysNewMatch = 1;
	std::unique_ptr<Arena> arena = MakeOneVsOne();
	DropshotKickoffState setter(alwaysNewMatch);

	// A new match only follows a goal, so even a certain chance leaves a timed-out floor alone.
	const DropshotTilesState tiles = SideStates(DropshotTileState::STATE_DAMAGED, DropshotTileState::STATE_BROKEN);
	arena->SetDropshotTilesState(tiles);
	const int playTicks = 120;
	arena->Step(playTicks);
	ASSERT_FALSE(arena->IsBallScored());

	setter.ResetArena(arena.get());
	const DropshotTilesState after = arena->GetDropshotTilesState();

	EXPECT_TRUE(SideIs(after, Team::BLUE, DropshotTileState::STATE_DAMAGED));
	EXPECT_TRUE(SideIs(after, Team::ORANGE, DropshotTileState::STATE_BROKEN));
	ExpectKickoff(*arena);
}

TEST_P(DropshotKickoffStateEngines, SeededSkillKickoffsRestoreTheFloorAndRelaunchOnReuse) {
	using namespace RocketForge;
	constexpr int TEAM_SIZE = 1;
	constexpr int AFTER_LAUNCH_TICKS = 60;
	const std::vector<uint64_t> seeds = {42, 42};
	const auto starts =
		SamplePolicyMatchStartStates(PolicyMatchStartType::Kickoff, TEAM_SIZE, CAR_CONFIG_OCTANE, seeds, GetParam(), GameMode::DROPSHOT);
	ASSERT_EQ(starts.size(), seeds.size());
	ASSERT_TRUE(starts.front().dropshotTiles);
	ASSERT_EQ(starts.front().cars.size(), 2u);
	ASSERT_EQ(starts.back().cars.size(), starts.front().cars.size());

	for (size_t i = 0; i < starts.front().cars.size(); i++) {
		const Vec pos = starts.front().cars[i].state.pos;
		ASSERT_NEAR(pos.Dist(starts.back().cars[i].state.pos), 0, 1e-4);
		const auto& spawns = RLConst::CAR_SPAWN_LOCATIONS_DROPSHOT;
		const auto matches = [&](const RLConst::CarSpawnPos& spawn) {
			constexpr float FUZZ_TOLERANCE = 1.f;

			return std::abs(std::abs(pos.y) - std::abs(spawn.y)) < FUZZ_TOLERANCE;
		};

		ASSERT_TRUE(std::any_of(std::begin(spawns), std::end(spawns), matches));
	}

	auto arena = MakeOneVsOne();
	const auto damaged = SideStates(DropshotTileState::STATE_DAMAGED, DropshotTileState::STATE_BROKEN);
	arena->SetDropshotTilesState(damaged);
	const auto saved = CapturePolicyMatchSnapshot(arena.get());

	for (const auto& start : starts) {
		ApplyPolicyMatchSnapshot(arena.get(), start);
		const auto floor = arena->GetDropshotTilesState();
		ASSERT_TRUE(SideIs(floor, Team::BLUE, DropshotTileState::STATE_FULL));
		ASSERT_TRUE(SideIs(floor, Team::ORANGE, DropshotTileState::STATE_FULL));
		arena->Step(AFTER_LAUNCH_TICKS);
		ASSERT_GT(arena->ball->GetState().vel.z, 0);
		arena->SetDropshotTilesState(damaged);
	}

	arena->SetDropshotTilesState({});
	ApplyPolicyMatchSnapshot(arena.get(), saved);
	ASSERT_TRUE(SideIs(arena->GetDropshotTilesState(), Team::BLUE, DropshotTileState::STATE_DAMAGED));
	ASSERT_TRUE(SideIs(arena->GetDropshotTilesState(), Team::ORANGE, DropshotTileState::STATE_BROKEN));
}

TEST_P(DropshotKickoffStateEngines, RefusesOtherModes) {
	ArenaConfig config;
	config.engine = GetParam();
	std::unique_ptr<Arena> arena(Arena::Create(GameMode::SOCCAR, config));
	DropshotKickoffState setter;

	EXPECT_THROW(setter.ResetArena(arena.get()), std::runtime_error);
}

INSTANTIATE_TEST_SUITE_P(Engines, DropshotKickoffStateEngines, ::testing::Values(EngineId::V2, EngineId::V3), [](const auto& info) {
	return info.param == EngineId::V2 ? "V2" : "V3";
});
