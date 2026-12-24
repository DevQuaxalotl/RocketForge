#include <gtest/gtest.h>
#include "TestSupport.h"

#include <DropshotMetrics.h>
#include <RLGymCPP/Gamestates/DropshotTileLayout.h>

using namespace RocketForge;
using namespace RLGC;

namespace {
	constexpr int ORANGE_START = RLConst::Dropshot::NUM_TILES_PER_TEAM;
	constexpr double EPSILON = 1e-6;
	constexpr bool PLAYING = false;
	constexpr bool TERMINAL = true;
	constexpr size_t ARENA = 0;

	GameState Floor(int players) {
		GameState state;
		state.gameMode = GameMode::DROPSHOT;
		state.players.resize(players);
		state.dropshotTiles.resize(DropshotTileLayout::TILE_AMOUNT);
		state.deltaTime = 0.5f;

		for (int i = 0; i < players; i++) {
			state.players[i].ballTouchedStep = false;
			state.players[i].team = i % 2 ? Team::ORANGE : Team::BLUE;
		}

		return state;
	}
}

TEST(DropshotMetrics, CreditsDelayedDamageAndWeightsRatesByElapsedTime) {
	DropshotMetrics metrics;
	Report report;
	GameState start = Floor(2);
	start.dropshotTiles[ORANGE_START] = DropshotTileState::STATE_DAMAGED;

	GameState touch = start;
	touch.prev = &start;
	touch.players.front().ballTouchedStep = true;
	touch.ball.dsInfo.chargeLevel = 2;
	metrics.Observe(ARENA, touch, PLAYING);
	metrics.Flush(report);

	GameState impact = start;
	impact.prev = &touch;
	impact.dropshotTiles[ORANGE_START] = DropshotTileState::STATE_BROKEN;
	impact.dropshotTiles[ORANGE_START + 1] = DropshotTileState::STATE_DAMAGED;
	metrics.Observe(ARENA, impact, PLAYING);
	metrics.Flush(report);
	report.Finish();

	ASSERT_NEAR(report["Player1v1/Tiles Damaged Per Minute"], 60, EPSILON);
	ASSERT_NEAR(report["Player1v1/Tiles Broken Per Minute"], 60, EPSILON);
	ASSERT_NEAR(report["Player1v1/Damage Per Touch"], 2, EPSILON);
	ASSERT_NEAR(report["Player1v1/Tiles Damaged Per Impact"], 2, EPSILON);
	ASSERT_NEAR(report["Player1v1/Average Impact Charge"], 2, EPSILON);
	ASSERT_NEAR(report["Debug/Dropshot Charge 2 Impact Share 1v1"], 1, EPSILON);
}

TEST(DropshotMetrics, TimesEachFloorAcrossKickoffsAndOmitsUnknownStarts) {
	DropshotMetrics metrics;
	Report report;
	GameState start = Floor(4);
	start.dropshotTiles[0] = DropshotTileState::STATE_BROKEN;
	start.dropshotTiles[1] = DropshotTileState::STATE_BROKEN;
	start.dropshotTiles[ORANGE_START] = DropshotTileState::STATE_DAMAGED;

	GameState impact = start;
	impact.prev = &start;
	impact.dropshotTiles[ORANGE_START] = DropshotTileState::STATE_BROKEN;
	metrics.Observe(ARENA, impact, TERMINAL);
	metrics.Flush(report);

	GameState goal = impact;
	goal.prev = &impact;
	goal.goalScored = true;
	goal.ball.pos.y = 1000;
	metrics.Observe(ARENA, goal, TERMINAL);
	metrics.Flush(report);
	report.Finish();

	ASSERT_NEAR(report["Player2v2/Open Tiles When Scoring"], 1, EPSILON);
	ASSERT_NEAR(report["Player2v2/Own Open Tiles When Scoring"], 2, EPSILON);
	ASSERT_NEAR(report["Player2v2/Time From First Hole To Goal"], 0.5, EPSILON);
	ASSERT_NEAR(report["Gameplay/Goals Per Minute 2v2"], 60, EPSILON);
	ASSERT_FALSE(report.Has("Player2v2/Damage Per Touch"));

	Report next;
	goal.prev = &start;
	goal.ball.pos.y = -1000;
	goal.dropshotTiles = start.dropshotTiles;
	metrics.Observe(ARENA, goal, TERMINAL);
	metrics.Flush(next);
	next.Finish();

	ASSERT_FALSE(next.Has("Player2v2/Time From First Hole To Goal"));
	ASSERT_FALSE(next.Has("Player2v2/Tiles Damaged Per Impact"));
	ASSERT_NEAR(next["Player2v2/Tiles Broken Per Minute"], 0, EPSILON);
}

TEST(DropshotMetrics, KeepsArenasSeparateAndExcludesOtherModes) {
	DropshotMetrics metrics;
	Report report;
	GameState start = Floor(6);
	GameState touch = start;
	touch.prev = &start;
	touch.players.front().ballTouchedStep = true;
	metrics.Observe(ARENA, touch, PLAYING);

	GameState impact = start;
	impact.prev = &start;
	impact.dropshotTiles[ORANGE_START] = DropshotTileState::STATE_DAMAGED;
	constexpr size_t OTHER_ARENA = 1;
	metrics.Observe(OTHER_ARENA, impact, TERMINAL);
	impact.dropshotTiles = start.dropshotTiles;
	impact.dropshotTiles[0] = DropshotTileState::STATE_DAMAGED;
	metrics.Observe(ARENA, impact, TERMINAL);
	metrics.Flush(report);
	report.Finish();

	ASSERT_TRUE(report.Has("Player3v3/Damage Per Touch"));
	ASSERT_NEAR(report["Player3v3/Damage Per Touch"], 0, EPSILON);

	Report soccar;
	impact.gameMode = GameMode::SOCCAR;
	metrics.Observe(ARENA, impact, TERMINAL);
	metrics.Flush(soccar);
	soccar.Finish();
	ASSERT_TRUE(soccar.data.empty());
}

TEST(DropshotMetrics, SeparatesUnevenTeamsFromEvenOnes) {
	DropshotMetrics metrics;
	Report report;
	GameState start = Floor(4);
	GameState even = start;
	even.prev = &start;
	metrics.Observe(ARENA, even, TERMINAL);

	// Either team can be the larger one.
	GameState uneven = even;
	uneven.players[0].team = Team::ORANGE;
	uneven.dropshotTiles[ORANGE_START] = DropshotTileState::STATE_DAMAGED;
	metrics.Observe(ARENA, uneven, TERMINAL);
	metrics.Flush(report);
	report.Finish();

	ASSERT_NEAR(report["Player2v2/Tiles Damaged Per Minute"], 0, EPSILON);
	ASSERT_NEAR(report["Player3v1/Tiles Damaged Per Minute"], 120, EPSILON);
}

TEST(DropshotMetrics, SeparatesAReboundFromTheTouchThatDamagedTheFloor) {
	DropshotMetrics metrics;
	Report report;
	GameState start = Floor(2);
	GameState state = start;
	state.prev = &start;
	state.lastTickCount = 8;
	state.ball.dsInfo.hasDamaged = true;
	state.ball.dsInfo.lastDamageTick = 4;
	state.players[0].ballTouchedStep = true;
	state.players[0].ballHitInfo.tickCountWhenHit = 2;
	state.players[1].ballTouchedStep = true;
	state.players[1].ballHitInfo.tickCountWhenHit = 6;
	state.dropshotTiles[ORANGE_START] = DropshotTileState::STATE_DAMAGED;
	state.dropshotTiles[ORANGE_START + 1] = DropshotTileState::STATE_DAMAGED;
	metrics.Observe(ARENA, state, TERMINAL);
	metrics.Flush(report);
	report.Finish();

	ASSERT_NEAR(report["Player1v1/Damage Per Touch"], 1, EPSILON);
	ASSERT_NEAR(report["Player1v1/Average Impact Charge"], 2, EPSILON);
}
