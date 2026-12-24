#include <gtest/gtest.h>

#include <RLGymCPP/Rewards/CommonRewards.h>

#include <vector>

using namespace RLGC;

namespace {
	/** Players alternate blue and orange, so even indices are teammates. */
	GameState MakeTeamState(int count) {
		GameState state;

		for (int i = 0; i < count; i++) {
			Player player = {};
			player.index = i;
			player.carId = i + 1;
			player.team = i % 2 ? Team::ORANGE : Team::BLUE;
			state.players.push_back(player);
		}

		return state;
	}

	std::vector<float> Evaluate(Reward& reward, const GameState& state) {
		std::vector<float> out;
		reward.GetAllRewardsInto(state, false, out);
		return out;
	}
}

TEST(TeamSpacingPenalty, ScalesWithDistanceToTheNearestTeammate) {
	GameState state = MakeTeamState(5);
	state.players[0].pos = Vec(0, 0, 0);
	state.players[2].pos = Vec(250, 0, 0);
	state.players[4].pos = Vec(1500, 0, 0);

	// An opponent on top of a car doesn't count.
	state.players[1].pos = Vec(0, 0, 0);
	state.players[3].pos = Vec(5000, 0, 0);

	const float minDistance = 1000.f;
	TeamSpacingPenalty penalty(minDistance);
	const std::vector<float> rewards = Evaluate(penalty, state);

	EXPECT_FLOAT_EQ(rewards[0], -0.75f);
	EXPECT_FLOAT_EQ(rewards[2], -0.75f);
	EXPECT_FLOAT_EQ(rewards[4], 0.f);
	EXPECT_FLOAT_EQ(rewards[1], 0.f);
	EXPECT_FLOAT_EQ(rewards[3], 0.f);
}

TEST(TeamSpacingPenalty, DemolishedCarsNeitherGiveNorReceiveIt) {
	GameState state = MakeTeamState(4);
	state.players[0].pos = Vec(0, 0, 0);
	state.players[2].pos = Vec(100, 0, 0);
	state.players[2].isDemoed = true;

	TeamSpacingPenalty penalty;
	const std::vector<float> rewards = Evaluate(penalty, state);

	EXPECT_FLOAT_EQ(rewards[0], 0.f);
	EXPECT_FLOAT_EQ(rewards[2], 0.f);
}

namespace {
	/** Both blue cars touch the ball while driving straight at it; player 2 is demolished on that step. */
	GameState MakeDemolishedTouchState() {
		GameState state = MakeTeamState(4);
		state.ball.pos = Vec(1000, 0, 0);

		for (int i : {0, 2}) {
			state.players[i].ballTouchedStep = true;
			state.players[i].pos = Vec(0, 0, 0);
			state.players[i].vel = Vec(CommonValues::CAR_MAX_SPEED, 0, 0);
		}

		state.players[2].isDemoed = true;
		return state;
	}
}

TEST(PlayerRewards, DemolishedCarsGetNoTouchOrVelocityToBall) {
	const GameState state = MakeDemolishedTouchState();

	TouchBallReward touch;
	VelocityPlayerToBallReward velocity;
	const std::vector<float> touchRewards = Evaluate(touch, state);
	const std::vector<float> velocityRewards = Evaluate(velocity, state);

	EXPECT_FLOAT_EQ(touchRewards[0], 1.f);
	EXPECT_FLOAT_EQ(velocityRewards[0], 1.f);
	EXPECT_FLOAT_EQ(touchRewards[2], 0.f);
	EXPECT_FLOAT_EQ(velocityRewards[2], 0.f);
}
