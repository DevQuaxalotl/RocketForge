#include <gtest/gtest.h>

#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/Gamestates/GameState.h>

#include <vector>

namespace {
	// About the height of a car resting on the floor.
	constexpr float FLOOR_HEIGHT = 17.f;
	constexpr float HIGH_IN_THE_AIR = 500.f;
	constexpr float FULL_TANK = 100.f;

	const RocketSim::RotMat UPRIGHT = RocketSim::RotMat::GetIdentity();
	const RocketSim::RotMat UPSIDE_DOWN = RocketSim::RotMat(RocketSim::Vec(1, 0, 0), RocketSim::Vec(0, -1, 0), RocketSim::Vec(0, 0, -1));

	/** An airborne car that has used its jump and its flip, so only a turtle recovery could let it jump. */
	RLGC::Player MakeAirborneWithoutFlip(float height, const RocketSim::RotMat& rotation) {
		RLGC::Player player = {};
		player.isOnGround = false;
		player.hasJumped = true;
		player.hasFlipped = true;
		player.boost = FULL_TANK;
		player.pos = RocketSim::Vec(0, 0, height);
		player.rotMat = rotation;
		return player;
	}

	std::vector<uint8_t> MaskFor(RLGC::DefaultAction& parser, const RLGC::Player& player) {
		const RLGC::GameState state = {};
		return parser.GetActionMask(player, state);
	}

	bool AllowsAny(const RLGC::DefaultAction& parser, const std::vector<uint8_t>& mask, bool (*matches)(const RLGC::Action&)) {
		for (size_t i = 0; i < mask.size(); i++) {
			if (mask[i] && matches(parser.actions[i]))
				return true;
		}

		return false;
	}

	bool IsJump(const RLGC::Action& action) {
		return action.jump != 0;
	}

	bool IsBoost(const RLGC::Action& action) {
		return action.boost != 0;
	}

	bool IsJumpAndBoost(const RLGC::Action& action) {
		return action.jump != 0 && action.boost != 0;
	}

	bool IsBoostWithoutJump(const RLGC::Action& action) {
		return action.boost != 0 && action.jump == 0;
	}
}

TEST(DefaultAction, Version1LetsJumpActionsBoostOnAnEmptyTank) {
	RLGC::DefaultActionV1 parser = {};

	RLGC::Player grounded = {};
	grounded.isOnGround = true;
	grounded.boost = 0;
	const std::vector<uint8_t> mask = MaskFor(parser, grounded);

	ASSERT_TRUE(AllowsAny(parser, mask, IsJumpAndBoost));
	ASSERT_FALSE(AllowsAny(parser, mask, IsBoostWithoutJump));
}

TEST(DefaultAction, Version1TurtleRecoveryNeedsWorldContact) {
	RLGC::DefaultActionV1 parser = {};
	RLGC::Player turtled = MakeAirborneWithoutFlip(FLOOR_HEIGHT, UPSIDE_DOWN);
	ASSERT_FALSE(AllowsAny(parser, MaskFor(parser, turtled), IsJump));

	turtled.worldContact.hasContact = true;
	turtled.worldContact.contactNormal = RocketSim::Vec(0, 0, 1);
	ASSERT_TRUE(AllowsAny(parser, MaskFor(parser, turtled), IsJump));
}

TEST(DefaultAction, Version1AirborneCarYawsOnlyWithHandbrake) {
	RLGC::DefaultActionV1 parser = {};
	const std::vector<uint8_t> mask = MaskFor(parser, MakeAirborneWithoutFlip(HIGH_IN_THE_AIR, UPRIGHT));
	bool yawWithHandbrake = false;

	for (size_t i = 0; i < mask.size(); i++) {
		const RLGC::Action& action = parser.actions[i];
		if (!mask[i] || action.yaw == 0 || action.pitch != 0 || action.roll != 0 || action.jump != 0)
			continue;

		ASSERT_NE(action.handbrake, 0);
		yawWithHandbrake = true;
	}

	ASSERT_TRUE(yawWithHandbrake);
}

TEST(DefaultAction, Version1KeepsThePolicyCompatibilityKey) {
	RLGC::DefaultAction parser = {};
	RLGC::DefaultActionV1 version1 = {};

	EXPECT_EQ(version1.GetPolicyCompatibilityKey(), parser.GetPolicyCompatibilityKey());
}

TEST(DefaultAction, EmptyTankMasksJumpActionsThatBoost) {
	RLGC::DefaultAction parser = {};

	RLGC::Player grounded = {};
	grounded.isOnGround = true;
	grounded.boost = 0;
	const std::vector<uint8_t> mask = MaskFor(parser, grounded);

	ASSERT_TRUE(AllowsAny(parser, mask, IsJump));
	ASSERT_FALSE(AllowsAny(parser, mask, IsBoost));
}

TEST(DefaultAction, TurtledCarCanJumpWithoutAFlip) {
	RLGC::DefaultAction parser = {};

	ASSERT_TRUE(AllowsAny(parser, MaskFor(parser, MakeAirborneWithoutFlip(FLOOR_HEIGHT, UPSIDE_DOWN)), IsJump));
	ASSERT_FALSE(AllowsAny(parser, MaskFor(parser, MakeAirborneWithoutFlip(FLOOR_HEIGHT, UPRIGHT)), IsJump));
	ASSERT_FALSE(AllowsAny(parser, MaskFor(parser, MakeAirborneWithoutFlip(HIGH_IN_THE_AIR, UPSIDE_DOWN)), IsJump));
}

TEST(DefaultAction, AirborneCarCanYawWithoutHandbrake) {
	RLGC::DefaultAction parser = {};
	const std::vector<uint8_t> mask = MaskFor(parser, MakeAirborneWithoutFlip(HIGH_IN_THE_AIR, UPRIGHT));

	auto isYawOnly = [](const RLGC::Action& action) {
		return action.yaw != 0 && action.pitch == 0 && action.roll == 0 && action.jump == 0;
	};

	bool yawWithoutHandbrake = false;
	bool yawWithHandbrake = false;
	bool neutralWithHandbrake = false;

	for (size_t i = 0; i < mask.size(); i++) {
		if (!mask[i])
			continue;

		const RLGC::Action& action = parser.actions[i];
		if (isYawOnly(action) && action.handbrake != 0)
			yawWithHandbrake = true;

		if (isYawOnly(action) && action.handbrake == 0)
			yawWithoutHandbrake = true;

		if (action.yaw == 0 && action.pitch == 0 && action.roll == 0 && action.jump == 0 && action.handbrake != 0)
			neutralWithHandbrake = true;
	}

	ASSERT_TRUE(yawWithoutHandbrake);
	ASSERT_FALSE(yawWithHandbrake);
	ASSERT_TRUE(neutralWithHandbrake);
}
