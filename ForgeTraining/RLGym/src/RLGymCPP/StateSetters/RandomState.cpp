#include "RandomState.h"
#include "../Math.h"

using RocketSim::Math::RandFloat;
using RLGC::Math::RandVec;

Vec RandNormVec() {
	return RandVec(Vec(-1, -1, -1), Vec(1, 1, 1)).Normalized();
}

void RLGC::RandomState::ResetArena(Arena* arena) {
	
	// Reset boost pads and everything
	arena->ResetToRandomKickoff();

	const bool hoops = arena->gameMode == GameMode::HOOPS;

	constexpr float SOCCAR_X_MAX = 3500;
	constexpr float SOCCAR_Y_MAX = 4000;
	constexpr float SOCCAR_Z_MAX = 1820;

	// Stay inside the Hoops walls and in front of the hoop rim (|y| ~= 2282) so resets never spawn scored or inside the net.
	constexpr float HOOPS_X_MAX = 2500;
	constexpr float HOOPS_Y_MAX = 2150;
	constexpr float HOOPS_Z_MAX = 1600;

	constexpr float CAR_Z_MIN = 150;
	constexpr float PITCH_MAX = M_PI / 2;
	constexpr float YAW_MAX = M_PI;
	constexpr float ROLL_MAX = M_PI;
	constexpr float ANGVEL_MAX = 5.5f;

	const float xMax = hoops ? HOOPS_X_MAX : SOCCAR_X_MAX;
	const float yMax = hoops ? HOOPS_Y_MAX : SOCCAR_Y_MAX;
	const float zMax = hoops ? HOOPS_Z_MAX : SOCCAR_Z_MAX;
	const float ballMinZ = hoops ? arena->GetMutatorConfig().ballRadius : CommonValues::BALL_RADIUS;

	{ // Randomize ball
		BallState bs = {};
		bs.pos = Math::RandVec(Vec(-xMax, -yMax, ballMinZ), Vec(xMax, yMax, zMax));
		if (randBallSpeed) {
			bs.vel = RandNormVec() * RandFloat(0, 4000);
			bs.angVel = Math::RandVec(Vec(-4, -4, -4), Vec(4, 4, 4));
		}
		arena->ball->SetState(bs);
	}

	for (Car* car : arena->_cars) { // Randomize cars
		CarState cs = {};
		cs.pos = Math::RandVec(Vec(-xMax, -yMax, CAR_Z_MIN), Vec(xMax, yMax, zMax));

		if (randCarSpeed) {
			Vec randVelDir = Math::RandVec(Vec(-1, -1, -1), Vec(1, 1, 1)).Normalized();
			cs.vel = RandNormVec() * RandFloat(0, RLConst::CAR_MAX_SPEED);
			cs.angVel = RandNormVec() * ANGVEL_MAX;
		}

		Angle angle = Angle(RandFloat(-YAW_MAX, YAW_MAX), RandFloat(-PITCH_MAX, PITCH_MAX), RandFloat(-ROLL_MAX, ROLL_MAX));

		bool onGround = carsOnGround ? true : (RandFloat() > 0.5);
		if (onGround) {
			cs.pos.z = 17;
			angle.pitch = angle.roll = 0;
			cs.vel.z = 0;
			cs.angVel = {};
		}

		// A default car state is on the ground, which the observation and the action mask of the first step would show.
		cs.isOnGround = cs.obsOnGround = cs.wasOnGroundDuringStep = onGround;

		cs.rotMat = angle.ToRotMat();

		cs.boost = RandFloat(0, 100);

		car->SetState(cs);
	}
}