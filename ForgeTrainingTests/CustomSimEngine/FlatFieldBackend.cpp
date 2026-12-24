#include "FlatFieldBackend.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace RocketSim;
using namespace ForgeTests;

using EngineBackend::StepResult;

REGISTER_SIM_ENGINE(FlatFieldBackend::ENGINE_ID, FlatFieldBackend::DISPLAY_NAME, FlatFieldBackend)

namespace {
	constexpr float BALL_RADIUS = RLConst::BALL_COLLISION_RADIUS_SOCCAR;
	constexpr float GOAL_HALF_WIDTH = 892.755f;
	constexpr float GOAL_HEIGHT = 642.775f;
	constexpr float GOAL_DEPTH = 880.f;

	constexpr float THROTTLE_ACCEL = 1600.f;
	constexpr float COAST_DRAG_PER_SECOND = 0.5f;
	constexpr float TURN_RATE = 2.5f;

	// Below this speed a car turns more slowly, so a parked car can't spin in place.
	constexpr float FULL_TURN_SPEED = 500.f;

	// How far from a car's centre its body reaches, as a sphere.
	constexpr float CAR_REACH = 70.f;
	constexpr float HIT_RESTITUTION = 0.4f;
	constexpr float HIT_LIFT = 0.3f;

	constexpr float BUMP_REACH = 2 * CAR_REACH;
	constexpr float BUMP_MIN_CLOSING_SPEED = 300.f;

	const uint32_t NO_CAR = UINT32_MAX;

	bool InGoalMouth(const Vec& pos) {
		return std::abs(pos.x) < GOAL_HALF_WIDTH - BALL_RADIUS && pos.z < GOAL_HEIGHT - BALL_RADIUS;
	}

	// Keeps `pos` within `limit` of zero along one axis, turning the velocity back when it was heading out.
	void BounceAxis(float& pos, float& vel, float limit) {
		if (std::abs(pos) <= limit)
			return;

		pos = std::copysign(limit, pos);

		if (pos * vel > 0)
			vel = -vel * RLConst::BALL_RESTITUTION;
	}

	std::vector<BoostPadConfig> SoccarPads() {
		std::vector<BoostPadConfig> pads;

		for (const Vec& pos : RLConst::BoostPads::LOCS_BIG_SOCCAR)
			pads.push_back({pos, true});

		for (const Vec& pos : RLConst::BoostPads::LOCS_SMALL_SOCCAR)
			pads.push_back({pos, false});

		return pads;
	}
}

FlatFieldBackend::FlatFieldBackend(GameMode mode, const ArenaConfig& config, float tickRate) : _tickTime(1 / tickRate) {
	if (mode != GameMode::SOCCAR)
		throw std::invalid_argument(std::string(DISPLAY_NAME) + " only runs soccar");
	if (config.useCustomBoostPads)
		throw std::invalid_argument(std::string(DISPLAY_NAME) + " has no custom boost pads");

	for (const BoostPadConfig& pad : SoccarPads())
		_pads.push_back({pad, {true, 0, NO_CAR, NO_CAR}});
}

uint32_t FlatFieldBackend::AddCar(Team team, const CarConfig&) {
	_cars.push_back({team, CarState()});

	return static_cast<uint32_t>(_cars.size() - 1);
}

void FlatFieldBackend::Step(int ticks, uint64_t startTick, const CarControls* controls, StepResult& out) {
	out.bumps.clear();

	for (int tick = 0; tick < ticks; tick++) {
		for (size_t i = 0; i < _cars.size(); i++)
			StepCar(_cars[i], controls[i]);

		const Vec ballAtTickStart = _ball.pos;
		StepBall();

		for (CarBody& car : _cars)
			TouchBall(car, startTick + tick, ballAtTickStart);

		StepPads();
		FindBumps(out);
	}
}

CarState FlatFieldBackend::GetCarState(uint32_t idx) {
	return _cars[idx].state;
}

void FlatFieldBackend::SetCarState(uint32_t idx, const CarState& state) {
	_cars[idx].state = state;
	_cars[idx].state.tickCountSinceUpdate = 0;
}

void FlatFieldBackend::ResetCarStepContact(uint32_t idx) {
	_cars[idx].state.wasOnGroundDuringStep = _cars[idx].state.isOnGround;
}

BallState FlatFieldBackend::GetBallState() {
	return _ball;
}

void FlatFieldBackend::SetBallState(const BallState& state) {
	_ball = state;
	_ball.tickCountSinceUpdate = 0;
}

uint32_t FlatFieldBackend::NumPads() {
	return static_cast<uint32_t>(_pads.size());
}

BoostPadConfig FlatFieldBackend::GetPadConfig(uint32_t idx) {
	return _pads[idx].config;
}

FlatFieldBackend::BoostPadStateRaw FlatFieldBackend::GetPadState(uint32_t idx) {
	return _pads[idx].state;
}

void FlatFieldBackend::GetPadTimers(BoostPadTimers* out) {
	for (size_t i = 0; i < _pads.size(); i++)
		out[i] = {_pads[i].state.isActive, _pads[i].state.cooldown};
}

void FlatFieldBackend::SetPadState(uint32_t idx, const BoostPadStateRaw& state) {
	_pads[idx].state = state;
}

void FlatFieldBackend::ResetToRandomKickoff(int seed) {
	_ball = BallState();

	for (Pad& pad : _pads)
		pad.state = {true, 0, NO_CAR, NO_CAR};

	// Team-mates take consecutive spawns, starting from the one the seed picks; orange mirrors blue through the centre.
	int teamCounts[2] = {};
	for (CarBody& car : _cars) {
		const int teamIndex = static_cast<int>(car.team);
		const int spawnIndex = (seed + teamCounts[teamIndex]++) % RLConst::CAR_SPAWN_LOCATION_AMOUNT;
		const RLConst::CarSpawnPos& spawn = RLConst::CAR_SPAWN_LOCATIONS_SOCCAR[spawnIndex];
		const bool isOrange = car.team == Team::ORANGE;
		const float side = isOrange ? -1.f : 1.f;

		car.state = CarState();
		car.state.pos = Vec(spawn.x * side, spawn.y * side, RLConst::CAR_SPAWN_REST_Z);
		car.state.rotMat = Angle(spawn.yawAng + (isOrange ? static_cast<float>(M_PI) : 0.f)).ToRotMat();
	}
}

bool FlatFieldBackend::IsBallScored() {
	return std::abs(_ball.pos.y) > RLConst::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + BALL_RADIUS;
}

int FlatFieldBackend::PredictBall(const BallState& start, int numTicks, BallState* out) {
	_ball = start;

	int firstScoringIndex = -1;
	for (int i = 0; i < numTicks; i++) {
		StepBall();
		out[i] = _ball;

		if (firstScoringIndex < 0 && IsBallScored())
			firstScoringIndex = i;
	}

	return firstScoringIndex;
}

void FlatFieldBackend::StepCar(CarBody& car, const CarControls& controls) const {
	CarState& state = car.state;
	const bool isBoosting = controls.boost && state.boost > 0;

	float speed = state.vel.Dot(state.rotMat.forward);
	speed += controls.throttle * THROTTLE_ACCEL * _tickTime;
	speed -= speed * COAST_DRAG_PER_SECOND * _tickTime;

	if (isBoosting) {
		speed += RLConst::BOOST_ACCEL_GROUND * _tickTime;
		state.boost = std::max(0.f, state.boost - RLConst::BOOST_USED_PER_SECOND * _tickTime);
	}

	speed = std::clamp(speed, -RLConst::CAR_MAX_SPEED, RLConst::CAR_MAX_SPEED);

	const float yawRate = controls.steer * TURN_RATE * std::clamp(speed / FULL_TURN_SPEED, -1.f, 1.f);
	const float yaw = Angle::FromRotMat(state.rotMat).yaw + yawRate * _tickTime;

	state.rotMat = Angle(yaw).ToRotMat();
	state.vel = state.rotMat.forward * speed;
	state.angVel = Vec(0, 0, yawRate);
	state.pos += state.vel * _tickTime;
	state.pos.x = std::clamp(state.pos.x, -RLConst::ARENA_EXTENT_X + CAR_REACH, RLConst::ARENA_EXTENT_X - CAR_REACH);
	state.pos.y = std::clamp(state.pos.y, -RLConst::ARENA_EXTENT_Y + CAR_REACH, RLConst::ARENA_EXTENT_Y - CAR_REACH);
	state.pos.z = RLConst::CAR_SPAWN_REST_Z;

	state.isBoosting = isBoosting;
	state.isSupersonic = std::abs(speed) >= RLConst::SUPERSONIC_START_SPEED;
	state.carContact.cooldownTimer = std::max(0.f, state.carContact.cooldownTimer - _tickTime);
	state.lastControls = controls;
	state.tickCountSinceUpdate++;
}

void FlatFieldBackend::StepBall() {
	_ball.vel.z += RLConst::GRAVITY_Z * _tickTime;
	_ball.vel *= 1 - RLConst::BALL_DRAG * _tickTime;
	_ball.pos += _ball.vel * _tickTime;

	// The floor is a wall around its half height, so one bounce covers the floor and the ceiling.
	const float halfHeight = RLConst::ARENA_HEIGHT / 2;
	float heightFromMiddle = _ball.pos.z - halfHeight;
	BounceAxis(heightFromMiddle, _ball.vel.z, halfHeight - BALL_RADIUS);
	_ball.pos.z = heightFromMiddle + halfHeight;

	BounceAxis(_ball.pos.x, _ball.vel.x, RLConst::ARENA_EXTENT_X - BALL_RADIUS);

	const float backWall = InGoalMouth(_ball.pos) ? RLConst::ARENA_EXTENT_Y + GOAL_DEPTH : RLConst::ARENA_EXTENT_Y;
	BounceAxis(_ball.pos.y, _ball.vel.y, backWall - BALL_RADIUS);

	_ball.tickCountSinceUpdate++;
}

void FlatFieldBackend::TouchBall(CarBody& car, uint64_t tick, const Vec& ballAtTickStart) {
	const Vec carToBall = _ball.pos - car.state.pos;
	const float distance = carToBall.Length();
	const float reach = BALL_RADIUS + CAR_REACH;
	if (distance >= reach || distance <= 0)
		return;

	const Vec hitDirection = carToBall / distance;
	const float closingSpeed = (car.state.vel - _ball.vel).Dot(hitDirection);

	if (closingSpeed > 0) {
		_ball.vel += hitDirection * (closingSpeed * (1 + HIT_RESTITUTION));
		_ball.vel.z += closingSpeed * HIT_LIFT;
	}

	_ball.pos = car.state.pos + hitDirection * reach;

	// The car's latest touch persists in its state, numbered in the caller's ticks, as the interface asks.
	BallHitInfo& hit = car.state.ballHitInfo;
	hit.isValid = true;
	hit.relativePosOnBall = hitDirection * -BALL_RADIUS;
	hit.ballPos = ballAtTickStart;
	hit.extraHitVel = Vec();
	hit.tickCountWhenHit = tick;
	hit.tickCountWhenExtraImpulseApplied = tick;
}

void FlatFieldBackend::StepPads() {
	for (Pad& pad : _pads) {
		if (!pad.state.isActive) {
			pad.state.cooldown -= _tickTime;
			pad.state.isActive = pad.state.cooldown <= 0;

			continue;
		}

		const float radius = pad.config.isBig ? RLConst::BoostPads::CYL_RAD_BIG : RLConst::BoostPads::CYL_RAD_SMALL;
		const float amount = pad.config.isBig ? RLConst::BoostPads::BOOST_AMOUNT_BIG : RLConst::BoostPads::BOOST_AMOUNT_SMALL;
		const float cooldown = pad.config.isBig ? RLConst::BoostPads::COOLDOWN_BIG : RLConst::BoostPads::COOLDOWN_SMALL;

		for (CarBody& car : _cars) {
			if (car.state.boost >= RLConst::BOOST_MAX || car.state.pos.Dist2D(pad.config.pos) > radius)
				continue;

			car.state.boost = std::min(RLConst::BOOST_MAX, car.state.boost + amount);
			pad.state.isActive = false;
			pad.state.cooldown = cooldown;

			break;
		}
	}
}

void FlatFieldBackend::FindBumps(StepResult& out) {
	for (uint32_t bumperIdx = 0; bumperIdx < _cars.size(); bumperIdx++) {
		CarBody& bumper = _cars[bumperIdx];
		if (bumper.state.carContact.cooldownTimer > 0)
			continue;

		for (uint32_t victimIdx = 0; victimIdx < _cars.size(); victimIdx++) {
			CarBody& victim = _cars[victimIdx];
			const Vec bumperToVictim = victim.state.pos - bumper.state.pos;
			const float distance = bumperToVictim.Length();
			if (victim.team == bumper.team || distance >= BUMP_REACH || distance <= 0)
				continue;

			const Vec bumpDirection = bumperToVictim / distance;
			const float closingSpeed = (bumper.state.vel - victim.state.vel).Dot(bumpDirection);

			// The car driving into the other one is the bumper; the victim sees a negative closing speed and reports nothing.
			if (closingSpeed < BUMP_MIN_CLOSING_SPEED || bumper.state.vel.Dot(bumpDirection) <= 0)
				continue;

			victim.state.vel += bumpDirection * closingSpeed;

			// Car references in a car's state are backend indices plus one, with 0 for no car.
			bumper.state.carContact.otherCarID = victimIdx + 1;
			bumper.state.carContact.cooldownTimer = RLConst::BUMP_COOLDOWN_TIME;

			const bool isDemo = false;
			out.bumps.push_back({bumperIdx, victimIdx, isDemo});

			break;
		}
	}
}
