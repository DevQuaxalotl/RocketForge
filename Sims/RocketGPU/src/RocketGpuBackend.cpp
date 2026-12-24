#include "RocketGpuBackend.h"

#include <RocketSim/EngineRegistry.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>

using namespace RocketSim;
using namespace SimAdapters;

using EngineBackend::ArenaBackend;
using EngineBackend::StepResult;

namespace {
	constexpr float TICK_RATE = 120.f;

	// RocketGPU reads its arena meshes from the folder this environment variable names.
	constexpr const char* MESH_FOLDER_VARIABLE = "ROCKETGPU_COLLISION_MESH_DIR";

	std::filesystem::path MeshFolder() {
		const char* folder = std::getenv(MESH_FOLDER_VARIABLE);

		return folder ? std::filesystem::path(folder) : std::filesystem::path();
	}

	// RocketGPU reads the same mesh files RocketSim v2 does, so it is pointed at RocketForge's unless the user named a folder.
	// A value this function wrote earlier isn't the user's, so a later call with another folder replaces it.
	void UseRocketForgeMeshes(const std::filesystem::path& collisionMeshesFolder, bool) {
		static std::string written;

		const char* current = std::getenv(MESH_FOLDER_VARIABLE);
		if (current && current != written)
			return;

		const std::string folder = collisionMeshesFolder.string();
		written = folder;
#ifdef _WIN32
		_putenv_s(MESH_FOLDER_VARIABLE, folder.c_str());
#else
		const int keepExisting = 0;
		setenv(MESH_FOLDER_VARIABLE, folder.c_str(), keepExisting);
#endif
	}

	bool CanRun(GameMode mode) {
		std::error_code ignored;

		return mode == GameMode::SOCCAR && std::filesystem::exists(MeshFolder() / "soccar", ignored);
	}

	Vec FromEngine(const rocketgpu::Vec3& v) {
		return Vec(v.x, v.y, v.z);
	}

	rocketgpu::Vec3 ToEngine(const Vec& v) {
		return rocketgpu::Vec3(v.x, v.y, v.z);
	}

	RotMat FromEngine(const rocketgpu::compat::RotMat& m) {
		return RotMat(FromEngine(m.forward), FromEngine(m.right), FromEngine(m.up));
	}

	rocketgpu::compat::RotMat ToEngine(const RotMat& m) {
		return rocketgpu::compat::RotMat{ToEngine(m.forward), ToEngine(m.right), ToEngine(m.up)};
	}

	CarControls FromEngine(const rocketgpu::CarControls& c) {
		CarControls out;
		out.throttle = c.throttle;
		out.steer = c.steer;
		out.pitch = c.pitch;
		out.yaw = c.yaw;
		out.roll = c.roll;
		out.jump = c.jump != 0;
		out.boost = c.boost != 0;
		out.handbrake = c.handbrake != 0;

		return out;
	}

	rocketgpu::CarControls ToEngine(const CarControls& c) {
		rocketgpu::CarControls out;
		out.throttle = c.throttle;
		out.steer = c.steer;
		out.pitch = c.pitch;
		out.yaw = c.yaw;
		out.roll = c.roll;
		out.jump = c.jump;
		out.boost = c.boost;
		out.handbrake = c.handbrake;

		return out;
	}

	bool SameWheels(const WheelPairConfig& a, const WheelPairConfig& b) {
		return a.wheelRadius == b.wheelRadius && a.suspensionRestLength == b.suspensionRestLength &&
			a.connectionPointOffset == b.connectionPointOffset;
	}

	bool SameBody(const CarConfig& a, const CarConfig& b) {
		return a.hitboxSize == b.hitboxSize && a.hitboxPosOffset == b.hitboxPosOffset && SameWheels(a.frontWheels, b.frontWheels) &&
			SameWheels(a.backWheels, b.backWheels) && a.threeWheels == b.threeWheels;
	}

	// A stock body becomes RocketGPU's own preset for it, which carries steering curves and spawn heights CarConfig has no fields for.
	// Any other body keeps the Octane's values for those.
	rocketgpu::CarConfig ToEngine(const CarConfig& config) {
		struct Preset {
			const CarConfig* config;
			rocketgpu::CarConfig (*make)();
		};

		const Preset presets[] = {
			{&CAR_CONFIG_OCTANE, rocketgpu::OctaneConfig},
			{&CAR_CONFIG_DOMINUS, rocketgpu::DominusConfig},
			{&CAR_CONFIG_PLANK, rocketgpu::PlankConfig},
			{&CAR_CONFIG_BREAKOUT, rocketgpu::BreakoutConfig},
			{&CAR_CONFIG_HYBRID, rocketgpu::HybridConfig},
			{&CAR_CONFIG_MERC, rocketgpu::MercConfig},
			{&CAR_CONFIG_PSYCLOPS, rocketgpu::PsyclopsConfig},
		};

		for (const Preset& preset : presets) {
			if (SameBody(config, *preset.config)) {
				rocketgpu::CarConfig out = preset.make();
				out.dodge_deadzone = config.dodgeDeadzone;

				return out;
			}
		}

		// RocketGPU's hitbox is the published one plus the 2.5 uu Bullet adds, which is also what CarConfig holds.
		constexpr float BULLET_BOX_MARGIN = 2.5f;

		rocketgpu::CarConfig out;
		out.hitbox_size = ToEngine(config.hitboxSize);
		out.hitbox_published = ToEngine(config.hitboxSize - Vec(BULLET_BOX_MARGIN, BULLET_BOX_MARGIN, BULLET_BOX_MARGIN));
		out.hitbox_offset = ToEngine(config.hitboxPosOffset);
		out.front_wheels_offset = ToEngine(config.frontWheels.connectionPointOffset);
		out.back_wheels_offset = ToEngine(config.backWheels.connectionPointOffset);
		out.front_wheel_radius = config.frontWheels.wheelRadius;
		out.back_wheel_radius = config.backWheels.wheelRadius;
		out.front_suspension_rest = config.frontWheels.suspensionRestLength;
		out.back_suspension_rest = config.backWheels.suspensionRestLength;
		out.dodge_deadzone = config.dodgeDeadzone;
		out.three_wheels = config.threeWheels;

		return out;
	}

	BallState FromEngine(const rocketgpu::compat::BallStateCompat& engineState) {
		BallState state;
		state.pos = FromEngine(engineState.pos);
		state.rotMat = FromEngine(engineState.rotMat);
		state.vel = FromEngine(engineState.vel);
		state.angVel = FromEngine(engineState.angVel);

		return state;
	}

	rocketgpu::compat::BallStateCompat ToEngine(const BallState& state) {
		rocketgpu::compat::BallStateCompat engineState;
		engineState.pos = ToEngine(state.pos);
		engineState.rotMat = ToEngine(state.rotMat);
		engineState.vel = ToEngine(state.vel);
		engineState.angVel = ToEngine(state.angVel);

		return engineState;
	}

	[[maybe_unused]] const bool g_rocketGpuRegistered = [] {
		EngineDefinition definition;
		definition.id = RocketGpuBackend::ENGINE_ID;
		definition.displayName = RocketGpuBackend::DISPLAY_NAME;
		definition.revision = ROCKETFORGE_ROCKETGPU_REVISION;
		definition.init = UseRocketForgeMeshes;
		definition.canRun = CanRun;
		definition.createArena = [](GameMode mode, const ArenaConfig& config, float tickRate, const uint64_t&) {
			return std::unique_ptr<ArenaBackend>(std::make_unique<RocketGpuBackend>(mode, config, tickRate));
		};
		RegisterEngine(std::move(definition));

		return true;
	}();
}

RocketGpuBackend::RocketGpuBackend(GameMode mode, const ArenaConfig& config, float tickRate) {
	if (mode != GameMode::SOCCAR)
		throw std::invalid_argument("RocketGPU: this adapter runs soccar only (got game mode " + std::to_string((int)mode) + ")");

	// Callers pass rates rebuilt from a tick time, such as 1 / (1 / 120.f), which can miss 120 by a rounding step.
	if (std::abs(tickRate - TICK_RATE) > 0.01f)
		throw std::invalid_argument("RocketGPU: only a 120Hz tick rate is supported (got " + std::to_string(tickRate) + ")");

	const ArenaConfig defaults;
	if (config.minPos != defaults.minPos || config.maxPos != defaults.maxPos || config.maxAABBLen != defaults.maxAABBLen ||
		config.maxObjects != defaults.maxObjects || config.useCustomBroadphase != defaults.useCustomBroadphase)
		throw std::invalid_argument("RocketGPU: RocketSim v2's broadphase settings are unsupported");

	_engineConfig.noBallRot = config.noBallRot;
	_engineConfig.useCustomBoostPads = config.useCustomBoostPads;
	for (const BoostPadConfig& pad : config.customBoostPads)
		_engineConfig.customBoostPads.push_back({ToEngine(pad.pos), pad.isBig});

	_arena.reset(rocketgpu::compat::Arena::Create(rocketgpu::compat::GameMode::SOCCAR, _engineConfig, TICK_RATE));

	const auto recordBump =
		[this](rocketgpu::compat::Arena*, rocketgpu::compat::Car* bumper, rocketgpu::compat::Car* victim, bool isDemo, void*) {
			// RocketGPU numbers cars from 1 in add order.
			_tickBumps.push_back({bumper->id - 1, victim->id - 1, isDemo});
		};

	_arena->SetCarBumpCallback(recordBump);
}

uint32_t RocketGpuBackend::AddCar(Team team, const CarConfig& config) {
	const rocketgpu::Team engineTeam = team == Team::BLUE ? rocketgpu::Team::Blue : rocketgpu::Team::Orange;
	_cars.push_back(_arena->AddCar(engineTeam, ToEngine(config)));
	_carExtras.push_back({});

	const uint32_t idx = (uint32_t)_cars.size() - 1;
	ForgetEngineTouch(idx);

	return idx;
}

void RocketGpuBackend::ForgetEngineTouch(uint32_t idx) {
	const rocketgpu::BallHitInfo& engineHit = _cars[idx]->GetNativeState().ball_hit_info;
	_carExtras[idx].engineHitTick = engineHit.is_valid ? std::optional<uint64_t>(engineHit.tick_count_when_hit) : std::nullopt;
}

void RocketGpuBackend::RecordTick(uint64_t tick, const Vec& ballPosBeforeTick) {
	for (size_t i = 0; i < _cars.size(); i++) {
		const rocketgpu::CarState engineState = _cars[i]->GetNativeState();
		CarExtras& extras = _carExtras[i];

		extras.wasOnGroundDuringStep = extras.wasOnGroundDuringStep || engineState.is_on_ground;

		const rocketgpu::BallHitInfo& engineHit = engineState.ball_hit_info;
		if (!engineHit.is_valid || engineHit.tick_count_when_hit == extras.engineHitTick)
			continue;

		extras.engineHitTick = engineHit.tick_count_when_hit;

		BallHitInfo& hit = extras.ballHitInfo;
		hit.isValid = true;
		hit.tickCountWhenHit = tick;
		hit.ballPos = ballPosBeforeTick;
		hit.relativePosOnBall = FromEngine(engineHit.relative_pos_on_ball);
		hit.extraHitVel = FromEngine(engineHit.extra_hit_vel);
		hit.tickCountWhenExtraImpulseApplied = 0;
	}
}

void RocketGpuBackend::Step(int ticks, uint64_t startTick, const CarControls* controls, StepResult& out) {
	for (size_t i = 0; i < _cars.size(); i++)
		_cars[i]->SetControls(ToEngine(controls[i]));

	// A car on the ground when the step starts counts, even if it leaves on the first tick.
	for (size_t i = 0; i < _cars.size(); i++)
		_carExtras[i].wasOnGroundDuringStep = _carExtras[i].wasOnGroundDuringStep || _cars[i]->GetNativeState().is_on_ground;

	_tickBumps.clear();

	// One tick at a time, so each touch gets its tick and the ball's position when that tick began.
	for (int tick = 0; tick < ticks; tick++) {
		const Vec ballPosBeforeTick = FromEngine(_arena->ball->GetState().pos);

		const int oneTick = 1;
		_arena->Step(oneTick);
		RecordTick(startTick + tick, ballPosBeforeTick);

		if (_arena->IsBallScored())
			out.lastScoredTick = tick + 1;
	}

	for (CarExtras& extras : _carExtras) {
		extras.ticksSinceSet += ticks;
		extras.groundContactGraceUsed = false;
		extras.jumpResetBlockTicks = 0;
	}

	_ballTicksSinceSet += ticks;
	_padStatesStale = true;
	out.bumps = _tickBumps;
}

CarState RocketGpuBackend::GetCarState(uint32_t idx) {
	const rocketgpu::compat::CarStateV3 engineState = _cars.at(idx)->GetStateV3();
	const CarExtras& extras = _carExtras[idx];

	CarState state;
	state.pos = FromEngine(engineState.pos);
	state.rotMat = FromEngine(engineState.rotMat);
	state.vel = FromEngine(engineState.vel);
	state.angVel = FromEngine(engineState.angVel);
	state.tickCountSinceUpdate = extras.ticksSinceSet;
	state.isOnGround = engineState.isOnGround;
	state.wasOnGroundDuringStep = extras.wasOnGroundDuringStep;
	state.groundContactGraceUsed = extras.groundContactGraceUsed;
	state.obsOnGround = engineState.isOnGround;
	for (int i = 0; i < 4; i++)
		state.wheelsWithContact[i] = engineState.wheelsWithContact[i];
	state.hasJumped = engineState.hasJumped;
	state.hasDoubleJumped = engineState.hasDoubleJumped;
	state.hasFlipped = engineState.hasFlipped;
	state.flipRelTorque = FromEngine(engineState.flipRelTorque);
	state.jumpTime = engineState.jumpTicks / TICK_RATE;
	state.flipTime = engineState.flipTime;
	state.isFlipping = engineState.isFlipping;
	state.isJumping = engineState.isJumping;
	state.airTime = engineState.airTime;
	state.airTimeSinceJump = engineState.airTimeSinceJump;
	state.boost = engineState.boost;
	state.timeSinceBoosted = engineState.timeSinceBoosted;
	state.isBoosting = engineState.isBoosting;
	state.boostingTime = engineState.boostingTime;
	state.isSupersonic = engineState.isSupersonic;

	// RocketGPU keeps v3's grace timer since dropping below supersonic instead of v2's time spent supersonic.
	state.supersonicTime = 0;

	state.handbrakeVal = engineState.handbrakeVal;
	state.isAutoFlipping = engineState.isAutoFlipping;
	state.autoFlipTimer = engineState.autoFlipTimer;
	state.autoFlipTorqueScale = engineState.autoFlipTorqueScale;
	state.worldContact.hasContact = engineState.hasWorldContact;
	state.worldContact.contactNormal = FromEngine(engineState.worldContactNormal);

	// A RocketGPU car id is its index plus one, which is also how a backend names another car.
	state.carContact.otherCarID = engineState.bumpCooldownVictim;
	state.carContact.cooldownTimer = engineState.bumpCooldownTimer;
	state.isDemoed = engineState.isDemoed;
	state.demoRespawnTimer = engineState.demoRespawnTimer;
	state.ballHitInfo = extras.ballHitInfo;
	state.lastControls = FromEngine(engineState.prevControls);
	state.jumpResetBlockTicks = extras.jumpResetBlockTicks;

	return state;
}

void RocketGpuBackend::SetCarState(uint32_t idx, const CarState& state) {
	rocketgpu::compat::Car* car = _cars.at(idx);
	const rocketgpu::compat::CarStateV3 previous = car->GetStateV3();

	rocketgpu::compat::CarStateV3 engineState;
	engineState.pos = ToEngine(state.pos);
	engineState.rotMat = ToEngine(state.rotMat);
	engineState.vel = ToEngine(state.vel);
	engineState.angVel = ToEngine(state.angVel);
	engineState.controls = previous.controls;
	engineState.prevControls = ToEngine(state.lastControls);
	engineState.hasPrevControls = true;
	engineState.isOnGround = state.isOnGround;
	for (int i = 0; i < 4; i++)
		engineState.wheelsWithContact[i] = state.wheelsWithContact[i];

	// Tells the engine the wheel contacts are the previous tick's, which its next tick's ground-stick force reads.
	// Without it a car set just after leaving the ground misses the last tick of that force.
	// A state says which wheels touch, not what they touch, so each is given the car's own up as its surface.
	// That is an approximation for one tick, after which the engine finds each wheel's surface itself.
	engineState.hasWheelContactNormals = true;
	for (int i = 0; i < 4; i++)
		engineState.wheelContactNormals[i] = engineState.rotMat.up;

	engineState.hasJumped = state.hasJumped;
	engineState.hasDoubleJumped = state.hasDoubleJumped;
	engineState.hasFlipped = state.hasFlipped;
	engineState.flipRelTorque = ToEngine(state.flipRelTorque);
	engineState.jumpTicks = (uint32_t)std::max(0L, std::lround(state.jumpTime * TICK_RATE));
	engineState.flipTime = state.flipTime;
	engineState.isFlipping = state.isFlipping;
	engineState.isJumping = state.isJumping;
	engineState.airTime = state.airTime;
	engineState.airTimeSinceJump = state.airTimeSinceJump;
	engineState.boost = state.boost;
	engineState.timeSinceBoosted = state.timeSinceBoosted;
	engineState.isBoosting = state.isBoosting;
	engineState.boostingTime = state.boostingTime;
	engineState.isSupersonic = state.isSupersonic;

	// A state has no field for the engine's time since dropping below supersonic speed, so the clock carries over
	// unless the state changes whether the car is supersonic.
	engineState.supersonicGraceTimer = previous.isSupersonic == state.isSupersonic ? previous.supersonicGraceTimer : 0;

	engineState.handbrakeVal = state.handbrakeVal;
	engineState.isAutoFlipping = state.isAutoFlipping;
	engineState.autoFlipTimer = state.autoFlipTimer;
	engineState.autoFlipTorqueScale = state.autoFlipTorqueScale;
	engineState.bumpCooldownTimer = state.carContact.cooldownTimer;
	engineState.bumpCooldownVictim = state.carContact.otherCarID <= _cars.size() ? state.carContact.otherCarID : 0;
	engineState.hasWorldContact = state.worldContact.hasContact;
	engineState.worldContactNormal = ToEngine(state.worldContact.contactNormal);
	engineState.isDemoed = state.isDemoed;
	engineState.demoRespawnTimer = state.demoRespawnTimer;

	// CarState has no field for these, so the car keeps its own, as it does on RocketForge's v3 engine.
	engineState.jumpHoldBroken = previous.jumpHoldBroken;
	engineState.lastExtraHitTick = previous.lastExtraHitTick;
	engineState.hasLastExtraHitTick = true;

	car->SetStateV3(engineState);

	CarExtras& extras = _carExtras[idx];
	extras.ballHitInfo = state.ballHitInfo;
	extras.wasOnGroundDuringStep = state.wasOnGroundDuringStep;
	extras.groundContactGraceUsed = state.groundContactGraceUsed;
	extras.jumpResetBlockTicks = state.jumpResetBlockTicks;
	extras.ticksSinceSet = 0;
}

void RocketGpuBackend::ResetCarStepContact(uint32_t idx) {
	_carExtras.at(idx).wasOnGroundDuringStep = false;
}

BallState RocketGpuBackend::GetBallState() {
	BallState state = FromEngine(_arena->ball->GetState());
	state.tickCountSinceUpdate = _ballTicksSinceSet;

	return state;
}

void RocketGpuBackend::SetBallState(const BallState& state) {
	_arena->ball->SetState(ToEngine(state));
	_ballTicksSinceSet = 0;
}

const std::vector<rocketgpu::BoostPadState>& RocketGpuBackend::PadStates() {
	if (_padStatesStale) {
		_padStates = _arena->GetBoostPadStates();
		_padStatesStale = false;
	}

	return _padStates;
}

uint32_t RocketGpuBackend::NumPads() {
	return (uint32_t)_arena->GetBoostPads().size();
}

BoostPadConfig RocketGpuBackend::GetPadConfig(uint32_t idx) {
	const rocketgpu::compat::BoostPad* pad = _arena->GetBoostPads().at(idx);

	return {FromEngine(pad->config.pos), pad->config.isBig};
}

ArenaBackend::BoostPadStateRaw RocketGpuBackend::GetPadState(uint32_t idx) {
	const rocketgpu::BoostPadState& engineState = PadStates().at(_arena->GetBoostPads().at(idx)->GetPadStateIndex());

	return {engineState.is_active != 0, engineState.cooldown, UINT32_MAX, UINT32_MAX};
}

void RocketGpuBackend::GetPadTimers(BoostPadTimers* out) {
	const std::vector<rocketgpu::BoostPadState>& engineStates = PadStates();

	for (const rocketgpu::compat::BoostPad* pad : _arena->GetBoostPads()) {
		const rocketgpu::BoostPadState& engineState = engineStates[pad->GetPadStateIndex()];
		*out++ = {engineState.is_active != 0, engineState.cooldown};
	}
}

void RocketGpuBackend::SetPadState(uint32_t idx, const BoostPadStateRaw& state) {
	PadStates();
	rocketgpu::BoostPadState& engineState = _padStates.at(_arena->GetBoostPads().at(idx)->GetPadStateIndex());

	// A taken pad needs time left on it, or the engine hands it back at once.
	engineState.is_active = state.isActive;
	engineState.cooldown = state.isActive ? 0.f : std::max(state.cooldown, 1 / TICK_RATE);

	_arena->SetBoostPadStates(_padStates);
	_padStatesStale = true;
}

void RocketGpuBackend::ResetToRandomKickoff(int seed) {
	_arena->ResetToRandomKickoff(seed);

	for (uint32_t i = 0; i < _cars.size(); i++) {
		_carExtras[i] = {};
		ForgetEngineTouch(i);
	}

	_ballTicksSinceSet = 0;
	_padStatesStale = true;
}

bool RocketGpuBackend::IsBallScored() {
	return _arena->IsBallScored();
}

int RocketGpuBackend::PredictBall(const BallState& start, int numTicks, BallState* out) {
	if (numTicks <= 0)
		return -1;

	if (!_predictArena)
		_predictArena.reset(rocketgpu::compat::Arena::Create(rocketgpu::compat::GameMode::SOCCAR, _engineConfig, TICK_RATE));

	_predictArena->ball->SetState(ToEngine(start));

	int firstScoringIndex = -1;

	for (int i = 0; i < numTicks; i++) {
		const int oneTick = 1;
		_predictArena->Step(oneTick);

		out[i] = FromEngine(_predictArena->ball->GetState());
		out[i].tickCountSinceUpdate = i + 1;
		if (firstScoringIndex < 0 && _predictArena->IsBallScored())
			firstScoringIndex = i;
	}

	return firstScoringIndex;
}
