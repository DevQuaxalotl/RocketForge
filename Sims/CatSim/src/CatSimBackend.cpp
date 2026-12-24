#include "CatSimBackend.h"

#include <RocketSim/EngineRegistry.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>

using namespace RocketSim;
using namespace SimAdapters;

using EngineBackend::ArenaBackend;
using EngineBackend::StepResult;

namespace {
	constexpr float TICK_RATE = 120.f;
	constexpr float TICK_TIME = 1 / TICK_RATE;

	// catSim's own name for the folder its dumper wrote, which its tools read too.
	constexpr const char* DATA_FOLDER_VARIABLE = "CATSIM_DATA";

	// The kickoff has five spots a team.
	constexpr int MAX_CARS_PER_TEAM = 5;

	constexpr size_t ERROR_TEXT_SIZE = 512;

	std::once_flag g_loadOnce;

	// Read by any thread that asks whether the engines are loaded.
	std::atomic<bool> g_loaded = false;
	CatSimPadConfig g_padLayout[CATSIM_NUM_PADS];

	/** Throws catSim's reason when one of its calls failed. */
	void Check(bool succeeded) {
		if (!succeeded)
			throw std::runtime_error(std::string("catSim: ") + catsim_last_error());
	}

	// The folder the user named, or the one beside this adapter in the checkout that built it.
	std::filesystem::path DataFolder() {
		const char* folder = std::getenv(DATA_FOLDER_VARIABLE);

		return folder ? std::filesystem::path(folder) : std::filesystem::path(ROCKETFORGE_CATSIM_DATA_DIR);
	}

	// string() throws for a path the system's code page can't hold, and this runs before main.
	std::string Utf8(const std::filesystem::path& path) {
		const std::u8string utf8 = path.u8string();

		return std::string(utf8.begin(), utf8.end());
	}

	std::string MissingDataReason() {
		const std::filesystem::path folder = DataFolder();
		std::error_code ignored;
		if (std::filesystem::exists(folder / "tables.txt", ignored))
			return {};

		return "catSim's game data isn't in " + Utf8(folder) +
			". Run catSim's dumper on your own copy of the game and put its output there, or name its folder in the " +
			DATA_FOLDER_VARIABLE + " environment variable.";
	}

	void LoadGameData(const std::filesystem::path&, bool) {
		std::call_once(g_loadOnce, [] {
			if (catsim_car_state_size() != sizeof(CatSimCarState))
				throw std::runtime_error("catSim: its C interface library and catsim_ffi.h were built apart; rebuild both");

			const std::string folder = Utf8(DataFolder());

			char error[ERROR_TEXT_SIZE] = {};
			if (!catsim_init(folder.c_str(), error, sizeof(error)))
				throw std::runtime_error(std::string("catSim: ") + error);

			Check(catsim_pad_layout(g_padLayout));
			g_loaded = true;
		});
	}

	Vec FromEngine(const CatSimVec3& v) {
		return Vec(v.x, v.y, v.z);
	}

	CatSimVec3 ToEngine(const Vec& v) {
		return {v.x, v.y, v.z};
	}

	CarControls FromEngine(const CatSimControls& c) {
		CarControls out;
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

	CatSimControls ToEngine(const CarControls& c) {
		CatSimControls out = {};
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

	BallState FromEngine(const CatSimBallState& engineState) {
		BallState state;
		state.pos = FromEngine(engineState.pos);
		state.rotMat = RotMat(FromEngine(engineState.forward), FromEngine(engineState.right), FromEngine(engineState.up));
		state.vel = FromEngine(engineState.vel);
		state.angVel = FromEngine(engineState.ang_vel);

		return state;
	}

	CatSimBallState ToEngine(const BallState& state) {
		CatSimBallState engineState = {};
		engineState.pos = ToEngine(state.pos);
		engineState.forward = ToEngine(state.rotMat.forward);
		engineState.right = ToEngine(state.rotMat.right);
		engineState.up = ToEngine(state.rotMat.up);
		engineState.vel = ToEngine(state.vel);
		engineState.ang_vel = ToEngine(state.angVel);

		return engineState;
	}

	bool SameWheels(const WheelPairConfig& a, const WheelPairConfig& b) {
		return a.wheelRadius == b.wheelRadius && a.suspensionRestLength == b.suspensionRestLength &&
			a.connectionPointOffset == b.connectionPointOffset;
	}

	bool SameBody(const CarConfig& a, const CarConfig& b) {
		return a.hitboxSize == b.hitboxSize && a.hitboxPosOffset == b.hitboxPosOffset && SameWheels(a.frontWheels, b.frontWheels) &&
			SameWheels(a.backWheels, b.backWheels) && a.threeWheels == b.threeWheels;
	}

	// catSim takes a car as one of the game's presets, read from the game data, and has no way to describe another body.
	uint8_t PresetOf(const CarConfig& config) {
		struct Preset {
			const CarConfig* config;
			uint8_t engineId;
		};

		const Preset presets[] = {
			{&CAR_CONFIG_OCTANE, CATSIM_PRESET_OCTANE},
			{&CAR_CONFIG_DOMINUS, CATSIM_PRESET_DOMINUS},
			{&CAR_CONFIG_PLANK, CATSIM_PRESET_PLANK},
			{&CAR_CONFIG_BREAKOUT, CATSIM_PRESET_BREAKOUT},
			{&CAR_CONFIG_HYBRID, CATSIM_PRESET_HYBRID},
			{&CAR_CONFIG_MERC, CATSIM_PRESET_MERC},
			{&CAR_CONFIG_PSYCLOPS, CATSIM_PRESET_PSYCLOPS},
		};

		for (const Preset& preset : presets) {
			if (SameBody(config, *preset.config))
				return preset.engineId;
		}

		throw std::invalid_argument(
			"catSim: only the stock car presets are supported (Octane, Dominus, Plank, Breakout, Hybrid, Merc, Psyclops)"
		);
	}

	// RocketSim's rule: the ball has scored once all of it is past the goal line.
	bool IsPastGoalLine(const Vec& ballPos) {
		return std::abs(ballPos.y) > RLConst::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + RLConst::BALL_COLLISION_RADIUS_SOCCAR;
	}

	[[maybe_unused]] const bool g_catSimRegistered = [] {
		EngineDefinition definition;
		definition.id = CatSimBackend::ENGINE_ID;
		definition.displayName = CatSimBackend::DISPLAY_NAME;
		definition.revision = ROCKETFORGE_CATSIM_REVISION;
		definition.unavailableReason = MissingDataReason();
		definition.init = LoadGameData;
		definition.isInitialized = [] { return g_loaded.load(); };
		definition.canRun = [](GameMode mode) { return mode == GameMode::SOCCAR; };
		definition.createArena = [](GameMode mode, const ArenaConfig& config, float tickRate, const uint64_t&) {
			return std::unique_ptr<ArenaBackend>(std::make_unique<CatSimBackend>(mode, config, tickRate));
		};
		RegisterEngine(std::move(definition));

		return true;
	}();
}

CatSimBackend::CatSimBackend(GameMode mode, const ArenaConfig& config, float tickRate) {
	if (mode != GameMode::SOCCAR)
		throw std::invalid_argument("catSim: soccar is the only mode it simulates (got game mode " + std::to_string((int)mode) + ")");

	// Callers pass rates rebuilt from a tick time, such as 1 / (1 / 120.f), which can miss 120 by a rounding step.
	if (std::abs(tickRate - TICK_RATE) > 0.01f)
		throw std::invalid_argument("catSim: only a 120Hz tick rate is supported (got " + std::to_string(tickRate) + ")");

	if (config.useCustomBoostPads)
		throw std::invalid_argument("catSim: custom boost pads are unsupported");

	const ArenaConfig defaults;
	if (config.minPos != defaults.minPos || config.maxPos != defaults.maxPos || config.maxAABBLen != defaults.maxAABBLen ||
		config.maxObjects != defaults.maxObjects || config.useCustomBroadphase != defaults.useCustomBroadphase)
		throw std::invalid_argument("catSim: RocketSim v2's broadphase settings are unsupported");

	if (!g_loaded)
		throw std::runtime_error("catSim: its game data isn't loaded; call RocketSim::Init first");

	Rebuild();
}

void CatSimBackend::Rebuild() {
	char error[ERROR_TEXT_SIZE] = {};
	CatSimArena* arena = catsim_arena_new(_carSpecs.data(), _carSpecs.size(), error, sizeof(error));
	if (!arena)
		throw std::runtime_error(std::string("catSim: ") + error);

	_arena.reset(arena);
	_carExtras.assign(_carSpecs.size(), {});
	_engineControls.assign(_carSpecs.size(), {});
	_carTicks.assign(_carSpecs.size(), {});
	_ballTicksSinceSet = 0;
	_goalScored = false;
	_padStatesStale = true;
}

uint32_t CatSimBackend::AddCar(Team team, const CarConfig& config) {
	const uint8_t engineTeam = team == Team::BLUE ? 0 : 1;
	const std::ptrdiff_t onTeam =
		std::count_if(_carSpecs.begin(), _carSpecs.end(), [&](const CatSimCarSpec& car) { return car.team == engineTeam; });
	if (onTeam >= MAX_CARS_PER_TEAM)
		throw std::invalid_argument("catSim: at most " + std::to_string(MAX_CARS_PER_TEAM) + " cars a team are supported");

	_carSpecs.push_back({PresetOf(config), engineTeam});

	try {
		Rebuild();
	} catch (...) {
		// The arena that is left still has only the earlier cars.
		_carSpecs.pop_back();
		throw;
	}

	return (uint32_t)_carSpecs.size() - 1;
}

void CatSimBackend::RecordTick(uint64_t tick, const CatSimTick& engineTick, StepResult& out) {
	for (size_t i = 0; i < _carTicks.size(); i++) {
		const CatSimCarTick& carTick = _carTicks[i];
		CarExtras& extras = _carExtras[i];

		extras.isOnGround = carTick.is_on_ground;
		extras.wasOnGroundDuringStep = extras.wasOnGroundDuringStep || carTick.is_on_ground;
		extras.ticksInAir = carTick.is_on_ground ? 0 : extras.ticksInAir + 1;

		if (carTick.touched_ball) {
			// catSim reports that a car touched the ball, not where on it or the extra speed the touch added.
			extras.ballHitInfo = {};
			extras.ballHitInfo.isValid = true;
			extras.ballHitInfo.tickCountWhenHit = tick;
			extras.ballHitInfo.ballPos = FromEngine(engineTick.ball_before.pos);
		}

		if (carTick.bump_victim >= 0)
			out.bumps.push_back({(uint32_t)i, (uint32_t)carTick.bump_victim, carTick.bump_is_demo});
	}

	if (engineTick.goal_team >= 0) {
		_goalScored = true;
		_ballAfterGoal = FromEngine(engineTick.ball_before);
		_ballAfterGoal.pos += _ballAfterGoal.vel * TICK_TIME;
	}
}

void CatSimBackend::Step(int ticks, uint64_t startTick, const CarControls* controls, StepResult& out) {
	for (size_t i = 0; i < _engineControls.size(); i++)
		_engineControls[i] = ToEngine(controls[i]);

	// A car on the ground when the step starts counts, even if it leaves on the first tick.
	for (CarExtras& extras : _carExtras)
		extras.wasOnGroundDuringStep = extras.wasOnGroundDuringStep || extras.isOnGround;

	out.bumps.clear();

	// One tick at a time, so each touch gets its tick and the ball's position when that tick began.
	for (int tick = 0; tick < ticks; tick++) {
		CatSimTick engineTick = {};
		Check(catsim_arena_step(_arena.get(), _engineControls.data(), _carTicks.data(), &engineTick));
		RecordTick(startTick + tick, engineTick, out);
	}

	for (CarExtras& extras : _carExtras) {
		extras.ticksSinceSet += ticks;
		extras.groundContactGraceUsed = false;
		extras.jumpResetBlockTicks = 0;
	}

	_ballTicksSinceSet += ticks;
	_padStatesStale = true;
}

CarState CatSimBackend::GetCarState(uint32_t idx) {
	const CarExtras& extras = _carExtras.at(idx);
	CatSimCarState engineState = {};
	Check(catsim_arena_get_car(_arena.get(), idx, &engineState));

	CarState state;
	state.pos = FromEngine(engineState.pos);
	state.rotMat = RotMat(FromEngine(engineState.forward), FromEngine(engineState.right), FromEngine(engineState.up));
	state.vel = FromEngine(engineState.vel);
	state.angVel = FromEngine(engineState.ang_vel);
	state.tickCountSinceUpdate = extras.ticksSinceSet;
	state.isOnGround = engineState.is_on_ground;
	state.wasOnGroundDuringStep = extras.wasOnGroundDuringStep;
	state.groundContactGraceUsed = extras.groundContactGraceUsed;
	state.obsOnGround = engineState.is_on_ground;
	for (int i = 0; i < 4; i++)
		state.wheelsWithContact[i] = engineState.wheels_with_contact[i];
	state.hasJumped = engineState.has_jumped;
	state.hasDoubleJumped = engineState.has_double_jumped;
	state.hasFlipped = engineState.has_flipped;
	state.flipRelTorque = FromEngine(engineState.flip_rel_torque);
	state.jumpTime = engineState.jump_time;
	state.flipTime = engineState.flip_time;
	state.isFlipping = engineState.is_flipping;
	state.isJumping = engineState.is_jumping;

	// catSim has no clock for time off the ground, which the game's physics never reads.
	state.airTime = engineState.is_demoed ? 0 : extras.ticksInAir * TICK_TIME;

	state.airTimeSinceJump = engineState.air_time_since_jump;
	state.boost = engineState.boost;
	state.timeSinceBoosted = engineState.time_since_boosted;
	state.isBoosting = engineState.is_boosting;
	state.boostingTime = engineState.boosting_time;
	state.isSupersonic = engineState.is_supersonic;

	// catSim keeps the game's grace timer since dropping below supersonic instead of v2's time spent supersonic.
	state.supersonicTime = 0;

	state.handbrakeVal = engineState.handbrake_val;
	state.isAutoFlipping = engineState.is_auto_flipping;
	state.autoFlipTimer = engineState.auto_flip_timer;
	state.autoFlipTorqueScale = engineState.auto_flip_torque_scale;
	state.worldContact.hasContact = engineState.has_world_contact;
	state.worldContact.contactNormal = FromEngine(engineState.world_contact_normal);

	// A backend names another car by its index plus one, and no car by zero.
	state.carContact.otherCarID = (uint32_t)(engineState.bump_victim + 1);
	state.carContact.cooldownTimer = engineState.bump_cooldown_timer;
	state.isDemoed = engineState.is_demoed;
	state.demoRespawnTimer = engineState.demo_respawn_timer;
	state.ballHitInfo = extras.ballHitInfo;
	state.lastControls = FromEngine(engineState.last_controls);
	state.jumpResetBlockTicks = extras.jumpResetBlockTicks;

	return state;
}

void CatSimBackend::SetCarState(uint32_t idx, const CarState& state) {
	CarExtras& extras = _carExtras.at(idx);

	CatSimCarState engineState = {};
	engineState.pos = ToEngine(state.pos);
	engineState.forward = ToEngine(state.rotMat.forward);
	engineState.right = ToEngine(state.rotMat.right);
	engineState.up = ToEngine(state.rotMat.up);
	engineState.vel = ToEngine(state.vel);
	engineState.ang_vel = ToEngine(state.angVel);
	engineState.is_on_ground = state.isOnGround;
	for (int i = 0; i < 4; i++)
		engineState.wheels_with_contact[i] = state.wheelsWithContact[i];
	engineState.has_jumped = state.hasJumped;
	engineState.has_double_jumped = state.hasDoubleJumped;
	engineState.has_flipped = state.hasFlipped;
	engineState.flip_rel_torque = ToEngine(state.flipRelTorque);
	engineState.is_jumping = state.isJumping;
	engineState.jump_time = state.jumpTime;
	engineState.is_flipping = state.isFlipping;
	engineState.flip_time = state.flipTime;
	engineState.air_time_since_jump = state.airTimeSinceJump;
	engineState.boost = state.boost;
	engineState.is_boosting = state.isBoosting;
	engineState.boosting_time = state.boostingTime;
	engineState.time_since_boosted = state.timeSinceBoosted;
	engineState.is_supersonic = state.isSupersonic;
	engineState.handbrake_val = state.handbrakeVal;
	engineState.is_auto_flipping = state.isAutoFlipping;
	engineState.auto_flip_timer = state.autoFlipTimer;
	engineState.auto_flip_torque_scale = state.autoFlipTorqueScale;
	engineState.has_world_contact = state.worldContact.hasContact;
	engineState.world_contact_normal = ToEngine(state.worldContact.contactNormal);

	const bool namesACar = state.carContact.otherCarID >= 1 && state.carContact.otherCarID <= _carSpecs.size();
	engineState.bump_victim = namesACar ? (int32_t)state.carContact.otherCarID - 1 : -1;
	engineState.bump_cooldown_timer = state.carContact.cooldownTimer;
	engineState.is_demoed = state.isDemoed;
	engineState.demo_respawn_timer = state.demoRespawnTimer;
	engineState.last_controls = ToEngine(state.lastControls);

	Check(catsim_arena_set_car(_arena.get(), idx, &engineState));

	extras.ballHitInfo = state.ballHitInfo;
	extras.isOnGround = state.isOnGround;
	extras.wasOnGroundDuringStep = state.wasOnGroundDuringStep;
	extras.groundContactGraceUsed = state.groundContactGraceUsed;
	extras.jumpResetBlockTicks = state.jumpResetBlockTicks;
	extras.ticksSinceSet = 0;
	extras.ticksInAir = (uint64_t)std::max(0L, std::lround(state.airTime * TICK_RATE));
}

void CatSimBackend::ResetCarStepContact(uint32_t idx) {
	_carExtras.at(idx).wasOnGroundDuringStep = false;
}

BallState CatSimBackend::GetBallState() {
	CatSimBallState engineState = {};
	const int32_t balls = catsim_arena_get_ball(_arena.get(), &engineState);
	Check(balls >= 0);

	BallState state = balls > 0 ? FromEngine(engineState) : _ballAfterGoal;
	state.tickCountSinceUpdate = _ballTicksSinceSet;

	return state;
}

void CatSimBackend::SetBallState(const BallState& state) {
	const CatSimBallState engineState = ToEngine(state);
	Check(catsim_arena_set_ball(_arena.get(), &engineState));

	_ballTicksSinceSet = 0;
	_goalScored = false;
}

const std::vector<CatSimPadState>& CatSimBackend::PadStates() {
	if (_padStatesStale) {
		_padStates.resize(CATSIM_NUM_PADS);
		Check(catsim_arena_get_pads(_arena.get(), _padStates.data()));
		_padStatesStale = false;
	}

	return _padStates;
}

uint32_t CatSimBackend::NumPads() {
	return CATSIM_NUM_PADS;
}

BoostPadConfig CatSimBackend::GetPadConfig(uint32_t idx) {
	if (idx >= CATSIM_NUM_PADS)
		throw std::out_of_range("catSim: no boost pad " + std::to_string(idx));

	return {FromEngine(g_padLayout[idx].pos), g_padLayout[idx].is_big};
}

ArenaBackend::BoostPadStateRaw CatSimBackend::GetPadState(uint32_t idx) {
	const CatSimPadState& engineState = PadStates().at(idx);

	return {engineState.is_active, engineState.cooldown, UINT32_MAX, UINT32_MAX};
}

void CatSimBackend::GetPadTimers(BoostPadTimers* out) {
	for (const CatSimPadState& engineState : PadStates())
		*out++ = {engineState.is_active, engineState.cooldown};
}

void CatSimBackend::SetPadState(uint32_t idx, const BoostPadStateRaw& state) {
	if (idx >= CATSIM_NUM_PADS)
		throw std::out_of_range("catSim: no boost pad " + std::to_string(idx));

	// A taken pad needs time left on it, or the engine hands it back at once.
	Check(catsim_arena_set_pad(_arena.get(), idx, state.isActive, std::max(state.cooldown, TICK_TIME)));
	_padStatesStale = true;
}

void CatSimBackend::ResetToRandomKickoff(int seed) {
	Check(catsim_arena_kickoff(_arena.get(), (uint64_t)(uint32_t)seed));

	_carExtras.assign(_carSpecs.size(), {});
	_ballTicksSinceSet = 0;
	_goalScored = false;
	_padStatesStale = true;
}

bool CatSimBackend::IsBallScored() {
	// catSim's own goal comes first; the line check covers a ball that a setter put in the net.
	return _goalScored || IsPastGoalLine(GetBallState().pos);
}

int CatSimBackend::PredictBall(const BallState& start, int numTicks, BallState* out) {
	if (numTicks <= 0)
		return -1;

	const CatSimBallState engineStart = ToEngine(start);
	_predicted.resize(numTicks);
	Check(catsim_arena_predict_ball(_arena.get(), &engineStart, _predicted.size(), _predicted.data()));

	int firstScoringIndex = -1;

	for (int i = 0; i < numTicks; i++) {
		out[i] = FromEngine(_predicted[i]);
		out[i].tickCountSinceUpdate = i + 1;
		if (firstScoringIndex < 0 && IsPastGoalLine(out[i].pos))
			firstScoringIndex = i;
	}

	return firstScoringIndex;
}
