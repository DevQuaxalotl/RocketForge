#pragma once

#include "Framework.h"
#include "Engine.h"
#include "GameMode.h"
#include "CarConfig.h"
#include "CarControls.h"
#include "CarState.h"
#include "BallState.h"
#include "MutatorConfig.h"
#include "DropshotTiles.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace RocketSim {

namespace EngineBackend {
	class ArenaBackend;
	struct StepResult;
}

enum class RocketSimStage : byte {
	UNINITIALIZED,
	INITIALIZING,
	INITIALIZED
};

/** Loads what every engine in this program needs before its first arena; RocketForge's own engines read the collision meshes. */
void Init(std::filesystem::path collisionMeshesFolder, bool silent = false);

/** Absolute, configure-time path of this source tree's collision_meshes folder; invalid for a binary moved off this machine. */
std::filesystem::path CollisionMeshesFolder();

/** CollisionMeshesFolder() relative to the top-level source directory, for copies of the tree that keep its layout. */
std::filesystem::path CollisionMeshesRelativePath();

RocketSimStage GetStage();

/**
 * True when `engine` has what it needs to run `gameMode`, which for RocketForge's own engines is the mode's meshes that Init loaded.
 * False for an engine this build can't run; throws as GetEngineInfo does for an id no engine has.
 */
bool HasCollisionMeshes(EngineId engine, GameMode gameMode);

class Arena;
struct BallPredTracker;

/**
 * A body's position and velocity in the engine's own units.
 * CarState and BallState convert them to uu and back, which can change their last bit.
 */
struct EngineMotion {
	Vec pos, vel;
};

/**
 * Engine state of a car that CarState leaves out or rounds, but the next tick still reads.
 * v2 sets each wheel's steering, drive and friction late in a tick, and the next tick's friction impulses use those values.
 * Engines without such state leave every field at its default, and ignore it when it is set.
 */
struct CarContinuation {
	struct Wheel {
		float steerAngle = 0;
		float engineForce = 0;
		float brake = 0;
		float latFriction = 0;
		float longFriction = 0;

		/** Extra suspension push set when a wheel compresses deeply against the arena; it carries over while the wheel touches. */
		float extraPushback = 0;
	};

	EngineMotion motion;
	Wheel wheels[4] = {};
};

/** Engine state of the ball that BallState rounds; see CarContinuation. */
struct BallContinuation {
	EngineMotion motion;
};

/** Handle to one car in an Arena. State lives in the arena's engine. */
class Car {
public:
	CarConfig config;
	Team team = Team::BLUE;

	/** Unique within the arena and always > 0. */
	uint32_t id = 0;

	/** The controls the next Arena::Step simulates this car with. */
	CarControls controls;

	CarState GetState();
	void SetState(const CarState& state);

	/** The engine state outside CarState that the next tick reads; see CarContinuation. */
	CarContinuation GetContinuation() const;

	/** Call after SetState, which leaves the continuation alone; together they let the car continue exactly as it would have. */
	void SetContinuation(const CarContinuation& continuation);

	/** Clears the per-step contact flags (wasOnGroundDuringStep). */
	void ResetStepContactState();

	Vec GetForwardDir() const;
	Vec GetRightDir() const;
	Vec GetUpDir() const;

	Arena* _arena = nullptr;
	uint32_t _idx = 0;

	Car() = default;
	Car(const Car&) = delete;
	Car& operator=(const Car&) = delete;
};

class Ball {
public:
	BallState GetState();
	void SetState(const BallState& state);

	/** The engine state outside BallState that the next tick reads; see BallContinuation. */
	BallContinuation GetContinuation() const;

	/** Call after SetState, which leaves the continuation alone. */
	void SetContinuation(const BallContinuation& continuation);

	Arena* _arena = nullptr;
	uint32_t _idx = 0;

	Ball() = default;
	Ball(const Ball&) = delete;
	Ball& operator=(const Ball&) = delete;
};

struct BoostPadConfig {
	Vec pos;
	bool isBig = false;
};

/** The part of a pad's state that changes every step. */
struct BoostPadTimers {
	bool isActive = true;
	float cooldown = 0;
};

struct BoostPadState {
	bool isActive = true;
	float cooldown = 0;

	Car* curLockedCar = nullptr;
	uint32_t prevLockedCarID = 0;
};

class BoostPad {
public:
	BoostPadConfig config;

	BoostPadState GetState() const;
	void SetState(const BoostPadState& state);

	Arena* _arena = nullptr;
	uint32_t _idx = 0;

	BoostPad() = default;
	BoostPad(const BoostPad&) = delete;
	BoostPad& operator=(const BoostPad&) = delete;
};

/** Speed/memory trade-off of the engine's collision caches. */
enum class ArenaMemWeightMode : byte {
	HEAVY,
	LIGHT,
	/** v2 has no balanced mode and runs it as HEAVY. */
	BALANCED
};

struct ArenaConfig {
	ArenaMemWeightMode memWeightMode = ArenaMemWeightMode::HEAVY;

	/** Broadphase bounds and sizing; v3 accepts only the defaults. */
	Vec minPos = Vec(-5600, -6000, 0);
	Vec maxPos = Vec(5600, 6000, 2200);
	float maxAABBLen = 370;

	/** Skips ball rotation updates for speed. Snowday always rotates the ball. */
	bool noBallRot = true;

	/** Uses v2's RocketSim-specific broadphase; turn off only for giant custom maps. */
	bool useCustomBroadphase = true;

	int maxObjects = 512;

	/** Replaces the standard boost pads with customBoostPads; v3 accepts only the defaults. */
	bool useCustomBoostPads = false;
	std::vector<BoostPadConfig> customBoostPads = {};

	EngineId engine = EngineId::V2;
};

typedef std::function<void(Arena* arena, Car* bumper, Car* victim, bool isDemo, void* userInfo)> CarBumpEventFn;

/** One simulated game: cars, ball and boost pads stepped by the engine chosen in ArenaConfig::engine. */
class Arena {
public:
	GameMode gameMode;

	/** Ticks simulated so far. Writable: Step(n) continues from whatever value it holds. */
	uint64_t tickCount = 0;

	float tickTime;

	Ball* ball = nullptr;

	/** In add order. Arena owns the handles. */
	std::vector<Car*> _cars;
	std::vector<BoostPad*> _boostPads;

	uint32_t _lastCarID = 0;
	std::unordered_map<uint32_t, Car*> _carIDMap;

	struct {
		CarBumpEventFn func = nullptr;
		void* userInfo = nullptr;
	} _bumpCallback;

	std::unique_ptr<EngineBackend::ArenaBackend> _backend;

	/** tickCount after the latest tick that Step saw end with the ball in a goal; unset once the ball is set or a kickoff starts. */
	std::optional<uint64_t> _lastScoredTick;

	/**
	 * The caller owns the result.
	 * Throws EngineUnavailableError when config.engine isn't built,
	 * and std::invalid_argument when no engine has that id or the engine refuses the mode, tick rate or config.
	 */
	static Arena* Create(GameMode gameMode, const ArenaConfig& config = {}, float tickRate = 120);
	~Arena();

	/**
	 * A copy that the caller owns, with the same cars, ids, controls, ball, pads, tiles and tickCount, and no bump callback.
	 * It steps exactly as this arena would when the engine copies its arenas itself, through ArenaBackend::Clone, as v3 does.
	 * Otherwise it starts from the same state but without what the engine keeps outside it,
	 * such as the collision bounds v2's wheels find other cars by,
	 * so it stays close for a few ticks and can then drift.
	 */
	Arena* Clone();

	/**
	 * Makes copy what Clone returns now, for a caller that copies this arena again and again.
	 * Building an arena can take longer than a tick, as v2's does,
	 * so copy's state is set instead when the engine doesn't copy its arenas itself and declares EngineInfo::restoresCarStateExactly.
	 * Otherwise copy is replaced.
	 * copy is null or came from this arena, which has had the same cars since.
	 */
	void CloneInto(std::unique_ptr<Arena>& copy);

	/**
	 * Clones only the underlying engine backend, bound to `arenaTickCount`, for exact engine-native snapshots.
	 * `arenaTickCount` must outlive the returned backend.
	 * Returns null when the engine doesn't implement ArenaBackend::Clone.
	 */
	std::unique_ptr<EngineBackend::ArenaBackend> CloneBackend(const uint64_t& arenaTickCount) const;

	/**
	 * Replaces the underlying engine backend with a cloned snapshot bound to this arena's tickCount,
	 * shifts backend-cached arena-tick fields by `tickShift`, and discards any stale ball-prediction cache.
	 * `backend` must come from an arena with the same engine, mode, cars, and pads;
	 * throws `std::invalid_argument` if null or if its pad count differs.
	 */
	void RestoreBackend(std::unique_ptr<EngineBackend::ArenaBackend> backend, uint64_t tickShift);

	Arena(const Arena&) = delete;
	Arena& operator=(const Arena&) = delete;

	EngineId GetEngine() const { return _config.engine; }

	const std::vector<Car*>& GetCars() { return _cars; }
	const std::vector<BoostPad*>& GetBoostPads() { return _boostPads; }

	/** Writes one entry per pad, in _boostPads order; cheaper than each pad's GetState since it skips the locked-car lookups. */
	void GetBoostPadTimers(BoostPadTimers* out) const;
	const MutatorConfig& GetMutatorConfig() { return _mutatorConfig; }
	const ArenaConfig& GetArenaConfig() const { return _config; }

	float GetTickRate() const { return 1 / tickTime; }

	Car* AddCar(Team team, const CarConfig& config = CAR_CONFIG_OCTANE);

	/** Returns null when no car has that id. */
	Car* GetCar(uint32_t id);

	/** Simulates every car with its current controls, then fires the bump callback for each bump in tick order. */
	void Step(int ticksToSimulate = 1);

	void ResetToRandomKickoff(int seed = -1);

	/** True while the ball is in a goal; works in every game mode (never true in THE_VOID). */
	bool IsBallScored() const;

	/**
	 * Whether the ball is in a goal now, or was after any tick stepped since tickCount was `sinceTick`.
	 * A ball can cross the line and come back out within one Step, which IsBallScored alone would miss.
	 * Setting the ball or starting a kickoff forgets earlier ticks.
	 */
	bool WasBallScoredSince(uint64_t sinceTick) const;

	/**
	 * Purposely overestimating straight-line shot check, like the game's own shot prediction; ignores wall and ceiling bounces.
	 * extraMargin widens the goal (negative to narrow it). Throws unless CanPredictGoals().
	 */
	bool IsBallProbablyGoingIn(float maxTime = 2.f, float extraMargin = 0, Team* goalTeamOut = nullptr) const;

	/** Whether IsBallProbablyGoingIn supports this arena's game mode: Soccar, Snowday and Hoops. */
	bool CanPredictGoals() const;

	/** Ball state `time` seconds ahead, from a prediction tracker shared by every caller on this arena. */
	BallState GetFutureBallState(float time);

	/** True when the last prediction scores; outputs the time to score and where. */
	bool GetPredictedScore(float& outScoreTime, Vec& outScorePos) const;

	void SetCarBumpCallback(CarBumpEventFn callbackFn, void* userInfo = nullptr) {
		_bumpCallback.func = callbackFn;
		_bumpCallback.userInfo = userInfo;
	}

	/** Dropshot only; throws std::logic_error in other modes. */
	DropshotTilesState GetDropshotTilesState() const;
	void SetDropshotTilesState(const DropshotTilesState& tilesState);

private:
	Arena(GameMode gameMode, const ArenaConfig& config, float tickRate);

	/** Makes the ball and boost pad handles for the engine's arena in _backend. */
	void AddHandles();

	/** Makes the handle of the engine's car at idx, which the engine has already added. */
	Car* AddCarHandle(Team team, const CarConfig& config, uint32_t idx);

	/** A copy made by the engine itself, or null when the engine doesn't copy its arenas. */
	std::unique_ptr<Arena> CloneByEngine();

	/** A new arena set to this one's state. */
	std::unique_ptr<Arena> CloneByState();

	/** Takes source's tickCount, and each car's id and controls. */
	void CopyHandlesFrom(const Arena& source);

	/** Sets every car, the ball, the pads and the tiles to source's, through the engine's setters. */
	void CopyStateFrom(Arena& source);

	ArenaConfig _config;
	MutatorConfig _mutatorConfig;
	BallPredTracker* _ballPredTracker = nullptr;

	/** Reused by every Step so stepping doesn't allocate. */
	std::vector<CarControls> _stepControls;
	std::unique_ptr<EngineBackend::StepResult> _stepResult;
};

}
