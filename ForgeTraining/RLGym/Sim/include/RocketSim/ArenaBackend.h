#pragma once

#include <RocketSim/Arena.h>

#include <memory>
#include <stdexcept>
#include <vector>

namespace RocketSim::EngineBackend {

/** Filled by Step; Arena fires its bump callback from it. */
struct StepResult {
	struct Bump {
		uint32_t bumperIdx, victimIdx;
		bool isDemo;
	};

	/** In tick order. */
	std::vector<Bump> bumps;

	/**
	 * The step's latest tick, counted from 1, that ended with the ball in a goal, or 0 when none did.
	 * Arena sets it to 0 before the step and asks IsBallScored after it,
	 * so an engine that leaves it alone misses only a ball that came back out within the step.
	 */
	int lastScoredTick = 0;
};

/**
 * One engine's arena, addressed by car and pad index.
 * RocketForge's Arena owns one and is the only caller, from one thread at a time.
 * An engine that isn't one of RocketForge's own derives from this and registers with REGISTER_SIM_ENGINE (RocketSim/EngineRegistry.h).
 * Car states use backend indices for car references: carContact.otherCarID is (car index + 1), or 0 for none.
 *
 * Each backend merges what happens during a step into the car states it returns:
 * ballHitInfo is the car's latest touch and persists across steps, with tickCountWhenHit counted in Step's startTick tick space;
 * wasOnGroundDuringStep accumulates over every stepped tick until ResetCarStepContact.
 */
class ArenaBackend {
public:
	virtual ~ArenaBackend() = default;

	/** Returns the backend car index; indices run 0, 1, 2... in add order. */
	virtual uint32_t AddCar(Team team, const CarConfig& config) = 0;

	/** `controls` holds one entry per car index; the step's first tick is numbered `startTick`. */
	virtual void Step(int ticks, uint64_t startTick, const CarControls* controls, StepResult& out) = 0;

	virtual CarState GetCarState(uint32_t idx) = 0;
	virtual void SetCarState(uint32_t idx, const CarState& state) = 0;
	virtual void ResetCarStepContact(uint32_t idx) = 0;

	/** Engines whose bodies keep nothing between ticks outside CarState and BallState keep these defaults. */
	virtual CarContinuation GetCarContinuation(uint32_t idx) { return {}; }

	virtual void SetCarContinuation(uint32_t idx, const CarContinuation& continuation) {}

	virtual BallContinuation GetBallContinuation() { return {}; }

	virtual void SetBallContinuation(const BallContinuation& continuation) {}

	virtual BallState GetBallState() = 0;
	virtual void SetBallState(const BallState& state) = 0;

	virtual uint32_t NumPads() = 0;
	virtual BoostPadConfig GetPadConfig(uint32_t idx) = 0;

	/** UINT32_MAX = none; Arena maps idx <-> Car*. */
	struct BoostPadStateRaw {
		bool isActive;
		float cooldown;
		uint32_t lockedCarIdx;
		uint32_t prevLockedCarIdx;
	};

	virtual BoostPadStateRaw GetPadState(uint32_t idx) = 0;

	/** Writes NumPads() entries. */
	virtual void GetPadTimers(BoostPadTimers* out) = 0;
	virtual void SetPadState(uint32_t idx, const BoostPadStateRaw& state) = 0;

	virtual void ResetToRandomKickoff(int seed) = 0;
	virtual bool IsBallScored() = 0;

	/**
	 * Dropshot's floor, which Arena asks for only in Dropshot.
	 * An engine that runs Dropshot overrides both; the defaults throw std::logic_error.
	 */
	virtual DropshotTilesState GetTiles() { throw std::logic_error("This simulation engine has no Dropshot floor tiles"); }

	virtual void SetTiles(const DropshotTilesState&) { throw std::logic_error("This simulation engine has no Dropshot floor tiles"); }

	/** Steps a ball-only arena from `start`; writes numTicks states; returns the first scoring index or -1. */
	virtual int PredictBall(const BallState& start, int numTicks, BallState* out) = 0;

	/**
	 * Extends the last prediction; `start` is its final state, and the arguments and result are PredictBall's.
	 * An engine whose PredictBall starts from the arena's own Dropshot tiles overrides this,
	 * to keep the tiles as the last prediction left them.
	 */
	virtual int ContinuePrediction(const BallState& start, int numTicks, BallState* out) { return PredictBall(start, numTicks, out); }

	/**
	 * A copy that steps exactly as this arena would, for Arena::Clone; `arenaTickCount` is the copy's Arena::tickCount.
	 * The default returns null, and Arena::Clone then copies the arena through the state getters and setters,
	 * which leaves out whatever the engine keeps between ticks that they don't carry.
	 */
	virtual std::unique_ptr<ArenaBackend> Clone(const uint64_t& arenaTickCount) { return nullptr; }

	/**
	 * Shifts any backend-cached fields stamped in Arena::tickCount space by `tickShift`.
	 * Called after restoring a cloned backend snapshot onto an arena whose tick count is ahead of the snapshot.
	 */
	virtual void ShiftArenaTick(uint64_t tickShift) {}
};

}
