#include "ArenaSnapshot.h"

#include <RocketSim/ArenaBackend.h>
#include <RocketSim/Engine.h>

#include <bit>
#include <limits>
#include <mutex>

using namespace RLGC;

struct RLGC::ArenaSnapshot::BackendSnapshot {
	// NOTE: `tickCount` must stay declared before `backend` so `backend` (which holds a reference to it) is destroyed first.
	uint64_t tickCount = 0;
	std::unique_ptr<RocketSim::EngineBackend::ArenaBackend> backend;
	mutable std::mutex cloneMutex;
};

namespace {
	constexpr uint64_t NO_TICK = std::numeric_limits<uint64_t>::max();
	constexpr uint64_t FNV_OFFSET = 14695981039346656037ull;
	constexpr uint64_t FNV_PRIME = 1099511628211ull;

	void HashBits(uint64_t& hash, uint32_t bits) {
		hash = (hash ^ bits) * FNV_PRIME;
	}

	void HashFloat(uint64_t& hash, float value) {
		HashBits(hash, std::bit_cast<uint32_t>(value));
	}

	void HashVec(uint64_t& hash, const Vec& vec) {
		HashFloat(hash, vec.x);
		HashFloat(hash, vec.y);
		HashFloat(hash, vec.z);
	}

	void HashPhys(uint64_t& hash, const PhysState& phys) {
		HashVec(hash, phys.pos);
		HashVec(hash, phys.vel);
		HashVec(hash, phys.angVel);
	}

	int IndexOfCar(Arena& arena, uint32_t carId) {
		Car* car = carId ? arena.GetCar(carId) : nullptr;
		return car ? static_cast<int>(car->_idx) : -1;
	}

	uint64_t ShiftTick(uint64_t tick, uint64_t shift) {
		return tick == NO_TICK ? tick : tick + shift;
	}
}

void RLGC::ArenaSnapshot::Capture(Arena& arena, const GameState& state, const std::vector<Action>* policyActions) {
	tickCount = arena.tickCount;
	ball = arena.ball->GetState();
	ballContinuation = arena.ball->GetContinuation();
	deltaTime = state.deltaTime;
	lastTouchCarIndex = IndexOfCar(arena, state.lastTouchCarID < 0 ? 0 : static_cast<uint32_t>(state.lastTouchCarID));

	fingerprint = FNV_OFFSET;
	HashPhys(fingerprint, ball);

	cars.resize(arena._cars.size());

	for (size_t i = 0; i < cars.size(); i++) {
		Car* car = arena._cars[i];
		const Player& player = state.players[i];
		CarEntry& entry = cars[i];
		entry.state = car->GetState();
		entry.continuation = car->GetContinuation();
		entry.controls = car->controls;
		entry.prevAction = player.prevAction;
		entry.ballTouchedStep = player.ballTouchedStep;
		entry.ballTouchedTick = player.ballTouchedTick;

		// Car ids belong to the arena, so the bumped car is kept as its index + 1, with zero still meaning none.
		uint32_t& otherCar = entry.state.carContact.otherCarID;
		otherCar = static_cast<uint32_t>(IndexOfCar(arena, otherCar) + 1);

		HashPhys(fingerprint, entry.state);
		HashFloat(fingerprint, entry.state.boost);
	}

	pads.resize(arena._boostPads.size());

	for (size_t i = 0; i < pads.size(); i++) {
		const BoostPadState pad = arena._boostPads[i]->GetState();
		pads[i] = {
			pad.isActive,
			pad.cooldown,
			pad.curLockedCar ? static_cast<int>(pad.curLockedCar->_idx) : -1,
			IndexOfCar(arena, pad.prevLockedCarID),
		};
	}

	if (policyActions)
		this->policyActions.assign(policyActions->begin(), policyActions->end());
	else
		this->policyActions.clear();

	if (!RocketSim::GetEngineInfo(arena.GetEngine()).restoresCarStateExactly) {
		auto native = std::make_shared<BackendSnapshot>();
		native->tickCount = tickCount;
		native->backend = arena.CloneBackend(native->tickCount);
		backendSnapshot = native->backend ? std::move(native) : nullptr;
	} else {
		backendSnapshot.reset();
	}
}

void RLGC::ArenaSnapshot::RestoreArena(Arena& arena) const {
	RG_ASSERT(arena._cars.size() == cars.size() && arena._boostPads.size() == pads.size());

	// Hit ticks are compared with the arena's tick count, so they move with it; moving it back could repeat ticks in rewards' caches.
	const uint64_t restoredTick = std::max(arena.tickCount, tickCount);
	const uint64_t shift = restoredTick - tickCount;
	arena.tickCount = restoredTick;

	if (backendSnapshot) {
		std::unique_ptr<RocketSim::EngineBackend::ArenaBackend> restored;
		{
			const std::lock_guard<std::mutex> lock(backendSnapshot->cloneMutex);
			restored = backendSnapshot->backend->Clone(arena.tickCount);
		}

		arena.RestoreBackend(std::move(restored), shift);
		for (size_t i = 0; i < cars.size(); i++)
			arena._cars[i]->controls = cars[i].controls;
		return;
	}

	BallState ballState = ball;
	if (ballState.dsInfo.hasDamaged)
		ballState.dsInfo.lastDamageTick += shift;
	arena.ball->SetState(ballState);
	arena.ball->SetContinuation(ballContinuation);

	for (size_t i = 0; i < cars.size(); i++) {
		Car* car = arena._cars[i];
		const CarEntry& entry = cars[i];

		CarState carState = entry.state;
		uint32_t& otherCar = carState.carContact.otherCarID;
		otherCar = otherCar ? arena._cars[otherCar - 1]->id : 0;

		BallHitInfo& hit = carState.ballHitInfo;
		hit.tickCountWhenHit = ShiftTick(hit.tickCountWhenHit, shift);
		hit.tickCountWhenExtraImpulseApplied = ShiftTick(hit.tickCountWhenExtraImpulseApplied, shift);

		car->SetState(carState);
		car->SetContinuation(entry.continuation);
		car->controls = entry.controls;
	}

	for (size_t i = 0; i < pads.size(); i++) {
		const PadEntry& entry = pads[i];
		BoostPadState pad;
		pad.isActive = entry.isActive;
		pad.cooldown = entry.cooldown;
		pad.curLockedCar = entry.lockedCarIndex >= 0 ? arena._cars[entry.lockedCarIndex] : nullptr;
		pad.prevLockedCarID = entry.prevLockedCarIndex >= 0 ? arena._cars[entry.prevLockedCarIndex]->id : 0;
		arena._boostPads[i]->SetState(pad);
	}
}

void RLGC::ArenaSnapshot::RestoreStepState(Arena& arena, GameState& state, std::vector<Action>* policyActions) const {
	RG_ASSERT(state.players.size() == cars.size());

	state.deltaTime = deltaTime;
	state.lastTouchCarID = lastTouchCarIndex >= 0 ? static_cast<int>(arena._cars[lastTouchCarIndex]->id) : -1;

	for (size_t i = 0; i < cars.size(); i++) {
		Player& player = state.players[i];
		player.prevAction = cars[i].prevAction;
		player.ballTouchedStep = cars[i].ballTouchedStep;
		player.ballTouchedTick = cars[i].ballTouchedTick;
	}

	if (!policyActions)
		return;

	policyActions->resize(cars.size());
	for (size_t i = 0; i < cars.size(); i++)
		(*policyActions)[i] = this->policyActions.empty() ? cars[i].prevAction : this->policyActions[i];
}

uint64_t RLGC::CarLayoutKey(Arena& arena) {
	uint64_t key = FNV_OFFSET;
	HashBits(key, static_cast<uint32_t>(arena._cars.size()));

	for (const Car* car : arena._cars) {
		const CarConfig& config = car->config;
		HashBits(key, static_cast<uint32_t>(car->team));
		HashBits(key, config.threeWheels);
		HashVec(key, config.hitboxSize);
		HashVec(key, config.hitboxPosOffset);

		for (const WheelPairConfig& wheels : {config.frontWheels, config.backWheels}) {
			HashFloat(key, wheels.wheelRadius);
			HashFloat(key, wheels.suspensionRestLength);
			HashVec(key, wheels.connectionPointOffset);
		}
	}

	return key;
}
