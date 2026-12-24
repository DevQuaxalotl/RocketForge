#include "RLBotShadowArena.h"

#include "RLBotPacketConversion.h"

#include <RocketSim/CarConfig.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>

using namespace RLGC;
using RocketSim::CarConfig;
using RocketSim::CarState;

namespace {
    // Whether the simulator's car has moved away from the packet's, or lacks a jump or flip the game has used.
    bool Drifted(const CarState& simulated, const Player& reading) {
        const bool latchMissing = (reading.hasJumped && !simulated.hasJumped) || (reading.hasDoubleJumped && !simulated.hasDoubleJumped) ||
            (reading.hasFlipped && !simulated.hasFlipped);

        return latchMissing || simulated.pos.Dist(reading.pos) > RLBotShadowArena::POSITION_TOLERANCE ||
            simulated.vel.Dist(reading.vel) > RLBotShadowArena::VELOCITY_TOLERANCE ||
            simulated.angVel.Dist(reading.angVel) > RLBotShadowArena::ANGULAR_VELOCITY_TOLERANCE ||
            RLBotRotationDegrees(simulated.rotMat, reading.rotMat) > RLBotShadowArena::ROTATION_TOLERANCE_DEGREES ||
            std::abs(simulated.boost - reading.boost) > RLBotShadowArena::BOOST_TOLERANCE ||
            std::abs(simulated.demoRespawnTimer - reading.demoRespawnTimer) > RLBotShadowArena::DEMO_TIMER_TOLERANCE;
    }

    /** The arena's index of each pad, in the order packets and game states list them. */
    std::vector<size_t> FindPadIndices(RocketSim::Arena& arena, const GameState& state) {
        constexpr float SAME_PLACE_DISTANCE_SQUARED = 10.f;

        const std::vector<RocketSim::BoostPad*>& pads = arena.GetBoostPads();
        const Vec* locations = state.GetBoostLocations();
        std::vector<size_t> indices;

        for (int i = 0; i < state.GetBoostLocationAmount(); i++) {
            const auto pad = std::find_if(pads.begin(), pads.end(), [&](const RocketSim::BoostPad* candidate) {
                return candidate->config.pos.DistSq2D(locations[i]) < SAME_PLACE_DISTANCE_SQUARED;
            });

            if (pad == pads.end())
                throw std::runtime_error("the simulator has no boost pad where the game has pad " + std::to_string(i));

            indices.push_back(pad - pads.begin());
        }

        return indices;
    }

    /** Steps arena one tick and notes the cars that touched the ground on it. */
    void StepOneTick(RocketSim::Arena& arena, std::vector<int64_t>& lastGroundTicks) {
        const std::vector<RocketSim::Car*>& cars = arena.GetCars();

        for (RocketSim::Car* car : cars)
            car->ResetStepContactState();

        arena.Step();

        for (size_t i = 0; i < cars.size(); i++) {
            if (cars[i]->GetState().wasOnGroundDuringStep)
                lastGroundTicks[i] = (int64_t)arena.tickCount;
        }
    }
}

float RLBotRotationDegrees(const RotMat& a, const RotMat& b) {
    constexpr float RADIANS_TO_DEGREES = 180.f / 3.14159265f;
    const float trace = a.forward.Dot(b.forward) + a.right.Dot(b.right) + a.up.Dot(b.up);
    const float cosine = std::clamp((trace - 1.f) / 2.f, -1.f, 1.f);

    return std::acos(cosine) * RADIANS_TO_DEGREES;
}

const CarConfig& RLBotNearestCarConfig(const rlbot::flat::BoxShape* hitbox) {
    static const CarConfig* const PRESETS[] = {
        &RocketSim::CAR_CONFIG_OCTANE,
        &RocketSim::CAR_CONFIG_DOMINUS,
        &RocketSim::CAR_CONFIG_PLANK,
        &RocketSim::CAR_CONFIG_BREAKOUT,
        &RocketSim::CAR_CONFIG_HYBRID,
        &RocketSim::CAR_CONFIG_MERC,
    };

    if (!hitbox)
        return RocketSim::CAR_CONFIG_OCTANE;

    const Vec size = Vec(hitbox->length(), hitbox->width(), hitbox->height());
    const CarConfig* nearest = PRESETS[0];

    for (const CarConfig* preset : PRESETS) {
        if (preset->hitboxSize.Dist(size) < nearest->hitboxSize.Dist(size))
            nearest = preset;
    }

    return *nearest;
}

CarState RLBotSeedCarState(const Player& reading, const CarState& simulated, const rlbot::flat::PlayerInfo& info) {
    CarState seeded = static_cast<const CarState&>(reading);

    std::copy(std::begin(simulated.wheelsWithContact), std::end(simulated.wheelsWithContact), std::begin(seeded.wheelsWithContact));
    seeded.worldContact = simulated.worldContact;
    seeded.carContact = simulated.carContact;
    seeded.lastControls = static_cast<RocketSim::CarControls>(ToAction(info.last_input()));

    return seeded;
}

bool RLBotShadowArena::MoveLatch::GivenBack(bool game, bool simulated, int ticks) {
    const bool cleared = _game && !game;
    _game = game;

    if (game || !simulated)
        _ticksSinceCleared.reset();
    else if (cleared)
        _ticksSinceCleared = 0;
    else if (_ticksSinceCleared)
        *_ticksSinceCleared += ticks;

    if (!_ticksSinceCleared || *_ticksSinceCleared < GIVE_BACK_TICKS)
        return false;

    // Given back once: if the simulator's car uses the move again, that latch is its own.
    _ticksSinceCleared.reset();
    return true;
}

RLBotShadowArena::RLBotShadowArena(RocketSim::EngineId engine, RocketSim::GameMode gameMode, int tickSkip) :
        _engine(engine),
        _gameMode(gameMode),
        _tickSkip(tickSkip),
        _arena(CreateArena()) {
}

void RLBotShadowArena::Update(const rlbot::flat::GamePacket& packet, GameState& state, int ticks, bool restarted) {
    _predicted.clear();
    _seeded.assign(state.players.size(), false);

    const bool sameCars = SameCars(state);

    if (restarted || !sameCars) {
        // A kickoff keeps the arena; only a new set of cars needs a new one.
        if (!sameCars)
            Rebuild(packet, state);

        for (size_t i = 0; i < state.players.size(); i++)
            SeedCar(i, packet, state);

        HoldPacketInputs(packet);
        SetField(state);
        WritePlayers(state);
        return;
    }

    const std::vector<RocketSim::Car*>& cars = _arena->GetCars();

    std::vector<bool> wereDemoed;
    for (RocketSim::Car* car : cars)
        wereDemoed.push_back(car->GetState().isDemoed);

    HoldPacketInputs(packet);

    for (int tick = 0; tick < ticks; tick++)
        StepOneTick(*_arena, _lastGroundTicks);

    for (size_t i = 0; i < cars.size(); i++) {
        const Player& reading = state.players[i];
        const CarState simulated = cars[i]->GetState();
        _predicted.push_back(simulated);

        // A car demolished, respawned or moved by state setting has nothing to carry on from, its latches included.
        const bool moved = simulated.pos.Dist(reading.pos) > TELEPORT_DISTANCE;

        // The simulator respawns a car at a random spawn point, with its jump and flip back and their timers at zero.
        // The game keeps a flip used before the demolition, so even a car that respawned in the right place starts over.
        const bool respawned = wereDemoed[i] && !reading.isDemoed;

        if (reading.isDemoed != simulated.isDemoed || respawned || moved) {
            SeedCar(i, packet, state);
            continue;
        }

        CarLatches& latches = _latches[i];
        const bool jumpBack = latches.jump.GivenBack(reading.hasJumped, simulated.hasJumped, ticks);
        const bool doubleJumpBack = latches.doubleJump.GivenBack(reading.hasDoubleJumped, simulated.hasDoubleJumped, ticks);
        const bool flipBack = latches.flip.GivenBack(reading.hasFlipped, simulated.hasFlipped, ticks);

        if (!Drifted(simulated, reading) && !jumpBack && !doubleJumpBack && !flipBack)
            continue;

        CarState fitted = simulated;
        static_cast<PhysState&>(fitted) = static_cast<const PhysState&>(reading);
        fitted.boost = reading.boost;
        fitted.demoRespawnTimer = reading.demoRespawnTimer;

        // A simulator that brushed the ground the game didn't touch has cleared these too early.
        fitted.hasJumped |= reading.hasJumped;
        fitted.hasDoubleJumped |= reading.hasDoubleJumped;
        fitted.hasFlipped |= reading.hasFlipped;

        fitted.hasJumped &= !jumpBack;
        fitted.hasDoubleJumped &= !doubleJumpBack;
        fitted.hasFlipped &= !flipBack;

        // The time to flip after a jump starts over with the jump; the simulator would only do that on its next step.
        if (jumpBack)
            fitted.airTimeSinceJump = 0.f;

        // The flip the car got back can't still be turning it, unless the game says so.
        if (flipBack)
            fitted.isFlipping &= reading.isFlipping;

        cars[i]->SetState(fitted);
    }

    SetField(state);
    WritePlayers(state);
}

void RLBotShadowArena::StartPolicyStep(int lookAheadTicks) {
    _policyStepStart = (int64_t)_arena->tickCount + lookAheadTicks;
}

void RLBotShadowArena::LookAhead(GameState& state, int ticks, const PlannedInputs& plannedInputs) {
    if (ticks <= 0)
        return;

    _arena->CloneInto(_ahead);
    const std::vector<RocketSim::Car*>& cars = _ahead->GetCars();
    std::vector<int64_t> lastGroundTicks = _lastGroundTicks;

    for (int tick = 0; tick < ticks; tick++) {
        for (const auto& [car, inputs] : plannedInputs)
            cars.at(car)->controls = inputs.at(tick);

        StepOneTick(*_ahead, lastGroundTicks);
    }

    state.ball = _ahead->ball->GetState();

    // The predicted ball may have damaged tiles on the way.
    state.UpdateDropshotTiles(*_ahead);

    std::vector<RocketSim::BoostPadTimers> pads(_ahead->GetBoostPads().size());
    _ahead->GetBoostPadTimers(pads.data());

    for (size_t i = 0; i < _padIndices.size(); i++) {
        const RocketSim::BoostPadTimers& pad = pads[_padIndices[i]];
        const size_t inverted = _padIndices.size() - 1 - i;

        state.boostPads[i] = pad.isActive;
        state.boostPadsInv[inverted] = pad.isActive;
        state.boostPadTimers[i] = pad.cooldown;
        state.boostPadTimersInv[inverted] = pad.cooldown;
    }

    Player* const noPreviousPlayer = nullptr;

    for (size_t i = 0; i < cars.size(); i++) {
        Player& player = state.players[i];

        // The simulator respawns a car at a spawn point of its own choosing, so where the game will put it isn't known yet.
        if (player.isDemoed && !cars[i]->GetState().isDemoed)
            continue;

        Player predicted = {};
        predicted.UpdateFromCar(cars[i], _ahead->tickCount, _tickSkip, player.prevAction, noPreviousPlayer);

        predicted.index = player.index;
        predicted.carId = player.carId;
        predicted.team = player.team;
        predicted.wasOnGroundDuringStep = lastGroundTicks[i] > _policyStepStart;

        player = predicted;
    }
}

bool RLBotShadowArena::SameCars(const GameState& state) const {
    if (!_arena || _arena->GetCars().size() != state.players.size())
        return false;

    for (size_t i = 0; i < state.players.size(); i++) {
        if (_arena->GetCars()[i]->team != state.players[i].team)
            return false;
    }

    return true;
}

std::unique_ptr<RocketSim::Arena> RLBotShadowArena::CreateArena() const {
    RocketSim::ArenaConfig config = {};
    config.engine = _engine;

    return std::unique_ptr<RocketSim::Arena>(RocketSim::Arena::Create(_gameMode, config));
}

void RLBotShadowArena::Rebuild(const rlbot::flat::GamePacket& packet, const GameState& state) {
    // An arena can't remove cars, so the arena made empty in the constructor is the only one reused.
    if (!_arena->GetCars().empty())
        _arena = CreateArena();

    _ahead.reset();
    _padIndices = FindPadIndices(*_arena, state);
    _policyStepStart = NO_TICK;
    _lastGroundTicks.assign(state.players.size(), NO_TICK);
    _latches.assign(state.players.size(), {});

    for (size_t i = 0; i < state.players.size(); i++)
        _arena->AddCar(state.players[i].team, RLBotNearestCarConfig(packet.players()->Get(i)->hitbox()));
}

void RLBotShadowArena::SeedCar(size_t car, const rlbot::flat::GamePacket& packet, const GameState& state) {
    RocketSim::Car* simulatedCar = _arena->GetCars()[car];
    simulatedCar->SetState(RLBotSeedCarState(state.players[car], simulatedCar->GetState(), *packet.players()->Get(car)));
    _lastGroundTicks[car] = state.players[car].wasOnGroundDuringStep ? (int64_t)_arena->tickCount : NO_TICK;
    _seeded[car] = true;

    const Player& reading = state.players[car];
    _latches[car].jump.Restart(reading.hasJumped);
    _latches[car].doubleJump.Restart(reading.hasDoubleJumped);
    _latches[car].flip.Restart(reading.hasFlipped);
}

void RLBotShadowArena::HoldPacketInputs(const rlbot::flat::GamePacket& packet) {
    const std::vector<RocketSim::Car*>& cars = _arena->GetCars();

    for (size_t i = 0; i < cars.size(); i++)
        cars[i]->controls = static_cast<RocketSim::CarControls>(ToAction(packet.players()->Get(i)->last_input()));
}

void RLBotShadowArena::SetField(const GameState& state) {
    // The ball only steps here so cars can collide with it.
    _arena->ball->SetState(state.ball);
    SetPads(state);

    // A tile the simulator broke differently from the game would hold a car up where the game's falls, or the reverse.
    SetDropshotFloor(*_arena, state.dropshotTiles);
}

void RLBotShadowArena::SetPads(const GameState& state) {
    const std::vector<RocketSim::BoostPad*>& pads = _arena->GetBoostPads();
    std::vector<RocketSim::BoostPadTimers> simulated(pads.size());
    _arena->GetBoostPadTimers(simulated.data());

    for (size_t i = 0; i < _padIndices.size(); i++) {
        const size_t pad = _padIndices[i];

        // The game reports a pad it is about to bring back with a time just below zero.
        const float cooldown = std::max(state.boostPadTimers[i], 0.f);
        const bool sameCooldown = std::abs(simulated[pad].cooldown - cooldown) <= PAD_TIMER_TOLERANCE;

        // Setting a pad drops the car the simulator has on it, so a pad that agrees is left alone.
        if (simulated[pad].isActive == state.boostPads[i] && sameCooldown)
            continue;

        RocketSim::BoostPadState fitted;
        fitted.isActive = state.boostPads[i];
        fitted.cooldown = cooldown;
        pads[pad]->SetState(fitted);
    }
}

void RLBotShadowArena::WritePlayers(GameState& state) {
    const std::vector<RocketSim::Car*>& cars = _arena->GetCars();
    Player* const noPreviousPlayer = nullptr;

    for (size_t i = 0; i < cars.size(); i++) {
        if (_seeded[i])
            continue;

        Player& player = state.players[i];

        // Training's own conversion, so every flag and timer means what it meant in training.
        Player simulated = {};
        simulated.UpdateFromCar(cars[i], _arena->tickCount, _tickSkip, player.prevAction, noPreviousPlayer);

        // The simulator numbers its cars itself; the packet's identity stays.
        simulated.index = player.index;
        simulated.carId = player.carId;
        simulated.team = player.team;
        simulated.wasOnGroundDuringStep = _lastGroundTicks[i] > _policyStepStart;

        // The packet's body and boost are the game's own; the simulator adds only what packets lack or report differently.
        static_cast<PhysState&>(simulated) = static_cast<const PhysState&>(player);
        simulated.boost = player.boost;

        player = simulated;
    }
}
