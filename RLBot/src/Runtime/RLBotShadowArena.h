#pragma once

#include <RLGymCPP/Gamestates/GameState.h>
#include <RocketSim/Arena.h>
#include <rlbot/Bot.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

/** The angle, in degrees, of the rotation that takes one orientation to the other. */
float RLBotRotationDegrees(const RocketSim::RotMat& a, const RocketSim::RotMat& b);

/** The car preset whose hitbox is closest to the one a packet reports; Octane when the packet has none. */
const RocketSim::CarConfig& RLBotNearestCarConfig(const rlbot::flat::BoxShape* hitbox);

/**
 * A car state to start the simulator from: the runner's reading of the packet,
 * with what a packet doesn't report, the car's contact, carried on from the simulator,
 * and the input the game applied on the packet's tick, so a held jump isn't taken as a new press.
 */
RocketSim::CarState RLBotSeedCarState(
    const RLGC::Player& reading,
    const RocketSim::CarState& simulated,
    const rlbot::flat::PlayerInfo& info
);

/**
 * A simulator kept in step with the game, so the policy sees each car's flags and timers as training's simulator reports them.
 * Each car's body and boost come from the packet, which is the game's own;
 * its contact, jump, flip and boost timers come from the simulator.
 * Every packet steps it with the inputs the game applied, then sets a car that has drifted from the packet back to the packet's body,
 * boost and demolition, keeping the simulator's own contact, jump, flip and boost state.
 * A jump, double-jump or flip latch the packet has set is taken at once, so the policy is never offered a move the car has used.
 * A latch only the simulator has set stays: RocketSim marks some moves differently from the game,
 * such as a dodge without a first jump, which sets has-jumped, and the policy learned RocketSim's way.
 * A latch the game had set and clears is cleared here too, so a flip reset the simulator missed still gives the flip back.
 * A car the simulator starts over from the packet keeps the runner's reading on that packet,
 * because the simulator only learns the car's contact when it next steps.
 */
class RLBotShadowArena {
public:
    /**
     * How far a car may drift from the packet before it is set back to it.
     * Well above the simulator's error over one tick, because setting a car rebuilds timers the engine keeps outside CarState
     * from the ones CarState has, and RocketSim v3's rebuilt jump timer can keep a landed car from re-arming its jump.
     */
    static constexpr float POSITION_TOLERANCE = 1.f;
    static constexpr float VELOCITY_TOLERANCE = 5.f;
    static constexpr float ANGULAR_VELOCITY_TOLERANCE = 0.5f;
    static constexpr float ROTATION_TOLERANCE_DEGREES = 1.f;
    static constexpr float BOOST_TOLERANCE = 1.f;
    static constexpr float DEMO_TIMER_TOLERANCE = 0.05f;

    /** How far a pad's cooldown may be from the packet's before the pad is set back to it. */
    static constexpr float PAD_TIMER_TOLERANCE = 0.05f;

    /** Farther than a car strays from the simulator's between packets, so a car this far away was moved by state setting. */
    static constexpr float TELEPORT_DISTANCE = 100.f;

    /**
     * engine and tickSkip are the ones the agent trained with.
     * Throws when the engine can't run gameMode, so a runner can refuse before play starts.
     */
    RLBotShadowArena(RocketSim::EngineId engine, RocketSim::GameMode gameMode, int tickSkip);

    /**
     * Steps to this packet, fits to it, and rewrites each player in state from the simulator.
     * state is the runner's reading of packet; ticks is the physics ticks since the previous packet.
     * A packet that restarted the clock, or that changes the cars, starts the simulator over from the packet.
     * The ball, the boost pads, and in Dropshot the floor's tiles follow the packet.
     */
    void Update(const rlbot::flat::GamePacket& packet, RLGC::GameState& state, int ticks, bool restarted);

    /**
     * Starts a policy step, whose ground contact each player's wasOnGroundDuringStep reports, on the tick the policy decided on:
     * lookAheadTicks past the latest packet.
     */
    void StartPolicyStep(int lookAheadTicks);

    /** Per car, the input the game applies on each tick ahead, the first tick first. */
    using PlannedInputs = std::unordered_map<size_t, std::vector<RocketSim::CarControls>>;

    /**
     * Rewrites the cars, ball, boost pads and Dropshot floor in state as the simulator expects them ticks ticks after the latest packet.
     * It steps a copy, so the shadow arena itself stays in step with the packets.
     * Unlike Update, each car's body is the simulator's too, since no packet reports that moment yet.
     * A car that respawns within those ticks stays demolished, since the simulator can't tell where the game will put it.
     * A car in plannedInputs needs an input for each tick; every other car holds the input it applied on the latest packet.
     */
    void LookAhead(RLGC::GameState& state, int ticks, const PlannedInputs& plannedInputs);

    /** Each car's state after stepping to the latest packet, before it was fitted; empty when that packet started the simulator over. */
    const std::vector<RocketSim::CarState>& Predicted() const { return _predicted; }

private:
    static constexpr int64_t NO_TICK = -1;

    /** Follows one of a car's jump, double-jump and flip latches, to notice when only the game has cleared it. */
    class MoveLatch {
    public:
        /** Starts over from what the game reports. */
        void Restart(bool game) {
            _game = game;
            _ticksSinceCleared.reset();
        }

        /**
         * Notes the latch in the game and in the simulator, ticks after the last call.
         * True once, when the game has had it cleared for GIVE_BACK_TICKS and the simulator still has it set.
         */
        bool GivenBack(bool game, bool simulated, int ticks);

    private:
        bool _game = false;

        /** Set while the simulator lags behind the game in clearing the latch. */
        std::optional<int> _ticksSinceCleared;
    };

    struct CarLatches {
        MoveLatch jump;
        MoveLatch doubleJump;
        MoveLatch flip;
    };

    /**
     * How long the simulator gets to clear a latch by itself.
     * Its car can land a tick or two after the game's, and setting a car that is landing can keep it from re-arming its jump.
     */
    static constexpr int GIVE_BACK_TICKS = 3;

    std::unique_ptr<RocketSim::Arena> CreateArena() const;
    bool SameCars(const RLGC::GameState& state) const;
    void Rebuild(const rlbot::flat::GamePacket& packet, const RLGC::GameState& state);
    void SeedCar(size_t car, const rlbot::flat::GamePacket& packet, const RLGC::GameState& state);

    /** Gives each car the input the packet reports the game applied, which the game holds through the ticks the packet skipped. */
    void HoldPacketInputs(const rlbot::flat::GamePacket& packet);
    void SetField(const RLGC::GameState& state);
    void SetPads(const RLGC::GameState& state);
    void WritePlayers(RLGC::GameState& state);

    RocketSim::EngineId _engine;
    RocketSim::GameMode _gameMode;
    int _tickSkip;
    std::unique_ptr<RocketSim::Arena> _arena;

    /** The copy LookAhead steps, kept because building one can take longer than a tick. */
    std::unique_ptr<RocketSim::Arena> _ahead;
    std::vector<RocketSim::CarState> _predicted;

    std::vector<CarLatches> _latches;

    /** The simulator's index of each boost pad, in the packet's order. */
    std::vector<size_t> _padIndices;

    /** The arena tick each car last touched the ground on, or NO_TICK. */
    std::vector<int64_t> _lastGroundTicks;

    /** The arena tick the current policy step started on, which may be ahead of the arena; NO_TICK before the first. */
    int64_t _policyStepStart = NO_TICK;

    /** The cars started over from the latest packet, which keep the runner's reading of it. */
    std::vector<bool> _seeded;
};
