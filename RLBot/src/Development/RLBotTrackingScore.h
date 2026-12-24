#pragma once

#include "Runtime/RLBotClientExtension.h"
#include "Runtime/RLBotPacketConversion.h"
#include "Runtime/RLBotShadowArena.h"
#include "Runtime/RLBotTiming.h"

#include <RocketSim/Arena.h>
#include <rlbot/Bot.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

/** How far a tracker's car or ball was from one packet, measured before anything is taken from that packet. */
struct RLBotTrackingSample {
    uint32_t frame = 0;

    /** The car's index in the packet, or BALL for the ball. */
    int car = 0;

    /** Whether the recording's bot drove the car. */
    bool controlled = false;

    /** Physics ticks since the previous packet. */
    int ticks = 0;

    /** Whether the packet has the car on the ground; false for the ball. */
    bool onGround = false;

    /** Distances in unreal units, speeds per second, and the angle between the two orientations. */
    float posError = 0;
    float velError = 0;
    float angVelError = 0;
    float rotErrorDegrees = 0;

    /**
     * Whether the tracker and the runner's reading of the packet disagree on each flag.
     * The held packet always agrees; the simulated and shadow trackers have flags of their own.
     */
    bool groundDiffers = false;
    bool jumpedDiffers = false;
    bool doubleJumpedDiffers = false;
    bool flippedDiffers = false;

    static constexpr int BALL = -1;
};

/**
 * Scores how closely a simulator follows a recorded match.
 * Every packet starts the simulator from the cars and ball as the runner reads them,
 * and the simulator then steps to the next packet with the inputs that packet reports the game applied.
 * The error is measured against that next packet before anything is taken from it.
 * The shadow arena the runner plays with is scored alongside: it carries its own flags and timers from packet to packet.
 * Holding the previous packet is scored too, as the baseline a tracker has to beat.
 */
class RLBotTrackingScorer {
public:
    /** tickSkip is the agent's; controlledCars are the packet indices of the cars the recording's bot drove. */
    RLBotTrackingScorer(RocketSim::EngineId engine, RocketSim::GameMode gameMode, int tickSkip, std::vector<unsigned> controlledCars);

    /** Scores this packet against the step from the previous one, then starts the next step from it. */
    void Add(const rlbot::flat::GamePacket& packet);

    const std::vector<RLBotTrackingSample>& Simulated() const { return _simulated; }

    const std::vector<RLBotTrackingSample>& Shadow() const { return _shadow; }

    const std::vector<RLBotTrackingSample>& Held() const { return _held; }

private:
    bool SameCars(const RLGC::GameState& state) const;
    void Rebuild(const rlbot::flat::GamePacket& packet, const RLGC::GameState& state);
    void Score(const rlbot::flat::GamePacket& packet, const RLGC::GameState& state, int ticks);
    void ScoreShadow(const rlbot::flat::GamePacket& packet, const RLGC::GameState& state, int ticks);
    bool Controlled(size_t car) const;
    void Seed(const rlbot::flat::GamePacket& packet, const RLGC::GameState& state);

    RocketSim::EngineId _engine;
    RocketSim::GameMode _gameMode;
    std::vector<unsigned> _controlledCars;
    std::unique_ptr<RocketSim::Arena> _arena;

    RLBotPacketClock _clock;
    bool _waitingForKickoff = false;
    std::vector<PlayerTimingState> _playerTiming;
    BallTracking _ballTracking;
    RLBotClientExtension _extension;
    RLGC::GameState _previous;
    RLBotShadowArena _shadowArena;

    std::vector<RLBotTrackingSample> _simulated;
    std::vector<RLBotTrackingSample> _shadow;
    std::vector<RLBotTrackingSample> _held;
};

/** Prints each tracker's mean, median and 99th percentile errors, by car group and packet gap, and the ball's. */
void PrintRLBotTrackingReport(const RLBotTrackingScorer& scorer);

/** Writes one row per sample of every tracker; throws when the file can't be written. */
void WriteRLBotTrackingCsv(const std::filesystem::path& path, const RLBotTrackingScorer& scorer);

/**
 * Runs `RLBot --score-tracking RECORDING [--engine 2|3] [--csv FILE] [--allow-incomplete]`.
 * The engine defaults to the one the recording's agent trained on.
 * Returns the process exit code.
 */
int RunRLBotTrackingScore(int argc, char* argv[]);
