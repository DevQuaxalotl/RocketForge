#pragma once

#include <RLGymCPP/Gamestates/GameState.h>
#include <RocketSim/Arena.h>
#include <RocketSim/RLConst.h>
#include <rlbot/BotManager.h>

#include <cstdint>
#include <optional>
#include <vector>

class RLBotClientExtension;

/**
 * What the runner tracks per car between packets, for state RLBot's packet doesn't report.
 * The flip, boost and handbrake timers follow RocketSim v3's rules; the jump and air timers are approximations.
 */
struct PlayerTimingState {
    float jumpTime = 0.f;
    float airTime = 0.f;
    float airTimeSinceJump = 0.f;
    bool hadJumped = false;
    bool wasOnGroundDuringStep = false;

    /** Whether the car was on the ground in its last packet before a demolition. */
    bool wasGrounded = true;

    // v3 restarts flipTime when a flip's torque ends, then counts up without a stop, even on the ground.
    float flipTime = 0.f;
    bool wasFlipping = false;

    bool isBoosting = false;
    float boostingTime = 0.f;
    float timeSinceBoosted = 0.f;

    float handbrakeVal = 0.f;
};

/**
 * What the runner tracks about the ball between packets, for modes where the ball has state of its own.
 * RLBot doesn't report which team's side the Dropshot or Heatseeker ball is after,
 * so that is rebuilt from touches by the simulator's rules.
 */
struct BallTracking {
    /** The floor the Dropshot ball can damage, or the goal the Heatseeker ball seeks: 1 for orange's (+y), -1 for blue's, 0 for neither. */
    int8_t yTargetDir = 0;

    /** Game time of the newest touch already applied, so each touch counts once. */
    float lastTouchSeconds = -1.f;

    /** In Dropshot, the previous packet's tiles in GameState::dropshotTiles order. */
    std::vector<uint8_t> previousTiles = {};

    /** In Heatseeker, the speed the ball is steered to, and the time since a touch last raised it. */
    float targetSpeed = RocketSim::RLConst::Heatseeker::INITIAL_TARGET_SPEED;
    float timeSinceHit = 0.f;

    /** In Heatseeker, the ball's velocity in the previous packet, to notice a bounce off a back wall. */
    RocketSim::Vec previousVelocity = {};

    /** Game time the running kickoff started at, by which Hoops and Dropshot launch the ball; unset when no kickoff was seen. */
    std::optional<float> kickoffSeconds;

    /** Starts over for the kickoff at this game time, so no touch from before it counts. */
    void StartKickoff(float seconds) {
        *this = {};
        lastTouchSeconds = seconds;
        kickoffSeconds = seconds;
    }

    /** Physics ticks from the kickoff's start to this game time; unset when no kickoff was seen. */
    std::optional<uint64_t> TicksSinceKickoff(float seconds) const;
};

/** A car's input as the packet reports it; all released when the packet has none. */
RLGC::Action ToAction(const rlbot::flat::ControllerState* input);

/** Maps RLBot's game mode to RocketSim's; modes RocketSim can't simulate resolve to the fallback. */
RocketSim::GameMode ToRocketSimGameMode(rlbot::flat::GameMode mode, RocketSim::GameMode fallback);

/** Maps RocketSim's game mode to RLBot's; throws std::invalid_argument for The Void, which the game doesn't have. */
rlbot::flat::GameMode ToRLBotGameMode(RocketSim::GameMode mode);

/**
 * Maps each tile in RLBot's field info, by position, to its index in GameState::dropshotTiles.
 * Returns an empty list unless every field tile matches a different layout tile.
 */
std::vector<int> MatchDropshotTileOrder(const std::vector<Vec>& fieldTiles);

/**
 * Builds a GameState from one RLBot packet, updating the per-car timers and the ball tracking.
 * dtSec is the game time since the previous packet.
 * playerTiming grows to the packet's player count; ballTracking is only read in Hoops, and also written in Dropshot and Heatseeker.
 * tileOrder maps the packet's tiles to GameState's, as MatchDropshotTileOrder returns it; empty keeps the packet's order.
 */
RLGC::GameState ToGameState(
    rlbot::flat::GamePacket const* packet,
    float dtSec,
    std::vector<PlayerTimingState>& playerTiming,
    BallTracking& ballTracking,
    const std::vector<int>& tileOrder,
    RLBotClientExtension& extension,
    RocketSim::GameMode gameMode
);

/**
 * The reverse of ToGameState, for playing offline: arena's current state as the game would report it in packet number frame.
 * Each car's controls are its last input.
 * Touches aren't reported, so a reader never sees the Dropshot ball armed or the Heatseeker ball seek a goal.
 */
rlbot::flat::GamePacketT ToRLBotPacket(RocketSim::Arena& arena, uint32_t frame, rlbot::flat::MatchPhase phase);

/** Serializes packet, for reading back with flatbuffers::GetRoot. */
flatbuffers::DetachedBuffer PackRLBotPacket(const rlbot::flat::GamePacketT& packet);
