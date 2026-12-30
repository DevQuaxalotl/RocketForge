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

/** The hits that charge the Dropshot ball; packets only have the charge level they give. */
struct DropshotCharge {
    /** The force the ball has absorbed since it last damaged the floor. */
    float absorbedForce = 0.f;

    /** The force absorbed lately, as of the last hit; it limits what the next hit adds, and damaging the floor doesn't clear it. */
    float recentForce = 0.f;
    float lastHitSeconds = 0.f;

    /** Game time the ball last damaged the floor, or its first hit after a kickoff; unset until then. */
    std::optional<float> startSeconds;

    /** Index in the packet of the last player to hit the ball since the charge started; unset when nobody has. */
    std::optional<int> lastHitPlayer;

    /** Drops the absorbed force when the ball damages the floor at this game time. */
    void StartOver(float seconds) {
        absorbedForce = 0.f;
        startSeconds = seconds;
        lastHitPlayer.reset();
    }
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

    DropshotCharge charge = {};

    /** In Dropshot, the previous packet's charge level, on RocketSim's scale from 1 to 3. */
    int chargeLevel = 1;

    /**
     * In Dropshot, the ball and each car in the previous packet, from just before any touch the next packet reports.
     * Clear the cars after a gap between packets, so no hit is measured from where they were before it.
     */
    RocketSim::PhysState previousBall = {};
    std::vector<RocketSim::PhysState> previousCars = {};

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
