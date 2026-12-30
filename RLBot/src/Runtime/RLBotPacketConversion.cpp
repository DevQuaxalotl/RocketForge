#include "RLBotPacketConversion.h"
#include "RLBotClientExtension.h"

#include <RLGymCPP/Framework.h>
#include <RLGymCPP/Gamestates/DropshotTileLayout.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

using namespace RLGC;

namespace {
    // The game spaces its tiles 768 uu apart and RocketSim 766.43, so a field tile lands well within a tile's half-width.
    constexpr float TILE_MATCH_DISTANCE = 300.f;

    Vec ToVec(const rlbot::flat::Vector3 rlbotVec) {
        return Vec(rlbotVec.x(), rlbotVec.y(), rlbotVec.z());
    }

    PhysState ToPhysObj(const rlbot::flat::Physics* phys) {
        PhysState obj = {};
        obj.pos = ToVec(phys->location());

        Angle ang = Angle(phys->rotation().yaw(), phys->rotation().pitch(), phys->rotation().roll());
        obj.rotMat = ang.ToRotMat();

        obj.vel = ToVec(phys->velocity());
        obj.angVel = ToVec(phys->angular_velocity());
        return obj;
    }

    // RocketSim v3's boost rule: once started, boosting lasts at least BOOST_MIN_TIME, and ends when the tank is empty.
    void UpdateBoostTimers(PlayerTimingState& timing, bool boostInput, float boost, float dtSec) {
        const bool latchExpired = !boostInput && timing.boostingTime >= RLConst::BOOST_MIN_TIME;
        const bool keepBoosting = timing.isBoosting && boost > 0.f && !latchExpired;
        const bool startBoosting = !timing.isBoosting && boostInput && boost > 0.f;

        timing.isBoosting = keepBoosting || startBoosting;

        if (timing.isBoosting) {
            timing.boostingTime += dtSec;
            timing.timeSinceBoosted = 0.f;
        } else {
            timing.boostingTime = 0.f;
            timing.timeSinceBoosted += dtSec;
        }
    }

    void UpdateFlipTime(PlayerTimingState& timing, bool isFlipping, float dodgeElapsed, float dtSec) {
        if (isFlipping)
            timing.flipTime = dodgeElapsed;
        else if (timing.wasFlipping)
            timing.flipTime = dtSec;
        else
            timing.flipTime += dtSec;

        timing.wasFlipping = isFlipping;
    }

    Player ToPlayer(const rlbot::flat::PlayerInfo* playerInfo, float dtSec, PlayerTimingState& timing) {
        Player pd = {};

        static_cast<PhysState&>(pd) = ToPhysObj(playerInfo->physics());

        pd.carId = playerInfo->player_id();
        pd.team = (Team)playerInfo->team();

        pd.boost = playerInfo->boost();

        // Raw values from RLBot
        const auto airState = playerInfo->air_state();
        const float rawDemoTimeout = playerInfo->demolished_timeout(); // RLBot: -1 when not demoed

        pd.isDemoed = rawDemoTimeout >= 0.f;

        // The game reports every demolished car as on the ground, while RocketSim leaves it as it was when it was hit.
        if (!pd.isDemoed)
            timing.wasGrounded = airState == rlbot::flat::AirState::OnGround;

        pd.isOnGround = timing.wasGrounded;
        timing.wasOnGroundDuringStep = timing.wasOnGroundDuringStep || pd.isOnGround;
        pd.wasOnGroundDuringStep = timing.wasOnGroundDuringStep;
        pd.obsOnGround = pd.isOnGround;
        pd.isJumping = (airState == rlbot::flat::AirState::Jumping);
        pd.isFlipping = (airState == rlbot::flat::AirState::Dodging);

        pd.hasJumped = playerInfo->has_jumped();
        pd.hasDoubleJumped = playerInfo->has_double_jumped();
        pd.hasFlipped = playerInfo->has_dodged();

        // Training sets hasDodged = hasFlipped || isFlipping
        pd.hasDodged = (pd.hasFlipped || pd.isFlipping);

        if (pd.hasJumped) {
            timing.jumpTime = timing.hadJumped ? timing.jumpTime + dtSec : dtSec;
        } else {
            timing.jumpTime = 0.f;
        }

        timing.hadJumped = pd.hasJumped;
        pd.jumpTime = timing.jumpTime;

        pd.isSupersonic = playerInfo->is_supersonic();
        pd.demoRespawnTimer = pd.isDemoed ? rawDemoTimeout : 0.f;

        // Approximate airtime timers (used for HasFlipOrJump behavior)
        if (pd.hasJumped && !pd.isJumping) {
            timing.airTime += dtSec;

            timing.airTimeSinceJump = pd.hasJumped ? timing.airTime : 0.f;
        } else {
            timing.airTime = 0.f;
            timing.airTimeSinceJump = 0.f;
        }

        pd.airTime = timing.airTime;
        pd.airTimeSinceJump = timing.airTimeSinceJump;

        // Training's airState mapping:
        // 0 OnGround, 1 Jumping, 2 DoubleJumping, 3 Dodging, 4 InAir
        pd.airState = pd.isOnGround ? 0 : pd.isJumping ? 1 : pd.hasDoubleJumped ? 2 : pd.isFlipping ? 3 : 4;

        const bool flipAvailable = pd.hasJumped && // <- key: require first jump used
            !pd.hasDoubleJumped && !pd.hasDodged && !pd.isOnGround;

        pd.dodgeTimeout = flipAvailable ? std::max(0.f, RLConst::DOUBLEJUMP_MAX_DELAY - pd.airTimeSinceJump) : 0.f;

        // Training's demolishedTimeout: 0 when not demoed
        pd.demolishedTimeout = pd.isDemoed ? pd.demoRespawnTimer : 0.f;

        UpdateFlipTime(timing, pd.isFlipping, playerInfo->dodge_elapsed(), dtSec);
        pd.flipTime = timing.flipTime;

        // RocketSim keeps the latest dodge's torque axis, (0, 0) for a stall, as RLBot keeps its direction.
        const rlbot::flat::Vector2* dodgeDir = playerInfo->dodge_dir();
        if (dodgeDir)
            pd.flipRelTorque = Vec(-dodgeDir->y(), dodgeDir->x(), 0.f);

        const rlbot::flat::ControllerState* input = playerInfo->last_input();
        const bool boostInput = input && input->boost();
        const bool handbrakeInput = input && input->handbrake();

        UpdateBoostTimers(timing, boostInput, pd.boost, dtSec);
        pd.isBoosting = timing.isBoosting;
        pd.boostingTime = timing.boostingTime;
        pd.timeSinceBoosted = timing.timeSinceBoosted;

        const float handbrakeRate = handbrakeInput ? RLConst::POWERSLIDE_RISE_RATE : -RLConst::POWERSLIDE_FALL_RATE;
        timing.handbrakeVal = std::clamp(timing.handbrakeVal + handbrakeRate * dtSec, 0.f, 1.f);
        pd.handbrakeVal = timing.handbrakeVal;

        return pd;
    }

    /** Whether the packet is from after a goal or the end of play; a paused match carries on where it was. */
    bool EpisodeEnded(const rlbot::flat::GamePacket& packet) {
        using rlbot::flat::MatchPhase;

        const MatchPhase phase = packet.match_info() ? packet.match_info()->match_phase() : MatchPhase::Active;

        return phase != MatchPhase::Active && phase != MatchPhase::Kickoff && phase != MatchPhase::Paused;
    }

    /** The player with the newest touch of the ball, which then counts as applied; null when no touch is new. */
    const rlbot::flat::PlayerInfo* TakeNewTouch(const rlbot::flat::GamePacket& packet, BallTracking& tracking) {
        const rlbot::flat::PlayerInfo* toucher = nullptr;

        if (!packet.players())
            return toucher;

        for (const rlbot::flat::PlayerInfo* player : *packet.players()) {
            const rlbot::flat::Touch* touch = player->latest_touch();

            if (touch && touch->ball_index() == 0 && touch->game_seconds() > tracking.lastTouchSeconds) {
                tracking.lastTouchSeconds = touch->game_seconds();
                toucher = player;
            }
        }

        return toucher;
    }

    /**
     * Adds one hit to the charge by the real game's rule, which was measured with controlled hits in the game.
     * RocketSim v3's rule differs: it adds up closing speeds without a limit.
     * Hits must come in time order.
     */
    void AbsorbHit(DropshotCharge& charge, int player, float relativeSpeed, float seconds) {
        // The game blocks a repeated hit for 12 ticks; half a tick more allows for rounding in the packets' times.
        constexpr float REPEAT_BLOCK_SECONDS = 12.5f * CommonValues::TICK_TIME;
        constexpr float MAX_RECENT_FORCE = 2500.f;
        constexpr float RECENT_FORCE_DECAY_PER_SECOND = 2500.f;

        const float decay = RECENT_FORCE_DECAY_PER_SECOND * (seconds - charge.lastHitSeconds);
        charge.recentForce = std::max(charge.recentForce - decay, 0.f);
        charge.lastHitSeconds = seconds;

        if (!charge.startSeconds)
            charge.startSeconds = seconds;

        const bool isRepeated = charge.lastHitPlayer == player;
        const bool isBlocked = isRepeated && seconds - *charge.startSeconds <= REPEAT_BLOCK_SECONDS;
        charge.lastHitPlayer = player;

        if (isBlocked || relativeSpeed < RLConst::Dropshot::MIN_CHARGE_HIT_SPEED)
            return;

        const float force = std::min(relativeSpeed, MAX_RECENT_FORCE - charge.recentForce);
        charge.recentForce += force;
        charge.absorbedForce += force;
    }

    /**
     * Adds each player's latest hit, if it's new, to the Dropshot ball's charge.
     * A packet has only the latest touch, so a player's earlier hits since the previous packet aren't counted.
     * The game also counts wheels landing on the ball as a hit, but RLBot doesn't report a touch for wheels alone.
     * Reads the touches TakeNewTouch hasn't taken yet.
     */
    void AbsorbNewHits(const rlbot::flat::GamePacket& packet, BallTracking& dropshot) {
        const size_t players = packet.players() ? packet.players()->size() : 0;
        std::vector<std::pair<float, int>> hits; // game time, player

        for (size_t i = 0; i < std::min(players, dropshot.previousCars.size()); i++) {
            const rlbot::flat::Touch* touch = packet.players()->Get(i)->latest_touch();

            if (touch && touch->ball_index() == 0 && touch->game_seconds() > dropshot.lastTouchSeconds)
                hits.emplace_back(touch->game_seconds(), (int)i);
        }

        std::sort(hits.begin(), hits.end());

        for (const auto& [seconds, player] : hits) {
            const float relativeSpeed = (dropshot.previousCars[player].vel - dropshot.previousBall.vel).Length();
            AbsorbHit(dropshot.charge, player, relativeSpeed, seconds);
        }
    }

    /** The least absorbed force at each charge level, from 1 to 3, and the end of the last level. */
    constexpr float CHARGE_LEVEL_STARTS[] = {
        0.f,
        RLConst::Dropshot::MIN_ABSORBED_FORCE_FOR_CHARGE,
        RLConst::Dropshot::MIN_ABSORBED_FORCE_FOR_SUPERCHARGE,
        std::numeric_limits<float>::max(),
    };

    /** Keeps the absorbed force within the charge level the game reports, however the runner judged the hits. */
    float FitToChargeLevel(float absorbedForce, int chargeLevel) {
        const float lowest = CHARGE_LEVEL_STARTS[chargeLevel - 1];
        const float highest = std::nextafter(CHARGE_LEVEL_STARTS[chargeLevel], lowest);

        return std::clamp(absorbedForce, lowest, highest);
    }

    /** The side a player's touch sends the ball after: the player's opponents'. */
    int8_t OpponentSide(const rlbot::flat::PlayerInfo& toucher) {
        return toucher.team() == (uint32_t)Team::BLUE ? 1 : -1;
    }

    void FillDropshotFloor(
        rlbot::flat::GamePacket const* packet,
        const std::vector<int>& tileOrder,
        BallTracking& dropshot,
        GameState& gs
    ) {
        constexpr int TILE_AMOUNT = DropshotTileLayout::TILE_AMOUNT;
        gs.dropshotTiles.assign(TILE_AMOUNT, DropshotTileState::STATE_FULL);

        const auto* tiles = packet->tiles();

        if (!tiles || (int)tiles->size() != TILE_AMOUNT) {
            if (rand() % 120 == 0) { // Don't spam-log as that will lag the bot
                RG_LOG(
                    "RocketForge RLBot: expected " << TILE_AMOUNT << " Dropshot tiles but the packet has "
                                                   << (tiles ? (int)tiles->size() : 0) << "; playing on an undamaged floor"
                );
            }
        } else {
            for (int i = 0; i < TILE_AMOUNT; i++) {
                const int tile = tileOrder.empty() ? i : tileOrder[i];
                gs.dropshotTiles[tile] = std::min<uint8_t>((uint8_t)tiles->Get(i), DropshotTileState::STATE_BROKEN);
            }
        }

        gs.dropshotTilesInv.resize(TILE_AMOUNT);
        for (int i = 0; i < TILE_AMOUNT; i++)
            gs.dropshotTilesInv[i] = gs.dropshotTiles[TILE_AMOUNT - 1 - i];

        // v3 disarms the ball when it damages tiles, and a goal or kickoff resets it.
        bool damaged = false, repaired = false;

        if (dropshot.previousTiles.size() == gs.dropshotTiles.size()) {
            for (int i = 0; i < TILE_AMOUNT; i++) {
                damaged |= gs.dropshotTiles[i] > dropshot.previousTiles[i];
                repaired |= gs.dropshotTiles[i] < dropshot.previousTiles[i];
            }
        }

        dropshot.previousTiles = gs.dropshotTiles;

        const bool ballReset = EpisodeEnded(*packet);
        const bool disarmed = damaged || repaired || ballReset;

        if (disarmed)
            dropshot.yTargetDir = 0;

        // The level only falls when the ball loses all its force, and the packet with the lower level can come after the tiles'.
        const rlbot::flat::BallInfo* ball = packet->balls()->Get(0);
        const int chargeLevel = std::clamp(ball->charge_level() + 1, 1, 3);

        // A charge that already started over at the tiles doesn't start over again at the level.
        const bool levelFell = chargeLevel < dropshot.chargeLevel;
        const bool stillCharged = dropshot.charge.absorbedForce >= CHARGE_LEVEL_STARTS[dropshot.chargeLevel - 1];

        if (ballReset || repaired)
            dropshot.charge = {};
        else if (damaged || (levelFell && stillCharged))
            dropshot.charge.StartOver(packet->match_info()->seconds_elapsed());

        dropshot.chargeLevel = chargeLevel;

        if (!ballReset)
            AbsorbNewHits(*packet, dropshot);

        // v3 arms the ball against the toucher's opponents on every touch; a touch after the damage wins.
        const rlbot::flat::PlayerInfo* toucher = TakeNewTouch(*packet, dropshot);
        if (toucher && !ballReset)
            dropshot.yTargetDir = OpponentSide(*toucher);

        gs.ball.dsInfo.chargeLevel = chargeLevel;
        gs.ball.dsInfo.yTargetDir = dropshot.yTargetDir;

        gs.ball.dsInfo.accumulatedHitForce = FitToChargeLevel(dropshot.charge.absorbedForce, chargeLevel);

        // The level can still be the old charge's in the packet that damages the tiles, so it doesn't correct the new one there.
        if (!disarmed)
            dropshot.charge.absorbedForce = gs.ball.dsInfo.accumulatedHitForce;

        dropshot.previousBall = gs.ball;
        dropshot.previousCars.assign(gs.players.begin(), gs.players.end());
    }

    /** Fills in which goal the Heatseeker ball seeks and how fast, by v3's rules for touches and back walls. */
    void TrackHeatseekerBall(const rlbot::flat::GamePacket& packet, float dtSec, BallTracking& tracking, BallState& ball) {
        namespace Heatseeker = RLConst::Heatseeker;

        const rlbot::flat::PlayerInfo* toucher = TakeNewTouch(packet, tracking);

        // Relative to the goal it seeks, so moving toward that goal is positive.
        const float previousVelY = tracking.previousVelocity.y * tracking.yTargetDir;
        const float velY = ball.vel.y * tracking.yTargetDir;

        // The ball may have flown back from the wall for the whole time since the previous packet.
        const float bounceDistance = Heatseeker::WALL_BOUNCE_CHANGE_Y_THRESH + ball.vel.Length() * dtSec;
        const bool atBackWall = ball.pos.y * tracking.yTargetDir >= RLConst::ARENA_EXTENT_Y - bounceDistance;

        if (tracking.yTargetDir != 0)
            tracking.timeSinceHit += dtSec;

        if (EpisodeEnded(packet)) {
            tracking.StartKickoff(tracking.lastTouchSeconds);
        } else if (toucher) {
            const int8_t side = OpponentSide(*toucher);
            const bool canSpeedUp = tracking.yTargetDir == 0 || tracking.timeSinceHit > Heatseeker::MIN_SPEEDUP_INTERVAL;

            if (canSpeedUp && side != tracking.yTargetDir) {
                tracking.targetSpeed = std::min(tracking.targetSpeed + Heatseeker::TARGET_SPEED_INCREMENT, Heatseeker::MAX_SPEED);
                tracking.timeSinceHit = 0.f;
            }

            tracking.yTargetDir = side;
        } else if (atBackWall && previousVelY > 0.f && velY < 0.f) {
            tracking.yTargetDir = -tracking.yTargetDir;
        }

        // The game's own target speed also counts touches that no packet showed; it's 0 when RLBot doesn't have it.
        const float reportedSpeed = packet.balls()->Get(0)->target_speed();

        if (reportedSpeed > 0.f) {
            if (reportedSpeed > tracking.targetSpeed)
                tracking.timeSinceHit = 0.f;

            tracking.targetSpeed = reportedSpeed;
        }

        tracking.previousVelocity = ball.vel;

        ball.hsInfo.yTargetDir = tracking.yTargetDir;
        ball.hsInfo.curTargetSpeed = tracking.targetSpeed;
        ball.hsInfo.timeSinceHit = tracking.timeSinceHit;
    }

    rlbot::flat::Vector3 ToFlat(const Vec& v) {
        return rlbot::flat::Vector3(v.x, v.y, v.z);
    }

    rlbot::flat::Physics ToFlatPhysics(const PhysState& state) {
        const Angle angle = Angle::FromRotMat(state.rotMat);
        const rlbot::flat::Rotator rotation(angle.pitch, angle.yaw, angle.roll);

        return rlbot::flat::Physics(ToFlat(state.pos), rotation, ToFlat(state.vel), ToFlat(state.angVel));
    }

    // As the game reports it: a car that has started a jump is Jumping, even while its wheels still touch the ground,
    // and a demolished car is OnGround.
    rlbot::flat::AirState ToAirState(const CarState& state) {
        if (state.isDemoed)
            return rlbot::flat::AirState::OnGround;

        if (state.isJumping)
            return rlbot::flat::AirState::Jumping;

        if (state.isFlipping)
            return rlbot::flat::AirState::Dodging;

        return state.isOnGround ? rlbot::flat::AirState::OnGround : rlbot::flat::AirState::InAir;
    }

    std::unique_ptr<rlbot::flat::PlayerInfoT> ToPlayerInfo(RocketSim::Car& car) {
        const CarState state = car.GetState();
        const RocketSim::CarControls& c = car.controls;
        const bool useItem = false;

        std::unique_ptr<rlbot::flat::PlayerInfoT> player = std::make_unique<rlbot::flat::PlayerInfoT>();
        player->player_id = car.id;
        player->team = (uint32_t)car.team;
        player->score_info = std::make_unique<rlbot::flat::ScoreInfo>();
        player->physics = std::make_unique<rlbot::flat::Physics>(ToFlatPhysics(state));
        player->last_input = std::make_unique<
            rlbot::flat::ControllerState>(c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump, c.boost, c.handbrake, useItem);

        player->hitbox = std::make_unique<rlbot::flat::BoxShapeT>();
        player->hitbox->length = car.config.hitboxSize.x;
        player->hitbox->width = car.config.hitboxSize.y;
        player->hitbox->height = car.config.hitboxSize.z;
        player->hitbox_offset = std::make_unique<rlbot::flat::Vector3>(ToFlat(car.config.hitboxPosOffset));

        player->boost = state.boost;
        player->is_supersonic = state.isSupersonic;
        player->demolished_timeout = state.isDemoed ? state.demoRespawnTimer : -1.f;
        player->air_state = ToAirState(state);
        player->has_jumped = state.hasJumped;
        player->has_double_jumped = state.hasDoubleJumped;
        player->has_dodged = state.hasFlipped;
        player->dodge_elapsed = state.isFlipping ? state.flipTime : 0.f;
        player->dodge_dir = std::make_unique<rlbot::flat::Vector2>(state.flipRelTorque.y, -state.flipRelTorque.x);

        return player;
    }
}

std::optional<uint64_t> BallTracking::TicksSinceKickoff(float seconds) const {
    if (!kickoffSeconds)
        return std::nullopt;

    const long ticks = std::lround((seconds - *kickoffSeconds) * CommonValues::TICKS_PER_SECOND);
    return static_cast<uint64_t>(std::max(0L, ticks));
}

Action ToAction(const rlbot::flat::ControllerState* input) {
    Action action = {};

    if (!input)
        return action;

    action.throttle = input->throttle();
    action.steer = input->steer();
    action.pitch = input->pitch();
    action.yaw = input->yaw();
    action.roll = input->roll();
    action.jump = input->jump() ? 1.f : 0.f;
    action.boost = input->boost() ? 1.f : 0.f;
    action.handbrake = input->handbrake() ? 1.f : 0.f;

    return action;
}

RocketSim::GameMode ToRocketSimGameMode(rlbot::flat::GameMode mode, RocketSim::GameMode fallback) {
    // Not a cast: the two mode enums are ordered differently.
    switch (mode) {
    case rlbot::flat::GameMode::Soccar:
        return RocketSim::GameMode::SOCCAR;
    case rlbot::flat::GameMode::Hoops:
        return RocketSim::GameMode::HOOPS;
    case rlbot::flat::GameMode::Dropshot:
        return RocketSim::GameMode::DROPSHOT;
    case rlbot::flat::GameMode::Snowday:
        return RocketSim::GameMode::SNOWDAY;
    case rlbot::flat::GameMode::Heatseeker:
        return RocketSim::GameMode::HEATSEEKER;
    default:
        return fallback;
    }
}

rlbot::flat::GameMode ToRLBotGameMode(RocketSim::GameMode mode) {
    switch (mode) {
    case RocketSim::GameMode::SOCCAR:
        return rlbot::flat::GameMode::Soccar;
    case RocketSim::GameMode::HOOPS:
        return rlbot::flat::GameMode::Hoops;
    case RocketSim::GameMode::DROPSHOT:
        return rlbot::flat::GameMode::Dropshot;
    case RocketSim::GameMode::SNOWDAY:
        return rlbot::flat::GameMode::Snowday;
    case RocketSim::GameMode::HEATSEEKER:
        return rlbot::flat::GameMode::Heatseeker;
    default:
        throw std::invalid_argument("RLBot has no matches in game mode " + RocketForge::FormatGameModeName(mode));
    }
}

std::vector<int> MatchDropshotTileOrder(const std::vector<Vec>& fieldTiles) {
    constexpr int TILE_AMOUNT = DropshotTileLayout::TILE_AMOUNT;
    if ((int)fieldTiles.size() != TILE_AMOUNT)
        return {};

    std::vector<int> order(TILE_AMOUNT, -1);
    std::vector<bool> taken(TILE_AMOUNT, false);

    for (int i = 0; i < TILE_AMOUNT; i++) {
        int nearest = -1;
        float nearestDistance = std::numeric_limits<float>::max();

        for (int tile = 0; tile < TILE_AMOUNT; tile++) {
            const Vec& location = DropshotTileLayout::GetTileLocation(tile);
            const float dx = fieldTiles[i].x - location.x, dy = fieldTiles[i].y - location.y;
            const float distance = std::sqrt(dx * dx + dy * dy);

            if (distance < nearestDistance) {
                nearestDistance = distance;
                nearest = tile;
            }
        }

        if (nearestDistance > TILE_MATCH_DISTANCE || taken[nearest])
            return {};

        order[i] = nearest;
        taken[nearest] = true;
    }

    return order;
}

GameState ToGameState(
    rlbot::flat::GamePacket const* packet,
    float dtSec,
    std::vector<PlayerTimingState>& playerTiming,
    BallTracking& ballTracking,
    const std::vector<int>& tileOrder,
    RLBotClientExtension& extension,
    RocketSim::GameMode gameMode
) {
    GameState gs = {};
    gs.deltaTime = dtSec;
    gs.gameMode = gameMode;

    auto players = packet->players();

    if (players) {
        const int n = (int)players->size();

        if ((int)playerTiming.size() < n)
            playerTiming.resize(n);

        gs.players.reserve(n);

        for (int i = 0; i < n; i++) {
            const rlbot::flat::PlayerInfo* playerInfo = players->Get(i);
            extension.CapturePlayerPacket(i, playerInfo);
            Player player = ToPlayer(playerInfo, dtSec, playerTiming[i]);
            player.index = i;
            gs.players.push_back(player);
        }
    }

    static_cast<PhysState&>(gs.ball) = ToPhysObj(packet->balls()->Get(0)->physics());

    // GameState's constructor sizes these for soccar; resize to this mode's count.
    // Defaulting to "on" also serves the bad-pad-count fallback below.
    const int boostLocationAmount = gs.GetBoostLocationAmount();
    gs.boostPads.assign(boostLocationAmount, true);
    gs.boostPadsInv.assign(boostLocationAmount, true);
    gs.boostPadTimers.assign(boostLocationAmount, 0.f);
    gs.boostPadTimersInv.assign(boostLocationAmount, 0.f);

    auto boostPadStates = packet->boost_pads();

    if ((int)boostPadStates->size() != boostLocationAmount) {
        if (rand() % 20 == 0) { // Don't spam-log as that will lag the bot
            RG_LOG("RocketForge RLBot: bad boost pad amount, expected " << boostLocationAmount << " but got " << boostPadStates->size());
        }
    } else {
        for (int i = 0; i < boostLocationAmount; i++) {
            gs.boostPads[i] = boostPadStates->Get(i)->is_active();
            gs.boostPadsInv[boostLocationAmount - i - 1] = gs.boostPads[i];

            gs.boostPadTimers[i] = boostPadStates->Get(i)->timer();
            gs.boostPadTimersInv[boostLocationAmount - i - 1] = gs.boostPadTimers[i];
        }
    }

    if (gameMode == RocketSim::GameMode::DROPSHOT)
        FillDropshotFloor(packet, tileOrder, ballTracking, gs);
    else if (gameMode == RocketSim::GameMode::HEATSEEKER)
        TrackHeatseekerBall(*packet, dtSec, ballTracking, gs.ball);

    if (gameMode == RocketSim::GameMode::DROPSHOT || gameMode == RocketSim::GameMode::HOOPS)
        gs.ball.ticksSinceKickoff = ballTracking.TicksSinceKickoff(packet->match_info()->seconds_elapsed());

    return gs;
}

rlbot::flat::GamePacketT ToRLBotPacket(RocketSim::Arena& arena, uint32_t frame, rlbot::flat::MatchPhase phase) {
    // Lists the pads and tiles in the game's order, not the simulator's.
    const GameState state(&arena);

    rlbot::flat::GamePacketT packet;
    packet.match_info = std::make_unique<rlbot::flat::MatchInfoT>();
    packet.match_info->match_phase = phase;
    packet.match_info->frame_num = frame;
    packet.match_info->seconds_elapsed = frame * CommonValues::TICK_TIME;

    std::unique_ptr<rlbot::flat::BallInfoT> ball = std::make_unique<rlbot::flat::BallInfoT>();
    ball->physics = std::make_unique<rlbot::flat::Physics>(ToFlatPhysics(state.ball));
    ball->shape.Set(rlbot::flat::SphereShapeT{});
    ball->charge_level = state.ball.dsInfo.chargeLevel - 1;
    ball->target_speed = arena.gameMode == RocketSim::GameMode::HEATSEEKER ? state.ball.hsInfo.curTargetSpeed : 0.f;
    packet.balls.push_back(std::move(ball));

    for (size_t i = 0; i < state.boostPads.size(); i++)
        packet.boost_pads.push_back(rlbot::flat::BoostPadState(state.boostPads[i], state.boostPadTimers[i]));

    for (uint8_t tile : state.dropshotTiles)
        packet.tiles.push_back((rlbot::flat::TileDamageLevel)tile);

    for (RocketSim::Car* car : arena.GetCars())
        packet.players.push_back(ToPlayerInfo(*car));

    return packet;
}

flatbuffers::DetachedBuffer PackRLBotPacket(const rlbot::flat::GamePacketT& packet) {
    flatbuffers::FlatBufferBuilder buffer;
    buffer.Finish(rlbot::flat::GamePacket::Pack(buffer, &packet));

    return buffer.Release();
}
