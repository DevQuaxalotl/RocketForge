#include <gtest/gtest.h>
#include "TestSupport.h"
#include "Runtime/RLBotPacketConversion.h"
#include "Runtime/RLBotClientExtension.h"

#include <RLGymCPP/Gamestates/DropshotTileLayout.h>
#include <RocketSim/RLConst.h>

#include <memory>
#include <vector>

using namespace RLGC;
namespace flat = rlbot::flat;

namespace {
    constexpr float TICK = 1.f / 120.f;
    constexpr int TILES = DropshotTileLayout::TILE_AMOUNT;

    struct NoExtension final : RLBotClientExtension {};

    /** One car and the ball in a Dropshot packet; tests change the fields they check. */
    struct PacketBuilder {
        flat::GamePacketT packet;

        PacketBuilder() {
            packet.match_info = std::make_unique<flat::MatchInfoT>();
            packet.match_info->match_phase = flat::MatchPhase::Active;
            packet.tiles.assign(TILES, flat::TileDamageLevel::Start);

            std::unique_ptr<flat::BallInfoT> ball = std::make_unique<flat::BallInfoT>();
            ball->physics = std::make_unique<flat::Physics>();
            ball->shape.Set(flat::SphereShapeT{});
            packet.balls.push_back(std::move(ball));

            for (int team = 0; team < 2; ++team) {
                std::unique_ptr<flat::PlayerInfoT> player = std::make_unique<flat::PlayerInfoT>();
                player->physics = std::make_unique<flat::Physics>();
                player->score_info = std::make_unique<flat::ScoreInfo>();
                player->hitbox = std::make_unique<flat::BoxShapeT>();
                player->hitbox_offset = std::make_unique<flat::Vector3>();
                player->last_input = std::make_unique<flat::ControllerState>();
                player->dodge_dir = std::make_unique<flat::Vector2>();
                player->player_id = team + 1;
                player->team = team;
                player->boost = 50;
                player->demolished_timeout = -1;
                player->air_state = flat::AirState::OnGround;
                packet.players.push_back(std::move(player));
            }
        }

        flat::PlayerInfoT& Car(int index) { return *packet.players[index]; }

        // Only boost and handbrake feed the timers these tests check, so every other control stays released.
        void Input(int index, bool boost, bool handbrake) {
            *Car(index).last_input = flat::ControllerState(0, 0, 0, 0, 0, false, boost, handbrake, false);
        }

        void Touch(int index, float seconds) {
            Car(index).latest_touch = std::make_unique<flat::TouchT>();
            Car(index).latest_touch->location = std::make_unique<flat::Vector3>();
            Car(index).latest_touch->normal = std::make_unique<flat::Vector3>();
            Car(index).latest_touch->game_seconds = seconds;
        }
    };

    struct Converter {
        std::vector<PlayerTimingState> timing;
        BallTracking ballTracking;
        std::vector<int> tileOrder;
        NoExtension extension;

        GameState Convert(const PacketBuilder& builder, float dt = TICK, RocketSim::GameMode mode = RocketSim::GameMode::DROPSHOT) {
            return Convert(builder.packet, dt, mode);
        }

        GameState Convert(const flat::GamePacketT& packetObject, float dt, RocketSim::GameMode mode) {
            flatbuffers::FlatBufferBuilder buffer;
            buffer.Finish(flat::GamePacket::Pack(buffer, &packetObject));
            const flat::GamePacket* packet = flatbuffers::GetRoot<flat::GamePacket>(buffer.GetBufferPointer());
            return ToGameState(packet, dt, timing, ballTracking, tileOrder, extension, mode);
        }
    };
}

TEST(RLBotPacketConversion, FillsTheFloorInBothTeamViews) {
    PacketBuilder builder;
    builder.packet.tiles[3] = flat::TileDamageLevel::Damaged;
    builder.packet.tiles[TILES - 1] = flat::TileDamageLevel::Broken;

    Converter converter;
    const GameState state = converter.Convert(builder);

    ASSERT_EQ(state.dropshotTiles.size(), size_t(TILES));
    EXPECT_EQ(state.dropshotTiles[3], DropshotTileState::STATE_DAMAGED);
    EXPECT_EQ(state.dropshotTiles[TILES - 1], DropshotTileState::STATE_BROKEN);
    EXPECT_EQ(state.dropshotTilesInv[TILES - 1 - 3], DropshotTileState::STATE_DAMAGED);
    EXPECT_EQ(state.dropshotTilesInv[0], DropshotTileState::STATE_BROKEN);
}

TEST(RLBotPacketConversion, FieldTilesMapToTheLayoutByPosition) {
    // The game's tile spacing is 768 uu, slightly wider than RocketSim's, so positions differ a little.
    std::vector<Vec> field;
    for (int tile = TILES - 1; tile >= 0; --tile)
        field.push_back(DropshotTileLayout::GetTileLocation(tile) * (768.f / 766.43f));

    const std::vector<int> order = MatchDropshotTileOrder(field);
    ASSERT_EQ(order.size(), size_t(TILES));
    for (int i = 0; i < TILES; ++i)
        EXPECT_EQ(order[i], TILES - 1 - i);

    field.pop_back();
    EXPECT_TRUE(MatchDropshotTileOrder(field).empty());
}

TEST(RLBotPacketConversion, ReadsChargeOnRocketSimsScale) {
    PacketBuilder builder;
    Converter converter;

    for (int charge = 0; charge <= 2; ++charge) {
        builder.packet.balls[0]->charge_level = charge;
        EXPECT_EQ(converter.Convert(builder).ball.dsInfo.chargeLevel, charge + 1);
    }
}

TEST(RLBotPacketConversion, TouchesArmAndDamageDisarmsTheBall) {
    PacketBuilder builder;
    Converter converter;
    EXPECT_EQ(converter.Convert(builder).ball.dsInfo.yTargetDir, 0);

    // A blue touch arms the ball against orange's floor (+y), and an orange touch against blue's.
    builder.Touch(0, 1.f);
    EXPECT_EQ(converter.Convert(builder).ball.dsInfo.yTargetDir, 1);
    EXPECT_EQ(converter.Convert(builder).ball.dsInfo.yTargetDir, 1);

    builder.Touch(1, 2.f);
    EXPECT_EQ(converter.Convert(builder).ball.dsInfo.yTargetDir, -1);

    builder.packet.tiles[10] = flat::TileDamageLevel::Damaged;
    EXPECT_EQ(converter.Convert(builder).ball.dsInfo.yTargetDir, 0);

    // A touch in the same packet as the damage happened after it.
    builder.Touch(0, 3.f);
    builder.packet.tiles[10] = flat::TileDamageLevel::Broken;
    EXPECT_EQ(converter.Convert(builder).ball.dsInfo.yTargetDir, 1);

    // A paused match goes on with the ball it had.
    builder.packet.match_info->match_phase = flat::MatchPhase::Paused;
    EXPECT_EQ(converter.Convert(builder).ball.dsInfo.yTargetDir, 1);

    builder.packet.match_info->match_phase = flat::MatchPhase::GoalScored;
    EXPECT_EQ(converter.Convert(builder).ball.dsInfo.yTargetDir, 0);
}

namespace {
    /** Dropshot hits in packets one tick apart. The expected forces are what the real game does, measured with controlled hits. */
    struct DropshotHits {
        PacketBuilder builder;
        Converter converter;
        int tick = 0;

        /** RLBot's charge level from the next hit on; the runner keeps the force within it. */
        int reportedLevel = 0;

        float Step() {
            builder.packet.match_info->seconds_elapsed = ++tick * TICK;
            return converter.Convert(builder).ball.dsInfo.accumulatedHitForce;
        }

        float Wait(int ticks) {
            float force = 0.f;

            for (int i = 0; i < ticks; i++)
                force = Step();

            return force;
        }

        /** A hit in the packet this many ticks from now, with the velocities from just before it. Returns the ball's force after it. */
        float HitAfter(int ticks, int car, flat::Vector3 carVelocity, flat::Vector3 ballVelocity = {}) {
            const flat::Vector3 origin = {};
            *builder.Car(car).physics = flat::Physics(origin, flat::Rotator(), carVelocity, origin);
            *builder.packet.balls[0]->physics = flat::Physics(origin, flat::Rotator(), ballVelocity, origin);
            Wait(ticks - 1);

            const int hitTick = tick + 1;
            builder.Touch(car, hitTick * TICK);
            builder.packet.balls[0]->charge_level = reportedLevel;
            return Step();
        }

        float HitAfter(int ticks, int car, float speed) { return HitAfter(ticks, car, flat::Vector3(speed, 0.f, 0.f)); }

        void DamageTile() {
            builder.packet.tiles[0] = flat::TileDamageLevel::Damaged;
            Step();
        }
    };

    constexpr float FORCE_TOLERANCE = 1.f;
    constexpr int ONE_SECOND = 120;
}

TEST(RLBotPacketConversion, AHitAddsItsFullRelativeSpeed) {
    DropshotHits glancing;
    const flat::Vector3 carVelocity(300.f, 900.f, 0.f), ballVelocity(-300.f, 100.f, 0.f);
    EXPECT_NEAR(glancing.HitAfter(2, 0, carVelocity, ballVelocity), 1000.f, FORCE_TOLERANCE);

    DropshotHits slow;
    EXPECT_EQ(slow.HitAfter(2, 0, 490.f), 0.f);
    EXPECT_NEAR(slow.HitAfter(ONE_SECOND, 0, 510.f), 510.f, FORCE_TOLERANCE);
}

TEST(RLBotPacketConversion, TheBallAbsorbsALimitedForceInAShortTime) {
    // Six ticks after a hit of 2000, 125 of it has decayed, which leaves room for 625.
    DropshotHits hits;
    EXPECT_NEAR(hits.HitAfter(2, 0, 2000.f), 2000.f, FORCE_TOLERANCE);
    hits.reportedLevel = 1;
    EXPECT_NEAR(hits.HitAfter(6, 1, 2000.f), 2625.f, FORCE_TOLERANCE);

    // After a second the ball absorbs a full hit again, up to the limit for one hit.
    EXPECT_NEAR(hits.HitAfter(ONE_SECOND, 0, 4000.f), 5125.f, FORCE_TOLERANCE);
}

TEST(RLBotPacketConversion, DamageKeepsTheLimitOnAbsorbedForce) {
    DropshotHits hits;
    hits.HitAfter(2, 0, 2000.f);
    hits.DamageTile();
    EXPECT_NEAR(hits.HitAfter(5, 1, 2000.f), 625.f, FORCE_TOLERANCE);

    // A goal clears everything.
    hits.builder.packet.match_info->match_phase = flat::MatchPhase::GoalScored;
    hits.Step();
    hits.builder.packet.match_info->match_phase = flat::MatchPhase::Active;
    EXPECT_NEAR(hits.HitAfter(2, 0, 2000.f), 2000.f, FORCE_TOLERANCE);
}

TEST(RLBotPacketConversion, AQuickRepeatedHitAddsNothingWhenTheChargeStarts) {
    // The first hit after a kickoff starts the 12 ticks.
    for (int ticks : {5, 12, 13}) {
        SCOPED_TRACE(ticks);
        DropshotHits hits;
        hits.HitAfter(2, 0, 600.f);
        EXPECT_NEAR(hits.HitAfter(ticks, 0, 600.f), ticks <= 12 ? 600.f : 1200.f, FORCE_TOLERANCE);
    }

    // Late in a match, the packets' times are less exact.
    DropshotHits late;
    late.tick = 40000;
    late.HitAfter(2, 0, 600.f);
    EXPECT_NEAR(late.HitAfter(12, 0, 600.f), 600.f, FORCE_TOLERANCE);
    EXPECT_NEAR(late.HitAfter(2, 0, 600.f), 1200.f, FORCE_TOLERANCE);

    // Damage starts them too, and forgets who hit the ball before it.
    DropshotHits afterDamage;
    afterDamage.HitAfter(2, 0, 600.f);
    afterDamage.DamageTile();
    EXPECT_NEAR(afterDamage.HitAfter(4, 0, 600.f), 600.f, FORCE_TOLERANCE);
    EXPECT_NEAR(afterDamage.HitAfter(4, 0, 600.f), 600.f, FORCE_TOLERANCE);

    // The hit that added nothing didn't start the ticks again.
    EXPECT_NEAR(afterDamage.HitAfter(5, 0, 600.f), 1200.f, FORCE_TOLERANCE);

    // Later in the charge, quick repeated hits count.
    EXPECT_NEAR(afterDamage.HitAfter(5, 0, 600.f), 1800.f, FORCE_TOLERANCE);
}

TEST(RLBotPacketConversion, TheChargeStartsOverOnceWhenTheLevelFallsAfterTheTiles) {
    DropshotHits hits;
    hits.reportedLevel = 1;
    hits.HitAfter(2, 0, 2600.f);
    hits.Wait(ONE_SECOND);

    // The level falls a packet after the tiles.
    hits.DamageTile();
    hits.builder.packet.balls[0]->charge_level = 0;
    hits.reportedLevel = 0;
    EXPECT_EQ(hits.Step(), 0.f);

    // The second hit is 13 ticks after the tiles, and 12 after the level.
    EXPECT_NEAR(hits.HitAfter(4, 0, 600.f), 600.f, FORCE_TOLERANCE);
    EXPECT_NEAR(hits.HitAfter(8, 0, 600.f), 1200.f, FORCE_TOLERANCE);
}

TEST(RLBotPacketConversion, HitsInOnePacketCountInTimeOrder) {
    // Car 1 hits 6 ticks before car 0, though the packet lists car 0 first.
    DropshotHits hits;
    const flat::Vector3 origin = {}, velocity(2000.f, 0.f, 0.f);
    *hits.builder.Car(0).physics = flat::Physics(origin, flat::Rotator(), velocity, origin);
    *hits.builder.Car(1).physics = flat::Physics(origin, flat::Rotator(), velocity, origin);
    hits.Step();

    hits.tick += 9;
    hits.builder.Touch(0, 11 * TICK);
    hits.builder.Touch(1, 5 * TICK);
    hits.builder.packet.balls[0]->charge_level = 1;
    EXPECT_NEAR(hits.Step(), 2625.f, FORCE_TOLERANCE);
}

TEST(RLBotPacketConversion, AQuickHitByAnotherCarCounts) {
    DropshotHits hits;
    hits.HitAfter(2, 0, 600.f);
    EXPECT_NEAR(hits.HitAfter(4, 1, 600.f), 1200.f, FORCE_TOLERANCE);
    EXPECT_NEAR(hits.HitAfter(4, 0, 600.f), 1800.f, FORCE_TOLERANCE);
}

TEST(RLBotPacketConversion, AbsorbedForceStaysWithinTheReportedChargeLevel) {
    namespace Dropshot = RocketSim::RLConst::Dropshot;

    PacketBuilder builder;
    Converter converter;
    const auto forceAtLevel = [&](int charge) {
        builder.packet.balls[0]->charge_level = charge;
        return converter.Convert(builder).ball.dsInfo.accumulatedHitForce;
    };

    // No packet showed the hits that charged this ball.
    EXPECT_EQ(forceAtLevel(0), 0.f);
    EXPECT_EQ(forceAtLevel(1), Dropshot::MIN_ABSORBED_FORCE_FOR_CHARGE);
    EXPECT_EQ(forceAtLevel(2), Dropshot::MIN_ABSORBED_FORCE_FOR_SUPERCHARGE);

    // A lower level means the ball lost its force, even when no packet showed the tiles it damaged.
    EXPECT_EQ(forceAtLevel(1), Dropshot::MIN_ABSORBED_FORCE_FOR_CHARGE);
    EXPECT_EQ(forceAtLevel(0), 0.f);

    // The damaged tile arrives a packet before the level it resets.
    EXPECT_EQ(forceAtLevel(1), Dropshot::MIN_ABSORBED_FORCE_FOR_CHARGE);
    builder.packet.tiles[10] = flat::TileDamageLevel::Damaged;
    EXPECT_EQ(forceAtLevel(1), Dropshot::MIN_ABSORBED_FORCE_FOR_CHARGE);
    EXPECT_EQ(forceAtLevel(0), 0.f);
}

TEST(RLBotPacketConversion, HeatseekerBallSeeksTheGoalRocketSimGivesIt) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);

    constexpr int TICKS = 480;
    constexpr int ONE_TICK = 1;

    RocketSim::ArenaConfig config = {};
    config.engine = RocketSim::EngineId::V3;

    // Without the game's own target speed, the touches give it.
    for (bool reportsTargetSpeed : {true, false}) {
        const std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::HEATSEEKER, config));

        // A blue car drives the ball into orange's back wall, wide of the goal, and it comes back for blue's.
        RocketSim::Car* car = arena->AddCar(RocketSim::Team::BLUE);
        RocketSim::CarState carState = car->GetState();
        carState.pos = {2800.f, 3300.f, RocketSim::RLConst::CAR_SPAWN_REST_Z};
        carState.vel = {0.f, 2000.f, 0.f};
        carState.rotMat = RocketSim::Angle(M_PI / 2, 0.f, 0.f).ToRotMat();
        car->SetState(carState);

        RocketSim::BallState ball = arena->ball->GetState();
        ball.pos = {2800.f, 3600.f, 100.f};
        arena->ball->SetState(ball);

        Converter converter;
        std::vector<int> sidesSeen;

        for (uint32_t tick = 1; tick <= TICKS; tick++) {
            arena->Step(ONE_TICK);
            flat::GamePacketT packet = ToRLBotPacket(*arena, tick, flat::MatchPhase::Active);
            const RocketSim::BallHitInfo hit = car->GetState().ballHitInfo;

            if (!reportsTargetSpeed)
                packet.balls[0]->target_speed = 0.f;

            if (hit.isValid) {
                packet.players[0]->latest_touch = std::make_unique<flat::TouchT>();
                packet.players[0]->latest_touch->location = std::make_unique<flat::Vector3>();
                packet.players[0]->latest_touch->normal = std::make_unique<flat::Vector3>();
                packet.players[0]->latest_touch->game_seconds = hit.tickCountWhenHit * TICK;
            }

            const GameState state = converter.Convert(packet, TICK, arena->gameMode);
            const RocketSim::BallState truth = arena->ball->GetState();

            SCOPED_TRACE(::testing::Message() << "tick " << tick << ", target speed reported: " << reportsTargetSpeed);
            ASSERT_EQ(state.ball.hsInfo.yTargetDir, truth.hsInfo.yTargetDir);
            ASSERT_EQ(state.ball.hsInfo.curTargetSpeed, truth.hsInfo.curTargetSpeed);
            ASSERT_NEAR(state.ball.hsInfo.timeSinceHit, truth.hsInfo.timeSinceHit, 2 * TICK);

            const int side = (int)state.ball.hsInfo.yTargetDir;
            if (sidesSeen.empty() || sidesSeen.back() != side)
                sidesSeen.push_back(side);
        }

        EXPECT_EQ(sidesSeen, (std::vector<int>{0, 1, -1}));
    }
}

TEST(RLBotPacketConversion, HeatseekerBallTurnsAtABackWallBetweenDistantPackets) {
    constexpr float SPEED = 3000.f;
    constexpr float FAR_FROM_WALL = 4000.f;
    constexpr float PACKET_GAP = 40 * TICK;

    PacketBuilder builder;
    Converter converter;
    const auto targetSideAfter = [&](float velocityY) {
        const flat::Vector3 origin;
        const flat::Vector3 location(0.f, FAR_FROM_WALL, 100.f);
        *builder.packet.balls[0]->physics = flat::Physics(location, flat::Rotator(), flat::Vector3(0.f, velocityY, 0.f), origin);

        return converter.Convert(builder.packet, PACKET_GAP, RocketSim::GameMode::HEATSEEKER).ball.hsInfo.yTargetDir;
    };

    builder.Touch(0, 1.f);
    EXPECT_EQ(targetSideAfter(SPEED), 1);

    // The ball went the last thousand units to orange's wall and back since the packet before.
    EXPECT_EQ(targetSideAfter(-SPEED), -1);
}

TEST(RLBotPacketConversion, ADemolishedCarKeepsItsGroundContact) {
    // The game reports every demolished car as on the ground.
    constexpr float RESPAWN_SECONDS = 2.f;

    for (flat::AirState airState : {flat::AirState::OnGround, flat::AirState::InAir}) {
        const bool grounded = airState == flat::AirState::OnGround;
        SCOPED_TRACE(grounded);

        PacketBuilder builder;
        Converter converter;
        builder.Car(0).air_state = airState;
        EXPECT_EQ(converter.Convert(builder).players[0].isOnGround, grounded);

        builder.Car(0).air_state = flat::AirState::OnGround;
        builder.Car(0).demolished_timeout = RESPAWN_SECONDS;
        EXPECT_EQ(converter.Convert(builder).players[0].isOnGround, grounded);
        EXPECT_EQ(converter.Convert(builder).players[0].isOnGround, grounded);

        builder.Car(0).demolished_timeout = -1.f;
        EXPECT_TRUE(converter.Convert(builder).players[0].isOnGround);
    }
}

TEST(RLBotPacketConversion, FlipTimeFollowsRocketSimV3) {
    PacketBuilder builder;
    Converter converter;
    flat::PlayerInfoT& car = builder.Car(0);
    car.air_state = flat::AirState::Dodging;
    car.has_dodged = true;
    *car.dodge_dir = flat::Vector2(1.f, 0.f);

    car.dodge_elapsed = 0.3f;
    GameState state = converter.Convert(builder);
    EXPECT_TRUE(state.players[0].isFlipping);
    EXPECT_FLOAT_EQ(state.players[0].flipTime, 0.3f);
    EXPECT_EQ(state.players[0].flipRelTorque, Vec(0, 1, 0));

    // When the torque ends, v3 restarts the timer and counts up from there.
    car.air_state = flat::AirState::InAir;
    car.dodge_elapsed = 0.66f;
    state = converter.Convert(builder);
    EXPECT_FLOAT_EQ(state.players[0].flipTime, TICK);

    state = converter.Convert(builder);
    EXPECT_FLOAT_EQ(state.players[0].flipTime, 2 * TICK);
}

TEST(RLBotPacketConversion, BoostTimersFollowRocketSimV3) {
    PacketBuilder builder;
    Converter converter;
    flat::PlayerInfoT& car = builder.Car(0);

    builder.Input(0, true, false);
    GameState state = converter.Convert(builder);
    EXPECT_TRUE(state.players[0].isBoosting);
    EXPECT_EQ(state.players[0].timeSinceBoosted, 0.f);

    // Releasing early keeps boosting until BOOST_MIN_TIME has passed.
    builder.Input(0, false, false);
    state = converter.Convert(builder);
    EXPECT_TRUE(state.players[0].isBoosting);

    // v3 checks the minimum before counting the tick, so the release takes effect on the packet after it's reached.
    state = converter.Convert(builder, RLConst::BOOST_MIN_TIME);
    EXPECT_TRUE(state.players[0].isBoosting);

    state = converter.Convert(builder);
    EXPECT_FALSE(state.players[0].isBoosting);
    EXPECT_FLOAT_EQ(state.players[0].timeSinceBoosted, TICK);

    // An empty tank stops boosting even with the button held.
    builder.Input(0, true, false);
    car.boost = 0;
    state = converter.Convert(builder);
    EXPECT_FALSE(state.players[0].isBoosting);
}

TEST(RLBotPacketConversion, HandbrakeRisesAndFallsAtRocketSimsRates) {
    PacketBuilder builder;
    Converter converter;

    builder.Input(0, false, true);
    EXPECT_FLOAT_EQ(converter.Convert(builder, 0.1f).players[0].handbrakeVal, 0.1f * RLConst::POWERSLIDE_RISE_RATE);
    EXPECT_FLOAT_EQ(converter.Convert(builder, 1.f).players[0].handbrakeVal, 1.f);

    builder.Input(0, false, false);
    EXPECT_FLOAT_EQ(converter.Convert(builder, 0.1f).players[0].handbrakeVal, 1.f - 0.1f * RLConst::POWERSLIDE_FALL_RATE);
}

TEST(RLBotPacketConversion, HoopsBoostPadsFillBothTeamViewsInSortedOrder) {
    constexpr int PADS = CommonValues::BOOST_LOCATIONS_AMOUNT_HOOPS;

    PacketBuilder builder;
    builder.packet.boost_pads.clear();
    builder.packet.boost_pads.reserve(PADS);

    for (int i = 0; i < PADS; i++) {
        const bool isActive = (i % 4 != 0);
        const float timer = isActive ? 0.f : 0.5f * static_cast<float>(i + 1);
        builder.packet.boost_pads.push_back(flat::BoostPadState(isActive, timer));
    }

    Converter converter;
    const GameState state = converter.Convert(builder, TICK, RocketSim::GameMode::HOOPS);

    ASSERT_EQ(state.gameMode, RocketSim::GameMode::HOOPS);
    ASSERT_EQ(state.boostPads.size(), static_cast<size_t>(PADS));
    ASSERT_EQ(state.boostPadsInv.size(), static_cast<size_t>(PADS));
    ASSERT_EQ(state.boostPadTimers.size(), static_cast<size_t>(PADS));
    ASSERT_EQ(state.boostPadTimersInv.size(), static_cast<size_t>(PADS));

    for (int i = 0; i < PADS; i++) {
        SCOPED_TRACE(i);
        const int mirrored = PADS - 1 - i;
        const bool expectedActive = (i % 4 != 0);
        const float expectedTimer = expectedActive ? 0.f : 0.5f * static_cast<float>(i + 1);

        EXPECT_EQ(state.boostPads[i], expectedActive);
        EXPECT_FLOAT_EQ(state.boostPadTimers[i], expectedTimer);
        EXPECT_EQ(state.boostPadsInv[mirrored], expectedActive);
        EXPECT_FLOAT_EQ(state.boostPadTimersInv[mirrored], expectedTimer);

        // The pad stored at index i and its orange mirror at mirrored are opposite across the arena center.
        const Vec location = state.GetBoostLocations()[i];
        const Vec mirrorLocation = state.GetBoostLocations()[mirrored];
        EXPECT_NEAR(location.x, -mirrorLocation.x, 0.02f);
        EXPECT_NEAR(location.y, -mirrorLocation.y, 0.02f);
        EXPECT_FLOAT_EQ(location.z, mirrorLocation.z);
    }
}

TEST(RLBotPacketConversion, ReadsBackAPacketMadeFromAnArena) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);

    constexpr uint32_t FRAME = 240;
    constexpr float TOLERANCE = 0.01f;
    constexpr int USED_PAD = 5;

    RocketSim::ArenaConfig config = {};
    config.engine = RocketSim::EngineId::V3;
    const std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR, config));

    // One car mid-flip and one demolished.
    RocketSim::Car* flipping = arena->AddCar(RocketSim::Team::BLUE);
    RocketSim::CarState flippingState = flipping->GetState();
    flippingState.pos = {500.f, -1000.f, 400.f};
    flippingState.vel = {900.f, 100.f, 50.f};
    flippingState.angVel = {0.5f, -1.5f, 2.f};
    flippingState.rotMat = RocketSim::Angle(1.f, 0.4f, -0.3f).ToRotMat();
    flippingState.boost = 42.f;
    flippingState.isOnGround = false;
    flippingState.hasJumped = true;
    flippingState.hasFlipped = true;
    flippingState.isSupersonic = true;
    flippingState.isFlipping = true;
    flippingState.flipTime = 0.2f;
    flippingState.flipRelTorque = {0.6f, 0.8f, 0.f};
    flipping->SetState(flippingState);
    flipping->controls.steer = -0.5f;
    flipping->controls.boost = true;

    RocketSim::Car* demolished = arena->AddCar(RocketSim::Team::ORANGE);
    RocketSim::CarState demolishedState = demolished->GetState();
    demolishedState.isDemoed = true;
    demolishedState.demoRespawnTimer = 1.5f;
    demolished->SetState(demolishedState);

    RocketSim::BallState ball = arena->ball->GetState();
    ball.pos = {-700.f, 1500.f, 300.f};
    ball.vel = {400.f, -800.f, 250.f};
    ball.angVel = {1.f, -2.f, 3.f};
    arena->ball->SetState(ball);

    RocketSim::BoostPadState usedPad;
    usedPad.isActive = false;
    usedPad.cooldown = 3.f;
    arena->GetBoostPads()[USED_PAD]->SetState(usedPad);

    const GameState expected(arena.get());
    const flatbuffers::DetachedBuffer buffer = PackRLBotPacket(ToRLBotPacket(*arena, FRAME, flat::MatchPhase::Active));
    const flat::GamePacket* packet = flatbuffers::GetRoot<flat::GamePacket>(buffer.data());

    EXPECT_EQ(packet->match_info()->frame_num(), FRAME);
    EXPECT_FLOAT_EQ(packet->match_info()->seconds_elapsed(), 2.f);

    Converter converter;
    const GameState actual =
        ToGameState(packet, TICK, converter.timing, converter.ballTracking, converter.tileOrder, converter.extension, arena->gameMode);

    EXPECT_LT(actual.ball.pos.Dist(ball.pos), TOLERANCE);
    EXPECT_LT(actual.ball.vel.Dist(ball.vel), TOLERANCE);
    EXPECT_LT(actual.ball.angVel.Dist(ball.angVel), TOLERANCE);

    EXPECT_EQ(actual.boostPads, expected.boostPads);
    EXPECT_EQ(actual.boostPadTimers, expected.boostPadTimers);
    EXPECT_NE(std::ranges::count(expected.boostPads, true), expected.boostPads.size());
    ASSERT_EQ(actual.players.size(), expected.players.size());

    const Player& flippingPlayer = actual.players[0];
    EXPECT_LT(flippingPlayer.pos.Dist(flippingState.pos), TOLERANCE);
    EXPECT_LT(flippingPlayer.vel.Dist(flippingState.vel), TOLERANCE);
    EXPECT_LT(flippingPlayer.angVel.Dist(flippingState.angVel), TOLERANCE);
    EXPECT_LT(flippingPlayer.rotMat.forward.Dist(flippingState.rotMat.forward), TOLERANCE);
    EXPECT_LT(flippingPlayer.rotMat.up.Dist(flippingState.rotMat.up), TOLERANCE);
    EXPECT_LT(flippingPlayer.flipRelTorque.Dist(flippingState.flipRelTorque), TOLERANCE);
    EXPECT_FLOAT_EQ(flippingPlayer.flipTime, flippingState.flipTime);
    EXPECT_FLOAT_EQ(flippingPlayer.boost, flippingState.boost);
    EXPECT_TRUE(flippingPlayer.isFlipping);
    EXPECT_TRUE(flippingPlayer.hasJumped);
    EXPECT_TRUE(flippingPlayer.isSupersonic);
    EXPECT_FALSE(flippingPlayer.hasDoubleJumped);
    EXPECT_FALSE(flippingPlayer.isOnGround);
    EXPECT_FALSE(flippingPlayer.isDemoed);

    const Action input = ToAction(packet->players()->Get(0)->last_input());
    EXPECT_EQ(input.steer, flipping->controls.steer);
    EXPECT_EQ(input.boost, 1.f);

    EXPECT_EQ(actual.players[1].team, RocketSim::Team::ORANGE);
    EXPECT_TRUE(actual.players[1].isDemoed);
    EXPECT_FLOAT_EQ(actual.players[1].demoRespawnTimer, demolishedState.demoRespawnTimer);
}

TEST(RLBotPacketConversion, GameModesReadBackAsTheyWereSent) {
    // The mode the reader falls back to is one no case expects, so a mode it doesn't know can't pass.
    constexpr RocketSim::GameMode UNKNOWN = RocketSim::GameMode::THE_VOID;

    for (RocketSim::GameMode mode :
         {RocketSim::GameMode::SOCCAR,
          RocketSim::GameMode::HOOPS,
          RocketSim::GameMode::HEATSEEKER,
          RocketSim::GameMode::SNOWDAY,
          RocketSim::GameMode::DROPSHOT})
        EXPECT_EQ(ToRocketSimGameMode(ToRLBotGameMode(mode), UNKNOWN), mode);

    EXPECT_THROW(ToRLBotGameMode(RocketSim::GameMode::THE_VOID), std::invalid_argument);
}

TEST(RLBotPacketConversion, ReadsBackADropshotFloorAndCharge) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);

    constexpr uint32_t FRAME = 0;
    constexpr int DAMAGED_TILE = 12;
    constexpr int BROKEN_TILE = 100;
    constexpr int CHARGE_LEVEL = 2;

    RocketSim::ArenaConfig config = {};
    config.engine = RocketSim::EngineId::V3;
    const std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::DROPSHOT, config));

    RocketSim::DropshotTilesState tiles = arena->GetDropshotTilesState();
    const DropshotTileLayout::EngineTile damaged = DropshotTileLayout::GetEngineTile(DAMAGED_TILE);
    const DropshotTileLayout::EngineTile broken = DropshotTileLayout::GetEngineTile(BROKEN_TILE);
    tiles.states[damaged.team][damaged.index].damageState = DropshotTileState::STATE_DAMAGED;
    tiles.states[broken.team][broken.index].damageState = DropshotTileState::STATE_BROKEN;
    arena->SetDropshotTilesState(tiles);

    RocketSim::BallState ball = arena->ball->GetState();
    ball.dsInfo.chargeLevel = CHARGE_LEVEL;
    arena->ball->SetState(ball);

    const GameState expected(arena.get());
    const flatbuffers::DetachedBuffer buffer = PackRLBotPacket(ToRLBotPacket(*arena, FRAME, flat::MatchPhase::Active));

    Converter converter;
    const GameState actual = ToGameState(
        flatbuffers::GetRoot<flat::GamePacket>(buffer.data()),
        TICK,
        converter.timing,
        converter.ballTracking,
        converter.tileOrder,
        converter.extension,
        arena->gameMode
    );

    EXPECT_EQ(actual.dropshotTiles, expected.dropshotTiles);
    EXPECT_EQ(actual.dropshotTiles[DAMAGED_TILE], DropshotTileState::STATE_DAMAGED);
    EXPECT_EQ(actual.dropshotTiles[BROKEN_TILE], DropshotTileState::STATE_BROKEN);
    EXPECT_EQ(actual.ball.dsInfo.chargeLevel, CHARGE_LEVEL);
}

TEST(RLBotPacketConversion, ReportsTheKickoffsAgeInModesThatLaunchTheBall) {
    constexpr float KICKOFF_SECONDS = 40.f;
    constexpr uint64_t ELAPSED_TICKS = 24;

    PacketBuilder builder;
    builder.packet.match_info->seconds_elapsed = KICKOFF_SECONDS + ELAPSED_TICKS * TICK;

    Converter converter;
    EXPECT_FALSE(converter.Convert(builder).ball.ticksSinceKickoff) << "no kickoff was seen";

    converter.ballTracking.StartKickoff(KICKOFF_SECONDS);
    EXPECT_EQ(converter.Convert(builder).ball.ticksSinceKickoff, ELAPSED_TICKS);
}
