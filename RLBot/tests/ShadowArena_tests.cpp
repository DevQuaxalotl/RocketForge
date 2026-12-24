#include <gtest/gtest.h>
#include "TestSupport.h"
#include "SimulatedMatch.h"
#include "Runtime/RLBotClientExtension.h"
#include "Runtime/RLBotPacketConversion.h"
#include "Runtime/RLBotShadowArena.h"

#include <RLGymCPP/CommonValues.h>

#include <algorithm>
#include <memory>
#include <vector>

namespace flat = rlbot::flat;
using RLGC::GameState;
using RLGC::Player;

namespace {
    constexpr RocketSim::EngineId ENGINE = SimulatedMatch::ENGINE;
    constexpr RocketSim::GameMode SOCCAR = RocketSim::GameMode::SOCCAR;
    constexpr int TICK_SKIP = 8;
    constexpr int ONE_TICK = 1;
    constexpr int NO_LOOK_AHEAD = 0;
    constexpr unsigned JUMPING_CAR = 0;

    /** The runner's reading of packets, as RLBotBot keeps it between them. */
    struct PacketReader {
        std::vector<PlayerTimingState> playerTiming;
        BallTracking ballTracking;
        RLBotClientExtension extension;
        const std::vector<int> tileOrder = {};

        GameState Read(const flat::GamePacket& packet, int ticks, RocketSim::GameMode mode = SOCCAR) {
            const float deltaTime = ticks * RLGC::CommonValues::TICK_TIME;

            return ToGameState(&packet, deltaTime, playerTiming, ballTracking, tileOrder, extension, mode);
        }
    };
}

TEST(RLBotShadowArena, ReportsEachCarAsTheSimulatorDoesWhereThePacketDiffers) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 600;
    constexpr int JUMP_EVERY = 120;
    constexpr float TIMER_TOLERANCE = 1e-4f;

    SimulatedMatch match;
    match.jumpEvery = JUMP_EVERY;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    int packetGroundDiffers = 0;

    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        const flatbuffers::DetachedBuffer buffer = match.Packet(flat::MatchPhase::Active);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());

        GameState state = reader.Read(gamePacket, ONE_TICK);
        const bool packetOnGround = state.players[JUMPING_CAR].isOnGround;
        const bool firstPacket = packet == 0;
        shadow.Update(gamePacket, state, ONE_TICK, firstPacket);

        if (packet % TICK_SKIP == 0)
            shadow.StartPolicyStep(NO_LOOK_AHEAD);

        // The first packet starts the simulator over, so the cars keep the runner's reading of it.
        if (firstPacket)
            continue;

        const RocketSim::CarState truth = match.arena->GetCars()[JUMPING_CAR]->GetState();
        const Player& player = state.players[JUMPING_CAR];
        SCOPED_TRACE(packet);

        packetGroundDiffers += packetOnGround != truth.isOnGround;

        ASSERT_EQ(player.isOnGround, truth.isOnGround);
        ASSERT_EQ(player.isJumping, truth.isJumping);
        ASSERT_EQ(player.isFlipping, truth.isFlipping);
        ASSERT_EQ(player.hasJumped, truth.hasJumped);
        ASSERT_EQ(player.hasDoubleJumped, truth.hasDoubleJumped);
        ASSERT_EQ(player.hasFlipped, truth.hasFlipped);

        // RocketSim keeps counting a timer that isn't in use, from wherever the car's state was last set.
        if (truth.isJumping)
            ASSERT_NEAR(player.jumpTime, truth.jumpTime, TIMER_TOLERANCE);

        if (truth.isFlipping)
            ASSERT_NEAR(player.flipTime, truth.flipTime, TIMER_TOLERANCE);

        if (truth.hasJumped)
            ASSERT_NEAR(player.airTimeSinceJump, truth.airTimeSinceJump, TIMER_TOLERANCE);

        ASSERT_EQ(player.index, (int)JUMPING_CAR);
    }

    // The match must reach the gap the shadow arena exists for: the packet has the car airborne while its wheels still touch.
    EXPECT_GT(packetGroundDiffers, 0);
}

TEST(RLBotShadowArena, TakesALatchThePacketHasSetAtOnce) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 10;

    SimulatedMatch match;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);

    // The first packet agrees with the simulator; every later one has a flip the car on the ground never made.
    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT packetObject = match.PacketObject(flat::MatchPhase::Active);
        const bool firstPacket = packet == 0;
        packetObject.players[JUMPING_CAR]->has_dodged = !firstPacket;

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(packetObject);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, firstPacket);

        SCOPED_TRACE(packet);
        EXPECT_EQ(state.players[JUMPING_CAR].hasFlipped, !firstPacket);
    }
}

TEST(RLBotShadowArena, TakesEachCarsBodyAndBoostFromThePacket) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 20;

    // Inside the drift tolerances, so the simulator's car is never set back to the packet.
    constexpr float POSITION_OFFSET = RLBotShadowArena::POSITION_TOLERANCE / 2;
    constexpr float BOOST_OFFSET = RLBotShadowArena::BOOST_TOLERANCE / 2;

    SimulatedMatch match;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    int offsetPackets = 0;

    // Every other packet reports the car slightly off from where the simulator has it.
    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT packetObject = match.PacketObject(flat::MatchPhase::Active);
        const bool offset = packet % 2 == 1;

        if (offset) {
            flat::PlayerInfoT& player = *packetObject.players[JUMPING_CAR];
            const flat::Physics& physics = *player.physics;
            const flat::Vector3& location = physics.location();
            const flat::Vector3 moved(location.x() + POSITION_OFFSET, location.y(), location.z());

            player.physics = std::make_unique<flat::Physics>(moved, physics.rotation(), physics.velocity(), physics.angular_velocity());
            player.boost += BOOST_OFFSET;
        }

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(packetObject);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        const Player reading = state.players[JUMPING_CAR];
        shadow.Update(gamePacket, state, ONE_TICK, packet == 0);

        const Player& player = state.players[JUMPING_CAR];
        SCOPED_TRACE(packet);
        EXPECT_EQ(player.pos.x, reading.pos.x);
        EXPECT_EQ(player.pos.y, reading.pos.y);
        EXPECT_EQ(player.pos.z, reading.pos.z);
        EXPECT_EQ(player.vel.x, reading.vel.x);
        EXPECT_EQ(player.angVel.z, reading.angVel.z);
        EXPECT_EQ(player.boost, reading.boost);

        if (offset)
            offsetPackets += shadow.Predicted()[JUMPING_CAR].pos.x != reading.pos.x;
    }

    // The simulator's own car must have stayed apart from the packet, or the test shows nothing.
    EXPECT_GT(offsetPackets, 0);
}

TEST(RLBotShadowArena, KeepsALatchOnlyTheSimulatorHasSet) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 240;
    constexpr int JUMP_EVERY = 120;

    SimulatedMatch match;
    match.jumpEvery = JUMP_EVERY;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    int latchedPackets = 0;

    // The packets never report a jump or a flip, as the game doesn't report RocketSim's has-jumped after a dodge without a jump.
    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT packetObject = match.PacketObject(flat::MatchPhase::Active);
        packetObject.players[JUMPING_CAR]->has_jumped = false;
        packetObject.players[JUMPING_CAR]->has_dodged = false;

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(packetObject);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        const bool firstPacket = packet == 0;
        shadow.Update(gamePacket, state, ONE_TICK, firstPacket);

        if (firstPacket)
            continue;

        const RocketSim::CarState truth = match.arena->GetCars()[JUMPING_CAR]->GetState();
        SCOPED_TRACE(packet);
        EXPECT_EQ(state.players[JUMPING_CAR].hasJumped, truth.hasJumped);
        EXPECT_EQ(state.players[JUMPING_CAR].hasFlipped, truth.hasFlipped);
        latchedPackets += truth.hasJumped;
    }

    EXPECT_GT(latchedPackets, 0);
}

TEST(RLBotShadowArena, GivesBackAFlipOnlyTheGameGaveBack) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 120;
    constexpr int JUMP_EVERY = 120;

    // The flip starts 70 packets in; the game resets it in the air, and the simulator never sees what did.
    constexpr int RESET_PACKET = 90;
    constexpr int GIVEN_BACK_PACKET = RESET_PACKET + 5;

    SimulatedMatch match;
    match.jumpEvery = JUMP_EVERY;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    int checkedPackets = 0;

    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT packetObject = match.PacketObject(flat::MatchPhase::Active);

        if (packet >= RESET_PACKET) {
            packetObject.players[JUMPING_CAR]->has_jumped = false;
            packetObject.players[JUMPING_CAR]->has_dodged = false;
            packetObject.players[JUMPING_CAR]->air_state = flat::AirState::InAir;
        }

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(packetObject);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, packet == 0);

        const RocketSim::CarState truth = match.arena->GetCars()[JUMPING_CAR]->GetState();
        if (truth.isOnGround || !truth.hasFlipped)
            continue;

        SCOPED_TRACE(packet);

        if (packet < RESET_PACKET) {
            EXPECT_TRUE(state.players[JUMPING_CAR].hasFlipped);
        } else if (packet >= GIVEN_BACK_PACKET) {
            EXPECT_FALSE(state.players[JUMPING_CAR].hasFlipped);
            EXPECT_FALSE(state.players[JUMPING_CAR].isFlipping);
            EXPECT_TRUE(state.players[JUMPING_CAR].HasFlipOrJump());
            checkedPackets++;
        }
    }

    EXPECT_GT(checkedPackets, 0);
}

TEST(RLBotShadowArena, KeepsAMoveUsedRightAfterItWasGivenBack) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 105;
    constexpr int JUMP_EVERY = 120;
    constexpr int RESET_PACKET = 90;

    SimulatedMatch match;
    match.jumpEvery = JUMP_EVERY;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    bool dodgedAgain = false;
    bool givenBack = false;

    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT packetObject = match.PacketObject(flat::MatchPhase::Active);
        flat::PlayerInfoT& car = *packetObject.players[JUMPING_CAR];

        // The car dodges on the packet after it got the move back. The game doesn't call that a jump, and the simulator does.
        dodgedAgain |= givenBack;

        if (packet >= RESET_PACKET) {
            const float throttle = 0, steer = 0, pitch = -1, yaw = 0, roll = 0;
            const bool boost = false, handbrake = false, useItem = false;
            *car.last_input = flat::ControllerState(throttle, steer, pitch, yaw, roll, dodgedAgain, boost, handbrake, useItem);
            car.has_jumped = false;
            car.has_dodged = dodgedAgain;
            car.air_state = dodgedAgain ? flat::AirState::Dodging : flat::AirState::InAir;
        }

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(packetObject);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, packet == 0);

        SCOPED_TRACE(packet);

        if (dodgedAgain) {
            EXPECT_TRUE(state.players[JUMPING_CAR].hasFlipped);
            EXPECT_TRUE(state.players[JUMPING_CAR].hasJumped);
        }

        givenBack |= packet >= RESET_PACKET && !state.players[JUMPING_CAR].hasFlipped;
    }

    EXPECT_TRUE(dodgedAgain);
}

TEST(RLBotShadowArena, SetsADriftedCarBackToThePacket) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 12;
    constexpr int MOVED_PACKET = 5;

    // Past the drift tolerance, but not so far that the car counts as moved by state setting.
    constexpr float OFFSET = RLBotShadowArena::POSITION_TOLERANCE * 10;
    constexpr float FOLLOWED = OFFSET / 2;

    SimulatedMatch match;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);

    // One packet reports the car shifted; the simulator should carry the shift into the next packet's prediction.
    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT packetObject = match.PacketObject(flat::MatchPhase::Active);

        if (packet == MOVED_PACKET) {
            flat::PlayerInfoT& player = *packetObject.players[JUMPING_CAR];
            const flat::Physics& physics = *player.physics;
            const flat::Vector3& location = physics.location();
            const flat::Vector3 moved(location.x() + OFFSET, location.y(), location.z());

            player.physics = std::make_unique<flat::Physics>(moved, physics.rotation(), physics.velocity(), physics.angular_velocity());
        }

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(packetObject);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, packet == 0);

        if (packet != MOVED_PACKET + 1)
            continue;

        const RocketSim::CarState truth = match.arena->GetCars()[JUMPING_CAR]->GetState();
        EXPECT_GT(shadow.Predicted()[JUMPING_CAR].pos.x - truth.pos.x, FOLLOWED);
    }
}

TEST(RLBotShadowArena, StartsACarOverWhenStateSettingMovesIt) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int JUMP_EVERY = 120;

    // The first jump starts half a period in and its flip 10 ticks later, so here the car is in the air with only its jump used.
    constexpr int MOVED_PACKET = JUMP_EVERY / 2 + 8;
    constexpr float MOVE = RLBotShadowArena::TELEPORT_DISTANCE * 5;

    SimulatedMatch match;
    match.jumpEvery = JUMP_EVERY;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);

    // State setting puts the jumping car somewhere else with its jump back, which a fit would keep as used.
    for (int packet = 0; packet <= MOVED_PACKET; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT packetObject = match.PacketObject(flat::MatchPhase::Active);
        const bool moved = packet == MOVED_PACKET;

        if (moved) {
            flat::PlayerInfoT& player = *packetObject.players[JUMPING_CAR];
            const flat::Physics& physics = *player.physics;
            const flat::Vector3& location = physics.location();
            const flat::Vector3 elsewhere(location.x() + MOVE, location.y(), location.z());

            player.physics = std::make_unique<flat::Physics>(elsewhere, physics.rotation(), physics.velocity(), physics.angular_velocity());
            player.has_jumped = false;
        }

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(packetObject);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, packet == 0);

        if (!moved)
            continue;

        ASSERT_TRUE(match.arena->GetCars()[JUMPING_CAR]->GetState().hasJumped);
        EXPECT_FALSE(state.players[JUMPING_CAR].hasJumped);
    }
}

TEST(RLBotShadowArena, StartsOverWhenTheCarsChange) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 6;
    constexpr int ONE_CAR_PACKET = 3;

    SimulatedMatch match;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);

    // One packet leaves out the second car; it and the packet after it change the cars.
    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT packetObject = match.PacketObject(flat::MatchPhase::Active);

        if (packet == ONE_CAR_PACKET)
            packetObject.players.pop_back();

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(packetObject);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, packet == 0);

        const bool carsChanged = packet == 0 || packet == ONE_CAR_PACKET || packet == ONE_CAR_PACKET + 1;
        SCOPED_TRACE(packet);
        EXPECT_EQ(shadow.Predicted().empty(), carsChanged);
        EXPECT_EQ(state.players.size(), packetObject.players.size());
    }
}

TEST(RLBotShadowArena, StartsOverAfterABreak) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 30;

    SimulatedMatch match;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);

    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        const flatbuffers::DetachedBuffer buffer = match.Packet(flat::MatchPhase::Active);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        const bool restarted = packet == 0 || packet == PACKETS / 2;
        shadow.Update(gamePacket, state, ONE_TICK, restarted);

        // A packet that starts over is taken as it is, so there's nothing predicted to compare with it.
        EXPECT_EQ(shadow.Predicted().empty(), restarted);
    }
}

TEST(RLBotShadowArena, LookAheadPredictsTheTickAnActionLands) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 300;
    constexpr int JUMP_EVERY = 60;
    constexpr int LOOK_AHEAD = 3;
    constexpr float POSITION_ERROR = 0.01f;
    constexpr float VELOCITY_ERROR = 0.1f;

    // Shorter than the look-ahead, so a policy step begins and ends past the packet it is decided on.
    constexpr int DECISION_TICKS = 2;

    // Played first, so each look-ahead can be given the inputs both cars really apply on the ticks ahead.
    SimulatedMatch match;
    match.jumpEvery = JUMP_EVERY;
    const size_t carAmount = match.arena->GetCars().size();
    std::vector<flatbuffers::DetachedBuffer> packets;
    std::vector<std::vector<RocketSim::CarControls>> applied(carAmount);
    std::vector<std::vector<RocketSim::CarState>> truths(carAmount);
    std::vector<std::vector<bool>> grounded(carAmount);
    bool carsTouched = false;

    for (int packet = 0; packet < PACKETS; packet++) {
        for (RocketSim::Car* car : match.arena->GetCars())
            car->ResetStepContactState();

        match.Step(ONE_TICK, packet);
        packets.push_back(match.Packet(flat::MatchPhase::Active));

        for (size_t car = 0; car < carAmount; car++) {
            applied[car].push_back(match.arena->GetCars()[car]->controls);
            truths[car].push_back(match.arena->GetCars()[car]->GetState());
            grounded[car].push_back(truths[car].back().wasOnGroundDuringStep);
            carsTouched |= truths[car].back().carContact.otherCarID != 0;
        }
    }

    // A collision shows up any car the look-ahead has in the wrong place.
    ASSERT_TRUE(carsTouched);

    PacketReader reader;
    PacketReader plainReader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    RLBotShadowArena plain(ENGINE, SOCCAR, TICK_SKIP);
    bool sawAirborneStep = false;

    for (int packet = 0; packet + LOOK_AHEAD < PACKETS; packet++) {
        const bool decides = packet % DECISION_TICKS == 0;
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(packets[packet].data());
        const bool firstPacket = packet == 0;

        GameState state = reader.Read(gamePacket, ONE_TICK);
        GameState plainState = plainReader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, firstPacket);
        plain.Update(gamePacket, plainState, ONE_TICK, firstPacket);

        SCOPED_TRACE(packet);

        // Looking ahead must leave the shadow arena as one that never looked ahead.
        ASSERT_EQ(shadow.Predicted().size(), plain.Predicted().size());

        for (size_t car = 0; car < shadow.Predicted().size(); car++) {
            ASSERT_EQ(shadow.Predicted()[car].pos.x, plain.Predicted()[car].pos.x);
            ASSERT_EQ(shadow.Predicted()[car].vel.y, plain.Predicted()[car].vel.y);
            ASSERT_EQ(shadow.Predicted()[car].hasJumped, plain.Predicted()[car].hasJumped);
        }

        RLBotShadowArena::PlannedInputs plannedInputs;

        for (size_t car = 0; car < carAmount; car++) {
            for (int tick = 1; tick <= LOOK_AHEAD; tick++)
                plannedInputs[car].push_back(applied[car][packet + tick]);
        }

        GameState ahead = state;
        shadow.LookAhead(ahead, LOOK_AHEAD, plannedInputs);

        // The runner starts each policy step after deciding on the state ahead, so the state above belongs to the step before.
        if (decides)
            shadow.StartPolicyStep(LOOK_AHEAD);

        // The first packet starts the simulator over, so its contact isn't known until it steps.
        if (firstPacket)
            continue;

        for (size_t car = 0; car < carAmount; car++) {
            const RocketSim::CarState& truth = truths[car][packet + LOOK_AHEAD];
            const Player& predicted = ahead.players[car];
            SCOPED_TRACE(car);

            ASSERT_LT(predicted.pos.Dist(truth.pos), POSITION_ERROR);
            ASSERT_LT(predicted.vel.Dist(truth.vel), VELOCITY_ERROR);
            ASSERT_EQ(predicted.isOnGround, truth.isOnGround);
            ASSERT_EQ(predicted.isJumping, truth.isJumping);
            ASSERT_EQ(predicted.hasJumped, truth.hasJumped);
            ASSERT_EQ(predicted.hasFlipped, truth.hasFlipped);
            ASSERT_EQ(predicted.index, (int)car);

            if (!decides)
                continue;

            // Training counts the contact of the ticks since the last decision, which here was made on a state LOOK_AHEAD past its packet.
            bool groundedDuringStep = false;
            for (int tick = 0; tick < DECISION_TICKS; tick++)
                groundedDuringStep |= grounded[car][packet + LOOK_AHEAD - tick];

            ASSERT_EQ(predicted.wasOnGroundDuringStep, groundedDuringStep);
            sawAirborneStep |= !groundedDuringStep;
        }
    }

    EXPECT_TRUE(sawAirborneStep);
}

TEST(RLBotShadowArena, LookAheadPicksUpOnlyThePadsTheGameHas) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr size_t CAR = 0;
    constexpr size_t PAD = 7;
    constexpr int LOOK_AHEAD = 60;
    constexpr float PAD_DISTANCE = 300.f;
    constexpr float SPEED = 1400.f;
    constexpr float START_BOOST = 20.f;
    constexpr float COOLDOWN_LEFT = 2.f;
    constexpr float TIMER_ERROR = 0.01f;

    // The car rolls over the pad within the look-ahead.
    SimulatedMatch match;
    RocketSim::Car* car = match.arena->GetCars()[CAR];
    const Vec padLocation = RLGC::CommonValues::BOOST_LOCATIONS[PAD];
    RocketSim::CarState carState = car->GetState();
    const Vec forward = carState.rotMat.forward;
    const Vec start = padLocation - forward * PAD_DISTANCE;
    carState.pos = Vec(start.x, start.y, carState.pos.z);
    carState.vel = forward * SPEED;
    carState.boost = START_BOOST;
    car->SetState(carState);

    const RLBotShadowArena::PlannedInputs noInputs;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);

    // The first packet starts the simulator over, and the second corrects a pad it has wrong.
    for (const bool padActive : {true, false}) {
        SCOPED_TRACE(padActive);

        flat::GamePacketT object = match.PacketObject(flat::MatchPhase::Active);
        object.boost_pads[PAD] = flat::BoostPadState(padActive, padActive ? 0.f : COOLDOWN_LEFT);

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(object);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        GameState state = reader.Read(gamePacket, ONE_TICK);
        const bool restarted = padActive;
        shadow.Update(gamePacket, state, ONE_TICK, restarted);
        shadow.LookAhead(state, LOOK_AHEAD, noInputs);

        const size_t inverted = state.boostPads.size() - 1 - PAD;
        const float pastPad = (state.players[CAR].pos - padLocation).Dot(forward);
        ASSERT_GT(pastPad, 0.f);
        EXPECT_FALSE(state.boostPads[PAD]);
        EXPECT_FALSE(state.boostPadsInv[inverted]);
        EXPECT_EQ(state.boostPadTimersInv[inverted], state.boostPadTimers[PAD]);

        if (padActive) {
            EXPECT_GT(state.players[CAR].boost, START_BOOST);
        } else {
            EXPECT_EQ(state.players[CAR].boost, START_BOOST);
            EXPECT_NEAR(state.boostPadTimers[PAD], COOLDOWN_LEFT - LOOK_AHEAD * RLGC::CommonValues::TICK_TIME, TIMER_ERROR);
        }

        // The other pads are untouched.
        EXPECT_EQ(std::count(state.boostPads.begin(), state.boostPads.end(), false), 1);
    }
}

TEST(RLBotShadowArena, LookAheadReportsTheTilesTheBallBreaks) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr RocketSim::GameMode DROPSHOT = RocketSim::GameMode::DROPSHOT;
    constexpr uint32_t FRAME = 120;
    constexpr int LOOK_AHEAD = 20;
    constexpr float TOUCH_SECONDS = 0.5f;
    constexpr bool FIRST_PACKET = true;

    RocketSim::ArenaConfig config = {};
    config.engine = ENGINE;
    const std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(DROPSHOT, config));
    arena->AddCar(RocketSim::Team::BLUE);

    // Blue's ball falls on orange's floor within the look-ahead.
    RocketSim::BallState ball = arena->ball->GetState();
    ball.pos = {0.f, 2000.f, 250.f};
    ball.vel = {0.f, 0.f, -1500.f};
    ball.dsInfo.yTargetDir = 1;
    arena->ball->SetState(ball);

    flat::GamePacketT packetObject = ToRLBotPacket(*arena, FRAME, flat::MatchPhase::Active);
    packetObject.players[0]->latest_touch = std::make_unique<flat::TouchT>();
    packetObject.players[0]->latest_touch->location = std::make_unique<flat::Vector3>();
    packetObject.players[0]->latest_touch->normal = std::make_unique<flat::Vector3>();
    packetObject.players[0]->latest_touch->game_seconds = TOUCH_SECONDS;

    const flatbuffers::DetachedBuffer buffer = PackRLBotPacket(packetObject);
    const flat::GamePacket& packet = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());

    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, DROPSHOT, TICK_SKIP);
    GameState state = reader.Read(packet, ONE_TICK, DROPSHOT);
    shadow.Update(packet, state, ONE_TICK, FIRST_PACKET);
    const std::vector<uint8_t> tilesBefore = state.dropshotTiles;

    const RLBotShadowArena::PlannedInputs noInputs;
    shadow.LookAhead(state, LOOK_AHEAD, noInputs);
    arena->Step(LOOK_AHEAD);
    const GameState truth(arena.get());

    EXPECT_NE(truth.dropshotTiles, tilesBefore);
    EXPECT_EQ(state.dropshotTiles, truth.dropshotTiles);
    EXPECT_EQ(state.dropshotTilesInv, truth.dropshotTilesInv);
}

TEST(RLBotShadowArena, LookAheadHoldsTheInputOfACarWithoutAPlan) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 30;
    constexpr int LOOK_AHEAD = 5;

    SimulatedMatch match;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    GameState state;

    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        const flatbuffers::DetachedBuffer buffer = match.Packet(flat::MatchPhase::Active);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        state = reader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, packet == 0);
    }

    RLBotShadowArena::PlannedInputs heldInputs;
    const std::vector<RocketSim::Car*>& cars = match.arena->GetCars();
    for (size_t car = 0; car < cars.size(); car++)
        heldInputs[car].assign(LOOK_AHEAD, cars[car]->controls);

    const RLBotShadowArena::PlannedInputs noInputs;
    GameState unplanned = state;
    GameState held = state;
    shadow.LookAhead(unplanned, LOOK_AHEAD, noInputs);
    shadow.LookAhead(held, LOOK_AHEAD, heldInputs);

    for (size_t car = 0; car < cars.size(); car++) {
        SCOPED_TRACE(car);
        EXPECT_EQ(unplanned.players[car].pos.x, held.players[car].pos.x);
        EXPECT_EQ(unplanned.players[car].pos.y, held.players[car].pos.y);
        EXPECT_EQ(unplanned.players[car].angVel.z, held.players[car].angVel.z);

        // The cars drive, so a look-ahead that never stepped would leave them on the packet.
        EXPECT_NE(unplanned.players[car].pos.x, state.players[car].pos.x);
    }
}

TEST(RLBotShadowArena, LookAheadKeepsACarDemolishedUntilTheGameRespawnsIt) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 10;
    constexpr int LOOK_AHEAD = 3;
    constexpr size_t DEMOLISHED_CAR = 1;
    constexpr size_t OTHER_CAR = 0;

    // Runs out within the look-ahead, so the simulator respawns the car.
    constexpr float RESPAWN_SECONDS = 0.01f;

    SimulatedMatch match;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    GameState state;

    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(ONE_TICK, packet);
        flat::GamePacketT object = match.PacketObject(flat::MatchPhase::Active);

        if (packet == PACKETS - 1)
            object.players[DEMOLISHED_CAR]->demolished_timeout = RESPAWN_SECONDS;

        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(object);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        state = reader.Read(gamePacket, ONE_TICK);
        shadow.Update(gamePacket, state, ONE_TICK, packet == 0);
    }

    ASSERT_TRUE(state.players[DEMOLISHED_CAR].isDemoed);

    const RLBotShadowArena::PlannedInputs noInputs;
    GameState ahead = state;
    shadow.LookAhead(ahead, LOOK_AHEAD, noInputs);

    EXPECT_TRUE(ahead.players[DEMOLISHED_CAR].isDemoed);
    EXPECT_EQ(ahead.players[DEMOLISHED_CAR].pos.x, state.players[DEMOLISHED_CAR].pos.x);
    EXPECT_EQ(ahead.players[DEMOLISHED_CAR].pos.y, state.players[DEMOLISHED_CAR].pos.y);
    EXPECT_NE(ahead.players[OTHER_CAR].pos.x, state.players[OTHER_CAR].pos.x);
}

TEST(RLBotShadowArena, StartsARespawnedCarOverFromThePacket) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    // The simulator picks one of a few spawn points at random, so in this many respawns it also picks the packet's.
    constexpr int RESPAWNS = 60;
    constexpr size_t RESPAWNED_CAR = 1;

    // Runs out on the next tick, so the simulator respawns the car on the same packet as the game.
    constexpr float RESPAWN_SECONDS = 0.008f;
    const Vec spawn(2688.f, 4608.f, 83.f);

    SimulatedMatch match;
    PacketReader reader;
    RLBotShadowArena shadow(ENGINE, SOCCAR, TICK_SKIP);
    GameState reading;

    const auto update = [&](const flat::GamePacketT& object, bool startsOver) {
        const flatbuffers::DetachedBuffer buffer = SimulatedMatch::Pack(object);
        const flat::GamePacket& gamePacket = *flatbuffers::GetRoot<flat::GamePacket>(buffer.data());
        reading = reader.Read(gamePacket, ONE_TICK);
        GameState state = reading;
        shadow.Update(gamePacket, state, ONE_TICK, startsOver);

        return state;
    };

    const bool restarted = true;
    const bool continued = false;
    update(match.PacketObject(flat::MatchPhase::Active), restarted);
    int samePlace = 0;

    for (int respawn = 0; respawn < RESPAWNS; respawn++) {
        SCOPED_TRACE(respawn);

        match.Step(ONE_TICK, respawn);
        flat::GamePacketT demolished = match.PacketObject(flat::MatchPhase::Active);
        demolished.players[RESPAWNED_CAR]->demolished_timeout = RESPAWN_SECONDS;
        update(demolished, continued);

        match.Step(ONE_TICK, respawn);
        flat::GamePacketT respawned = match.PacketObject(flat::MatchPhase::Active);
        flat::PlayerInfoT& player = *respawned.players[RESPAWNED_CAR];
        player.physics = std::make_unique<flat::Physics>(
            flat::Vector3(spawn.x, spawn.y, spawn.z),
            player.physics->rotation(),
            player.physics->velocity(),
            player.physics->angular_velocity()
        );
        player.air_state = flat::AirState::InAir;
        player.has_jumped = true;
        player.has_dodged = true;

        const GameState state = update(respawned, continued);
        const Player& reported = state.players[RESPAWNED_CAR];
        const Player& expected = reading.players[RESPAWNED_CAR];
        const RocketSim::CarState& simulated = shadow.Predicted()[RESPAWNED_CAR];
        ASSERT_FALSE(simulated.isDemoed);
        samePlace += simulated.pos.Dist(spawn) < RLBotShadowArena::TELEPORT_DISTANCE;

        ASSERT_TRUE(reported.hasJumped);
        ASSERT_TRUE(reported.hasFlipped);
        ASSERT_EQ(reported.airTimeSinceJump, expected.airTimeSinceJump);
        ASSERT_EQ(reported.flipTime, expected.flipTime);
    }

    EXPECT_GT(samePlace, 0);
}
