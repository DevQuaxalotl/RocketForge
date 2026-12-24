#pragma once

#include "Runtime/RLBotPacketConversion.h"

#include <RocketSim/Arena.h>
#include <RocketSim/Engine.h>
#include <rlbot/Bot.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

/** A 1v1 played in the simulator and reported as RLBot packets; a tracker that matched the simulator exactly would score zero. */
class SimulatedMatch {
public:
    static constexpr RocketSim::EngineId ENGINE = RocketSim::EngineId::V3;

    /** Packets between the starts of car 0's jump-and-flip moves; 0 keeps both cars on the ground. */
    int jumpEvery = 0;

    std::unique_ptr<RocketSim::Arena> arena;
    uint32_t frame = 0;

    SimulatedMatch() {
        RocketSim::ArenaConfig config = {};
        config.engine = ENGINE;
        arena.reset(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR, config));

        // Apart and off the ball's line, so the cars drive freely for the whole test.
        const float laneY[] = {-2000.f, 2000.f};

        for (float y : laneY) {
            RocketSim::Car* car = arena->AddCar(y < 0 ? RocketSim::Team::BLUE : RocketSim::Team::ORANGE);
            RocketSim::CarState state = car->GetState();
            state.pos = RocketSim::Vec(-2000.f, y, RocketSim::RLConst::CAR_SPAWN_REST_Z);
            car->SetState(state);
        }
    }

    /** Steps gapTicks with each car holding the controls chosen for this packet. */
    void Step(int gapTicks, int packet) {
        const std::vector<RocketSim::Car*>& cars = arena->GetCars();

        // Steering changes every packet, so a tracker that held old inputs would fall behind.
        cars[0]->controls.throttle = 1.f;
        cars[0]->controls.boost = true;
        cars[0]->controls.steer = std::sin(packet * 0.2f);
        cars[1]->controls.throttle = 1.f;
        cars[1]->controls.steer = -std::cos(packet * 0.3f);

        if (jumpEvery > 0) {
            // A held jump, a pause in the air, then a forward flip.
            // Moves start half a period in, so a tracker starts from a car on the ground.
            constexpr int JUMP_END = 6;
            constexpr int FLIP_START = 10;
            constexpr int FLIP_END = 12;
            const int moveTick = (packet + jumpEvery / 2) % jumpEvery;
            const bool flipping = moveTick >= FLIP_START && moveTick < FLIP_END;

            cars[0]->controls.jump = moveTick < JUMP_END || flipping;
            cars[0]->controls.pitch = flipping ? -1.f : 0.f;
        }

        arena->Step(gapTicks);
        frame += gapTicks;
    }

    /** The current state as the game reports it, for a test to change before packing. */
    rlbot::flat::GamePacketT PacketObject(rlbot::flat::MatchPhase phase) const { return ToRLBotPacket(*arena, frame, phase); }

    static flatbuffers::DetachedBuffer Pack(const rlbot::flat::GamePacketT& packet) { return PackRLBotPacket(packet); }

    flatbuffers::DetachedBuffer Packet(rlbot::flat::MatchPhase phase) const { return Pack(PacketObject(phase)); }

    /** The simulator's pad nearest to location. */
    RocketSim::BoostPad& PadAt(const RocketSim::Vec& location) const {
        const std::vector<RocketSim::BoostPad*>& pads = arena->GetBoostPads();

        return **std::min_element(pads.begin(), pads.end(), [&](const RocketSim::BoostPad* a, const RocketSim::BoostPad* b) {
            return a->config.pos.DistSq2D(location) < b->config.pos.DistSq2D(location);
        });
    }
};
