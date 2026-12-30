#include "RLBotTrackingScore.h"

#include "Runtime/RLBotCapture.h"
#include "Runtime/RLBotShadowArena.h"

#include <RLGymCPP/CommonValues.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketSim/CarConfig.h>
#include <RocketSim/Engine.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>

using namespace RLGC;

namespace {
    RLBotTrackingSample BodySample(uint32_t frame, int car, bool controlled, int ticks, const PhysState& tracked, const PhysState& packet) {
        RLBotTrackingSample sample = {};
        sample.frame = frame;
        sample.car = car;
        sample.controlled = controlled;
        sample.ticks = ticks;
        sample.posError = tracked.pos.Dist(packet.pos);
        sample.velError = tracked.vel.Dist(packet.vel);
        sample.angVelError = tracked.angVel.Dist(packet.angVel);
        sample.rotErrorDegrees = RLBotRotationDegrees(tracked.rotMat, packet.rotMat);

        return sample;
    }

    // A tracked car's body error, and where its flags disagree with the runner's reading of the packet.
    RLBotTrackingSample CarSample(
        uint32_t frame,
        int car,
        bool controlled,
        int ticks,
        const RocketSim::CarState& tracked,
        const Player& packet
    ) {
        RLBotTrackingSample sample = BodySample(frame, car, controlled, ticks, tracked, packet);
        sample.onGround = packet.isOnGround;
        sample.groundDiffers = tracked.isOnGround != packet.isOnGround;
        sample.jumpedDiffers = tracked.hasJumped != packet.hasJumped;
        sample.doubleJumpedDiffers = tracked.hasDoubleJumped != packet.hasDoubleJumped;
        sample.flippedDiffers = tracked.hasFlipped != packet.hasFlipped;

        return sample;
    }

    struct ErrorStats {
        double mean = 0;
        double median = 0;
        double p99 = 0;
    };

    ErrorStats Stats(std::vector<float> values) {
        ErrorStats stats = {};

        if (values.empty())
            return stats;

        std::sort(values.begin(), values.end());

        double sum = 0;
        for (float value : values)
            sum += value;

        stats.mean = sum / values.size();
        stats.median = values[values.size() / 2];
        stats.p99 = values[std::min(values.size() - 1, values.size() * 99 / 100)];

        return stats;
    }

    struct SampleGroup {
        const char* name;
        std::function<bool(const RLBotTrackingSample&)> includes;
    };

    void PrintRow(const char* tracker, const SampleGroup& group, const std::vector<RLBotTrackingSample>& samples, bool flags) {
        std::vector<const RLBotTrackingSample*> rows;

        for (const RLBotTrackingSample& sample : samples) {
            if (group.includes(sample))
                rows.push_back(&sample);
        }

        auto statsOf = [&](float RLBotTrackingSample::* field) {
            std::vector<float> values;
            values.reserve(rows.size());

            for (const RLBotTrackingSample* row : rows)
                values.push_back(row->*field);

            return Stats(std::move(values));
        };

        auto percentDiffering = [&](bool RLBotTrackingSample::* field) {
            size_t differing = 0;

            for (const RLBotTrackingSample* row : rows)
                differing += row->*field ? 1 : 0;

            return rows.empty() ? 0.0 : 100.0 * differing / rows.size();
        };

        const ErrorStats pos = statsOf(&RLBotTrackingSample::posError);
        const ErrorStats vel = statsOf(&RLBotTrackingSample::velError);
        const ErrorStats angVel = statsOf(&RLBotTrackingSample::angVelError);
        const ErrorStats rot = statsOf(&RLBotTrackingSample::rotErrorDegrees);

        std::printf(
            "%-9s %-28s %8zu | %8.3f %8.3f %9.2f | %8.2f %9.2f | %7.4f %8.4f | %7.3f %8.3f",
            tracker,
            group.name,
            rows.size(),
            pos.mean,
            pos.median,
            pos.p99,
            vel.mean,
            vel.p99,
            angVel.mean,
            angVel.p99,
            rot.mean,
            rot.p99
        );

        if (flags && !rows.empty()) {
            std::printf(
                " | %6.2f %6.2f %6.2f %6.2f",
                percentDiffering(&RLBotTrackingSample::groundDiffers),
                percentDiffering(&RLBotTrackingSample::jumpedDiffers),
                percentDiffering(&RLBotTrackingSample::doubleJumpedDiffers),
                percentDiffering(&RLBotTrackingSample::flippedDiffers)
            );
        }

        std::printf("\n");
    }

    void WriteRows(std::ofstream& file, const char* tracker, const std::vector<RLBotTrackingSample>& samples) {
        for (const RLBotTrackingSample& s : samples) {
            file << tracker << ',' << s.frame << ',' << s.car << ',' << s.controlled << ',' << s.ticks << ',' << s.onGround << ','
                 << s.posError << ',' << s.velError << ',' << s.angVelError << ',' << s.rotErrorDegrees << ',' << s.groundDiffers << ','
                 << s.jumpedDiffers << ',' << s.doubleJumpedDiffers << ',' << s.flippedDiffers << '\n';
        }
    }
}

RLBotTrackingScorer::RLBotTrackingScorer(
    RocketSim::EngineId engine,
    RocketSim::GameMode gameMode,
    int tickSkip,
    std::vector<unsigned> controlledCars
) :
        _engine(engine),
        _gameMode(gameMode),
        _controlledCars(std::move(controlledCars)),
        _shadowArena(engine, gameMode, tickSkip) {
}

void RLBotTrackingScorer::Add(const rlbot::flat::GamePacket& packet) {
    if (!packet.match_info() || !packet.balls() || packet.balls()->size() == 0 || !packet.players())
        return;

    // Between episodes the game moves cars and ball by itself, so nothing there is scored or carried over.
    const bool wasWaiting = _waitingForKickoff;
    _waitingForKickoff = RLBotWaitsForKickoff(packet.match_info()->match_phase(), wasWaiting);

    if (_waitingForKickoff) {
        _clock.Restart();
        return;
    }

    if (wasWaiting)
        _ballTracking.StartKickoff(packet.match_info()->seconds_elapsed());

    const RLBotPacketStep step = _clock.Advance(packet.match_info()->frame_num());

    if (!step.restarted && step.ticks == 0)
        return;

    // The runner starts its timers over at a break, so the reading of the packet does too.
    if (step.restarted) {
        _playerTiming.clear();
        _ballTracking.previousCars.clear();
    }

    const float deltaTime = step.ticks * CommonValues::TICK_TIME;
    const std::vector<int> packetTileOrder = {};
    const GameState state = ToGameState(&packet, deltaTime, _playerTiming, _ballTracking, packetTileOrder, _extension, _gameMode);

    const bool scored = SameCars(state) && !step.restarted;

    if (!SameCars(state))
        Rebuild(packet, state);
    else if (!step.restarted)
        Score(packet, state, step.ticks);

    Seed(packet, state);

    // The shadow arena rewrites the players it's given, so it gets its own copy of the reading.
    GameState shadowState = state;
    _shadowArena.Update(packet, shadowState, step.ticks, step.restarted);

    if (scored && !_shadowArena.Predicted().empty())
        ScoreShadow(packet, state, step.ticks);

    _previous = state;
}

bool RLBotTrackingScorer::SameCars(const GameState& state) const {
    if (!_arena || _arena->GetCars().size() != state.players.size())
        return false;

    for (size_t i = 0; i < state.players.size(); i++) {
        if (_arena->GetCars()[i]->team != state.players[i].team)
            return false;
    }

    return true;
}

void RLBotTrackingScorer::Rebuild(const rlbot::flat::GamePacket& packet, const GameState& state) {
    RocketSim::ArenaConfig config = {};
    config.engine = _engine;

    // Training skips ball rotation for speed; it doesn't move a sphere, but the ball's orientation is scored too.
    config.noBallRot = false;
    _arena.reset(RocketSim::Arena::Create(_gameMode, config));

    for (size_t i = 0; i < state.players.size(); i++)
        _arena->AddCar(state.players[i].team, RLBotNearestCarConfig(packet.players()->Get(i)->hitbox()));
}

void RLBotTrackingScorer::Score(const rlbot::flat::GamePacket& packet, const GameState& state, int ticks) {
    const std::vector<RocketSim::Car*>& cars = _arena->GetCars();
    const uint32_t frame = packet.match_info()->frame_num();

    // A packet reports the input the game applied on its own tick, and it held that input through any ticks the packet skipped.
    for (size_t i = 0; i < cars.size(); i++)
        cars[i]->controls = static_cast<RocketSim::CarControls>(ToAction(packet.players()->Get(i)->last_input()));

    _arena->Step(ticks);

    for (size_t i = 0; i < cars.size(); i++) {
        const Player& now = state.players[i];
        const Player& before = _previous.players[i];

        // A demolished car has no body to follow, and the one that respawns starts somewhere new.
        if (now.isDemoed || before.isDemoed)
            continue;

        const bool controlled = Controlled(i);
        _simulated.push_back(CarSample(frame, (int)i, controlled, ticks, cars[i]->GetState(), now));

        RLBotTrackingSample held = BodySample(frame, (int)i, controlled, ticks, before, now);
        held.onGround = now.isOnGround;
        _held.push_back(held);
    }

    const bool notControlled = false;
    _simulated.push_back(BodySample(frame, RLBotTrackingSample::BALL, notControlled, ticks, _arena->ball->GetState(), state.ball));
    _held.push_back(BodySample(frame, RLBotTrackingSample::BALL, notControlled, ticks, _previous.ball, state.ball));
}

void RLBotTrackingScorer::ScoreShadow(const rlbot::flat::GamePacket& packet, const GameState& state, int ticks) {
    const std::vector<RocketSim::CarState>& predicted = _shadowArena.Predicted();
    const uint32_t frame = packet.match_info()->frame_num();

    for (size_t i = 0; i < predicted.size(); i++) {
        if (state.players[i].isDemoed || _previous.players[i].isDemoed)
            continue;

        _shadow.push_back(CarSample(frame, (int)i, Controlled(i), ticks, predicted[i], state.players[i]));
    }
}

bool RLBotTrackingScorer::Controlled(size_t car) const {
    return std::find(_controlledCars.begin(), _controlledCars.end(), (unsigned)car) != _controlledCars.end();
}

void RLBotTrackingScorer::Seed(const rlbot::flat::GamePacket& packet, const GameState& state) {
    const std::vector<RocketSim::Car*>& cars = _arena->GetCars();

    for (size_t i = 0; i < cars.size(); i++)
        cars[i]->SetState(RLBotSeedCarState(state.players[i], cars[i]->GetState(), *packet.players()->Get(i)));

    _arena->ball->SetState(state.ball);
}

void PrintRLBotTrackingReport(const RLBotTrackingScorer& scorer) {
    using Sample = RLBotTrackingSample;

    const SampleGroup carGroups[] = {
        {"all cars", [](const Sample& s) { return s.car != Sample::BALL; }},
        {"bot's cars, 1-tick packets", [](const Sample& s) { return s.car != Sample::BALL && s.controlled && s.ticks == 1; }},
        {"bot's cars, longer gaps", [](const Sample& s) { return s.car != Sample::BALL && s.controlled && s.ticks > 1; }},
        {"other cars, 1-tick packets", [](const Sample& s) { return s.car != Sample::BALL && !s.controlled && s.ticks == 1; }},
        {"other cars, longer gaps", [](const Sample& s) { return s.car != Sample::BALL && !s.controlled && s.ticks > 1; }},
    };
    const SampleGroup ballGroup = {"ball", [](const Sample& s) { return s.car == Sample::BALL; }};

    std::printf(
        "%-9s %-28s %8s | %-28s | %-18s | %-16s | %-16s | %s\n",
        "tracker",
        "group",
        "samples",
        "position uu mean/median/p99",
        "velocity uu/s mean/p99",
        "ang vel mean/p99",
        "rotation deg",
        "flags differ %: ground/jumped/double/flipped"
    );

    const bool withFlags = true;
    const bool withoutFlags = false;

    for (const SampleGroup& group : carGroups) {
        PrintRow("simulated", group, scorer.Simulated(), withFlags);
        PrintRow("shadow", group, scorer.Shadow(), withFlags);
        PrintRow("held", group, scorer.Held(), withoutFlags);
    }

    PrintRow("simulated", ballGroup, scorer.Simulated(), withoutFlags);
    PrintRow("held", ballGroup, scorer.Held(), withoutFlags);
}

void WriteRLBotTrackingCsv(const std::filesystem::path& path, const RLBotTrackingScorer& scorer) {
    std::ofstream file(path);

    if (!file)
        throw std::runtime_error("can't write " + path.string());

    file << "tracker,frame,car,controlled,ticks,on_ground,position,velocity,angular_velocity,rotation_degrees,"
            "ground_differs,jumped_differs,double_jumped_differs,flipped_differs\n";
    WriteRows(file, "simulated", scorer.Simulated());
    WriteRows(file, "shadow", scorer.Shadow());
    WriteRows(file, "held", scorer.Held());

    if (!file)
        throw std::runtime_error("failed writing " + path.string());
}

int RunRLBotTrackingScore(int argc, char* argv[]) {
    const char* usage = "Usage: RLBot --score-tracking RECORDING [--engine 2|3] [--csv FILE] [--allow-incomplete]\n";

    if (argc < 3) {
        std::fprintf(stderr, "%s", usage);
        return EXIT_FAILURE;
    }

    const std::filesystem::path recording = argv[2];
    std::filesystem::path csvPath;
    int engineVersion = 0;
    bool allowIncomplete = false;

    for (int i = 3; i < argc; i++) {
        const std::string arg = argv[i];

        if (arg == "--engine" && i + 1 < argc) {
            const std::string value = argv[++i];
            const std::from_chars_result parsed = std::from_chars(value.data(), value.data() + value.size(), engineVersion);

            if (parsed.ec != std::errc() || parsed.ptr != value.data() + value.size()) {
                std::fprintf(stderr, "--engine must be an engine version, such as 3\n");
                return EXIT_FAILURE;
            }
        } else if (arg == "--csv" && i + 1 < argc) {
            csvPath = argv[++i];
        } else if (arg == "--allow-incomplete") {
            allowIncomplete = true;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument %s\n%s", arg.c_str(), usage);
            return EXIT_FAILURE;
        }
    }

    try {
        const nlohmann::json header = ReadRLBotCapture(recording, allowIncomplete);
        const std::optional<RocketForge::AgentSetupSnapshot> setup = RocketForge::AgentSetupSnapshotFromJson(header.at("setup"));

        if (!setup)
            throw std::runtime_error("the recording's agent setup can't be read");

        // The first required engine is the one the agent trained on.
        const RocketSim::EngineId engine =
            engineVersion ? RocketSim::EngineFromVersion(engineVersion) : RocketForge::RequiredEngines(*setup).front();
        const std::vector<unsigned> controlledCars = header.at("indices").get<std::vector<unsigned>>();

        const bool silent = true;
        RocketSim::RequireEngine(engine);
        RocketSim::Init(RocketSim::CollisionMeshesFolder(), silent);

        std::unique_ptr<RLBotTrackingScorer> scorer;

        auto scorePacket = [&](const rlbot::flat::GamePacket& packet, const rlbot::flat::MatchConfiguration* match) {
            if (!scorer) {
                const RocketSim::GameMode soccar = RocketSim::GameMode::SOCCAR;
                const RocketSim::GameMode gameMode = match ? ToRocketSimGameMode(match->game_mode(), soccar) : soccar;
                scorer = std::make_unique<RLBotTrackingScorer>(engine, gameMode, setup->tickSkip, controlledCars);
            }

            scorer->Add(packet);
        };

        ReadRLBotCapturePackets(recording, allowIncomplete, scorePacket);

        if (!scorer)
            throw std::runtime_error("the recording has no game packets to score");

        std::printf(
            "Tracking scored on %s, %s\n\n",
            RocketSim::GetEngineInfo(engine).displayName.c_str(),
            header.at("complete").get<bool>() ? "complete recording" : "verified prefix of an incomplete recording"
        );
        PrintRLBotTrackingReport(*scorer);

        if (!csvPath.empty())
            WriteRLBotTrackingCsv(csvPath, *scorer);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Tracking score failed: %s\n", error.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
