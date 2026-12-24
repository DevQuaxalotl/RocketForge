#include <gtest/gtest.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include "SimulatedMatch.h"
#include "TestSupport.h"
#include "Runtime/RLBotClient.h"
#include "Runtime/RLBotCapture.h"
#include "Runtime/RLBotSelfTest.h"
#include "Runtime/RunRLBot.h"
#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include "Development/RLBotDevelopmentExtension.h"
#include "Runtime/RLBotPolicyRuntime.h"
#include <RocketForgeInference/Inference/InferUnit.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RLGymCPP/Gamestates/DropshotTileLayout.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <optional>
#include <mutex>
#include <thread>
#include <utility>

using namespace RLGC;
namespace flat = rlbot::flat;

namespace {
    bool TestGPU() { return std::getenv("ROCKETFORGE_TEST_GPU") != nullptr; }

    struct TestObs final : ObsBuilder {
        std::vector<GameState>* seenStates;

        explicit TestObs(std::vector<GameState>* seenStates) : seenStates(seenStates) {}

        FList BuildObs(const Player& player, const GameState& state) override {
            if (seenStates)
                seenStates->push_back(state);

            float total = 0;
            for (const Player& other : state.players) total += other.lastControls.throttle;
            return {static_cast<float>(player.index), player.prevAction.throttle, player.lastControls.throttle, total};
        }
    };

    /** Gives every car the same observation until it has built callsUntilThrow of them, then throws. */
    struct FixedObs final : ObsBuilder {
        float value;
        int callsUntilThrow;

        FixedObs(float value, int callsUntilThrow) : value(value), callsUntilThrow(callsUntilThrow) {}

        FList BuildObs(const Player&, const GameState&) override {
            if (callsUntilThrow-- <= 0)
                throw std::runtime_error("this observation always breaks");

            return FList(4, value);
        }
    };

    /** Observes the cars in the match without padding for missing ones, so its size depends on the team sizes. */
    struct UnpaddedObs final : ObsBuilder {
        int valuesPerCar;

        explicit UnpaddedObs(int valuesPerCar) : valuesPerCar(valuesPerCar) {}

        FList BuildObs(const Player&, const GameState& state) override { return FList(valuesPerCar * state.players.size(), 0.f); }
    };

    /** Takes delay to observe each car. */
    struct SlowObs final : ObsBuilder {
        std::chrono::milliseconds delay;

        explicit SlowObs(std::chrono::milliseconds delay) : delay(delay) {}

        FList BuildObs(const Player&, const GameState&) override {
            std::this_thread::sleep_for(delay);

            return FList(4, 0.f);
        }
    };

    struct TestActions final : ActionParser {
        /** Multiplies every throttle, to send one the game can't take. */
        float throttleScale = 1.f;

        /** Whether every action is a macro that changes the controls after two ticks. */
        bool macros = true;

        /** Steers every car for this many ticks of each episode in place of the policy, as a scripted kickoff does. */
        int scriptedTicks = 0;

        /** Each car's ticks into the episode's script. */
        std::map<uint32_t, int> scriptTicks;

        bool HasRuntimeActionOverride() const override { return scriptedTicks > 0; }

        void ResetRuntimeActionOverride() override { scriptTicks.clear(); }

        Action OverrideRuntimeAction(const Action& policyAction, const Player& player, const GameState&, int ticksElapsed) override {
            const auto [tick, started] = scriptTicks.try_emplace(player.carId, 0);
            if (!started)
                tick->second += ticksElapsed;

            if (tick->second >= scriptedTicks)
                return policyAction;

            Action scripted{};
            scripted.throttle = SCRIPTED_THROTTLE;
            return scripted;
        }

        static constexpr float SCRIPTED_THROTTLE = -0.125f;

        int GetActionAmount() override { return 3; }

        std::vector<uint8_t> GetActionMask(const Player& player, const GameState&) override {
            std::vector<uint8_t> mask(3, 0);
            mask.at(player.index % 3) = 1;
            return mask;
        }

        Action ParseAction(int action, const Player&, const GameState&) override {
            Action result{};
            result.throttle = throttleScale * (action + 1) / 3.f;
            return result;
        }

        void ParseActionMacros(
            int action,
            const Player& player,
            const GameState& state,
            int ticks,
            std::vector<ActionMacro>& out) override {
            if (!macros) {
                ActionParser::ParseActionMacros(action, player, state, ticks, out);
                return;
            }

            Action first = ParseAction(action, player, state);
            Action second = first;
            second.throttle = -first.throttle;
            out = {{first, 2}, {second, ticks - 2}};
        }

        bool IsMacroAction(int, const Player&, const GameState&) override { return macros; }
    };

    struct TestAgent final : Agent {
        mutable int modelFactoryCalls = 0;
        mutable bool lastUsedGPU = false;

        /** When set, gets the state each car is observed in. */
        std::vector<GameState>* seenStates = nullptr;

        /** When set, makes the observation builder instead of TestObs. */
        std::function<ObsBuilder*()> makeObs;

        float throttleScale = 1.f;

        /** TestActions::macros. */
        bool macros = true;

        /** TestActions::scriptedTicks. */
        int scriptedTicks = 0;

        TestAgent() {
            // Batching doesn't depend on the engine; v2 is the one every build has.
            trainingEngineVersion = 2;
            tickSkip = 4;
            actionDelay = 0;
            maxTeamSize = 3;
            sharedHead.layerSizes = {8};
            sharedHead.addOutputLayer = false;
            policy.layerSizes = {8};
        }

        ObsBuilder* MakeObsBuilder() const override { return makeObs ? makeObs() : new TestObs(seenStates); }

        ActionParser* MakeActionParser() const override {
            TestActions* actions = new TestActions;
            actions->throttleScale = throttleScale;
            actions->macros = macros;
            actions->scriptedTicks = scriptedTicks;

            return actions;
        }

        int GetObsSize() const override { return 4; }

        std::unique_ptr<RocketForge::NetworkSet> MakeInferenceNetworks(
            int obsSize,
            int numActions,
            const c10::Device& device
        ) const override {
            ++modelFactoryCalls;
            lastUsedGPU = device.is_cuda();
            return Agent::MakeInferenceNetworks(obsSize, numActions, device);
        }
    };

    struct Capture final : RLBotClientExtension, RLBotPolicyObserver {
        int calls = 0;
        std::vector<unsigned> indices;
        std::vector<int> actions;
        std::vector<float> obs;
        int inputDelay = 0;

        /** The first car's position in the latest recorded frame. */
        Vec recordedPosition;

        void RecordFrame(const RLBotFrameEvent& frame) override {
            inputDelay = frame.inputDelay;
            recordedPosition = frame.gameState.players[0].pos;
        }

        RLBotPolicyObserver* GetPolicyObserver() override { return this; }
        bool CapturePolicyDiagnostics() const override { return true; }
        void OnPolicyRuntimeReady(double) override {}

        void OnPolicyInference(int, double, const RocketForge::InferUnit&) override {}

        void OnPolicyBatchInference(
            const std::vector<unsigned>& rows,
            const std::vector<int>& result,
            double,
            const RocketForge::InferUnit& unit
        ) override {
            ++calls;
            indices = rows;
            actions = result;
            obs = unit.lastObs;
        }
    };

    struct Fixture {
        std::shared_ptr<TestAgent> agent = std::make_shared<TestAgent>();
        std::filesystem::path checkpoint = RocketForgeTests::TestTempDir("model");

        Fixture() {
            static std::once_flag init;
            std::call_once(init, [] {
                at::set_num_threads(1);
                RocketSim::Init(RocketSim::CollisionMeshesFolder(), true);
            });

            std::filesystem::create_directories(checkpoint);
            SaveModel();

            // The runner refuses a model folder without the current save-format marker.
            RocketForge::WriteSaveFormatMarker(checkpoint);
        }

        /** Writes a new model to checkpoint, with every weight of the policy set to policyWeight when given. */
        void SaveModel(std::optional<float> policyWeight = {}) {
            // Resolved as the runner resolves them, so the saved layers use the agent's activation.
            const RocketForge::NetworkSetConfig networks{
                .policy = RocketForge::ResolveModelConfig(*agent, agent->policy),
                .sharedHead = RocketForge::ResolveModelConfig(*agent, agent->sharedHead),
            };

            RocketForge::NetworkSet models(networks, {4, 3}, torch::kCPU);

            if (policyWeight) {
                const torch::NoGradGuard noGrad;
                for (torch::Tensor& parameter : models.Policy().parameters())
                    parameter.fill_(*policyWeight);
            }

            models.Save(checkpoint);
        }

        std::shared_ptr<SharedBotContext> Context(Capture*& capture) {
            std::shared_ptr<SharedBotContext> context = std::make_shared<SharedBotContext>();
            context->agent = agent;
            context->useGPU = TestGPU();
            context->modelsFolder = checkpoint;
            context->extensionFactory = [&capture](unsigned, const std::unordered_set<unsigned>&) {
                std::unique_ptr<Capture> extension = std::make_unique<Capture>();
                capture = extension.get();
                return extension;
            };

            return context;
        }
    };

    /** A model for AddRouting, with label as its id too. */
    RLBotResolvedModel RoutedModel(const std::string& label, std::shared_ptr<const Agent> agent, std::filesystem::path modelsFolder) {
        return {.id = label, .label = label, .agent = std::move(agent), .modelsFolder = std::move(modelsFolder)};
    }

    /** Turns context into a multi-mode bot; the first model is the default. */
    void AddRouting(
        SharedBotContext& context,
        const std::vector<RLBotResolvedModel>& models,
        const std::vector<RocketForge::RLBotModelRoute>& routes
    ) {
        RocketForge::RLBotModelRoutingConfig config = {.defaultModelId = models.front().id, .routes = routes};

        for (const RLBotResolvedModel& model : models) {
            config.models.push_back({.id = model.id, .label = model.label});
            context.routedModels[model.id] = model;
        }

        context.agent = models.front().agent;
        context.modelRouting = config;
    }

    int CountOf(const std::string& part, const std::string& text) {
        int count = 0;
        for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size()))
            count++;

        return count;
    }

    /** What a test packet holds beyond its tick. */
    struct PacketOptions {
        int count = 6;
        flat::MatchPhase phase = flat::MatchPhase::Inactive;

        /** The throttle every car's last input reports. */
        float inputThrottle = 0;

        /** The Dropshot floor, for a bot in that mode. */
        std::vector<flat::TileDamageLevel> tiles;
    };

    void Step(RLBotBot& bot, int tick, const PacketOptions& options) {
        const int count = options.count;
        const float steer = 0, pitch = 0, yaw = 0, roll = 0;
        const bool jump = false, boost = false, handbrake = false, useItem = false;
        flat::GamePacketT packet;
        packet.match_info = std::make_unique<flat::MatchInfoT>();
        packet.match_info->seconds_elapsed = tick / 120.f;
        packet.match_info->frame_num = tick;
        packet.match_info->match_phase = options.phase;
        packet.boost_pads.assign(34, flat::BoostPadState(true, 0.f));
        packet.tiles = options.tiles;

        std::unique_ptr<flat::BallInfoT> ball = std::make_unique<flat::BallInfoT>();
        ball->physics = std::make_unique<flat::Physics>();
        ball->shape.Set(flat::SphereShapeT{});
        packet.balls.push_back(std::move(ball));

        for (int i = 0; i < count; ++i) {
            std::unique_ptr<flat::PlayerInfoT> player = std::make_unique<flat::PlayerInfoT>();
            player->physics = std::make_unique<flat::Physics>();
            player->score_info = std::make_unique<flat::ScoreInfo>();
            player->hitbox = std::make_unique<flat::BoxShapeT>();
            player->hitbox_offset = std::make_unique<flat::Vector3>();
            player->last_input =
                std::make_unique<flat::ControllerState>(options.inputThrottle, steer, pitch, yaw, roll, jump, boost, handbrake, useItem);
            player->dodge_dir = std::make_unique<flat::Vector2>();
            player->player_id = i + 1;
            player->team = i < 3 ? 0 : 1;
            player->demolished_timeout = -1;
            packet.players.push_back(std::move(player));
        }

        flatbuffers::FlatBufferBuilder buffer;
        buffer.Finish(flat::GamePacket::Pack(buffer, &packet));
        bot.update(flatbuffers::GetRoot<flat::GamePacket>(buffer.GetBufferPointer()), nullptr);
    }

    void Step(RLBotBot& bot, int tick, int count = 6) {
        Step(bot, tick, PacketOptions{.count = count});
    }

    void Step(RLBotBot& bot, int tick, flat::MatchPhase phase) {
        Step(bot, tick, PacketOptions{.phase = phase});
    }
}

TEST(RLBotHivemind, RowsMasksAndSingletonParity) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    Capture capture;
    const unsigned warmupBatchSize = 3;
    RLBotPolicyRuntime runtime(*fixture.agent, fixture.checkpoint, TestGPU(), &capture, warmupBatchSize);

    GameState state;
    state.players.resize(6);
    for (unsigned i = 0; i < 6; ++i) {
        state.players[i].index = i;
        state.players[i].prevAction.throttle = (i + 1) / 10.f;
    }

    runtime.PrepareObservationState(state);
    const std::vector<unsigned> indices{5, 1, 3};
    const std::vector<int> batch = runtime.InferBatch(indices, state);
    ASSERT_EQ(batch, (std::vector<int>{2, 1, 0}));
    ASSERT_EQ(fixture.agent->modelFactoryCalls, 1);
    ASSERT_EQ(fixture.agent->lastUsedGPU, TestGPU());
    ASSERT_EQ(capture.indices, indices);
    ASSERT_EQ(capture.obs.size(), size_t(12));

    for (size_t row = 0; row < indices.size(); ++row) {
        ASSERT_EQ(capture.obs[row * 4], static_cast<float>(indices[row]));
        ASSERT_EQ(capture.obs[row * 4 + 1], state.players[indices[row]].prevAction.throttle);
        ASSERT_EQ(runtime.Infer(state.players[indices[row]], state), batch[row]);
    }

    ASSERT_TRUE(runtime.InferBatch({}, state).empty());
    ASSERT_EQ(capture.calls, 1);

    bool rejected = false;
    try {
        runtime.InferBatch({6}, state);
    } catch (const std::out_of_range&) {
        rejected = true;
    }

    ASSERT_TRUE(rejected);
}

TEST(RLBotHivemind, LiveBatchPreservesMacrosAndPreviousActions) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    Capture* capture = nullptr;
    RLBotBot bot({2, 0, 1}, 0, "test", fixture.Context(capture));

    Step(bot, 0);
    ASSERT_EQ(capture->calls, 1);
    ASSERT_EQ(capture->indices, (std::vector<unsigned>{0, 1, 2}));
    for (unsigned i = 0; i < 3; ++i) ASSERT_EQ(bot.getOutput(i).throttle(), (i + 1) / 3.f);

    Step(bot, 2);
    ASSERT_EQ(capture->calls, 1);
    for (unsigned i = 0; i < 3; ++i) ASSERT_EQ(bot.getOutput(i).throttle(), -static_cast<float>(i + 1) / 3.f);

    Step(bot, 4);
    ASSERT_EQ(capture->calls, 2);
    for (unsigned i = 0; i < 3; ++i) {
        ASSERT_EQ(capture->obs[i * 4 + 1], -static_cast<float>(i + 1) / 3.f);
        ASSERT_EQ(capture->obs[i * 4 + 2], -static_cast<float>(i + 1) / 3.f);
    }

    for (unsigned i = 0; i < 3; ++i) ASSERT_FLOAT_EQ(capture->obs[i * 4 + 3], -2.f);

    Step(bot, 8, 2);
    ASSERT_EQ(capture->indices, (std::vector<unsigned>{0, 1}));
    ASSERT_EQ(bot.getOutput(2).throttle(), 0.f);
}

TEST(RLBotHivemind, LiveBatchPreservesDelayedActions) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    fixture.agent->actionDelay = 3;
    Capture* capture = nullptr;
    RLBotBot bot({5, 3, 4}, 1, "test", fixture.Context(capture));

    Step(bot, 0);
    for (unsigned i = 3; i < 6; ++i) ASSERT_EQ(bot.getOutput(i).throttle(), 0.f);

    Step(bot, 2);
    ASSERT_EQ(capture->calls, 1);

    Step(bot, 3);
    for (unsigned i = 3; i < 6; ++i) ASSERT_EQ(bot.getOutput(i).throttle(), (i % 3 + 1) / 3.f);

    Step(bot, 4);
    ASSERT_EQ(capture->calls, 2);
    for (unsigned i = 0; i < 3; ++i) {
        ASSERT_EQ(capture->obs[i * 4 + 1], (i + 1) / 3.f);
        ASSERT_EQ(capture->obs[i * 4 + 2], (i + 1) / 3.f);
    }
}

TEST(RLBotHivemind, AnActionDelayAsLongAsTheTickSkipHoldsEachAction) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr int TICKS = 4;

    Fixture fixture;
    fixture.agent->macros = false;
    fixture.agent->tickSkip = TICKS;
    fixture.agent->actionDelay = TICKS;
    Capture* capture = nullptr;
    RLBotBot bot({0}, 0, "test", fixture.Context(capture));

    testing::internal::CaptureStdout();

    for (int tick = 0; tick < 3 * TICKS; tick++) {
        SCOPED_TRACE(tick);
        Step(bot, tick);
        EXPECT_EQ(bot.getOutput(0).throttle(), tick < TICKS ? 0.f : 1 / 3.f);
    }

    const std::string output = testing::internal::GetCapturedStdout();
    EXPECT_EQ(output.find("falling back"), std::string::npos) << output;
    EXPECT_EQ(capture->calls, 3);
}

TEST(RLBotHivemind, KickoffStartsFromNeutralControlsAndADecision) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    fixture.agent->tickSkip = 8;
    Capture* capture = nullptr;
    RLBotBot bot({2, 0, 1}, 0, "test", fixture.Context(capture));

    Step(bot, 0, flat::MatchPhase::Active);
    ASSERT_EQ(capture->calls, 1);
    for (unsigned i = 0; i < 3; ++i)
        ASSERT_EQ(bot.getOutput(i).throttle(), (i + 1) / 3.f);

    // A goal, its replay and the countdown: nothing is decided and the controls are released.
    int tick = 1;

    for (flat::MatchPhase phase : {flat::MatchPhase::GoalScored, flat::MatchPhase::Replay, flat::MatchPhase::Countdown}) {
        Step(bot, tick++, phase);
        ASSERT_EQ(capture->calls, 1);
        for (unsigned i = 0; i < 3; ++i)
            ASSERT_EQ(bot.getOutput(i).throttle(), 0.f);
    }

    // A pause during the countdown doesn't end the wait.
    Step(bot, tick++, flat::MatchPhase::Paused);
    ASSERT_EQ(capture->calls, 1);

    // The kickoff's first packet decides, though the last decision is less than a tick skip old, and sees no earlier action.
    ASSERT_LT(tick, fixture.agent->tickSkip);
    Step(bot, tick, flat::MatchPhase::Kickoff);
    ASSERT_EQ(capture->calls, 2);

    for (unsigned i = 0; i < 3; ++i) {
        ASSERT_EQ(capture->obs[i * 4 + 1], 0.f);
        ASSERT_EQ(capture->obs[i * 4 + 2], 0.f);
        ASSERT_EQ(bot.getOutput(i).throttle(), (i + 1) / 3.f);
    }

    // Play goes on from there on the usual clock.
    Step(bot, tick + fixture.agent->tickSkip - 1, flat::MatchPhase::Kickoff);
    ASSERT_EQ(capture->calls, 2);
    Step(bot, tick + fixture.agent->tickSkip, flat::MatchPhase::Active);
    ASSERT_EQ(capture->calls, 3);
}

TEST(RLBotHivemind, AScriptedKickoffDrivesTheCarUntilItEnds) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    fixture.agent->scriptedTicks = 5;
    Capture* capture = nullptr;
    const unsigned car = 1, team = 0;
    RLBotBot bot({car}, team, "test", fixture.Context(capture));

    // The policy decides every 4 ticks, on a macro that holds its action for 2 ticks and then its reverse.
    const float decided = 2 / 3.f, scripted = TestActions::SCRIPTED_THROTTLE;
    const std::vector<float> expected = {scripted, scripted, scripted, scripted, scripted, decided, -decided, -decided, decided};

    // Every kickoff runs the script from its start again.
    int tick = 0;

    for (int kickoff = 0; kickoff < 2; kickoff++) {
        SCOPED_TRACE(testing::Message() << "kickoff " << kickoff);
        Step(bot, tick++, flat::MatchPhase::Countdown);
        const int callsBefore = capture->calls;

        for (size_t i = 0; i < expected.size(); i++) {
            SCOPED_TRACE(testing::Message() << "tick " << i);
            Step(bot, tick++, flat::MatchPhase::Kickoff);
            EXPECT_FLOAT_EQ(bot.getOutput(car).throttle(), expected[i]);

            // The policy keeps deciding under the script, and sees the script's controls as its previous action.
            if (i == 4) {
                EXPECT_EQ(capture->calls, callsBefore + 2);
                EXPECT_FLOAT_EQ(capture->obs[1], scripted);
                EXPECT_FLOAT_EQ(capture->obs[2], scripted);
            }
        }

        EXPECT_EQ(capture->calls, callsBefore + 3);
        EXPECT_FLOAT_EQ(capture->obs[1], -decided);
    }
}

TEST(RLBotHivemind, AScriptedKickoffCoversDelayedDecisions) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    const int noGameDelay = 1;
    Fixture fixture;
    fixture.agent->actionDelay = 3;
    fixture.agent->scriptedTicks = 5;
    Capture* capture = nullptr;
    std::shared_ptr<SharedBotContext> context = fixture.Context(capture);
    context->inputDelay = noGameDelay;
    const unsigned car = 1, team = 0;
    RLBotBot bot({car}, team, "test", context);

    int tick = 0;
    Step(bot, tick++, flat::MatchPhase::Countdown);

    // The decisions on ticks 0 and 4 apply on 3 and 7. The first is hidden by the script until the script ends.
    const float decided = 2 / 3.f, scripted = TestActions::SCRIPTED_THROTTLE;
    const std::vector<float> expected = {scripted, scripted, scripted, scripted, scripted, decided, decided, decided, decided};
    const size_t secondDecision = 4;

    for (size_t i = 0; i < expected.size(); i++) {
        SCOPED_TRACE(testing::Message() << "tick " << i);
        Step(bot, tick++, flat::MatchPhase::Kickoff);
        EXPECT_FLOAT_EQ(bot.getOutput(car).throttle(), expected[i]);

        // The first decision has applied by now, but the car did what the script said.
        if (i == secondDecision)
            EXPECT_FLOAT_EQ(capture->obs[1], scripted);
    }

    EXPECT_FLOAT_EQ(capture->obs[1], decided);
}

TEST(RLBotHivemind, BallPredictionUsesTheGamesDropshotFloor) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);

    constexpr int DAMAGED_TILE = 12, BROKEN_TILE = 100;

    std::vector<GameState> seenStates;
    Fixture fixture;
    fixture.agent->gameMode = RocketSim::GameMode::DROPSHOT;
    fixture.agent->trainingEngineVersion = (int)RocketSim::EngineId::V3;
    fixture.agent->useBallPrediction = true;
    fixture.agent->seenStates = &seenStates;
    Capture* unused = nullptr;
    const unsigned car = 0, team = 0;
    RLBotBot bot({car}, team, "test", fixture.Context(unused));

    // The arena a bot's state names is the one its ball predictions run on.
    const auto predictionFloor = [&] { return GameState(seenStates.back().lastArena).dropshotTiles; };

    std::vector<flat::TileDamageLevel> tiles(DropshotTileLayout::TILE_AMOUNT, flat::TileDamageLevel::Start);
    tiles[DAMAGED_TILE] = flat::TileDamageLevel::Damaged;
    Step(bot, 0, PacketOptions{.tiles = tiles});
    ASSERT_FALSE(seenStates.empty());
    EXPECT_EQ(predictionFloor(), seenStates.back().dropshotTiles);
    EXPECT_EQ(predictionFloor()[DAMAGED_TILE], DropshotTileState::STATE_DAMAGED);

    // The floor keeps changing on the same arena.
    tiles[BROKEN_TILE] = flat::TileDamageLevel::Broken;
    Step(bot, fixture.agent->tickSkip, PacketOptions{.tiles = tiles});
    EXPECT_EQ(predictionFloor(), seenStates.back().dropshotTiles);
    EXPECT_EQ(predictionFloor()[BROKEN_TILE], DropshotTileState::STATE_BROKEN);
}

TEST(RLBotHivemind, ABreakInTheFramesStartsOver) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    Capture* capture = nullptr;
    RLBotBot bot({2, 0, 1}, 0, "test", fixture.Context(capture));

    Step(bot, 1000);
    Step(bot, 1002);
    ASSERT_EQ(capture->calls, 1);

    // The same packet twice moves no clock.
    Step(bot, 1002);
    ASSERT_EQ(capture->calls, 1);

    // Frames that went back, then a jump too long to be continuous play: each decides at once with no earlier action.
    const int wentBack = 40;
    const int jumpedAhead = wentBack + 1 + RLBotPacketClock::MAX_GAP_TICKS + 1;

    for (int tick : {wentBack, jumpedAhead}) {
        const int callsBefore = capture->calls;
        Step(bot, tick);
        ASSERT_EQ(capture->calls, callsBefore + 1);

        for (unsigned i = 0; i < 3; ++i) {
            ASSERT_EQ(capture->obs[i * 4 + 1], 0.f);
            ASSERT_EQ(capture->obs[i * 4 + 2], 0.f);
        }

        Step(bot, tick + 1);
        ASSERT_EQ(capture->calls, callsBefore + 1);
    }
}

TEST(RLBotHivemind, ABreakDropsTheQueuedAction) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    const int actionDelay = 3;
    const int noGameDelay = 1;
    Fixture fixture;
    fixture.agent->actionDelay = actionDelay;
    Capture* capture = nullptr;
    std::shared_ptr<SharedBotContext> context = fixture.Context(capture);
    context->inputDelay = noGameDelay;
    RLBotBot bot({2, 0, 1}, 0, "test", context);

    for (int tick = 0; tick <= actionDelay; tick++)
        Step(bot, tick);

    for (unsigned i = 0; i < 3; ++i)
        ASSERT_EQ(bot.getOutput(i).throttle(), (i + 1) / 3.f);

    // The frames go back: controls return to neutral, and the decision made there waits out its own action delay.
    const int wentBack = 1;
    const int callsBefore = capture->calls;
    Step(bot, wentBack);
    ASSERT_EQ(capture->calls, callsBefore + 1);

    for (unsigned i = 0; i < 3; ++i)
        ASSERT_EQ(bot.getOutput(i).throttle(), 0.f);

    Step(bot, wentBack + actionDelay);

    for (unsigned i = 0; i < 3; ++i)
        ASSERT_EQ(bot.getOutput(i).throttle(), (i + 1) / 3.f);
}

TEST(RLBotHivemind, QueuedActionsGoOutEarlyByTheGameDelay) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    // Training applies the action 3 ticks after its state. The game takes inputDelay - 1 of those ticks itself.
    const int actionDelay = 3;

    for (int inputDelay = 1; inputDelay <= 5; inputDelay++) {
        Fixture fixture;
        fixture.agent->actionDelay = actionDelay;
        Capture* capture = nullptr;
        std::shared_ptr<SharedBotContext> context = fixture.Context(capture);
        context->inputDelay = inputDelay;
        RLBotBot bot({5, 3, 4}, 1, "test", context);

        const int sendTick = std::max(0, actionDelay - (inputDelay - 1));

        for (int tick = 0; tick <= sendTick; tick++) {
            Step(bot, tick);
            ASSERT_EQ(capture->inputDelay, inputDelay);

            const bool sent = tick == sendTick;
            for (unsigned i = 3; i < 6; ++i)
                ASSERT_EQ(bot.getOutput(i).throttle(), sent ? (i % 3 + 1) / 3.f : 0.f) << "tick " << tick;
        }
    }
}

TEST(RLBotHivemind, MeasuresTheGameDelayFromItsOwnControls) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    Capture* capture = nullptr;
    RLBotBot bot({2, 0, 1}, 0, "test", fixture.Context(capture));

    // The game applies controls gameDelay ticks after the packet they answer, and reports them in that packet.
    const int gameDelay = 3;
    const unsigned measuredCar = 0;
    const int tickAmount = 40;
    std::vector<float> sentThrottle;

    for (int tick = 0; tick < tickAmount; tick++) {
        const float applied = tick >= gameDelay ? sentThrottle[tick - gameDelay] : 0.f;
        Step(bot, tick, PacketOptions{.inputThrottle = applied});
        sentThrottle.push_back(bot.getOutput(measuredCar).throttle());
    }

    ASSERT_EQ(capture->inputDelay, gameDelay);
}

namespace {
    struct ScopedEnv {
        std::string name;
        std::optional<std::string> previous;

        static void Set(const std::string& name, const char* value) {
#ifdef _WIN32
            _putenv_s(name.c_str(), value ? value : "");
#else
            if (value)
                setenv(name.c_str(), value, 1);
            else
                unsetenv(name.c_str());
#endif
        }

        ScopedEnv(std::string key, const std::string& value) : name(std::move(key)) {
            if (const char* old = std::getenv(name.c_str())) previous = old;
            Set(name, value.c_str());
        }

        ~ScopedEnv() { Set(name, previous ? previous->c_str() : nullptr); }
    };

    std::vector<std::string> Split(const std::string& value, char delimiter) {
        std::vector<std::string> parts;
        std::istringstream stream(value);
        std::string part;
        while (std::getline(stream, part, delimiter)) parts.push_back(part);
        return parts;
    }
}

TEST(RLBotHivemind, BatchedControlsMatchSeparateCars) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;

    for (int delay : {0, 3}) {
        fixture.agent->actionDelay = delay;
        Capture* capture = nullptr;
        RLBotBot batch({3, 4, 5}, 1, "batch", fixture.Context(capture));
        std::vector<std::unique_ptr<RLBotBot>> singles;
        for (unsigned i : {3, 4, 5})
            singles.push_back(std::make_unique<RLBotBot>(std::unordered_set<unsigned>{i}, 1, "single", fixture.Context(capture)));

        for (int tick = 0; tick <= 16; ++tick) {
            Step(batch, tick);
            for (unsigned row = 0; row < singles.size(); ++row) {
                Step(*singles[row], tick);
                ASSERT_EQ(batch.getOutput(row + 3).throttle(), singles[row]->getOutput(row + 3).throttle())
                    << "delay=" << delay << ", tick=" << tick << ", row=" << row;
            }
        }
    }
}

TEST(RLBotHivemind, DiagnosticsStayWithTheirCar) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    const std::filesystem::path traces = RocketForgeTests::TestTempDir("trace");
    ScopedEnv enabled("ROCKETFORGE_RLBOT_TRACE", "1");
    ScopedEnv output("ROCKETFORGE_RLBOT_TRACE_PATH", (traces / "trace.csv").string());
    ScopedEnv diagnostics("ROCKETFORGE_RLBOT_TRACE_POLICY_DIAGNOSTICS", "1");
    ScopedEnv snapshots("ROCKETFORGE_RLBOT_TRACE_STATE_SNAPSHOTS", "0");

    {
        Capture* ignored = nullptr;
        std::shared_ptr<SharedBotContext> context = fixture.Context(ignored);
        context->extensionFactory = CreateRLBotDevelopmentExtension;
        RLBotBot bot({5, 3, 4}, 1, "trace", context);
        Step(bot, 0);
        Step(bot, 4);
    }

    std::ifstream trace(traces / "trace_team1_idx3_idx4_idx5.csv");
    ASSERT_TRUE(trace.good());
    std::string line;
    ASSERT_TRUE(static_cast<bool>(std::getline(trace, line)));

    const std::vector<std::string> headers = Split(line, ',');
    const auto column = [&headers](const std::string& name) {
        const auto found = std::find(headers.begin(), headers.end(), name);
        EXPECT_NE(found, headers.end());
        return static_cast<size_t>(found - headers.begin());
    };

    const size_t indexColumn = column("bot_index"), obsColumn = column("obs_values"), maskColumn = column("mask_bits");
    const size_t probabilitiesColumn = column("action_probs"), actionColumn = column("selected_action_id");
    int rows = 0;

    while (std::getline(trace, line)) {
        const std::vector<std::string> fields = Split(line, ',');
        ASSERT_GT(fields.size(), probabilitiesColumn);

        const unsigned index = std::stoul(fields[indexColumn]);
        ASSERT_EQ(index, 3 + rows % 3);

        const std::vector<std::string> observation = Split(fields[obsColumn], ';');
        ASSERT_EQ(observation.size(), 4);
        ASSERT_EQ(std::stof(observation[0]), static_cast<float>(index));

        const std::vector<std::string> probabilities = Split(fields[probabilitiesColumn], ';');
        ASSERT_EQ(probabilities.size(), 3);
        ASSERT_FLOAT_EQ(std::stof(probabilities[index % 3]), 1.f);

        std::string mask(3, '0');
        mask[index % 3] = '1';
        ASSERT_EQ(fields[maskColumn], mask);
        ASSERT_EQ(std::stoi(fields[actionColumn]), index % 3);
        ++rows;
    }

    ASSERT_EQ(rows, 6);
}

TEST(RLBotHivemind, SingleCarObserversRemainCompatible) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;

    struct SingleObserver final : RLBotPolicyObserver {
        int calls = 0;
        bool CapturePolicyDiagnostics() const override { return false; }
        void OnPolicyRuntimeReady(double) override {}

        void OnPolicyInference(int, double, const RocketForge::InferUnit&) override { ++calls; }
    } observer;

    RLBotPolicyRuntime runtime(*fixture.agent, fixture.checkpoint, TestGPU(), &observer);
    GameState state;
    state.players.resize(1);
    state.players[0].index = 0;
    runtime.PrepareObservationState(state);
    ASSERT_EQ(runtime.InferBatch({0}, state), (std::vector<int>{0}));
    ASSERT_EQ(observer.calls, 1);

    const unsigned emptyWarmupBatch = 0;
    EXPECT_THROW(RLBotPolicyRuntime(*fixture.agent, fixture.checkpoint, TestGPU(), nullptr, emptyWarmupBatch), std::invalid_argument);
}

TEST(RLBotHivemind, DecidesOnTheTickItsControlsLand) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(SimulatedMatch::ENGINE);

    // The runner holds its outputs back for the added ticks, and the match below applies them the game's delay after that.
    // Together they miss the agent's action delay of 0 by LOOK_AHEAD ticks, in which the macros change the controls.
    constexpr int GAME_DELAY = 2;
    constexpr int ADDED_INPUT_DELAY = 2;
    constexpr int LOOK_AHEAD = GAME_DELAY + ADDED_INPUT_DELAY - 1;
    constexpr int TICKS = 200;
    constexpr float POSITION_ERROR = 0.01f;
    constexpr float VELOCITY_ERROR = 0.1f;
    const std::vector<unsigned> cars = {0, 1};

    std::vector<GameState> seenStates;
    Fixture fixture;
    fixture.agent->trainingEngineVersion = (int)SimulatedMatch::ENGINE;
    fixture.agent->seenStates = &seenStates;

    Capture* capture = nullptr;
    std::shared_ptr<SharedBotContext> context = fixture.Context(capture);
    context->shadowArena = true;
    context->lookAhead = true;
    context->inputDelay = GAME_DELAY;
    context->addedInputDelay = {ADDED_INPUT_DELAY, ADDED_INPUT_DELAY};

    RLBotBot bot({cars.begin(), cars.end()}, 0, "test", context);
    bot.initialize(nullptr, nullptr, nullptr);

    SimulatedMatch match;
    std::vector<std::vector<RocketSim::CarControls>> outputs(cars.size());
    std::vector<std::vector<RocketSim::CarState>> truths(cars.size());
    std::vector<std::pair<int, GameState>> decisions;

    for (int tick = 0; tick < TICKS; tick++) {
        for (unsigned car : cars) {
            RocketSim::CarControls& controls = match.arena->GetCars()[car]->controls;
            controls = tick >= GAME_DELAY ? outputs[car][tick - GAME_DELAY] : RocketSim::CarControls();
        }

        match.arena->Step();
        match.frame = tick;

        for (unsigned car : cars)
            truths[car].push_back(match.arena->GetCars()[car]->GetState());

        seenStates.clear();
        const flatbuffers::DetachedBuffer buffer = match.Packet(flat::MatchPhase::Active);
        bot.update(flatbuffers::GetRoot<flat::GamePacket>(buffer.data()), nullptr);

        if (!seenStates.empty())
            decisions.emplace_back(tick, seenStates.back());

        for (unsigned car : cars) {
            RocketSim::CarControls output;
            output.throttle = bot.getOutput(car).throttle();
            outputs[car].push_back(output);
        }

        // A recorded frame stays on the packet's tick, whatever the policy saw.
        ASSERT_EQ(capture->recordedPosition.Dist(truths[0][tick].pos), 0.f);
    }

    EXPECT_EQ(capture->inputDelay, GAME_DELAY + ADDED_INPUT_DELAY);
    int compared = 0;

    for (const auto& [tick, seen] : decisions) {
        // The first packet has nothing to look ahead from, and the last decisions land after the match.
        if (tick == 0 || tick + LOOK_AHEAD >= TICKS)
            continue;

        for (unsigned car : cars) {
            SCOPED_TRACE(::testing::Message() << "tick " << tick << ", car " << car);
            const RocketSim::CarState& truth = truths[car][tick + LOOK_AHEAD];

            ASSERT_LT(seen.players[car].pos.Dist(truth.pos), POSITION_ERROR);
            ASSERT_LT(seen.players[car].vel.Dist(truth.vel), VELOCITY_ERROR);
            compared++;
        }
    }

    EXPECT_GT(compared, 0);
}

TEST(RLBotCapture, ShadowArenaLookAheadAndAddedDelayAreRecordedAndReplayExactly) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    // Longer than the agent's action delay of 0 covers, so every decision after the first looks ahead.
    constexpr int INPUT_DELAY = 3;
    constexpr int ADDED_INPUT_DELAY = 2;
    constexpr int PACKETS = 17;
    constexpr int FEWER_CARS_PACKET = 8;
    constexpr int FEWER_CARS = 2;
    constexpr int ALL_CARS = 6;

    Fixture fixture;
    const std::filesystem::path output = RocketForgeTests::TestTempDir("capture-shadow");
    Capture* observer = nullptr;
    std::shared_ptr<SharedBotContext> context = fixture.Context(observer);
    context->captureDirectory = output;
    context->shadowArena = true;
    context->lookAhead = true;
    context->inputDelay = INPUT_DELAY;
    context->addedInputDelay = {ADDED_INPUT_DELAY, ADDED_INPUT_DELAY};

    // The packet with fewer cars makes the shadow arena build a new arena, and the next one another.
    {
        RLBotBot bot({0, 1, 2}, 0, "capture", context);
        bot.initialize(nullptr, nullptr, nullptr);
        for (int tick = 0; tick < PACKETS; ++tick)
            Step(bot, tick, tick == FEWER_CARS_PACKET ? FEWER_CARS : ALL_CARS);
    }

    std::filesystem::path path;
    for (const std::filesystem::directory_entry& entry : std::filesystem::recursive_directory_iterator(output))
        if (entry.path().extension() == ".rfcapture")
            path = entry.path();
    ASSERT_FALSE(path.empty());

    const bool allowIncomplete = false;
    std::vector<nlohmann::json> original, replay;
    const nlohmann::json header = ReadRLBotCapture(path, allowIncomplete, [&](const nlohmann::json& row) {
        if (row.at("kind") == "callback")
            original.push_back(row);
    });
    EXPECT_EQ(header.at("shadow_arena"), true);
    EXPECT_EQ(header.at("look_ahead"), true);
    EXPECT_EQ(header.at("added_input_delay"), ADDED_INPUT_DELAY);
    EXPECT_EQ(header.at("added_input_delay_longest"), ADDED_INPUT_DELAY);

    context->captureDirectory.clear();
    context->captureSink = [&](const nlohmann::json& row) {
        if (row.at("kind") == "callback")
            replay.push_back(row);
    };

    const bool separateCars = false;
    ReplayRLBotCapture(path, context, separateCars, allowIncomplete);
    ASSERT_EQ(original.size(), replay.size());

    for (size_t i = 0; i < original.size(); ++i) {
        EXPECT_EQ(original[i].at("policy"), replay[i].at("policy"));
        EXPECT_EQ(original[i].at("controls"), replay[i].at("controls"));
        EXPECT_EQ(original[i].at("schedule"), replay[i].at("schedule"));
    }
}

TEST(RLBotCapture, RoundTripPreservesPolicyControlsAndTiming) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    const std::filesystem::path output = RocketForgeTests::TestTempDir("capture");
    Capture* observer = nullptr;
    std::shared_ptr<SharedBotContext> context = fixture.Context(observer);
    context->captureDirectory = output;

    {
        RLBotBot bot({0, 1, 2}, 0, "capture", context);
        bot.initialize(nullptr, nullptr, nullptr);
        for (int tick = 0; tick < 17; ++tick) Step(bot, tick, tick == 8 ? 2 : 6);

        // Early-return callbacks must still record controls.
        bot.update(nullptr, nullptr);
        ASSERT_EQ(observer->calls, 5);
    }

    std::filesystem::path path;
    for (const std::filesystem::directory_entry& entry : std::filesystem::recursive_directory_iterator(output))
        if (entry.path().extension() == ".rfcapture") path = entry.path();
    ASSERT_FALSE(path.empty());

    std::vector<nlohmann::json> original, replay;
    nlohmann::json header = ReadRLBotCapture(path, false, [&](const auto& row) {
        if (row.at("kind") == "callback") original.push_back(row);
    });
    ASSERT_TRUE(header.at("complete"));
    ASSERT_EQ(header.at("callbacks"), 18);

    // Every callback but the last, which had no packet, comes back from the packet reader.
    const int callbacksWithPackets = 17;
    const bool allowIncomplete = false;
    int packets = 0;
    ReadRLBotCapturePackets(path, allowIncomplete, [&](const rlbot::flat::GamePacket&, const rlbot::flat::MatchConfiguration*) {
        ++packets;
    });
    ASSERT_EQ(packets, callbacksWithPackets);

    context->captureDirectory.clear();
    context->captureSink = [&](const auto& row) {
        if (row.at("kind") == "callback") replay.push_back(row);
    };
    ReplayRLBotCapture(path, context, false, false);
    ASSERT_EQ(original.size(), replay.size());
    for (size_t i = 0; i < original.size(); ++i) {
        EXPECT_EQ(original[i].at("policy"), replay[i].at("policy"));
        EXPECT_EQ(original[i].at("controls"), replay[i].at("controls"));
        EXPECT_EQ(original[i].at("schedule"), replay[i].at("schedule"));
    }

    // Single-car replay can change observations (teammates' previous controls),
    // but this synthetic policy's decisions must still match.
    replay.clear();
    ReplayRLBotCapture(path, context, true, false);
    ASSERT_EQ(replay.size(), original.size() * 3);
    for (size_t i = 0; i < original.size(); ++i)
        for (size_t car = 0; car < 3; ++car)
            EXPECT_EQ(original[i].at("controls")[car], replay[i * 3 + car].at("controls")[0]);

    // Incomplete files are usable only as explicitly requested verified prefixes.
    std::ifstream input(path, std::ios::binary);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) lines.push_back(line);

    const std::filesystem::path partial = output / "partial.rfcapture";
    {
        std::ofstream file(partial, std::ios::binary);
        for (size_t i = 0; i + 1 < lines.size(); ++i) file << lines[i] << '\n';
        file << "{incomplete";
    }

    EXPECT_THROW(ReadRLBotCapture(partial, false), std::runtime_error);
    EXPECT_FALSE(ReadRLBotCapture(partial, true).at("complete"));
    replay.clear();
    ReplayRLBotCapture(partial, context, false, true);
    EXPECT_EQ(replay.size(), original.size());

    const std::filesystem::path corrupt = output / "corrupt.rfcapture";
    {
        std::ofstream file(corrupt, std::ios::binary);
        nlohmann::json envelope = nlohmann::json::parse(lines[0]);
        envelope["crc32"] = 0;
        file << envelope.dump() << '\n';
    }

    EXPECT_THROW(ReadRLBotCapture(corrupt, true), std::runtime_error);

    // New captures in the same output directory must never overwrite old files.
    context->captureSink = {};
    context->captureDirectory = output;
    {
        RLBotBot bot({0}, 0, "another", context);
        bot.initialize(nullptr, nullptr, nullptr);
        Step(bot, 0);
    }

    EXPECT_EQ(ReadRLBotCapture(path, false).at("callbacks"), 18);

    std::ofstream changed(fixture.checkpoint / "POLICY.lt", std::ios::app | std::ios::binary);
    changed << 'x';
    changed.close();
    EXPECT_THROW(ReplayRLBotCapture(path, context, false, false), std::runtime_error);
}

TEST(RLBotSelfTest, CheckPlaysEveryTeamSize) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr int MATCH_TICKS = 120;

    Fixture fixture;
    Capture* unused = nullptr;

    for (bool teamBatching : {true, false}) {
        std::shared_ptr<SharedBotContext> context = fixture.Context(unused);
        context->teamBatching = teamBatching;

        testing::internal::CaptureStdout();
        RunRLBotSelfTest(*context, RLBotSelfTestMode::CHECK, MATCH_TICKS);
        const std::string output = testing::internal::GetCapturedStdout();

        // One decision per tick skip from the whole team, or from each of its cars.
        const int decisionsPerBot = MATCH_TICKS / fixture.agent->tickSkip;

        for (int teamSize = 1; teamSize <= fixture.agent->maxTeamSize; teamSize++) {
            const std::string match = std::to_string(teamSize) + "v" + std::to_string(teamSize);
            const int decisions = decisionsPerBot * (teamBatching ? 1 : teamSize);

            // Each car always picks the action of its index, and the orange cars come after the blue ones.
            const int actions = std::min(2 * teamSize, 3);
            const std::string expected = match + " played 1 s of game time as blue and orange, " + std::to_string(decisions) +
                " decisions using " + std::to_string(actions) + " of 3 actions";

            EXPECT_NE(output.find(expected), std::string::npos) << expected << "\n" << output;
        }

        EXPECT_NE(output.find("check passed"), std::string::npos);
    }
}

TEST(RLBotSelfTest, CheckSkipsTeamSizesTheModelCannotRead) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr int MATCH_TICKS = 40;

    // The model reads four values, so with two per car it plays only 1v1, and with three per car nothing.
    constexpr int PLAYS_ONE_SIZE = 2;
    constexpr int PLAYS_NONE = 3;

    Fixture fixture;
    fixture.agent->maxTeamSize = 2;
    fixture.agent->makeObs = [] { return new UnpaddedObs(PLAYS_ONE_SIZE); };
    Capture* unused = nullptr;

    testing::internal::CaptureStdout();
    RunRLBotSelfTest(*fixture.Context(unused), RLBotSelfTestMode::CHECK, MATCH_TICKS);
    const std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("1v1 played"), std::string::npos) << output;
    EXPECT_NE(output.find("warning: 2v2 wasn't tested, because its observation has 8 values and the model reads 4"), std::string::npos)
        << output;
    EXPECT_NE(output.find("check passed"), std::string::npos) << output;

    fixture.agent->makeObs = [] { return new UnpaddedObs(PLAYS_NONE); };

    try {
        RunRLBotSelfTest(*fixture.Context(unused), RLBotSelfTestMode::CHECK, MATCH_TICKS);
        ADD_FAILURE() << "a bot that can't play any match passed";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("the bot can't play any match"), std::string::npos) << error.what();
    }
}

TEST(RLBotSelfTest, CheckPlaysTheAgentsGameMode) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);

    constexpr int MATCH_TICKS = 40;

    std::vector<GameState> seenStates;
    Fixture fixture;
    fixture.agent->gameMode = RocketSim::GameMode::DROPSHOT;
    fixture.agent->trainingEngineVersion = (int)RocketSim::EngineId::V3;
    fixture.agent->maxTeamSize = 1;
    fixture.agent->seenStates = &seenStates;
    Capture* unused = nullptr;

    RunRLBotSelfTest(*fixture.Context(unused), RLBotSelfTestMode::CHECK, MATCH_TICKS);

    ASSERT_FALSE(seenStates.empty());
    EXPECT_EQ(seenStates.back().gameMode, RocketSim::GameMode::DROPSHOT);
}

TEST(RLBotSelfTest, CheckPlaysEveryRoutedMatchWithItsOwnModel) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr int MATCH_TICKS = 80;

    Fixture fixture;
    Capture* unused = nullptr;
    std::vector<GameState> teamStates;

    const std::shared_ptr<TestAgent> solo = std::make_shared<TestAgent>();
    solo->maxTeamSize = 1;

    const std::shared_ptr<TestAgent> team = std::make_shared<TestAgent>();
    team->maxTeamSize = 3;
    team->tickSkip = 8;
    team->seenStates = &teamStates;

    const std::shared_ptr<SharedBotContext> context = fixture.Context(unused);
    const std::vector<RocketForge::RLBotModelRoute> routes = {
        {.ownTeamSize = 1, .modelId = "team"},
        {.gameMode = RocketSim::GameMode::SOCCAR, .ownTeamSize = 1, .otherTeamSize = 1, .modelId = "solo"},
        {.gameMode = RocketSim::GameMode::HOOPS, .ownTeamSize = 2, .otherTeamSize = 2, .modelId = "team"},
    };
    AddRouting(*context, {RoutedModel("solo", solo, fixture.checkpoint), RoutedModel("team", team, fixture.checkpoint)}, routes);

    testing::internal::CaptureStdout();
    RunRLBotSelfTest(*context, RLBotSelfTestMode::CHECK, MATCH_TICKS);
    const std::string output = testing::internal::GetCapturedStdout();

    // The team model decides half as often, so the counts show which model played.
    const char* expected[] = {
        "check: Soccar 1v1 with 'solo' played 0 s of game time as blue and orange, 20 decisions",
        "check: Soccar 1v2 with 'team' played 0 s of game time as blue and orange, 10 decisions",
        "check: Soccar 1v3 with 'team' played 0 s of game time as blue and orange, 10 decisions",
        "check: Hoops 2v2 with 'team' played 0 s of game time as blue and orange, 10 decisions",
        "check: warning: Soccar 2v2 goes to 'solo', which was built for teams of up to 1",
        "check: warning: Soccar 3v3 goes to 'solo', which was built for teams of up to 1",
        "check: warning: Hoops 3v3 goes to 'solo', which was built for teams of up to 1",
        "check passed",
    };

    for (const char* line : expected)
        EXPECT_NE(output.find(line), std::string::npos) << line << "\n" << output;

    // Nothing else is played, such as the route for any game mode in Hoops.
    EXPECT_EQ(CountOf(" played ", output), 4) << output;
    EXPECT_EQ(CountOf("check: warning:", output), 3) << output;

    // The match configuration names the teams, so a bot starts with the right model instead of changing to it.
    EXPECT_EQ(output.find("switched to"), std::string::npos) << output;

    // The model trained in Soccar, so only its route can have put it in Hoops.
    const bool playedHoops =
        std::ranges::any_of(teamStates, [](const GameState& state) { return state.gameMode == RocketSim::GameMode::HOOPS; });
    EXPECT_TRUE(playedHoops);
}

TEST(RLBotSelfTest, CheckWarnsAboutAModelNoMatchGoesTo) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr int MATCH_TICKS = 40;

    Fixture fixture;
    fixture.agent->maxTeamSize = 1;
    Capture* unused = nullptr;

    // A game mode outranks team sizes, so in Soccar the second route takes the first one's match.
    const std::vector<RocketForge::RLBotModelRoute> routes = {
        {.ownTeamSize = 1, .otherTeamSize = 1, .modelId = "hidden"},
        {.gameMode = RocketSim::GameMode::SOCCAR, .modelId = "main"},
    };
    const std::shared_ptr<SharedBotContext> context = fixture.Context(unused);
    AddRouting(
        *context,
        {RoutedModel("main", fixture.agent, fixture.checkpoint), RoutedModel("hidden", fixture.agent, fixture.checkpoint)},
        routes
    );

    testing::internal::CaptureStdout();
    RunRLBotSelfTest(*context, RLBotSelfTestMode::CHECK, MATCH_TICKS);
    const std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("warning: 'hidden' wasn't tested, because no match here goes to it"), std::string::npos) << output;
    EXPECT_EQ(output.find("'main' wasn't tested"), std::string::npos) << output;
}

TEST(RLBotSelfTest, CheckRejectsARouteItsModelIsTooSmallFor) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    Fixture fixture;
    fixture.agent->maxTeamSize = 2;
    Capture* unused = nullptr;

    const std::shared_ptr<SharedBotContext> context = fixture.Context(unused);
    AddRouting(
        *context,
        {RoutedModel("duo", fixture.agent, fixture.checkpoint)},
        {{.gameMode = RocketSim::GameMode::SOCCAR, .ownTeamSize = 1, .otherTeamSize = 3, .modelId = "duo"}}
    );

    try {
        RunRLBotSelfTest(*context, RLBotSelfTestMode::CHECK);
        ADD_FAILURE() << "a 1v3 route to a 2v2 model passed";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "the route Soccar 1v3 names 'duo', which was built for teams of up to 2");
    }
}

TEST(RLBotSelfTest, CheckRejectsUnusableOutputs) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr int MATCH_TICKS = 40;
    constexpr int NEVER = std::numeric_limits<int>::max();

    Capture* unused = nullptr;

    const auto errorOf = [&](Fixture& fixture) -> std::string {
        try {
            RunRLBotSelfTest(*fixture.Context(unused), RLBotSelfTestMode::CHECK, MATCH_TICKS);
        } catch (const std::exception& error) {
            return error.what();
        }

        return "";
    };

    Fixture badObs;
    badObs.agent->makeObs = [] { return new FixedObs(std::numeric_limits<float>::quiet_NaN(), NEVER); };
    EXPECT_EQ(errorOf(badObs), "in 1v1 as blue, value 0 of the observation isn't a finite number");

    // The policy still picks legal actions from this model, so nothing else shows that it's broken.
    Fixture badModel;
    badModel.SaveModel(std::numeric_limits<float>::quiet_NaN());
    EXPECT_NE(errorOf(badModel).find("in 1v1 as blue, the network's output isn't a finite number"), std::string::npos) << errorOf(badModel);

    Fixture badControls;
    badControls.agent->throttleScale = 6;
    EXPECT_NE(errorOf(badControls).find("car 0 got a control of 2.0"), std::string::npos) << errorOf(badControls);

    Fixture noTeam;
    noTeam.agent->maxTeamSize = 0;
    EXPECT_NE(errorOf(noTeam).find("there is no match to play"), std::string::npos) << errorOf(noTeam);
}

TEST(RLBotSelfTest, CheckReportsWhatTheBotThrewDuringPlay) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    // Past the runner's warm-up, whose errors are ordinary exceptions.
    constexpr int CALLS_UNTIL_THROW = 5;
    constexpr int MATCH_TICKS = 120;

    Fixture fixture;
    fixture.agent->makeObs = [] { return new FixedObs(0.f, CALLS_UNTIL_THROW); };
    Capture* unused = nullptr;

    EXPECT_EXIT(
        RunRLBotSelfTest(*fixture.Context(unused), RLBotSelfTestMode::CHECK, MATCH_TICKS),
        testing::ExitedWithCode(EXIT_FAILURE),
        "the bot failed during play: this observation always breaks"
    );
}

TEST(RLBotHivemind, AMatchReportsWhatTheBotThrew) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    // Past the runner's warm-up, whose errors are ordinary exceptions.
    constexpr int CALLS_UNTIL_THROW = 5;
    constexpr int MATCH_TICKS = 120;

    Fixture fixture;
    fixture.agent->makeObs = [] { return new FixedObs(0.f, CALLS_UNTIL_THROW); };
    Capture* unused = nullptr;
    const auto playMatch = [&] {
        RLBotBot bot({0}, 0, "throws", fixture.Context(unused));
        bot.initialize(nullptr, nullptr, nullptr);
        for (int tick = 0; tick < MATCH_TICKS; tick++)
            Step(bot, tick);
    };

    EXPECT_EXIT(playMatch(), testing::ExitedWithCode(EXIT_FAILURE), "the bot failed during play: this observation always breaks");
}

TEST(RLBotSelfTest, BenchTimesEveryTeamSizeAtTheGamesSpeed) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr int MATCH_TICKS = 60;

    Fixture fixture;
    Capture* unused = nullptr;
    const std::shared_ptr<SharedBotContext> context = fixture.Context(unused);

    testing::internal::CaptureStdout();
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    RunRLBotSelfTest(*context, RLBotSelfTestMode::BENCH, MATCH_TICKS);
    const std::chrono::duration<float> elapsed = std::chrono::steady_clock::now() - start;
    const std::string output = testing::internal::GetCapturedStdout();

    // The first packet of each match doesn't wait.
    EXPECT_GE(elapsed.count(), fixture.agent->maxTeamSize * (MATCH_TICKS - 1) * CommonValues::TICK_TIME);

    const std::string decisions = " of " + std::to_string(MATCH_TICKS / fixture.agent->tickSkip) + "\n";

    for (const char* match : {"\n1v1 ", "\n2v2 ", "\n3v3 "}) {
        const size_t row = output.find(match);
        ASSERT_NE(row, std::string::npos) << output;
        EXPECT_EQ(output.find(decisions, row), output.find('\n', row + 1) + 1 - decisions.size()) << output;
    }
}

TEST(RLBotSelfTest, BenchJudgesDecisionsByWhenTheirActionIsDue) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    struct Case {
        int actionDelay;
        int addedInputDelay;
        const char* due;
    };

    // The simulated match has an input delay of 1, which takes nothing from the action delay.
    const Case cases[] = {
        {0, 0, "due 8.33 ms (1 tick(s))"},
        {1, 0, "due 8.33 ms (1 tick(s))"},
        {4, 0, "due 33.33 ms (4 tick(s))"},
        {4, 2, "due 16.67 ms (2 tick(s))"},
        {4, 6, "due 8.33 ms (1 tick(s))"},
    };

    constexpr int MATCH_TICKS = 8;

    Fixture fixture;
    fixture.agent->maxTeamSize = 1;
    Capture* unused = nullptr;

    const auto bench = [&](const SharedBotContext& context) {
        testing::internal::CaptureStdout();
        RunRLBotSelfTest(context, RLBotSelfTestMode::BENCH, MATCH_TICKS);

        return testing::internal::GetCapturedStdout();
    };

    for (const Case& expected : cases) {
        fixture.agent->actionDelay = expected.actionDelay;
        const std::shared_ptr<SharedBotContext> context = fixture.Context(unused);
        context->addedInputDelay = {expected.addedInputDelay, expected.addedInputDelay};

        const std::string output = bench(*context);
        EXPECT_NE(output.find(expected.due), std::string::npos) << expected.due << "\n" << output;
    }

    // Separate cars decide side by side in a match but one after another here, so nothing is said about being in time.
    const std::shared_ptr<SharedBotContext> separateCars = fixture.Context(unused);
    separateCars->teamBatching = false;
    const std::string output = bench(*separateCars);
    EXPECT_NE(output.find("every car's time added up"), std::string::npos) << output;
    EXPECT_EQ(output.find(" due "), std::string::npos) << output;
}

TEST(RLBotSelfTest, BenchJudgesEachRoutedModelByItsOwnActionDelay) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr int MATCH_TICKS = 8;

    // Longer than a tick, and far shorter than the delayed model's 24.
    constexpr std::chrono::milliseconds OBS_TIME(15);

    Fixture fixture;
    Capture* unused = nullptr;

    const std::shared_ptr<TestAgent> prompt = std::make_shared<TestAgent>();
    prompt->maxTeamSize = 1;
    prompt->makeObs = [] { return new SlowObs(OBS_TIME); };

    const std::shared_ptr<TestAgent> delayed = std::make_shared<TestAgent>();
    delayed->maxTeamSize = 2;
    delayed->tickSkip = 24;
    delayed->actionDelay = 24;
    delayed->makeObs = prompt->makeObs;

    const std::shared_ptr<SharedBotContext> context = fixture.Context(unused);
    AddRouting(
        *context,
        {RoutedModel("prompt", prompt, fixture.checkpoint), RoutedModel("delayed", delayed, fixture.checkpoint)},
        {{.ownTeamSize = 2, .otherTeamSize = 2, .modelId = "delayed"}}
    );

    testing::internal::CaptureStdout();
    RunRLBotSelfTest(*context, RLBotSelfTestMode::BENCH, MATCH_TICKS);
    const std::string output = testing::internal::GetCapturedStdout();

    const char* expected[] = {
        "\nSoccar 1v1 with 'prompt' ",
        "\nSoccar 2v2 with 'delayed' ",
        "An action with 'prompt' is due 8.33 ms (1 tick(s))",
        "An action with 'delayed' is due 200.00 ms (24 tick(s))",
        "longer than that in Soccar 1v1 with 'prompt', so",
    };

    for (const char* line : expected)
        EXPECT_NE(output.find(line), std::string::npos) << line << "\n" << output;
}

TEST(RLBotSelfTest, CliChecksAModelWithoutRLBot) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    Fixture fixture;
    AgentRegistry::RegisterOrReplace("self-test-agent", [] {
        std::unique_ptr<TestAgent> agent = std::make_unique<TestAgent>();
        agent->agentName = "self-test-agent";
        agent->maxTeamSize = 1;

        return agent;
    });

    const auto run = [&](const std::vector<std::string>& options, const std::string& modelOption, const std::filesystem::path& model) {
        std::vector<std::string> args = {"RLBot", "self-test-agent", "--device", "cpu", modelOption, model.string()};
        args.insert(args.end(), options.begin(), options.end());

        std::vector<char*> argv;
        for (std::string& arg : args)
            argv.push_back(arg.data());

        return RunRLBot((int)argv.size(), argv.data(), RLBotLaunchMode::ROCKET_FORGE_DEVELOPMENT, {});
    };

    // The model's folder says nothing about the timing it trained with, so the user has to hear which one it plays with.
    testing::internal::CaptureStdout();
    EXPECT_EQ(run({"--check"}, "--model-dir", fixture.checkpoint), EXIT_SUCCESS);
    const std::string checkOutput = testing::internal::GetCapturedStdout();
    EXPECT_NE(checkOutput.find("has no saved agent setup"), std::string::npos) << checkOutput;

    EXPECT_EQ(run({"--check", "--bench"}, "--model-dir", fixture.checkpoint), EXIT_FAILURE);

    const std::filesystem::path routingFile = fixture.checkpoint / "model_routing.json";
    RocketForge::RLBotModelRoutingConfig routing = {
        .defaultModelId = "solo",
        .models = {{.id = "solo", .modelDir = fixture.checkpoint.string()}},
    };
    RocketForge::SaveRLBotModelRouting(routing, routingFile);
    EXPECT_EQ(run({"--check"}, "--model-routing", routingFile), EXIT_SUCCESS);

    // The agent plays teams of one.
    routing.routes = {{.ownTeamSize = 2, .otherTeamSize = 2, .modelId = "solo"}};
    RocketForge::SaveRLBotModelRouting(routing, routingFile);
    EXPECT_EQ(run({"--check"}, "--model-routing", routingFile), EXIT_FAILURE);

    // The recording doesn't exist, which is an error of its own, so the reason has to be the right one.
    testing::internal::CaptureStderr();
    EXPECT_EQ(run({"--check", "--replay", "match.rfcapture", "--capture-dir", "unused"}, "--model-dir", fixture.checkpoint), EXIT_FAILURE);
    EXPECT_NE(testing::internal::GetCapturedStderr().find("can't be used with --replay"), std::string::npos);
}

TEST(RLBotCapture, CliReplaysTheSameUnevenDelays) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();

    constexpr RLBotTickRange ADDED_INPUT_DELAY = {1, 6};
    constexpr int GOAL_TICK = 40;
    constexpr int KICKOFF_TICK = 45;
    constexpr int TICKS = 90;

    Fixture fixture;
    fixture.agent->agentName = "capture-uneven-agent";
    AgentRegistry::RegisterOrReplace("capture-uneven-agent", [] {
        std::unique_ptr<TestAgent> agent = std::make_unique<TestAgent>();
        agent->agentName = "capture-uneven-agent";
        return agent;
    });

    const std::filesystem::path output = RocketForgeTests::TestTempDir("cli-uneven");
    Capture* observer = nullptr;
    std::shared_ptr<SharedBotContext> context = fixture.Context(observer);
    context->captureDirectory = output / "original";
    context->addedInputDelay = ADDED_INPUT_DELAY;

    // Through a goal, since play after it must draw the same delays in the replay as well.
    {
        RLBotBot bot({0, 1, 2}, 0, "capture", context);
        bot.initialize(nullptr, nullptr, nullptr);

        for (int tick = 0; tick < TICKS; tick++) {
            const bool betweenEpisodes = tick >= GOAL_TICK && tick < KICKOFF_TICK;
            Step(bot, tick, betweenEpisodes ? flat::MatchPhase::GoalScored : flat::MatchPhase::Active);
        }
    }

    const auto findCapture = [](const std::filesystem::path& root) {
        for (const std::filesystem::directory_entry& entry : std::filesystem::recursive_directory_iterator(root)) {
            if (entry.path().extension() == ".rfcapture")
                return entry.path();
        }

        return std::filesystem::path{};
    };

    const std::filesystem::path original = findCapture(output / "original");
    ASSERT_FALSE(original.empty());

    std::vector<std::string> args = {
        "RLBot",
        "--replay",
        original.string(),
        "--model-dir",
        fixture.checkpoint.string(),
        "--capture-dir",
        (output / "replayed").string(),
        "--device",
        "cpu",
    };

    const auto run = [&] {
        std::vector<char*> argv;
        for (std::string& arg : args)
            argv.push_back(arg.data());

        return RunRLBot((int)argv.size(), argv.data(), RLBotLaunchMode::ROCKET_FORGE_DEVELOPMENT, {});
    };

    ASSERT_EQ(run(), EXIT_SUCCESS);

    const auto readControls = [](const std::filesystem::path& path) {
        const bool allowIncomplete = false;
        std::vector<nlohmann::json> controls;

        ReadRLBotCapture(path, allowIncomplete, [&](const nlohmann::json& row) {
            if (row.at("kind") == "callback")
                controls.push_back(row.at("controls"));
        });

        return controls;
    };

    EXPECT_EQ(readControls(findCapture(output / "replayed")), readControls(original));

    // No fixed delay describes a range.
    args.insert(args.end(), {"--input-delay", "3"});
    EXPECT_EQ(run(), EXIT_FAILURE);
}

TEST(RLBotCapture, CliRestoresSetupAndReplaysDelayedControlsOnCPU) {
    ROCKETFORGE_REQUIRE_COLLISION_MESHES();
    Fixture fixture;
    fixture.agent->agentName = "capture-cli-agent";
    fixture.agent->actionDelay = 3;
    AgentRegistry::RegisterOrReplace("capture-cli-agent", [] {
        std::unique_ptr<TestAgent> agent = std::make_unique<TestAgent>();
        agent->agentName = "capture-cli-agent";
        return agent;
    });

    const std::filesystem::path output = RocketForgeTests::TestTempDir("cli-capture");
    Capture* observer = nullptr;
    std::shared_ptr<SharedBotContext> context = fixture.Context(observer);
    context->captureDirectory = output / "original";
    {
        RLBotBot bot({0, 1, 2}, 0, "capture", context);
        bot.initialize(nullptr, nullptr, nullptr);
        for (int tick = 0; tick <= 16; ++tick) Step(bot, tick);
    }

    const auto findCapture = [](const std::filesystem::path& root) {
        for (const std::filesystem::directory_entry& entry : std::filesystem::recursive_directory_iterator(root))
            if (entry.path().extension() == ".rfcapture") return entry.path();
        return std::filesystem::path{};
    };

    const std::filesystem::path original = findCapture(output / "original");
    ASSERT_FALSE(original.empty());

    std::vector<std::string> args{"RLBot", "--replay", original.string(),
        "--model-dir", fixture.checkpoint.string(), "--capture-dir", (output / "replayed").string(),
        "--device", "cpu"};
    std::vector<char*> argv;
    for (std::string& arg : args) argv.push_back(arg.data());
    ASSERT_EQ(RunRLBot(static_cast<int>(argv.size()), argv.data(), RLBotLaunchMode::ROCKET_FORGE_DEVELOPMENT, {}), 0);

    const std::filesystem::path replayed = findCapture(output / "replayed");
    std::vector<nlohmann::json> expected, actual;
    nlohmann::json header = ReadRLBotCapture(original, false, [&](const auto& row) {
        if (row.at("kind") == "callback") expected.push_back(row);
    });
    nlohmann::json replayHeader = ReadRLBotCapture(replayed, false, [&](const auto& row) {
        if (row.at("kind") == "callback") actual.push_back(row);
    });
    EXPECT_EQ(replayHeader.at("setup"), header.at("setup"));
    EXPECT_EQ(replayHeader.at("device"), "cpu");
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].at("controls"), actual[i].at("controls"));
        EXPECT_EQ(expected[i].at("schedule"), actual[i].at("schedule"));
        EXPECT_EQ(expected[i].at("policy"), actual[i].at("policy"));
    }

    // A portable package's neighboring default setup must not silently replace the recorded setup.
    // An explicit --agent-setup remains a checked override.
    const std::filesystem::path portableRoot = output / "portable";
    std::filesystem::create_directories(portableRoot);
    std::unique_ptr<Agent> defaults = AgentRegistry::Create("capture-cli-agent");
    std::ofstream(portableRoot / "agent_setup.json")
        << RocketForge::AgentSetupSnapshotToJson(RocketForge::CaptureAgentSetupSnapshot(*defaults));

    args[0] = (portableRoot / "RLBotCore.exe").string();
    args[6] = (output / "portable-replay").string();
    argv.clear();
    for (std::string& arg : args) argv.push_back(arg.data());
    ASSERT_EQ(RunRLBot(static_cast<int>(argv.size()), argv.data(), RLBotLaunchMode::PORTABLE, {}), 0);
    EXPECT_EQ(ReadRLBotCapture(findCapture(output / "portable-replay"), false).at("setup"), header.at("setup"));

    if (const char* artifact = std::getenv("ROCKETFORGE_CAPTURE_TEST_DIR")) {
        ASSERT_FALSE(std::filesystem::exists(artifact));
        std::filesystem::copy(output, artifact, std::filesystem::copy_options::recursive);
    }
}
