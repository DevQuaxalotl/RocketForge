#include "RunRLBot.h"

#include "RLBotClient.h"
#include "RLBotDevice.h"
#include "RLBotSelfTest.h"
#include "RLBotCapture.h"

#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>

#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RLGymCPP/Framework.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <fstream>
#include <optional>
#include <utility>

#ifndef RLBOT_USE_GPU
#define RLBOT_USE_GPU 1
#endif

#ifndef RLBOT_DEFAULT_AGENT
#define RLBOT_DEFAULT_AGENT "example-agent"
#endif

using namespace std;

namespace
{
    filesystem::path ResolveExecutableDirectory(const char* executablePath) {
        std::error_code error;
        if (!executablePath || executablePath[0] == '\0')
            return filesystem::current_path(error);

        filesystem::path path = executablePath;
        if (path.is_relative())
            path = filesystem::absolute(path, error);
        if (error)
            return filesystem::current_path();
        return path.parent_path();
    }

    filesystem::path ResolveCheckpointDirectory(const filesystem::path& basePath) {
        if (basePath.empty() || !filesystem::exists(basePath))
            return {};

        if (filesystem::exists(basePath / RocketForge::POLICY_FILE_NAME))
            return basePath;

        int64_t highestStep = -1;
        filesystem::path highestPath = {};
        for (const auto& entry : filesystem::directory_iterator(basePath)) {
            if (!entry.is_directory())
                continue;

            const string name = entry.path().filename().string();
            if (name.empty() || !all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c) != 0; }))
                continue;

            int64_t step = 0;
            const std::from_chars_result parsed = std::from_chars(name.data(), name.data() + name.size(), step);
            if (parsed.ec != std::errc() || parsed.ptr != name.data() + name.size())
                continue;

            if (step > highestStep && filesystem::exists(entry.path() / RocketForge::POLICY_FILE_NAME)) {
                highestStep = step;
                highestPath = entry.path();
            }
        }

        return highestPath;
    }

    /** The checkpoint in a folder the user named; throws when it holds none, so a mistyped path never plays another model. */
    filesystem::path ResolveExplicitModelDirectory(const filesystem::path& path, const string& source) {
        filesystem::path resolved = ResolveCheckpointDirectory(path);

        if (resolved.empty()) {
            throw runtime_error(
                source + " \"" + path.string() + "\" holds no " + RocketForge::POLICY_FILE_NAME +
                ", directly or in a numbered checkpoint folder"
            );
        }

        return resolved;
    }

    /** Warns that a model without a saved setup plays with the agent's current settings; setupSource is where the user can name one. */
    void WarnWithoutSavedSetup(const filesystem::path& modelFolder, const Agent& agent, const string& setupSource) {
        RG_LOG(
            "RocketForge RLBot: warning: " << modelFolder.string() << " has no saved agent setup, so the model plays with "
                                           << agent.agentName << "'s current settings, such as a tick skip of " << agent.tickSkip
                                           << " and an action delay of " << agent.actionDelay
                                           << ". If it trained with others, name its setup file with " << setupSource << "."
        );
    }

    filesystem::path ResolveModelDirectory(
        const Agent* agent,
        const filesystem::path& overridePath,
        const filesystem::path& executableDirectory,
        RLBotLaunchMode mode
    ) {
        // Resolve models in priority order: explicit CLI override, environment override,
        // a portable build's own folder, the agent's model path, then a portable build's working folder.
        if (!overridePath.empty())
            return ResolveExplicitModelDirectory(overridePath, "--model-dir");

        const char* envModelDir = getenv("ROCKETFORGE_MODEL_DIR");
        if (envModelDir && envModelDir[0] != '\0')
            return ResolveExplicitModelDirectory(envModelDir, "ROCKETFORGE_MODEL_DIR");

        if (mode == RLBotLaunchMode::PORTABLE) {
            filesystem::path resolved = ResolveCheckpointDirectory(executableDirectory);
            if (!resolved.empty())
                return resolved;
        }

        if (agent && !agent->modelPath.empty()) {
            filesystem::path resolved = ResolveCheckpointDirectory(agent->modelPath);
            if (!resolved.empty())
                return resolved;
            RG_LOG(
                "RocketForge RLBot: agent->modelPath \"" << agent->modelPath << "\" set but no usable model was found there, falling back."
            );
        }

        if (mode == RLBotLaunchMode::PORTABLE)
            return ResolveCheckpointDirectory(filesystem::current_path());

        return {};
    }

    filesystem::path ResolveRelativeToBase(const filesystem::path& baseDir, const string& rawPath) {
        filesystem::path parsed(rawPath);
        if (parsed.is_relative() && !baseDir.empty())
            parsed = baseDir / parsed;

        return parsed.lexically_normal();
    }

    filesystem::path ResolveCollisionMeshesDirectory(const filesystem::path& executableDirectory) {
        const filesystem::path candidates[] = {
            executableDirectory / "collision_meshes",
            filesystem::current_path() / "collision_meshes",
            RocketSim::CollisionMeshesFolder(),
        };
        for (const filesystem::path& candidate : candidates) {
            if (filesystem::exists(candidate) && filesystem::is_directory(candidate))
                return candidate;
        }
        return {};
    }
}

int RunRLBot(
    int argc,
    char* argv[],
    RLBotLaunchMode mode,
    RLBotClientExtensionFactory extensionFactory)
{
    const filesystem::path executableDirectory = ResolveExecutableDirectory(argc > 0 ? argv[0] : nullptr);
    if (argc > 1)
    {
        string arg = argv[1];

        if (arg == "--help") {
            cout << "RLBot [agent] [--device gpu|cpu] [--hivemind on|off]\n"
                 << "  --model-dir CHECKPOINT     Load weights and their saved setup; an error when it holds no model\n"
                 << "  --model-routing FILE       Load a multi-mode model_routing.json manifest\n"
                 << "  --agent-setup SETUP.json   Override with agent_setup.json or training_setup.json\n"
                 << "  --capture-dir DIRECTORY    Record live callback inputs and decisions (off by default)\n"
                 << "  --replay FILE --capture-dir DIRECTORY --model-dir CHECKPOINT\n"
                 << "                             Replay offline; --hivemind off tests separate cars\n"
                 << "  --allow-incomplete         Replay only a verified interrupted prefix\n"
                 << "  --input-delay auto|TICKS   Game input delay that actions are sent early for;\n"
                 << "                             auto (the default) measures it, 1 sends nothing early\n"
                 << "  --shadow on|off            Override the agent's useShadowArena (a simulator kept in step with the game)\n"
                 << "  --look-ahead on|off        With the shadow arena, decide on the tick an action lands when the game's\n"
                 << "                             input delay is longer than the model's action delay covers (on by default)\n"
                 << "  --add-input-delay TICKS    Hold every output back TICKS more ticks, to test play under more lag;\n"
                 << "                             a range such as 2-5 gives each change of the controls its own delay\n"
                 << "  --debug                    Log diagnostics during play, such as each change in the input delay\n"
                 << "  --check                    Play short simulated matches without RLBot, and fail if the bot can't play\n"
                 << "  --bench                    Time the bot's decisions in simulated matches without RLBot\n"
                 << "RLBot --list-agents          Print the agents compiled into the runner\n"
                 << "RLBot --help                 Print these options\n"
                 << "\n"
                 << "ROCKETFORGE_MODEL_DIR sets the checkpoint folder when --model-dir isn't given;\n"
                 << "like --model-dir, it is an error when it holds no model.\n";
            return EXIT_SUCCESS;
        }

        if (arg == "--list-agents")
        {
            vector<string> agents = AgentRegistry::GetAvailableAgents();

            cout << "Available Agents:\n";
            for (const auto& name : agents)
            {
                cout << "  - " << name << "\n";
            }

            return 0;
        }
    }

    // Portable launchers may supply options without an explicit compiled-in agent name.
    const bool hasAgentArgument = argc > 1 && string(argv[1]).rfind("--", 0) != 0;
    string selectedAgent = hasAgentArgument ? argv[1] : RLBOT_DEFAULT_AGENT;
    bool hivemind = true;
    bool useGPU = RLBOT_USE_GPU != 0;
    filesystem::path modelDirOverride = {};
    filesystem::path modelRoutingOverride = {};
    filesystem::path agentSetupOverride = {};
    filesystem::path captureDirectory, replayPath;
    bool allowIncomplete = false;
    int inputDelay = 0;
    bool hasInputDelayArgument = false;
    bool debugLogging = false;
    std::optional<RLBotSelfTestMode> selfTest;
    bool shadowArena = false;
    bool hasShadowArgument = false;
    bool lookAhead = true;
    bool hasLookAheadArgument = false;
    RLBotTickRange addedInputDelay;
    bool hasAddedInputDelayArgument = false;
    nlohmann::json replayHeader;

    for (int i = hasAgentArgument ? 2 : 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--capture-dir" || arg == "--replay") {
            if (i + 1 >= argc || string(argv[i + 1]).rfind("--", 0) == 0) {
                fprintf(stderr, "%s requires a path\n", arg.c_str());
                return EXIT_FAILURE;
            }
            (arg == "--capture-dir" ? captureDirectory : replayPath) = argv[++i];
        } else if (arg == "--allow-incomplete") {
            allowIncomplete = true;
        } else if (arg == "--device") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--device requires gpu or cpu\n");
                return EXIT_FAILURE;
            }
            const string value = argv[++i];
            if (value != "gpu" && value != "cpu") {
                fprintf(stderr, "--device must be gpu or cpu\n");
                return EXIT_FAILURE;
            }
            useGPU = value == "gpu";
        } else if (arg == "--input-delay") {
            hasInputDelayArgument = true;
            const string value = i + 1 < argc ? argv[++i] : "";
            const std::from_chars_result parsed = std::from_chars(value.data(), value.data() + value.size(), inputDelay);
            const bool isTicks = parsed.ec == std::errc() && parsed.ptr == value.data() + value.size() && inputDelay >= 1;

            if (value == "auto") {
                inputDelay = 0;
            } else if (!isTicks) {
                fprintf(stderr, "--input-delay must be auto or a number of ticks, 1 or more\n");
                return EXIT_FAILURE;
            }
        } else if (arg == "--debug") {
            debugLogging = true;
        } else if (arg == "--check" || arg == "--bench") {
            const RLBotSelfTestMode mode = arg == "--check" ? RLBotSelfTestMode::CHECK : RLBotSelfTestMode::BENCH;

            if (selfTest && *selfTest != mode) {
                fprintf(stderr, "--check and --bench can't be used together\n");
                return EXIT_FAILURE;
            }

            selfTest = mode;
        } else if (arg == "--shadow") {
            hasShadowArgument = true;
            const string value = i + 1 < argc ? argv[++i] : "";

            if (value != "on" && value != "off") {
                fprintf(stderr, "--shadow must be on or off\n");
                return EXIT_FAILURE;
            }

            shadowArena = value == "on";
        } else if (arg == "--look-ahead") {
            hasLookAheadArgument = true;
            const string value = i + 1 < argc ? argv[++i] : "";

            if (value != "on" && value != "off") {
                fprintf(stderr, "--look-ahead must be on or off\n");
                return EXIT_FAILURE;
            }

            lookAhead = value == "on";
        } else if (arg == "--add-input-delay") {
            hasAddedInputDelayArgument = true;
            const string value = i + 1 < argc ? argv[++i] : "";
            const std::optional<RLBotTickRange> ticks = ParseRLBotTickRange(value);

            if (!ticks) {
                fprintf(stderr, "--add-input-delay must be a number of ticks, 0 or more, or a range such as 2-5\n");
                return EXIT_FAILURE;
            }

            addedInputDelay = *ticks;
        } else if (arg == "--hivemind") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--hivemind requires on or off\n");
                return EXIT_FAILURE;
            }
            const string value = argv[++i];
            if (value != "on" && value != "off") {
                fprintf(stderr, "--hivemind must be on or off\n");
                return EXIT_FAILURE;
            }
            hivemind = value == "on";
        } else if (arg == "--model-dir" || arg == "--model-routing" || arg == "--agent-setup") {
            if (i + 1 >= argc || string(argv[i + 1]).rfind("--", 0) == 0) {
                fprintf(stderr, "%s requires a path\n", arg.c_str());
                return EXIT_FAILURE;
            }

            if (arg == "--model-dir")
                modelDirOverride = argv[++i];
            else if (arg == "--model-routing")
                modelRoutingOverride = argv[++i];
            else
                agentSetupOverride = argv[++i];
        } else {
            fprintf(stderr, "Unknown argument %s; run RLBot --help for the options\n", arg.c_str());
            return EXIT_FAILURE;
        }
    }

    if ((!replayPath.empty() && (captureDirectory.empty() || modelDirOverride.empty())) ||
        (allowIncomplete && replayPath.empty())) {
        fprintf(stderr, "Replay requires --replay FILE --model-dir CHECKPOINT --capture-dir OUTPUT; --allow-incomplete is replay-only\n");
        return EXIT_FAILURE;
    }

    if (selfTest && !replayPath.empty()) {
        fprintf(stderr, "--check and --bench play their own matches, so they can't be used with --replay\n");
        return EXIT_FAILURE;
    }

    try {
        if (!replayPath.empty()) {
            replayHeader = ReadRLBotCapture(replayPath, allowIncomplete);
            if (!hasAgentArgument)
                selectedAgent = replayHeader.at("agent").get<string>();
            else if (selectedAgent != replayHeader.at("agent").get<string>())
                throw runtime_error("selected agent differs from the recording");

            // Actions are timed as they were in the match; a recording without the setting measured the delay.
            if (!hasInputDelayArgument)
                inputDelay = replayHeader.value("input_delay", 0);

            if (!hasShadowArgument)
                shadowArena = replayHeader.value("shadow_arena", false);

            // Recordings from before the look-ahead existed played without it.
            if (!hasLookAheadArgument)
                lookAhead = replayHeader.value("look_ahead", false);

            if (!hasAddedInputDelayArgument) {
                addedInputDelay.shortest = replayHeader.value("added_input_delay", 0);
                addedInputDelay.longest = replayHeader.value("added_input_delay_longest", addedInputDelay.shortest);
            }
        }

        ValidateRLBotDevice(useGPU);
    } catch (const std::exception& error) {
        fprintf(stderr, "RocketForge RLBot: %s initialization failed: %s\n", useGPU ? "GPU" : "CPU", error.what());
        return EXIT_FAILURE;
    }

    if (!modelRoutingOverride.empty() && !modelDirOverride.empty()) {
        fprintf(stderr, "--model-routing cannot be combined with --model-dir\n");
        return EXIT_FAILURE;
    }

    if (!modelRoutingOverride.empty() && !agentSetupOverride.empty()) {
        fprintf(stderr, "--model-routing cannot be combined with --agent-setup\n");
        return EXIT_FAILURE;
    }

    if (!modelRoutingOverride.empty() && (!replayPath.empty() || !captureDirectory.empty())) {
        fprintf(stderr, "--model-routing cannot be combined with --replay or --capture-dir\n");
        return EXIT_FAILURE;
    }

    if (mode == RLBotLaunchMode::PORTABLE && replayPath.empty() && modelRoutingOverride.empty() && modelDirOverride.empty()) {
        const char* envModelDir = getenv("ROCKETFORGE_MODEL_DIR");

        if (!envModelDir || envModelDir[0] == '\0') {
            const filesystem::path besideExe = executableDirectory / RocketForge::RLBOT_MODEL_ROUTING_FILE_NAME;
            const filesystem::path inCwd = filesystem::current_path() / RocketForge::RLBOT_MODEL_ROUTING_FILE_NAME;

            if (filesystem::exists(besideExe))
                modelRoutingOverride = besideExe;
            else if (ResolveCheckpointDirectory(executableDirectory).empty() && filesystem::exists(inCwd))
                modelRoutingOverride = inCwd;
        }
    }

    unique_ptr<Agent> agent;
    filesystem::path modelsFolder;
    optional<RocketForge::RLBotModelRoutingConfig> loadedRouting;
    unordered_map<string, RLBotResolvedModel> resolvedModels;

    if (!modelRoutingOverride.empty()) {
        try {
            const filesystem::path routingPath = filesystem::absolute(modelRoutingOverride).lexically_normal();
            const filesystem::path routingBaseDir = routingPath.parent_path();
            RocketForge::RLBotModelRoutingConfig routing = RocketForge::LoadRLBotModelRouting(routingPath);

            for (const RocketForge::RLBotModelEntry& entry : routing.models) {
                const string entryAgentName = entry.agentName.empty() ? selectedAgent : entry.agentName;
                unique_ptr<Agent> entryAgent = AgentRegistry::Create(entryAgentName);
                if (!entryAgent)
                    throw runtime_error("Failed to construct agent '" + entryAgentName + "' for model '" + entry.id + "'");

                const filesystem::path rawModelDir = ResolveRelativeToBase(routingBaseDir, entry.modelDir);
                const filesystem::path checkpointDir = ResolveExplicitModelDirectory(rawModelDir, "model '" + entry.id + "'");
                RocketForge::RequireCurrentSaveFormat(checkpointDir);

                filesystem::path setupPath;
                if (!entry.agentSetupPath.empty())
                    setupPath = ResolveRelativeToBase(routingBaseDir, entry.agentSetupPath);
                else
                    setupPath = RocketForge::FindModelSetupFile(checkpointDir);

                entryAgent->behaviorVersion = RocketForge::FIRST_BEHAVIOR_VERSION;

                optional<RocketForge::AgentSetupSnapshot> setup;

                if (!setupPath.empty()) {
                    setup = RocketForge::LoadModelAgentSetup(setupPath);
                    if (setup)
                        RocketForge::ApplyAgentSetupSnapshot(*entryAgent, *setup);
                    else if (!entry.agentSetupPath.empty() || mode == RLBotLaunchMode::PORTABLE)
                        throw runtime_error("No agent setup in " + setupPath.string());
                } else if (mode == RLBotLaunchMode::PORTABLE) {
                    throw runtime_error("Missing agent_setup.json for model '" + entry.id + "' in " + checkpointDir.string());
                }

                if (!setup)
                    WarnWithoutSavedSetup(checkpointDir, *entryAgent, "the model's \"agent_setup\" in " + routingPath.string());

                for (RocketSim::EngineId engine : RocketForge::RequiredEngines(RocketForge::CaptureAgentSetupSnapshot(*entryAgent)))
                    RocketSim::RequireEngine(engine);

                RLBotResolvedModel resolved = {};
                resolved.id = entry.id;
                resolved.label = entry.label.empty() ? entry.id : entry.label;
                resolved.agent = shared_ptr<const Agent>(std::move(entryAgent));
                resolved.modelsFolder = checkpointDir;
                resolvedModels[entry.id] = std::move(resolved);
            }

            const auto defaultIt = resolvedModels.find(routing.defaultModelId);
            if (defaultIt == resolvedModels.end())
                throw runtime_error("Default routed model '" + routing.defaultModelId + "' could not be resolved.");

            modelsFolder = defaultIt->second.modelsFolder;
            agent = defaultIt->second.agent->Clone();
            loadedRouting = std::move(routing);
        } catch (const exception& error) {
            fprintf(stderr, "Failed to load model routing '%s': %s\n", modelRoutingOverride.string().c_str(), error.what());
            return EXIT_FAILURE;
        }
    } else {
        try {
            agent = AgentRegistry::Create(selectedAgent);
        } catch (exception const& ex) {
            fprintf(stderr, "Failed to construct agent '%s': %s\n", selectedAgent.c_str(), ex.what());
            return EXIT_FAILURE;
        }

        try {
            modelsFolder = replayPath.empty() ? ResolveModelDirectory(agent.get(), modelDirOverride, executableDirectory, mode)
                                              : ResolveExplicitModelDirectory(modelDirOverride, "--model-dir");
        } catch (const exception& error) {
            fprintf(stderr, "%s\n", error.what());
            return EXIT_FAILURE;
        }

        if (modelsFolder.empty()) {
            RG_LOG(
                "Failed to find model directory for agent "
                << selectedAgent << ". Pass --model-dir, set ROCKETFORGE_MODEL_DIR, or give the agent a modelPath."
            );
            return EXIT_FAILURE;
        }

        try {
            RocketForge::RequireCurrentSaveFormat(modelsFolder);
        } catch (const exception& error) {
            fprintf(stderr, "%s\n", error.what());
            return EXIT_FAILURE;
        }

        try {
            if (!agentSetupOverride.empty()) {
                const auto setup = RocketForge::LoadModelAgentSetup(agentSetupOverride);
                if (!setup)
                    throw runtime_error("No agent setup in " + agentSetupOverride.string());

                RocketForge::ApplyAgentSetupSnapshot(*agent, *setup);
            } else if (!replayPath.empty()) {
                const auto setup = RocketForge::AgentSetupSnapshotFromJson(replayHeader.at("setup"));
                if (!setup)
                    throw runtime_error("Invalid recorded agent setup");

                RocketForge::ApplyAgentSetupSnapshot(*agent, *setup);
            } else {
                filesystem::path setupPath = RocketForge::FindModelSetupFile(modelsFolder);
                if (setupPath.empty() && mode == RLBotLaunchMode::PORTABLE)
                    setupPath = executableDirectory / "agent_setup.json";

                // Every model trained since behaviour versions were recorded saves its setup, so one without is version 1.
                agent->behaviorVersion = RocketForge::FIRST_BEHAVIOR_VERSION;

                optional<RocketForge::AgentSetupSnapshot> setup;

                if (!setupPath.empty()) {
                    setup = RocketForge::LoadModelAgentSetup(setupPath);
                    if (setup)
                        RocketForge::ApplyAgentSetupSnapshot(*agent, *setup);
                    else if (mode == RLBotLaunchMode::PORTABLE)
                        throw runtime_error("No agent setup in " + setupPath.string());
                }

                if (!setup)
                    WarnWithoutSavedSetup(modelsFolder, *agent, "--agent-setup");
            }
        } catch (const exception& error) {
            fprintf(stderr, "Failed to apply model setup: %s\n", error.what());
            return EXIT_FAILURE;
        }

        // Fail before connecting rather than on the first packet, when the match is already waiting on this bot.
        try {
            for (RocketSim::EngineId engine : RocketForge::RequiredEngines(RocketForge::CaptureAgentSetupSnapshot(*agent)))
                RocketSim::RequireEngine(engine);
        } catch (const exception& error) {
            fprintf(stderr, "This bot can't run in this RLBot build: %s\n", error.what());
            return EXIT_FAILURE;
        }
    }

    // A replay plays as the recording was played, so only a live match takes the agent's setting.
    if (!hasShadowArgument && replayPath.empty()) {
        shadowArena = agent->useShadowArena;

        for (const auto& [id, resolved] : resolvedModels)
            shadowArena = shadowArena || (resolved.agent && resolved.agent->useShadowArena);
    }

    if (hasLookAheadArgument && lookAhead && !shadowArena) {
        fprintf(stderr, "--look-ahead on needs the shadow arena: set the agent's useShadowArena or pass --shadow on\n");
        return EXIT_FAILURE;
    }

    if (inputDelay > 0 && addedInputDelay.Varies()) {
        fprintf(stderr, "--add-input-delay with a range needs --input-delay auto\n");
        return EXIT_FAILURE;
    }

    if (RocketSim::GetStage() == RocketSim::RocketSimStage::UNINITIALIZED) {
		if (mode == RLBotLaunchMode::PORTABLE) {
			const filesystem::path collisionMeshes = ResolveCollisionMeshesDirectory(executableDirectory);
			if (collisionMeshes.empty()) {
				fprintf(stderr, "Failed to find the collision_meshes folder beside the RLBot runtime.\n");
				return EXIT_FAILURE;
			}
			RocketSim::Init(collisionMeshes, true);
		} else {
			RocketSim::Init(RocketSim::CollisionMeshesFolder(), true);
		}
	}

    auto const serverHost = []() -> char const* {
        auto const env = getenv("RLBOT_SERVER_IP");
        return env ? env : "127.0.0.1";
        }();

    auto const serverPort = []() -> char const* {
        auto const env = getenv("RLBOT_SERVER_PORT");
        return env ? env : "23234";
        }();

    // The match's team sizes are reported once play starts.
    try {
        if (loadedRouting) {
            RG_LOG(
                "RocketForge RLBot: " << selectedAgent << " on " << (useGPU ? "GPU" : "CPU") << ", multi-mode routing ("
                                      << loadedRouting->models.size() << " model(s), " << loadedRouting->routes.size() << " route(s))"
                                      << (shadowArena ? (lookAhead ? ", shadow arena with look-ahead" : ", shadow arena") : "")
            );

            for (const RocketForge::RLBotModelRoute& route : loadedRouting->routes) {
                const RLBotResolvedModel& target = resolvedModels.at(route.modelId);
                RG_LOG("  route " << route.DescribeMatchup() << " -> " << target.label);
            }

            const RLBotResolvedModel& fallback = resolvedModels.at(loadedRouting->defaultModelId);
            RG_LOG("  default -> " << fallback.label);
        } else {
            const int actionAmount = unique_ptr<RLGC::ActionParser>(agent->MakeActionParser())->GetActionAmount();
            RG_LOG(
                "RocketForge RLBot: " << agent->agentName << " on " << (useGPU ? "GPU" : "CPU") << ", obs=" << agent->GetObsSize()
                                      << ", actions=" << actionAmount << ", FP32, most likely action"
                                      << (shadowArena ? (lookAhead ? ", shadow arena with look-ahead" : ", shadow arena") : "")
            );
            RG_LOG("RocketForge RLBot: model folder " << filesystem::absolute(modelsFolder).lexically_normal().string());
        }
    } catch (const exception& error) {
        fprintf(stderr, "Failed to describe agent '%s': %s\n", selectedAgent.c_str(), error.what());
        return EXIT_FAILURE;
    }

    auto ctx = make_shared<SharedBotContext>();
    ctx->agent = shared_ptr<const Agent>(move(agent));
    ctx->modelsFolder = modelsFolder;
    ctx->modelRouting = std::move(loadedRouting);
    ctx->routedModels = std::move(resolvedModels);
    ctx->useGPU = useGPU;
    ctx->extensionFactory = std::move(extensionFactory);
    ctx->captureDirectory = captureDirectory;
    ctx->inputDelay = inputDelay;
    ctx->debugLogging = debugLogging;
    ctx->shadowArena = shadowArena;
    ctx->lookAhead = shadowArena && lookAhead;
    ctx->addedInputDelay = addedInputDelay;
    ctx->teamBatching = hivemind;

    try {
        if (!captureDirectory.empty()) {
            filesystem::create_directories(captureDirectory);
            ctx->captureChecksums = RLBotCheckpointChecksums(modelsFolder);
        }

        if (!replayPath.empty()) {
            ReplayRLBotCapture(replayPath, ctx, !hivemind, allowIncomplete);
            return EXIT_SUCCESS;
        }
    } catch (const exception& error) {
        fprintf(stderr, "RocketForge RLBot: recording or replay failed: %s\n", error.what());
        return EXIT_FAILURE;
    }

    if (selfTest) {
        try {
            RunRLBotSelfTest(*ctx, *selfTest);
            return EXIT_SUCCESS;
        } catch (const exception& error) {
            fprintf(stderr, "RocketForge RLBot: the bot can't play: %s\n", error.what());
            return EXIT_FAILURE;
        }
    }

    const char* agentId = getenv("RLBOT_AGENT_ID");
    if (!agentId || strlen(agentId) == 0) {
        fprintf(stderr, "Missing environment variable RLBOT_AGENT_ID\n");
        return EXIT_FAILURE;
    }

    const bool requestCppInterfaceBallPrediction = false;

    RLBotBotManager manager(ctx, hivemind);
    if (!manager.connect(serverHost, serverPort, agentId, requestCppInterfaceBallPrediction)) {
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
