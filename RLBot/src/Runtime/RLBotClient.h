#pragma once

#include "RLBotClientExtension.h"
#include "RLBotPacketConversion.h"
#include "RLBotTiming.h"

#include <rlbot/BotManager.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>

#include <nlohmann/json.hpp>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace RLGC { struct GameState; }
namespace RocketSim { class Arena; }
class RLBotPolicyRuntime;
class RLBotCapture;
class RLBotShadowArena;

/** One resolved model target inside a multi-mode RLBot context. */
struct RLBotResolvedModel {
    std::string id;
    std::string label;
    std::shared_ptr<const Agent> agent;
    std::filesystem::path modelsFolder;
};

struct SharedBotContext {
    std::shared_ptr<const Agent> agent;
    std::filesystem::path modelsFolder;

    /** Multi-mode routing manifest; unset for single-model runs. */
    std::optional<RocketForge::RLBotModelRoutingConfig> modelRouting;

    /** Resolved models keyed by RLBotModelEntry::id when modelRouting is set. */
    std::unordered_map<std::string, RLBotResolvedModel> routedModels;

    /** Resolves the configured model for a live game mode and own-vs-opponent team sizes, or nullptr when unrouted. */
    const RLBotResolvedModel* ResolveModel(RocketSim::GameMode mode, int ownTeamSize, int otherTeamSize) const;

    bool useGPU = false;
    RLBotClientExtensionFactory extensionFactory;
    std::filesystem::path captureDirectory;
    nlohmann::json captureChecksums;
    std::string replaySource;

    /** The game's input delay in ticks, as RLBotInputDelayMeter counts it; 0 measures it during play. */
    int inputDelay = 0;

    /** Logs diagnostics during play that would otherwise flood the console, such as each change in the measured input delay. */
    bool debugLogging = false;

    /** Whether players come from a simulator kept in step with the game (RLBotShadowArena) rather than from the packet alone. */
    bool shadowArena = false;

    /**
     * With the shadow arena, whether the policy decides on its prediction of the tick the action will land,
     * when the game applies controls later than the model's action delay covers.
     */
    bool lookAhead = false;

    /**
     * Ticks each output is held back before it goes to the game, to test play under more input delay than the machine has.
     * A range needs a measured inputDelay, since no fixed one describes it.
     */
    RLBotTickRange addedInputDelay;

    /** Whether one bot process plays every car of a team in one batch; only reported in the match message. */
    bool teamBatching = true;

    /** In-memory capture sink for deterministic offline checks. */
    std::function<void(const nlohmann::json&)> captureSink;
};

class RLBotBot : public rlbot::Bot {
public:
    struct PerBotState {
        bool initialized = false;

        /** The latest decision's parsed action, which waits out the action delay before it applies. */
        RLGC::Action action = {};

        /** The controls the car is driven with, after any runtime override of the action parser. */
        RLGC::Action controls = {};

        /** The policy's own controls, which take over again when an override ends. */
        RLGC::Action policyControls = {};

        std::vector<RLGC::ActionMacro> pendingActionMacros;
        std::vector<RLGC::ActionMacro> activeActionMacros;
        RLGC::Action obsPrevAction = {};
        int activeMacroIndex = 0;
        int activeMacroTicksLeft = 0;

        /** The controls sent on recent packets, which the game is still to apply while its input delay runs. */
        RLBotSentControls sent;
    };

    /** Ticks since the last decision. */
    int ticks = 0;

    RLBotBot() noexcept = delete;
    ~RLBotBot() noexcept override;

    RLBotBot(std::unordered_set<unsigned> indices_,
        unsigned team_,
        std::string name_,
        std::shared_ptr<const SharedBotContext> ctx_);

    void initialize(rlbot::flat::ControllableTeamInfo const* controllableTeamInfo_,
        rlbot::flat::FieldInfo const* fieldInfo_,
        rlbot::flat::MatchConfiguration const* matchConfiguration_) noexcept override;

    void update(rlbot::flat::GamePacket const* packet_,
        rlbot::flat::BallPrediction const* ballPrediction_) noexcept override;

private:
    /** Decides and sends the controls that answer one game packet. Throws whatever the bot's own code throws. */
    void AnswerPacket(const rlbot::flat::GamePacket* packet, const rlbot::flat::BallPrediction* ballPrediction);

    void ClearExtensionControls(bool resetExtensionState);

    /** Returns the controlled cars to how an episode starts: neutral controls, no queued action and no history. */
    void ResetEpisode();

    /** The game's input delay for this packet: the configured one, or the measured one after this packet's input is counted. */
    int UpdateInputDelay(rlbot::flat::GamePacket const* packet, const RLBotPacketStep& step);

    /** With debug logging on, logs the input delay when it changes, with how much of it the model's action delay can absorb. */
    void ReportInputDelay(int inputDelay, int actionDelay);

    /** Rewrites gs as the shadow arena predicts it ticks ticks ahead, with each controlled car driven by the controls already sent. */
    void LookAhead(RLGC::GameState& gs, const rlbot::flat::GamePacket& packet, int inputDelay, int ticks);

    /** Logs the match's team sizes and whether teams are batched, once per process until they change. */
    void ReportMatch(const RLGC::GameState& gs);

    /**
     * Selects the model for (mode, ownTeamSize, otherTeamSize) when multi-mode routing is active.
     * Lazily loads and caches each model's policy runtime; returns true when the active model changed.
     * Sets *shadowRebuiltOut to true when the switch rebuilt an existing shadow arena.
     */
    bool ActivateRoutedModel(RocketSim::GameMode mode, int ownTeamSize, int otherTeamSize, bool* shadowRebuiltOut = nullptr);

    /** Builds or rebuilds the shadow arena for the active agent and match mode when shadowArena is enabled. */
    void RebuildShadowArena();

    /** The car whose input the delay is measured on. */
    unsigned InputDelayCar() const;

    void ResetDrillObservedPlayers(RLGC::GameState& gs);
    bool HandleExtensionStep(RLGC::GameState& gs, float curTime, bool& forceInferAction);

    std::shared_ptr<const SharedBotContext> ctx_;
    std::shared_ptr<const Agent> m_activeAgent;
    std::string m_activeModelId;
    std::unique_ptr<RLBotClientExtension> extension_;
    std::unique_ptr<RLBotCapture> capture_;
    std::unique_ptr<RLBotPolicyRuntime> policyRuntime_;
    std::unordered_map<std::string, std::unique_ptr<RLBotPolicyRuntime>> m_routedRuntimes;
    RLBotPolicyRuntime* m_activeRuntime = nullptr;
    std::unordered_map<unsigned, PerBotState> m_botState;
    std::vector<PlayerTimingState> m_playerTiming;
    BallTracking m_ballTracking;

    RLBotPacketClock m_clock;
    RLBotInputDelayMeter m_inputDelay;
    bool m_waitingForKickoff = false;

    /** Starts at the delay the meter reports before it has measured anything, so only a measurement is logged. */
    int m_reportedInputDelay = 1;

    /** The team sizes this bot last reported, so the report is built only when they change. */
    int m_reportedOwnTeamSize = 0;
    int m_reportedOtherTeamSize = 0;

    /** True once a packet has been played since the last reset, so a restart doesn't reset twice. */
    bool m_midEpisode = false;

    // Maps the packet's Dropshot tiles to GameState's, from the field's tile positions; empty keeps RLBot's order.
    std::vector<int> m_tileOrder;
    std::unique_ptr<RocketSim::Arena> m_ballPredArena;
    std::uint64_t m_ballPredTickCount = 0;
    std::unique_ptr<RLBotShadowArena> m_shadowArena;

    /** Each car's outputs, held back by addedInputDelay. */
    std::unordered_map<unsigned, RLBotOutputDelay> m_outputDelays;

    // Resolved from RLBot's match config in initialize(), or the agent's mode as fallback.
    RocketSim::GameMode m_gameMode = RocketSim::GameMode::SOCCAR;
};

class RLBotBotManager final : public rlbot::BotManagerBase {
public:
    explicit RLBotBotManager(
        std::shared_ptr<const SharedBotContext> ctx_,
        bool batchHivemind_ = true) noexcept;

private:
    static std::unique_ptr<rlbot::Bot> spawn(
        std::unordered_set<unsigned> indices_,
        unsigned team_,
        std::string name_) noexcept;
};
