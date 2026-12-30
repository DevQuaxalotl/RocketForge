#include "RLBotClient.h"
#include "RLBotClientExtension.h"
#include "RLBotPolicyRuntime.h"
#include "RLBotCapture.h"
#include "RLBotPacketConversion.h"
#include "RLBotShadowArena.h"
#include "RLBotTiming.h"

#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Framework.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

using namespace RLGC;

namespace
{
    /** Reports why the bot can't play on and ends the process. */
    [[noreturn]] void ExitWithReason(const std::string& reason) {
        std::fprintf(stderr, "RocketForge RLBot: %s\n", reason.c_str());

        // Not exit, which would run destructors while the match's other threads still use what they destroy.
        std::fflush(nullptr);
        std::_Exit(EXIT_FAILURE);
    }

    std::shared_ptr<const SharedBotContext>& SpawnContextStorage() {
        static std::shared_ptr<const SharedBotContext> ctx;
        return ctx;
    }

    void ResetPerBotState(RLBotBot::PerBotState& state)
    {
        state.initialized = true;
        state.action = {};
        state.controls = {};
        state.policyControls = {};
        state.pendingActionMacros.clear();
        state.activeActionMacros.clear();
        state.obsPrevAction = {};
        state.activeMacroIndex = 0;
        state.activeMacroTicksLeft = 0;
        state.sent.Clear();
    }

    void SetActiveMacro(RLBotBot::PerBotState& state)
    {
        while (state.activeMacroIndex < (int)state.activeActionMacros.size())
        {
            const RLGC::ActionMacro& macro = state.activeActionMacros[state.activeMacroIndex];
            state.activeMacroTicksLeft = macro.ticks;
            state.policyControls = macro.action;
            if (state.activeMacroTicksLeft > 0)
                return;

            state.activeMacroIndex++;
        }

        state.activeActionMacros.clear();
        state.activeMacroIndex = 0;
        state.activeMacroTicksLeft = 0;
    }

    void ActivatePendingMacros(RLBotBot::PerBotState& state)
    {
        if (state.pendingActionMacros.empty())
            return;

        state.activeActionMacros = std::move(state.pendingActionMacros);
        state.pendingActionMacros.clear();
        state.activeMacroIndex = 0;
        state.activeMacroTicksLeft = 0;
        SetActiveMacro(state);
    }

    void AdvanceActiveMacros(RLBotBot::PerBotState& state, int ticksElapsed)
    {
        while (ticksElapsed > 0 && !state.activeActionMacros.empty())
        {
            if (state.activeMacroTicksLeft > ticksElapsed)
            {
                state.activeMacroTicksLeft -= ticksElapsed;
                return;
            }

            ticksElapsed -= std::max(0, state.activeMacroTicksLeft);
            state.activeMacroIndex++;
            SetActiveMacro(state);
        }
    }

    std::vector<RLGC::ActionMacro> BuildActionMacros(
        RLGC::ActionParser& actionParser,
        int actionId,
        const RLGC::Player& player,
        const RLGC::GameState& state,
        int tickCount,
        const RLGC::Action& fallbackAction)
    {
        std::vector<RLGC::ActionMacro> macros;
        if (tickCount <= 0)
            return macros;

        actionParser.ParseActionMacros(actionId, player, state, tickCount, macros);
        if (macros.empty())
            macros.push_back({ fallbackAction, tickCount });

        int macroTicks = 0;
        bool validMacros = true;
        for (const RLGC::ActionMacro& macro : macros)
        {
            if (macro.ticks < 0)
                validMacros = false;
            macroTicks += macro.ticks;
        }

        if (!validMacros || macroTicks != tickCount)
        {
            RG_LOG(
                "RocketForge RLBot: action parser returned invalid macros for action " << actionId
                                                                                       << "; falling back to a single action macro."
            );
            macros.clear();
            macros.push_back({ fallbackAction, tickCount });
        }

        return macros;
    }

    bool IsSegmentedActionMacro(const std::vector<RLGC::ActionMacro>& macros, int actionTicks)
    {
        return macros.size() != 1 || (!macros.empty() && macros.front().ticks != actionTicks);
    }
} // anonymous namespace

RLBotBotManager::RLBotBotManager(
    std::shared_ptr<const SharedBotContext> ctx,
    bool const batchHivemind) noexcept
    : rlbot::BotManagerBase(batchHivemind, RLBotBotManager::spawn)
{
    SpawnContextStorage() = std::move(ctx);
}

std::unique_ptr<rlbot::Bot> RLBotBotManager::spawn(
    std::unordered_set<unsigned> indices_,
    unsigned const team_,
    std::string name_) noexcept
{
    std::shared_ptr<const SharedBotContext> ctx = SpawnContextStorage();
    if (!ctx || !ctx->agent) {
        std::fprintf(stderr, "RocketForge RLBot: shared bot context was not initialized\n");
        std::exit(EXIT_FAILURE);
    }

    try {
        return std::make_unique<RLBotBot>(
            std::move(indices_), team_, std::move(name_), std::move(ctx));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RocketForge RLBot: failed to initialize bot: %s\n", error.what());
        std::exit(EXIT_FAILURE);
    }
}

const RLBotResolvedModel* SharedBotContext::ResolveModel(RocketSim::GameMode mode, int ownTeamSize, int otherTeamSize) const {
    if (!modelRouting)
        return nullptr;

    const RocketForge::RLBotModelEntry* entry = modelRouting->Resolve(mode, ownTeamSize, otherTeamSize);
    if (!entry)
        return nullptr;

    const auto it = routedModels.find(entry->id);
    return it == routedModels.end() ? nullptr : &it->second;
}

RLBotBot::RLBotBot(
    std::unordered_set<unsigned> indices_,
    unsigned const team_,
    std::string name_,
    std::shared_ptr<const SharedBotContext> ctx
) :
        rlbot::Bot(std::move(indices_), team_, std::move(name_)),
        ctx_(std::move(ctx)),
        m_activeAgent(ctx_->agent) {
    // Default to the agent's declared mode until initialize() supplies the live match mode.
    m_gameMode = m_activeAgent->gameMode;

    extension_ = ctx_->extensionFactory
        ? ctx_->extensionFactory(team_, indices)
        : std::make_unique<RLBotClientExtension>();
    if (!extension_)
        extension_ = std::make_unique<RLBotClientExtension>();

    if (!ctx_->captureDirectory.empty() || ctx_->captureSink)
        capture_ = std::make_unique<RLBotCapture>(*ctx_, *this, extension_->GetPolicyObserver());

    // Routed bots defer loading until initialize() supplies the live match mode and team sizes.
    if (!ctx_->modelRouting) {
        policyRuntime_ = std::make_unique<RLBotPolicyRuntime>(
            *m_activeAgent,
            ctx_->modelsFolder,
            ctx_->useGPU,
            capture_ ? capture_.get() : extension_->GetPolicyObserver(),
            static_cast<unsigned>(indices.size())
        );
        m_activeRuntime = policyRuntime_.get();
    }

    std::set<unsigned> sorted(std::begin(indices), std::end(indices));
    for (unsigned index : sorted)
        std::printf("Team %u Index %u: %s created\n", team_, index, name.c_str());
}

RLBotBot::~RLBotBot() {}

void RLBotBot::RebuildShadowArena() {
    if (!ctx_->shadowArena)
        return;

    try {
        const RocketSim::EngineId engine = RocketSim::EngineFromVersion(m_activeAgent->trainingEngineVersion);
        m_shadowArena = std::make_unique<RLBotShadowArena>(engine, m_gameMode, std::max(1, m_activeAgent->tickSkip));
    } catch (const std::exception& error) {
        ExitWithReason(std::string("the shadow arena can't play this match: ") + error.what());
    }
}

bool RLBotBot::ActivateRoutedModel(RocketSim::GameMode mode, int ownTeamSize, int otherTeamSize, bool* shadowRebuiltOut) {
    if (shadowRebuiltOut)
        *shadowRebuiltOut = false;

    if (!ctx_->modelRouting)
        return false;

    const RLBotResolvedModel* target = ctx_->ResolveModel(mode, ownTeamSize, otherTeamSize);
    if (!target)
        return false;

    if (m_activeRuntime && target->id == m_activeModelId)
        return false;

    std::unique_ptr<RLBotPolicyRuntime>& slot = m_routedRuntimes[target->id];

    if (!slot) {
        try {
            slot = std::make_unique<RLBotPolicyRuntime>(
                *target->agent,
                target->modelsFolder,
                ctx_->useGPU,
                capture_ ? capture_.get() : extension_->GetPolicyObserver(),
                static_cast<unsigned>(std::max<size_t>(1, indices.size()))
            );
        } catch (const std::exception& error) {
            ExitWithReason("failed to load routed model '" + target->id + "': " + error.what());
        }
    }

    const bool hadPreviousModel = m_activeRuntime != nullptr;
    const int previousTickSkip = m_activeAgent ? m_activeAgent->tickSkip : 0;
    const int previousEngine = m_activeAgent ? m_activeAgent->trainingEngineVersion : 0;

    m_activeModelId = target->id;
    m_activeAgent = target->agent;
    m_activeRuntime = slot.get();

    const std::string displayLabel = target->label.empty() ? target->id : target->label;
    const std::string matchup = (ownTeamSize > 0 || otherTeamSize > 0) ? (std::to_string(ownTeamSize) + "v" + std::to_string(otherTeamSize))
                                                                       : std::string("default");
    const std::string action = hadPreviousModel ? "switched to" : "selected";
    const std::string message = action + " model '" + displayLabel + "' for " + RocketForge::FormatGameModeName(mode) + " " + matchup;

    static std::mutex switchLogMutex;
    static std::string lastSwitchMessage;
    {
        std::lock_guard lock(switchLogMutex);

        if (message != lastSwitchMessage) {
            lastSwitchMessage = message;
            RG_LOG("RocketForge RLBot: " << message);
        }
    }

    if (hadPreviousModel) {
        m_ballPredArena.reset();
        m_ballPredTickCount = 0;
        m_activeRuntime->RequestObservationReset();
        ticks = 0;

        for (unsigned index : indices) {
            PerBotState& st = m_botState[index];
            st.pendingActionMacros.clear();
            st.activeActionMacros.clear();
            st.activeMacroIndex = 0;
            st.activeMacroTicksLeft = 0;
        }

        if (m_shadowArena && (m_activeAgent->tickSkip != previousTickSkip || m_activeAgent->trainingEngineVersion != previousEngine)) {
            RebuildShadowArena();
            if (shadowRebuiltOut)
                *shadowRebuiltOut = true;
        }
    }

    return true;
}

void RLBotBot::initialize(
    rlbot::flat::ControllableTeamInfo const* controllableTeamInfo_,
    rlbot::flat::FieldInfo const* fieldInfo_,
    rlbot::flat::MatchConfiguration const* matchConfiguration_) noexcept
{
    if (capture_) capture_->Initialize(controllableTeamInfo_, fieldInfo_, matchConfiguration_);

    // Runs once before the first update(), so update() can trust m_gameMode.
    if (matchConfiguration_)
        m_gameMode = ToRocketSimGameMode(matchConfiguration_->game_mode(), ctx_->agent->gameMode);

    if (ctx_->modelRouting) {
        int ownTeamSize = 0;
        int otherTeamSize = 0;

        if (matchConfiguration_ && matchConfiguration_->player_configurations()) {
            for (const rlbot::flat::PlayerConfiguration* player : *matchConfiguration_->player_configurations()) {
                if (player)
                    (player->team() == team ? ownTeamSize : otherTeamSize)++;
            }
        }

        ActivateRoutedModel(m_gameMode, ownTeamSize, otherTeamSize);
    }

    // Made here, where the mode and initial model are known, so an engine that can't run it stops before play.
    RebuildShadowArena();

    if (m_gameMode == RocketSim::GameMode::DROPSHOT && fieldInfo_ && fieldInfo_->tiles()) {
        std::vector<Vec> locations;
        for (const rlbot::flat::Tile* tile : *fieldInfo_->tiles())
            locations.push_back(Vec(tile->location()->x(), tile->location()->y(), tile->location()->z()));

        m_tileOrder = MatchDropshotTileOrder(locations);
        if (m_tileOrder.empty())
            RG_LOG(
                "RocketForge RLBot: the field's " << locations.size()
                                                  << " Dropshot tiles don't match RocketSim's layout; using RLBot's tile order"
            );
    }
}

void RLBotBot::ClearExtensionControls(bool resetExtensionState)
{
    m_ballPredArena.reset();
    m_ballPredTickCount = 0;
    if (m_activeRuntime)
        m_activeRuntime->RequestObservationReset();

    // Reset cached routed runtimes too so switching back to one after a goal starts a clean episode.
    for (auto& [id, runtime] : m_routedRuntimes) {
        if (runtime)
            runtime->RequestObservationReset();
    }

    for (unsigned index : indices) {
        ResetPerBotState(m_botState[index]);
        if (index < m_playerTiming.size()) {
            m_playerTiming[index] = {};
            extension_->ResetCapturedPlayerPacket(index);
        }
        if (resetExtensionState)
            extension_->ResetBot(index);

        setOutput(index, {});
    }
}

void RLBotBot::ResetEpisode() {
    const bool resetExtensionState = true;
    ClearExtensionControls(resetExtensionState);

    // Every car's timers start over, not only the controlled cars' that ClearExtensionControls resets.
    m_playerTiming.clear();
    m_ballTracking.previousCars.clear();
    m_inputDelay.ClearPending();
    for (auto& [index, outputDelay] : m_outputDelays)
        outputDelay.Clear();

    ticks = 0;
    m_midEpisode = false;
}

unsigned RLBotBot::InputDelayCar() const {
    return indices.empty() ? 0 : *std::min_element(indices.begin(), indices.end());
}

int RLBotBot::UpdateInputDelay(rlbot::flat::GamePacket const* packet, const RLBotPacketStep& step) {
    // A measured delay includes the added one, since the game applies each output that much later.
    if (ctx_->inputDelay > 0)
        return ctx_->inputDelay + ctx_->addedInputDelay.shortest;

    const unsigned car = InputDelayCar();
    const auto* players = packet->players();

    if (players && car < players->size())
        m_inputDelay.Seen(packet->match_info()->frame_num(), ToAction(players->Get(car)->last_input()), step.ticks);

    return m_inputDelay.Delay();
}

void RLBotBot::ReportMatch(const GameState& gs) {
    int ownTeamSize = 0;
    int otherTeamSize = 0;

    for (const Player& player : gs.players)
        (player.team == static_cast<Team>(team) ? ownTeamSize : otherTeamSize)++;

    if (ownTeamSize == m_reportedOwnTeamSize && otherTeamSize == m_reportedOtherTeamSize)
        return;

    m_reportedOwnTeamSize = ownTeamSize;
    m_reportedOtherTeamSize = otherTeamSize;

    const std::string message =
        std::to_string(ownTeamSize) + "v" + std::to_string(otherTeamSize) + " match, team batching " + (ctx_->teamBatching ? "on" : "off");

    // Without team batching every car has a bot of its own in this process, and each would report the same match.
    static std::mutex reportMutex;
    static std::string lastMessage;

    std::lock_guard lock(reportMutex);
    if (message == lastMessage)
        return;

    lastMessage = message;
    RG_LOG("RocketForge RLBot: " << message);
}

void RLBotBot::ReportInputDelay(int inputDelay, int actionDelay) {
    if (inputDelay == m_reportedInputDelay)
        return;

    m_reportedInputDelay = inputDelay;

    // The measurement moves between neighbouring values through a match, so this would repeat every few seconds.
    if (!ctx_->debugLogging)
        return;

    const int madeUp = actionDelay - RLBotSendDelayTicks(actionDelay, inputDelay);
    const int late = RLBotLookAheadTicks(actionDelay, inputDelay);

    RG_LOG(
        "RocketForge RLBot: the game applies controls " << inputDelay << " tick(s) after the packet they answer, so each action is sent "
                                                        << madeUp << " tick(s) early"
    );

    if (late == 0)
        return;

    if (m_shadowArena && ctx_->lookAhead) {
        RG_LOG(
            "RocketForge RLBot: the policy decides on the shadow arena's prediction " << late << " tick(s) ahead, which makes up the rest"
        );
    } else {
        RG_LOG(
            "RocketForge RLBot: " << late << " tick(s) of that delay can't be made up, because the model trained with an action delay of "
                                  << actionDelay
        );
    }
}

void RLBotBot::LookAhead(GameState& gs, const rlbot::flat::GamePacket& packet, int inputDelay, int ticks) {
    const uint32_t frame = packet.match_info()->frame_num();
    RLBotShadowArena::PlannedInputs plannedInputs;

    // Every tick ahead applies controls already sent, since the controls sent now land only after the last of them.
    for (unsigned index : indices) {
        if (index >= gs.players.size())
            continue;

        const Action shown = ToAction(packet.players()->Get(index)->last_input());
        std::vector<RocketSim::CarControls>& inputs = plannedInputs[index];

        for (const Action& controls : m_botState[index].sent.Upcoming(frame, ticks, inputDelay, shown))
            inputs.push_back(static_cast<RocketSim::CarControls>(controls));
    }

    try {
        m_shadowArena->LookAhead(gs, ticks, plannedInputs);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("the shadow arena's look-ahead failed: ") + error.what());
    }
}

void RLBotBot::ResetDrillObservedPlayers(GameState& gs)
{
    for (unsigned index : indices) {
        if (index < gs.players.size()) {
            Player& player = gs.players[index];
            player.lastControls = {};
            player.prevAction = {};
            player.wasOnGroundDuringStep = player.isOnGround;
            player.obsOnGround = player.isOnGround;
        }
    }
}

bool RLBotBot::HandleExtensionStep(GameState& gs, float curTime, bool& forceInferAction)
{
    RLBotClientExtensionStep step = extension_->Step(gs, indices, curTime);
    if (step.desiredGameState)
        sendDesiredGameState(std::move(*step.desiredGameState));

    if (step.clearControls)
        ClearExtensionControls(step.resetExtensionState);

    if (step.resetTickCounter)
        ticks = 0;

    if (step.resetObservedPlayerState)
        ResetDrillObservedPlayers(gs);

    forceInferAction = forceInferAction || step.forceInferAction;

    return step.consumedPacket;
}

void RLBotBot::update(rlbot::flat::GamePacket const* packet,
    rlbot::flat::BallPrediction const* ballPrediction_) noexcept
{
    // An exception can't leave this function, and RLBot would show only an exit code for one that tried.
    try {
        AnswerPacket(packet, ballPrediction_);
    } catch (const std::exception& error) {
        ExitWithReason(std::string("the bot failed during play: ") + error.what());
    } catch (...) {
        ExitWithReason("the bot failed during play: unknown error");
    }
}

void RLBotBot::AnswerPacket(const rlbot::flat::GamePacket* packet, const rlbot::flat::BallPrediction* ballPrediction) {
    if (capture_)
        capture_->Begin(packet, ballPrediction);

    // Record every return path, including ball-absent replay/teardown packets.
    struct CaptureEnd {
        RLBotCapture* capture;
        RLBotBot& bot;
        ~CaptureEnd() { if (capture) capture->End(bot); }
    } captureEnd{capture_.get(), *this};

    if (!packet || !packet->match_info() || !packet->balls() || packet->balls()->size() == 0) {
        return;
    }

    const float curTime = packet->match_info()->seconds_elapsed();
    const bool wasWaiting = m_waitingForKickoff;
    m_waitingForKickoff = RLBotWaitsForKickoff(packet->match_info()->match_phase(), wasWaiting);

    // Training starts every episode with neutral controls and no history, so nothing carries over a goal or a countdown.
    // The extension resets its own state only inside a callback.
    if (m_waitingForKickoff) {
        if (!wasWaiting) {
            extension_->BeginCallback();
            ResetEpisode();
            extension_->FinishCallback();
        }

        return;
    }

    if (wasWaiting) {
        m_clock.Restart();

        // A kickoff starts with the ball after neither side, and a touch from before it must not change that.
        m_ballTracking.StartKickoff(curTime);
    }

    extension_->BeginCallback();

    const RLBotPacketStep step = m_clock.Advance(packet->match_info()->frame_num());

    // A packet that doesn't continue the previous one starts over, as an episode does.
    if (step.restarted && m_midEpisode)
        ResetEpisode();

    m_midEpisode = true;

    const bool firstPacket = step.restarted;
    const int ticksElapsed = step.ticks;
    const float deltaTime = ticksElapsed * CommonValues::TICK_TIME;

    // Live player counts can differ from spawn or change mid-match, so resolve the routed model every packet.
    bool switchedModel = false;
    bool shadowRebuilt = false;

    if (ctx_->modelRouting) {
        int ownTeamSize = 0;
        int otherTeamSize = 0;

        if (const auto* players = packet->players()) {
            for (const rlbot::flat::PlayerInfo* player : *players) {
                if (player)
                    (player->team() == team ? ownTeamSize : otherTeamSize)++;
            }
        }

        switchedModel = ActivateRoutedModel(m_gameMode, ownTeamSize, otherTeamSize, &shadowRebuilt);
    }

    if (!m_activeRuntime)
        throw std::runtime_error("no policy runtime could be resolved for this match");

    const int tickSkip = std::max(1, m_activeAgent->tickSkip);
    const int actionDelay = std::clamp(m_activeAgent->actionDelay, 0, tickSkip);

    // The game applies controls some ticks after the packet they answer, so a queued action goes out that much sooner.
    const int inputDelay = UpdateInputDelay(packet, step);
    const int sendDelay = RLBotSendDelayTicks(actionDelay, inputDelay);
    ReportInputDelay(inputDelay, actionDelay);

    if (firstPacket)
        ticks = 0;
    else
        ticks += ticksElapsed;

    GameState gs = ToGameState(packet, deltaTime, m_playerTiming, m_ballTracking, m_tileOrder, *extension_, m_gameMode);

    if (m_shadowArena) {
        try {
            m_shadowArena->Update(*packet, gs, ticksElapsed, firstPacket || shadowRebuilt);
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string("the shadow arena failed: ") + error.what());
        }
    }

    bool forceInferAction = switchedModel;
    if (HandleExtensionStep(gs, curTime, forceInferAction))
        return;

    const bool inferAction = forceInferAction || firstPacket || ticks >= tickSkip;
    const bool queuedActionDue = !firstPacket && ticks >= sendDelay;

    if (inferAction)
        ticks = 0;

    // When the game applies the action later than training would, the policy decides on the tick the action will land instead.
    // Skip look-ahead on the first packet or right after a model switch because no controls for the new model are in flight yet.
    const bool lookAhead = m_shadowArena && ctx_->lookAhead && inferAction && !firstPacket && !switchedModel;
    const int lookAheadTicks = lookAhead ? RLBotLookAheadTicks(actionDelay, inputDelay) : 0;

    // A recorded frame describes the packet's tick, so the packet's state is kept beside the one the policy decides on.
    std::optional<GameState> packetState;

    if (lookAheadTicks > 0) {
        packetState = gs;
        LookAhead(gs, *packet, inputDelay, lookAheadTicks);
    }

    if (m_activeAgent->useBallPrediction) {
        if (!m_ballPredArena || m_ballPredArena->gameMode != gs.gameMode) {
            RocketSim::ArenaConfig predictionConfig = {};
            predictionConfig.engine = RocketSim::EngineFromVersion(m_activeAgent->GetBallPredictionEngineVersion());
            m_ballPredArena.reset(RocketSim::Arena::Create(gs.gameMode, predictionConfig));

            m_ballPredTickCount = 0;
        }

        if (!firstPacket)
            m_ballPredTickCount += (std::uint64_t)ticksElapsed;

        m_ballPredArena->tickCount = m_ballPredTickCount;
        m_ballPredArena->ball->SetState(gs.ball);

        // The predicted ball falls through broken tiles and bounces off the edges of the ones beside them.
        SetDropshotFloor(*m_ballPredArena, gs.dropshotTiles);

        gs.lastArena = m_ballPredArena.get();
        gs.lastTickCount = m_ballPredArena->tickCount;

        if (packetState)
            packetState->lastTickCount = m_ballPredArena->tickCount;
    }

    ReportMatch(gs);

    m_activeRuntime->PrepareObservationState(gs);
    RLGC::ActionParser& actionParser = m_activeRuntime->GetActionParser();
    const bool hasOverride = actionParser.HasRuntimeActionOverride();

    // Prepare every controlled car before observing any car.
    // Stable rows keep observations, masks, actions and diagnostics tied to the same player.
    std::vector<unsigned> activeIndices;
    for (unsigned index : indices) {
        if (index < gs.players.size()) {
            activeIndices.push_back(index);
        } else {
            setOutput(index, {});
            m_botState.erase(index);
        }
    }

    std::sort(activeIndices.begin(), activeIndices.end());

    std::unordered_set<unsigned> activatedPendingIndices;
    for (unsigned index : activeIndices) {
        PerBotState& st = m_botState[index];
        bool activatedPendingAction = false;
        if (!st.initialized) {
            st.initialized = true;

            st.action = RLGC::Action{};
            st.controls = RLGC::Action{};
            st.policyControls = RLGC::Action{};
            st.pendingActionMacros.clear();
            st.activeActionMacros.clear();
            st.obsPrevAction = {};
            st.activeMacroIndex = 0;
            st.activeMacroTicksLeft = 0;
            extension_->ResetBot(index);
        }

        if (!firstPacket)
            AdvanceActiveMacros(st, ticksElapsed);

        if (queuedActionDue) {
            const bool hadPendingMacros = !st.pendingActionMacros.empty();
            ActivatePendingMacros(st);
            if (hadPendingMacros) {
                activatedPendingAction = true;
                extension_->ActivatePendingAction(index);
            }
        }

        // An overriding parser chooses this packet's controls only below, so until then the car has the last packet's.
        if (!hasOverride)
            st.controls = st.policyControls;

        Player& localPlayer = gs.players[index];
        localPlayer.lastControls = (CarControls)st.controls;
        localPlayer.prevAction = st.obsPrevAction;

        if (packetState) {
            packetState->players[index].lastControls = localPlayer.lastControls;
            packetState->players[index].prevAction = localPlayer.prevAction;
        }

        if (activatedPendingAction)
            activatedPendingIndices.insert(index);
    }

    const std::vector<int> actions = inferAction ? m_activeRuntime->InferBatch(activeIndices, gs) : std::vector<int>{};

    for (size_t row = 0; row < activeIndices.size(); ++row) {
        const unsigned index = activeIndices[row];
        PerBotState& st = m_botState[index];
        Player& localPlayer = gs.players[index];
        bool activatedPendingAction = activatedPendingIndices.contains(index);
        if (inferAction) {
            const int actionId = actions[row];
            st.action = actionParser.ParseAction(actionId, localPlayer, gs);

            // With an action delay as long as the tick skip, the next decision comes due as this action starts,
            // so its macro lasts no ticks and the action is held until the next one starts.
            const int actionTicks = tickSkip - actionDelay;
            const ActionMacro wholeAction = {st.action, actionTicks};

            if (actionDelay != 0 && actionParser.IsMacroAction(actionId, localPlayer, gs)) {
                RG_LOG("RocketForge RLBot: action macros require actionDelay == 0; falling back to a single parsed action.");
                st.pendingActionMacros = {wholeAction};
            } else if (actionTicks == 0) {
                st.pendingActionMacros = {wholeAction};
            } else {
                st.pendingActionMacros = BuildActionMacros(actionParser, actionId, localPlayer, gs, actionTicks, st.action);

                if (actionDelay != 0 && IsSegmentedActionMacro(st.pendingActionMacros, actionTicks)) {
                    RG_LOG("RocketForge RLBot: action parser returned segmented macros with actionDelay != 0; "
                           "falling back to a single parsed action.");
                    st.pendingActionMacros = {wholeAction};
                }
            }
            st.obsPrevAction = st.pendingActionMacros.empty() ? st.action : st.pendingActionMacros.back().action;
            extension_->RecordInference(index, st.pendingActionMacros, actionId);
        }

        // With nothing left to wait, the action applies on the packet it was decided on.
        if (inferAction && sendDelay == 0) {
            const bool hadPendingMacros = !st.pendingActionMacros.empty();
            ActivatePendingMacros(st);
            if (hadPendingMacros) {
                activatedPendingAction = true;
                extension_->ActivatePendingAction(index);
            }
        }

        const GameState& recordedState = packetState ? *packetState : gs;
        st.controls = st.policyControls;

        if (hasOverride) {
            st.controls = actionParser.OverrideRuntimeAction(st.policyControls, recordedState.players[index], recordedState, ticksElapsed);

            // As in training, the next decision's previous action is what the car really did, once the latest decision applies.
            if (st.pendingActionMacros.empty())
                st.obsPrevAction = st.controls;
        }

        Action c = st.controls;

        if (ctx_->addedInputDelay.longest > 0) {
            // Seeded by the car, so a replay of the match holds each output back as the match did.
            RLBotOutputDelay& outputDelay = m_outputDelays.try_emplace(index, ctx_->addedInputDelay, index).first->second;
            c = outputDelay.Next(packet->match_info()->frame_num(), st.controls);
        }

        setOutput(index, {
            c.throttle,
            c.steer,
            c.pitch,
            c.yaw,
            c.roll,
            c.jump > 0.5f,
            c.boost > 0.5f,
            c.handbrake > 0.5f,
            false,
            });

        // Before any added delay, which the input delay includes.
        st.sent.Sent(packet->match_info()->frame_num(), st.controls);

        const RLBotFrameEvent frame{
            .index = index,
            .player = recordedState.players[index],
            .gameState = recordedState,
            .actionParser = actionParser,
            .selectedAction = st.action,
            .appliedControls = st.controls,
            .prevAction = localPlayer.prevAction,
            .activeActionMacros = st.activeActionMacros,
            .pendingActionMacros = st.pendingActionMacros,
            .activeMacroIndex = st.activeMacroIndex,
            .activeMacroTicksLeft = st.activeMacroTicksLeft,
            .tickSkip = tickSkip,
            .actionDelay = actionDelay,
            .inputDelay = inputDelay,
            .ticksElapsed = ticksElapsed,
            .policyTick = firstPacket || inferAction ? 0 : ticks,
            .secondsElapsed = curTime,
            .gameTimeRemaining = packet->match_info()->game_time_remaining(),
            .matchPhase = (int)packet->match_info()->match_phase(),
            .deltaTime = deltaTime,
            .useGPU = ctx_->useGPU,
            .inferAction = inferAction,
            .activatedPendingAction = activatedPendingAction,
            .frameNum = packet->match_info()->frame_num(),
            .trainingEngineVersion = m_activeAgent->trainingEngineVersion,
        };

        extension_->RecordFrame(frame);
        if (capture_) capture_->Frame(frame);

        if (inferAction)
            extension_->AdvancePolicyStep(index);
    }

    if (inferAction) {
        for (PlayerTimingState& timing : m_playerTiming)
            timing.wasOnGroundDuringStep = false;

        if (m_shadowArena)
            m_shadowArena->StartPolicyStep(lookAheadTicks);
    }

    const unsigned inputDelayCar = InputDelayCar();

    if (ctx_->inputDelay == 0 && std::binary_search(activeIndices.begin(), activeIndices.end(), inputDelayCar))
        m_inputDelay.Sent(packet->match_info()->frame_num(), m_botState[inputDelayCar].controls);

    extension_->FinishCallback();
}
