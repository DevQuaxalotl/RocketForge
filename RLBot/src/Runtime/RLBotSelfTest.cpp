#include "RLBotSelfTest.h"
#include "RLBotClient.h"
#include "RLBotPacketConversion.h"
#include "RLBotTiming.h"

#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Framework.h>
#include <RocketForgeInference/Inference/InferUnit.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketSim/Arena.h>
#include <RocketSim/Engine.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace RLGC;
using Clock = std::chrono::steady_clock;

namespace {
    /** A kickoff starts play every this many ticks, and after each goal. */
    constexpr int EPISODE_TICKS = 600;

    constexpr double TICK_MILLISECONDS = CommonValues::TICK_TIME * 1000.;

    /** Matches up to this many cars a side are common enough to warn about when a multi-mode bot's model for one can't play it. */
    constexpr int LARGEST_COMMON_TEAM = 3;

    /** A game mode and the team sizes, as the bot's own team sees them. */
    struct Matchup {
        RocketSim::GameMode mode;
        int ownTeamSize;
        int otherTeamSize;

        std::strong_ordering operator<=>(const Matchup&) const = default;

        std::string Sizes() const { return std::to_string(ownTeamSize) + "v" + std::to_string(otherTeamSize); }
    };

    /** One matchup to play, and the agent and model that play it. */
    struct PlannedMatch {
        Matchup matchup;
        std::shared_ptr<const Agent> agent;

        /** Names the routed model in results; empty for a bot with one model. */
        std::string modelLabel;

        std::string Name() const {
            if (modelLabel.empty())
                return matchup.Sizes();

            return RocketForge::FormatGameModeName(matchup.mode) + " " + matchup.Sizes() + " with '" + modelLabel + "'";
        }
    };

    struct MatchPlan {
        std::vector<PlannedMatch> matches;

        /** Matches the bot can't play, and models that no match goes to. */
        std::vector<std::string> warnings;
    };

    /** What one match's decisions looked like, filled in by every bot that plays it. */
    struct PolicyLog {
        int decisions = 0;
        double milliseconds = 0;
        std::set<int> actions;

        /** The first thing wrong with the policy's input or output; empty while there is nothing. */
        std::string problem;
    };

    /** Notes the policy's decisions in a PolicyLog. */
    class SelfTestExtension final : public RLBotClientExtension, public RLBotPolicyObserver {
    public:
        /** checkNumbers also looks for observations and network outputs that aren't numbers, which runs the network a second time. */
        SelfTestExtension(PolicyLog& log, bool checkNumbers) : _log(log), _checkNumbers(checkNumbers) {}

        RLBotPolicyObserver* GetPolicyObserver() override { return this; }
        bool CapturePolicyDiagnostics() const override { return _checkNumbers; }
        void OnPolicyRuntimeReady(double) override {}

        void OnPolicyInference(int actionId, double inferenceMicros, const RocketForge::InferUnit& inferUnit) override {
            Note({actionId}, inferenceMicros, inferUnit);
        }

        void OnPolicyBatchInference(
            const std::vector<unsigned>& indices,
            const std::vector<int>& actions,
            double inferenceMicros,
            const RocketForge::InferUnit& inferUnit
        ) override {
            Note(actions, inferenceMicros, inferUnit);
        }

    private:
        void Note(const std::vector<int>& actions, double inferenceMicros, const RocketForge::InferUnit& inferUnit) {
            _log.decisions++;
            _log.milliseconds += inferenceMicros / 1000;
            _log.actions.insert(actions.begin(), actions.end());

            if (_checkNumbers && _log.problem.empty())
                _log.problem = FindProblem(inferUnit);
        }

        static std::string FindProblem(const RocketForge::InferUnit& inferUnit) {
            const std::vector<float>& obs = inferUnit.lastObs;

            for (size_t i = 0; i < obs.size(); i++) {
                if (!std::isfinite(obs[i]))
                    return "value " + std::to_string(i % inferUnit.obsSize) + " of the observation isn't a finite number";
            }

            // The network's own output, because the action probabilities turn one that isn't a number into a usable one.
            const torch::NoGradGuard noGrad;
            const RocketForge::NetworkSet& models = *inferUnit.models;
            const torch::Tensor rows = torch::tensor(obs).reshape({inferUnit.lastBatchSize, inferUnit.obsSize}).to(models.Policy().device);
            const torch::Tensor logits = models.Policy().Forward(models.SharedFeatures(rows));

            if (!logits.isfinite().all().item<bool>())
                return "the network's output isn't a finite number, so the model is damaged or its training diverged";

            return "";
        }

        PolicyLog& _log;
        bool _checkNumbers;
    };

    /** How long the bot took over the packets of one match, in milliseconds. */
    struct MatchTimes {
        /** Whole packets the policy decided on, and the policy's share of each. */
        std::vector<double> decisions;
        std::vector<double> policy;

        /** Packets between decisions. */
        std::vector<double> others;
    };

    struct MatchResult {
        PolicyLog log;
        MatchTimes times;
    };

    /** The value that fraction of values are at or below. */
    double Percentile(std::vector<double> values, double fraction) {
        if (values.empty())
            return 0;

        const size_t index = std::min((size_t)(fraction * values.size()), values.size() - 1);
        std::ranges::nth_element(values, values.begin() + index);

        return values[index];
    }

    double Median(const std::vector<double>& values) {
        return Percentile(values, 0.5);
    }

    /** Every even team size a bot with one model was built for, in its own game mode. */
    MatchPlan PlanTeamSizes(const std::shared_ptr<const Agent>& agent) {
        MatchPlan plan;

        for (int teamSize = 1; teamSize <= agent->maxTeamSize; teamSize++)
            plan.matches.push_back({.matchup = {agent->gameMode, teamSize, teamSize}, .agent = agent});

        return plan;
    }

    std::string DescribeSizeLimit(const RLBotResolvedModel& model) {
        return "'" + model.label + "', which was built for teams of up to " + std::to_string(model.agent->maxTeamSize);
    }

    /**
     * Every matchup the routes name, with each open side filled in up to the size the route's model was built for,
     * and the default model's even team sizes.
     * A route with both sides open gives even sizes only.
     * A route for any game mode is played in its model's own.
     * Throws when a route names a team its model wasn't built for.
     */
    MatchPlan PlanRoutedMatches(const SharedBotContext& context) {
        // The default model plays whatever no route matches, as a route for any match would.
        std::vector<RocketForge::RLBotModelRoute> routes = context.modelRouting->routes;
        routes.push_back({.modelId = context.modelRouting->defaultModelId});

        // A set, because several routes can lead to the same match.
        std::set<Matchup> matchups;

        for (const RocketForge::RLBotModelRoute& route : routes) {
            const RLBotResolvedModel& model = context.routedModels.at(route.modelId);
            const int maxTeamSize = model.agent->maxTeamSize;
            const RocketSim::GameMode mode = route.gameMode.value_or(model.agent->gameMode);

            if (std::max(route.ownTeamSize, route.otherTeamSize) > maxTeamSize)
                throw std::runtime_error("the route " + route.DescribeMatchup() + " names " + DescribeSizeLimit(model));

            for (int size = 1; size <= maxTeamSize; size++) {
                const int ownTeamSize = route.ownTeamSize > 0 ? route.ownTeamSize : size;
                const int otherTeamSize = route.otherTeamSize > 0 ? route.otherTeamSize : size;
                matchups.insert({mode, ownTeamSize, otherTeamSize});
            }
        }

        std::set<Matchup> withCommonSizes = matchups;

        for (const Matchup& matchup : matchups) {
            for (int size = 1; size <= LARGEST_COMMON_TEAM; size++)
                withCommonSizes.insert({matchup.mode, size, size});
        }

        MatchPlan plan;
        std::set<std::string> plannedIds;

        for (const Matchup& matchup : withCommonSizes) {
            // A more specific route can give the match to another model than the route that listed it.
            const RLBotResolvedModel& model = *context.ResolveModel(matchup.mode, matchup.ownTeamSize, matchup.otherTeamSize);

            if (std::max(matchup.ownTeamSize, matchup.otherTeamSize) > model.agent->maxTeamSize) {
                const std::string match = RocketForge::FormatGameModeName(matchup.mode) + " " + matchup.Sizes();
                plan.warnings.push_back(match + " goes to " + DescribeSizeLimit(model));
            } else if (matchups.contains(matchup)) {
                plan.matches.push_back({.matchup = matchup, .agent = model.agent, .modelLabel = model.label});
                plannedIds.insert(model.id);
            }
        }

        // More specific or earlier routes can take every match a model was listed for, though it may still play in another game mode.
        for (const RocketForge::RLBotModelEntry& entry : context.modelRouting->models) {
            if (!plannedIds.contains(entry.id))
                plan.warnings.push_back(
                    "'" + context.routedModels.at(entry.id).label + "' wasn't tested, because no match here goes to it"
                );
        }

        return plan;
    }

    void LogWarnings(const MatchPlan& plan, const std::string& testName) {
        for (const std::string& warning : plan.warnings)
            RG_LOG("RocketForge RLBot: " << testName << ": warning: " << warning);
    }

    void RequireUsableControls(const Action& controls, unsigned car) {
        for (float axis : {controls.throttle, controls.steer, controls.pitch, controls.yaw, controls.roll}) {
            if (!std::isfinite(axis) || std::abs(axis) > 1.f)
                throw std::runtime_error("car " + std::to_string(car) + " got a control of " + std::to_string(axis) + ", outside -1 to 1");
        }
    }

    int TeamSize(const Matchup& matchup, RocketSim::Team botTeam, RocketSim::Team team) {
        return team == botTeam ? matchup.ownTeamSize : matchup.otherTeamSize;
    }

    std::unique_ptr<RocketSim::Arena> MakeArena(const PlannedMatch& match, RocketSim::Team botTeam) {
        RocketSim::ArenaConfig config = {};
        config.engine = RocketSim::EngineFromVersion(match.agent->trainingEngineVersion);

        std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(match.matchup.mode, config));
        if (!arena)
            throw std::runtime_error("the simulator can't make an arena for " + match.Name());

        for (RocketSim::Team team : {RocketSim::Team::BLUE, RocketSim::Team::ORANGE}) {
            for (int i = 0; i < TeamSize(match.matchup, botTeam, team); i++)
                arena->AddCar(team, match.agent->carConfig);
        }

        return arena;
    }

    /** Values in the observation of the bot's first car. */
    int MatchObservationSize(const PlannedMatch& match) {
        const std::unique_ptr<RocketSim::Arena> arena = MakeArena(match, RocketSim::Team::BLUE);
        const GameState state(arena.get());
        const std::unique_ptr<ObsBuilder> obsBuilder(match.agent->MakeConfiguredObsBuilder());
        obsBuilder->Reset(state);

        return (int)obsBuilder->BuildObs(state.players.front(), state).size();
    }

    /** Replaces each match whose observation isn't the size its model reads, as without padding for missing cars, with a warning. */
    void SkipOtherObservationSizes(MatchPlan& plan) {
        std::erase_if(plan.matches, [&](const PlannedMatch& match) {
            const int size = MatchObservationSize(match);
            const int modelSize = match.agent->GetObsSize();

            if (size == modelSize)
                return false;

            plan.warnings.push_back(
                match.Name() + " wasn't tested, because its observation has " + std::to_string(size) + " values and the model reads " +
                std::to_string(modelSize) + ", so the bot can't play it"
            );

            return true;
        });
    }

    /** The match as RLBot announces it, which is what the runner picks a routed model from. */
    flatbuffers::DetachedBuffer PackMatchConfiguration(const Matchup& matchup, RocketSim::Team botTeam) {
        rlbot::flat::MatchConfigurationT configuration;
        configuration.game_mode = ToRLBotGameMode(matchup.mode);

        for (RocketSim::Team team : {RocketSim::Team::BLUE, RocketSim::Team::ORANGE}) {
            for (int i = 0; i < TeamSize(matchup, botTeam, team); i++) {
                std::unique_ptr<rlbot::flat::PlayerConfigurationT> player = std::make_unique<rlbot::flat::PlayerConfigurationT>();
                player->team = (uint32_t)team;

                // The runner doesn't read it, but RLBot's format requires one.
                player->variety.Set(rlbot::flat::HumanT{});
                configuration.player_configurations.push_back(std::move(player));
            }
        }

        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(rlbot::flat::MatchConfiguration::Pack(builder, &configuration));

        return builder.Release();
    }

    /** One team's bots, as RLBot would start them: one for the whole team with team batching, else one for each car. */
    std::vector<std::unique_ptr<RLBotBot>> MakeBots(
        const std::shared_ptr<const SharedBotContext>& context,
        const Matchup& matchup,
        RocketSim::Team team,
        const std::vector<unsigned>& cars
    ) {
        const std::string name = "self test";
        std::vector<std::unique_ptr<RLBotBot>> bots;

        if (context->teamBatching) {
            const std::unordered_set<unsigned> wholeTeam(cars.begin(), cars.end());
            bots.push_back(std::make_unique<RLBotBot>(wholeTeam, (unsigned)team, name, context));
        } else {
            for (unsigned car : cars)
                bots.push_back(std::make_unique<RLBotBot>(std::unordered_set<unsigned>{car}, (unsigned)team, name, context));
        }

        const rlbot::flat::ControllableTeamInfo* noTeamInfo = nullptr;
        const rlbot::flat::FieldInfo* noFieldInfo = nullptr;

        // Without a match configuration the bot plays the agent's own game mode.
        const rlbot::flat::MatchConfiguration* configuration = nullptr;
        flatbuffers::DetachedBuffer buffer;

        if (context->modelRouting) {
            buffer = PackMatchConfiguration(matchup, team);
            configuration = flatbuffers::GetRoot<rlbot::flat::MatchConfiguration>(buffer.data());
        }

        for (std::unique_ptr<RLBotBot>& bot : bots)
            bot->initialize(noTeamInfo, noFieldInfo, configuration);

        return bots;
    }

    /** Blocks this thread between packets, as a bot's thread does in a match, so the timings include the machine waking up again. */
    class PacketWait {
    public:
        PacketWait() = default;
        PacketWait(const PacketWait&) = delete;
        PacketWait& operator=(const PacketWait&) = delete;

#ifdef _WIN32
        ~PacketWait() {
            if (_timer)
                CloseHandle(_timer);
        }
#endif

        void Until(Clock::time_point time) {
            for (Clock::duration left = time - Clock::now(); left > Clock::duration::zero(); left = time - Clock::now())
                Block(left);
        }

    private:
#ifdef _WIN32
        void Block(Clock::duration duration) {
            using TimerTicks = std::chrono::duration<LONGLONG, std::ratio<1, 10'000'000>>;

            // A negative time counts from now.
            LARGE_INTEGER due = {};
            due.QuadPart = -std::max<LONGLONG>(std::chrono::duration_cast<TimerTicks>(duration).count(), 1);

            if (_timer && SetWaitableTimer(_timer, &due, 0, nullptr, nullptr, FALSE))
                WaitForSingleObject(_timer, INFINITE);
            else
                std::this_thread::sleep_for(duration);
        }

        // An ordinary sleep can last two of the game's ticks.
        HANDLE _timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#else
        void Block(Clock::duration duration) { std::this_thread::sleep_for(duration); }
#endif
    };

    /** Plays the bot as team against cars that only drive forward. */
    MatchResult PlayMatch(
        const SharedBotContext& settings,
        const PlannedMatch& match,
        RocketSim::Team team,
        RLBotSelfTestMode mode,
        int matchTicks
    ) {
        const bool checkNumbers = mode == RLBotSelfTestMode::CHECK;
        const std::chrono::duration<double, std::milli> tickMilliseconds(TICK_MILLISECONDS);
        const Clock::duration tickTime = std::chrono::duration_cast<Clock::duration>(tickMilliseconds);

        MatchResult result;
        const std::shared_ptr<SharedBotContext> context = std::make_shared<SharedBotContext>(settings);
        context->extensionFactory = [&](unsigned, const std::unordered_set<unsigned>&) {
            return std::make_unique<SelfTestExtension>(result.log, checkNumbers);
        };

        const std::unique_ptr<RocketSim::Arena> arena = MakeArena(match, team);
        const std::vector<RocketSim::Car*>& cars = arena->GetCars();

        std::vector<unsigned> botCars;

        for (unsigned car = 0; car < cars.size(); car++) {
            if (cars[car]->team == team)
                botCars.push_back(car);
        }

        const std::vector<std::unique_ptr<RLBotBot>> bots = MakeBots(context, match.matchup, team, botCars);
        uint32_t frame = 0;

        // Returns how long the bots took over the packet, in milliseconds.
        const auto sendPacket = [&](rlbot::flat::MatchPhase phase) {
            const flatbuffers::DetachedBuffer buffer = PackRLBotPacket(ToRLBotPacket(*arena, frame, phase));
            const rlbot::flat::GamePacket* packet = flatbuffers::GetRoot<rlbot::flat::GamePacket>(buffer.data());
            frame++;

            const rlbot::flat::BallPrediction* noPrediction = nullptr;
            const Clock::time_point start = Clock::now();
            for (const std::unique_ptr<RLBotBot>& bot : bots)
                bot->update(packet, noPrediction);

            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };

        PacketWait packetWait;
        Clock::time_point nextPacket = Clock::now();

        for (int tick = 0; tick < matchTicks; tick++) {
            if (tick % EPISODE_TICKS == 0 || arena->IsBallScored()) {
                arena->ResetToRandomKickoff(tick);
                for (RocketSim::Car* car : cars)
                    car->controls = {};

                sendPacket(rlbot::flat::MatchPhase::Countdown);
            }

            if (mode == RLBotSelfTestMode::BENCH) {
                packetWait.Until(nextPacket);

                // A bot that is late skips packets in a match, so the next ones aren't sent early to catch up.
                nextPacket = std::max(nextPacket + tickTime, Clock::now());
            }

            const int decisionsBefore = result.log.decisions;
            const double policyBefore = result.log.milliseconds;
            const double milliseconds = sendPacket(rlbot::flat::MatchPhase::Active);

            if (result.log.decisions > decisionsBefore) {
                result.times.decisions.push_back(milliseconds);
                result.times.policy.push_back(result.log.milliseconds - policyBefore);
            } else {
                result.times.others.push_back(milliseconds);
            }

            for (RocketSim::Car* car : cars)
                car->controls.throttle = 1.f;

            for (size_t i = 0; i < botCars.size(); i++) {
                const unsigned car = botCars[i];
                const rlbot::flat::ControllerState output = bots[context->teamBatching ? 0 : i]->getOutput(car);
                const Action controls = ToAction(&output);
                RequireUsableControls(controls, car);
                cars[car]->controls = static_cast<RocketSim::CarControls>(controls);
            }

            arena->Step();
        }

        return result;
    }

    void RunCheck(const SharedBotContext& context, const MatchPlan& plan, int matchTicks) {
        for (const PlannedMatch& planned : plan.matches) {
            const int actionAmount = std::unique_ptr<ActionParser>(planned.agent->MakeActionParser())->GetActionAmount();
            int decisions = 0;
            std::set<int> actions;

            for (RocketSim::Team team : {RocketSim::Team::BLUE, RocketSim::Team::ORANGE}) {
                const PolicyLog log = PlayMatch(context, planned, team, RLBotSelfTestMode::CHECK, matchTicks / 2).log;
                const std::string match = planned.Name() + (team == RocketSim::Team::BLUE ? " as blue" : " as orange");

                if (log.decisions == 0)
                    throw std::runtime_error("the policy made no decision in " + match);

                if (!log.problem.empty())
                    throw std::runtime_error("in " + match + ", " + log.problem);

                decisions += log.decisions;
                actions.insert(log.actions.begin(), log.actions.end());
            }

            RG_LOG(
                "RocketForge RLBot: check: " << planned.Name() << " played " << matchTicks / CommonValues::TICKS_PER_SECOND
                                             << " s of game time as blue and orange, " << decisions << " decisions using " << actions.size()
                                             << " of " << actionAmount << " actions"
            );
        }

        LogWarnings(plan, "check");
        RG_LOG("RocketForge RLBot: check passed");
    }

    /** Ticks from the packet a decision answers until its action is due to go out, and at least the one until the next packet. */
    int DecisionTicks(const SharedBotContext& context, const Agent& agent) {
        // The simulated match applies an output on the next tick, which the runner counts as a delay of 1.
        const int gameDelay = context.inputDelay > 0 ? context.inputDelay : 1;
        const int tickSkip = std::max(1, agent.tickSkip);
        const int actionDelay = std::clamp(agent.actionDelay, 0, tickSkip);

        return std::max(1, RLBotSendDelayTicks(actionDelay, gameDelay + context.addedInputDelay.longest));
    }

    std::string FormatMilliseconds(double milliseconds) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.2f", milliseconds);

        return text;
    }

    void RunBench(const SharedBotContext& context, const MatchPlan& plan, int matchTicks) {
        struct Row {
            std::string match;
            MatchTimes times;
            double decisionMilliseconds;
        };

        // Collected first, so what the bots log while they start doesn't split the table.
        std::vector<Row> rows;
        size_t nameWidth = 6;

        // One line for each model, because each has its own action delay.
        std::set<std::string> dueTimes;

        for (const PlannedMatch& planned : plan.matches) {
            const MatchResult result = PlayMatch(context, planned, RocketSim::Team::BLUE, RLBotSelfTestMode::BENCH, matchTicks);
            const int decisionTicks = DecisionTicks(context, *planned.agent);
            const double decisionMilliseconds = decisionTicks * TICK_MILLISECONDS;

            rows.push_back({planned.Name(), result.times, decisionMilliseconds});
            nameWidth = std::max(nameWidth, planned.Name().size());

            const std::string model = planned.modelLabel.empty() ? "" : " with '" + planned.modelLabel + "'";
            dueTimes.insert(
                "An action" + model + " is due " + FormatMilliseconds(decisionMilliseconds) + " ms (" + std::to_string(decisionTicks) +
                " tick(s)) after the packet it answers"
            );
        }

        LogWarnings(plan, "bench");
        std::string slowMatches;

        std::printf("\nMilliseconds to answer a packet\n");
        std::printf(
            "%-*s %10s %10s %10s %10s %12s %12s\n",
            (int)nameWidth,
            "match",
            "decision",
            "95%",
            "slowest",
            "policy",
            "no decision",
            "late"
        );

        for (const Row& row : rows) {
            const std::vector<double>& decisions = row.times.decisions;
            const double percentile95 = Percentile(decisions, 0.95);
            const double slowest = Percentile(decisions, 1);
            const long long late = std::ranges::count_if(decisions, [&](double time) { return time > row.decisionMilliseconds; });
            const std::string lateOfAll = context.teamBatching ? std::to_string(late) + " of " + std::to_string(decisions.size()) : "-";
            const std::string noDecision = row.times.others.empty() ? "-" : FormatMilliseconds(Median(row.times.others));

            if (percentile95 > row.decisionMilliseconds)
                slowMatches += (slowMatches.empty() ? "" : ", ") + row.match;

            std::printf(
                "%-*s %10.2f %10.2f %10.2f %10.2f %12s %12s\n",
                (int)nameWidth,
                row.match.c_str(),
                Median(decisions),
                percentile95,
                slowest,
                Median(row.times.policy),
                noDecision.c_str(),
                lateOfAll.c_str()
            );
        }

        std::printf("decision, policy and no decision are medians; policy is the network's part of a decision\n");

        // In a match each car then has a thread of its own, so the total here is neither what one car takes nor what the team does.
        if (!context.teamBatching) {
            std::printf("Without team batching a decision is every car's time added up, though in a match the cars decide side by side\n");
            return;
        }

        for (const std::string& dueTime : dueTimes)
            std::printf("%s\n", dueTime.c_str());

        if (!slowMatches.empty())
            std::printf("Decisions often take longer than that in %s, so their actions would reach the game late\n", slowMatches.c_str());
        else
            std::printf("Decisions are ready in time here; in a match, Rocket League uses the same machine\n");
    }
}

void RunRLBotSelfTest(const SharedBotContext& context, RLBotSelfTestMode mode, int matchTicks) {
    MatchPlan plan = context.modelRouting ? PlanRoutedMatches(context) : PlanTeamSizes(context.agent);
    if (plan.matches.empty())
        throw std::runtime_error("the agent's maxTeamSize is below 1, so there is no match to play");

    SkipOtherObservationSizes(plan);
    if (plan.matches.empty())
        throw std::runtime_error("the bot can't play any match: " + plan.warnings.back());

    if (mode == RLBotSelfTestMode::CHECK)
        RunCheck(context, plan, matchTicks);
    else
        RunBench(context, plan, matchTicks);
}
