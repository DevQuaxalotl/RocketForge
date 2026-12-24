#include <gtest/gtest.h>

#include "CustomSimEngine/FlatFieldBackend.h"
#include "TestSupport.h"

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/StateSetters/RandomState.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/GoalReplay/GoalReplay.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketSim/Math.h>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

using namespace RocketForge;
using RocketSim::Team;

namespace {
	constexpr int TICK_SKIP = 8;
	constexpr uint64_t SEED = 5;
	constexpr uint64_t LAYOUT = 1, OTHER_LAYOUT = 2;
	constexpr int MAX_PLAYERS = 3;

	GoalReplayBank::Entry MakeEntry(uint64_t fingerprint) {
		GoalReplayBank::Entry entry;
		entry.snapshot.fingerprint = fingerprint;
		return entry;
	}

	struct NoAction : RLGC::ActionParser {
		RLGC::Action ParseAction(int, const RLGC::Player&, const RLGC::GameState&) override { return {}; }

		int GetActionAmount() override { return 1; }
	};

	/** One arena per case: which cars it holds and what kind of episode its stage setter starts. */
	struct ArenaSetup {
		int blueCars, orangeCars;
		bool kickoff;
	};

	/** An EnvSet whose arenas start as setups describes; the setters, builders and parsers live as long as the fixture. */
	struct GoalReplayEnv {
		std::vector<std::unique_ptr<RLGC::StateSetter>> setters;

		// Padded builders keep each episode's slot orders, so every arena needs its own.
		std::vector<std::unique_ptr<RLGC::DefaultObsPadded>> obsBuilders;
		NoAction parser;
		std::unique_ptr<RLGC::EnvSet> envSet;

		explicit GoalReplayEnv(const std::vector<ArenaSetup>& setups) {
			for (const ArenaSetup& setup : setups) {
				const bool randBallSpeed = true, randCarSpeed = true, carsOnGround = true;
				if (setup.kickoff)
					setters.push_back(std::make_unique<RLGC::KickoffState>());
				else
					setters.push_back(std::make_unique<RLGC::RandomState>(randBallSpeed, randCarSpeed, carsOnGround));

				obsBuilders.push_back(std::make_unique<RLGC::DefaultObsPadded>(MAX_PLAYERS));
			}

			RLGC::EnvSetConfig config = {};
			config.numArenas = static_cast<int>(setups.size());
			config.tickSkip = TICK_SKIP;
			config.actionDelay = TICK_SKIP - 1;
			config.saveRewards = false;
			config.randomSeed = SEED;
			config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
			config.envCreateFn = [&](int index, const RLGC::EnvCreateConfig& create) {
				RLGC::EnvCreateResult result = {};
				result.arena = RocketSim::Arena::Create(create.mode);
				for (int car = 0; car < setups[index].blueCars; car++)
					result.arena->AddCar(Team::BLUE);
				for (int car = 0; car < setups[index].orangeCars; car++)
					result.arena->AddCar(Team::ORANGE);
				result.obsBuilder = obsBuilders[index].get();
				result.actionParser = &parser;
				result.stateSetter = setters[index].get();
				return result;
			};
			envSet = std::make_unique<RLGC::EnvSet>(config);
		}

		/**
		 * Shows replay the arena's steps for the given seconds without simulating them, then a goal that orange concedes.
		 * The tick count gives the lead times, and moving the ball keeps the saves from being duplicates of each other.
		 */
		void PlayToGoal(GoalReplay& replay, int arena, float seconds, bool hasOpponent = false) {
			RocketSim::Arena& simArena = *envSet->arenas[arena];
			const int steps = static_cast<int>(seconds * 120 / TICK_SKIP);
			const bool terminal = false;

			for (int step = 0; step < steps; step++) {
				RocketSim::BallState ball = simArena.ball->GetState();
				ball.pos.x = static_cast<float>(step);
				simArena.ball->SetState(ball);
				simArena.tickCount += TICK_SKIP;
				replay.ObserveStep(arena, std::nullopt, terminal, hasOpponent);
			}

			simArena.tickCount += TICK_SKIP;
			const bool goalEndsEpisode = true;
			replay.ObserveStep(arena, Team::ORANGE, goalEndsEpisode, hasOpponent);
		}

		int BankedStates(const GoalReplay& replay) const {
			int states = 0;
			for (int bucket = 0; bucket < replay.Bank().BucketCount(); bucket++)
				states += replay.Bank().StatesInBucket(bucket);
			return states;
		}
	};
}

TEST(GoalReplayBank, BucketsLeadTimesInHalfOpenRangesWithAClosedLastBucket) {
	const GoalReplayBank bank(GoalReplayConfig{});

	struct Case {
		uint64_t leadTicks;
		int bucket;
	};

	const Case cases[] = {
		{0, -1},
		{359, -1},
		{360, 0},
		{719, 0},
		{720, 1},
		{1439, 2},
		{1440, 3},
		{1800, 3},
		{1801, -1},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.leadTicks);
		EXPECT_EQ(bank.BucketOf(testCase.leadTicks), testCase.bucket);
	}
}

TEST(GoalReplayBank, TurnsAwayStatesOnceABucketIsFull) {
	GoalReplayConfig config;
	config.statesPerBucket = 2;
	GoalReplayBank bank(config);
	const uint64_t now = 0;

	EXPECT_EQ(bank.Admit(LAYOUT, 0, MakeEntry(1), now), GoalReplayBank::AdmitResult::Banked);
	EXPECT_EQ(bank.Admit(LAYOUT, 0, MakeEntry(2), now), GoalReplayBank::AdmitResult::Banked);
	EXPECT_EQ(bank.Admit(LAYOUT, 0, MakeEntry(3), now), GoalReplayBank::AdmitResult::BucketFull);

	// Each bucket of each car layout has its own cap.
	EXPECT_EQ(bank.Admit(LAYOUT, 1, MakeEntry(4), now), GoalReplayBank::AdmitResult::Banked);
	EXPECT_EQ(bank.Admit(OTHER_LAYOUT, 0, MakeEntry(5), now), GoalReplayBank::AdmitResult::Banked);
	EXPECT_EQ(bank.StatesInBucket(0), 3);
}

TEST(GoalReplayBank, RejectsADuplicateOfAStateInAnyBucketOfTheLayout) {
	GoalReplayBank bank(GoalReplayConfig{});
	const uint64_t now = 0;

	EXPECT_EQ(bank.Admit(LAYOUT, 0, MakeEntry(7), now), GoalReplayBank::AdmitResult::Banked);
	EXPECT_EQ(bank.Admit(LAYOUT, 2, MakeEntry(7), now), GoalReplayBank::AdmitResult::Duplicate);
	EXPECT_EQ(bank.Admit(OTHER_LAYOUT, 0, MakeEntry(7), now), GoalReplayBank::AdmitResult::Banked);
}

TEST(GoalReplayBank, DropsStatesPastTheirAgeOrUses) {
	GoalReplayConfig config;
	config.maxAgeTimesteps = 100;
	config.maxUses = 2;
	GoalReplayBank bank(config);

	bank.Admit(LAYOUT, 0, MakeEntry(1), 0);
	bank.Admit(LAYOUT, 0, MakeEntry(2), 50);
	EXPECT_EQ(bank.Expire(100), 0);
	EXPECT_EQ(bank.Expire(101), 1);
	ASSERT_EQ(bank.StatesInBucket(0), 1);

	std::default_random_engine random(SEED);
	RocketSim::Math::ScopedRandEngine scope(random);
	const uint64_t id = bank.Choose(LAYOUT)->id;
	bank.CountUse(LAYOUT, id);
	EXPECT_EQ(bank.StatesInBucket(0), 1);
	bank.CountUse(LAYOUT, id);
	EXPECT_EQ(bank.StatesInBucket(0), 0);
	EXPECT_EQ(bank.Choose(LAYOUT), nullptr);
}

TEST(GoalReplayBank, ChoosesOnlyStatesOfTheArenasCarLayout) {
	GoalReplayBank bank(GoalReplayConfig{});
	bank.Admit(LAYOUT, 3, MakeEntry(1), 0);

	std::default_random_engine random(SEED);
	RocketSim::Math::ScopedRandEngine scope(random);
	EXPECT_EQ(bank.Choose(OTHER_LAYOUT), nullptr);

	// An empty bucket is never chosen, so the one filled bucket always is.
	for (int draw = 0; draw < 20; draw++)
		EXPECT_EQ(bank.Choose(LAYOUT)->snapshot.fingerprint, 1u);
}

TEST(GoalReplay, BanksOneStatePerBucketOnlyFromKickoffEpisodesOfBalancedTeams) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const ArenaSetup balancedKickoff = {1, 1, true}, unbalancedKickoff = {1, 2, true}, balancedScenario = {1, 1, false};
	GoalReplayEnv env({balancedKickoff, unbalancedKickoff, balancedScenario, balancedKickoff});
	GoalReplay replay(*env.envSet, GoalReplayConfig{}, TICK_SKIP, SEED);

	const float episodeSeconds = 16;
	const bool hasOpponent = true;
	for (int arena = 0; arena < 3; arena++)
		env.PlayToGoal(replay, arena, episodeSeconds);
	env.PlayToGoal(replay, 3, episodeSeconds, hasOpponent);
	replay.Commit(0);

	// Saves come every bucket width, so a goal after sixteen seconds has one save in each bucket.
	for (int bucket = 0; bucket < replay.Bank().BucketCount(); bucket++)
		EXPECT_EQ(replay.Bank().StatesInBucket(bucket), 1) << "bucket " << bucket;

	Report report;
	replay.Report(report);
	EXPECT_EQ(report["Goal Replay/Source Goals"], 1);
	EXPECT_EQ(report["Goal Replay/States Banked"], 4);
}

TEST(GoalReplay, ReplaysBankedStatesButNeverBanksFromAReplay) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const ArenaSetup balancedKickoff = {1, 1, true};
	GoalReplayEnv env({balancedKickoff, balancedKickoff});
	GoalReplayConfig config;
	config.replayProbability = 1;
	config.maxUses = 1;
	GoalReplay replay(*env.envSet, config, TICK_SKIP, SEED);

	// Nothing is banked yet, so the reset falls back to the stage's kickoff.
	env.envSet->ResetArena(1);
	EXPECT_EQ(env.envSet->stateSetters[1]->setterType, RLGC::StateSetterType::Kickoff);
	EXPECT_EQ(env.envSet->stateSetters[1]->RestoredSnapshot(), nullptr);

	const float episodeSeconds = 7;
	env.PlayToGoal(replay, 0, episodeSeconds);
	replay.Commit(0);
	const int banked = env.BankedStates(replay);
	ASSERT_GT(banked, 0);

	env.envSet->ResetArena(1);
	RLGC::StateSetter& setter = *env.envSet->stateSetters[1];
	ASSERT_EQ(setter.setterType, RLGC::StateSetterType::GoalReplay);
	ASSERT_NE(setter.RestoredSnapshot(), nullptr);
	EXPECT_TRUE(RLGC::IsNormalGameplayEpisode(setter.setterType));
	EXPECT_EQ(env.envSet->arenas[1]->ball->GetState().pos, setter.RestoredSnapshot()->ball.pos);

	// The replayed episode ends in a goal of its own, which must not bank its lead-up.
	env.PlayToGoal(replay, 1, episodeSeconds);
	replay.Commit(0);
	EXPECT_EQ(env.BankedStates(replay), banked - 1);

	Report report;
	replay.Report(report);
	EXPECT_EQ(report["Goal Replay/Replays Started"], 1);
	EXPECT_EQ(report["Goal Replay/Fallbacks"], 1);
	EXPECT_EQ(report["Goal Replay/Source Goals"], 1);
	EXPECT_EQ(report["Goal Replay/Outcome Same Scorer"], 1);
}

TEST(GoalReplay, PutsTheStageSettersBackWhenItEnds) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const ArenaSetup balancedKickoff = {1, 1, true};
	GoalReplayEnv env({balancedKickoff});
	RLGC::StateSetter* stageSetter = env.envSet->stateSetters[0];
	{
		GoalReplay replay(*env.envSet, GoalReplayConfig{}, TICK_SKIP, SEED);
		EXPECT_NE(env.envSet->stateSetters[0], stageSetter);
	}

	EXPECT_EQ(env.envSet->stateSetters[0], stageSetter);
}

TEST(GoalReplayConfig, RejectsSettingsAndEnginesItCantReplayExactly) {
	struct Case {
		const char* label;
		void (*change)(LearnerConfig&);
		bool valid;
	};

	const Case cases[] = {
		{"defaults", [](LearnerConfig&) {}, true},
		{"v3", [](LearnerConfig& config) { config.engine = RocketSim::EngineId::V3; }, true},
		{
			"hoops on v3",
			[](LearnerConfig& config) {
				config.engine = RocketSim::EngineId::V3;
				config.gameMode = static_cast<uint8_t>(RocketSim::GameMode::HOOPS);
			},
			true,
		},
		{
			"custom engine without exact snapshot",
			[](LearnerConfig& config) { config.engine = static_cast<RocketSim::EngineId>(ForgeTests::FlatFieldBackend::ENGINE_ID); },
			false,
		},
		{"dropshot", [](LearnerConfig& config) { config.gameMode = static_cast<uint8_t>(RocketSim::GameMode::DROPSHOT); }, false},
		{"bucket shorter than a step", [](LearnerConfig& config) { config.rollout.useGoalReplay->bucketSeconds = 0.05f; }, false},
		{"probability above one", [](LearnerConfig& config) { config.rollout.useGoalReplay->replayProbability = 1.5f; }, false},
		{"no buckets", [](LearnerConfig& config) { config.rollout.useGoalReplay->bucketCount = 0; }, false},
		{"no uses", [](LearnerConfig& config) { config.rollout.useGoalReplay->maxUses = 0; }, false},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		LearnerConfig config;
		config.rollout.useGoalReplay = true;
		testCase.change(config);
		EXPECT_EQ(StageAlgorithmValidationError(config) == nullptr, testCase.valid);
	}

	LearnerConfig custom;
	custom.engine = static_cast<RocketSim::EngineId>(ForgeTests::FlatFieldBackend::ENGINE_ID);
	EXPECT_EQ(StageAlgorithmValidationError(custom), nullptr) << "goal replay is off, so the custom engine is fine";
	custom.rollout.useGoalReplay = true;
	EXPECT_NE(StageAlgorithmValidationError(custom), nullptr);
}

TEST(GoalReplay, ReplaysV3HoopsEpisodesExactly) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);
	ROCKETFORGE_REQUIRE_HOOPS_MESHES();

	struct DriveAction : RLGC::ActionParser {
		RLGC::Action ParseAction(int, const RLGC::Player&, const RLGC::GameState&) override {
			RLGC::Action action = {};
			action.throttle = 1;
			action.steer = 0.25f;
			return action;
		}

		int GetActionAmount() override { return 1; }
	};

	struct StepSample {
		RocketSim::Vec ballPos;
		RocketSim::Vec ballVel;
		RocketSim::Vec bluePos;
		RocketSim::Vec orangePos;
	};

	std::vector<std::unique_ptr<RLGC::StateSetter>> setters;
	std::vector<std::unique_ptr<RocketForge::EntityObs>> obsBuilders;
	DriveAction parser;

	for (int i = 0; i < 2; i++) {
		setters.push_back(std::make_unique<RLGC::KickoffState>());
		obsBuilders.push_back(std::make_unique<RocketForge::EntityObs>(2));
	}

	RLGC::EnvSetConfig config = {};
	config.numArenas = 2;
	config.tickSkip = TICK_SKIP;
	config.actionDelay = TICK_SKIP - 1;
	config.saveRewards = false;
	config.randomSeed = SEED;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, static_cast<uint8_t>(RocketSim::GameMode::HOOPS));
	config.envCreateCfg.engine = RocketSim::EngineId::V3;
	config.envCreateFn = [&](int index, const RLGC::EnvCreateConfig& create) {
		RocketSim::ArenaConfig arenaConfig;
		arenaConfig.engine = create.engine;

		RLGC::EnvCreateResult result = {};
		result.arena = RocketSim::Arena::Create(create.mode, arenaConfig);
		result.arena->AddCar(Team::BLUE);
		result.arena->AddCar(Team::ORANGE);
		result.obsBuilder = obsBuilders[index].get();
		result.actionParser = &parser;
		result.stateSetter = setters[index].get();
		return result;
	};

	RLGC::EnvSet envSet(config);
	GoalReplayConfig replayConfig;
	replayConfig.replayProbability = 1;
	GoalReplay replay(envSet, replayConfig, TICK_SKIP, SEED);

	RocketSim::Arena& source = *envSet.arenas[0];
	const RLGC::IList actions(envSet.state.numPlayers, 0);
	const bool async = false, terminal = false, hasOpponent = false, goalEndsEpisode = true;
	const int steps = 7 * 120 / TICK_SKIP;

	const auto sampleArena = [](RocketSim::Arena& arena) {
		const RocketSim::BallState ball = arena.ball->GetState();
		return StepSample{
			ball.pos,
			ball.vel,
			arena.GetCars()[0]->GetState().pos,
			arena.GetCars()[1]->GetState().pos,
		};
	};

	std::unordered_map<uint64_t, StepSample> recorded;
	for (int step = 0; step < steps; step++) {
		envSet.StepFirstHalf(async);
		envSet.StepSecondHalf(actions, async);
		recorded[source.tickCount] = sampleArena(source);
		replay.ObserveStep(0, std::nullopt, terminal, hasOpponent);
	}

	envSet.StepFirstHalf(async);
	envSet.StepSecondHalf(actions, async);
	recorded[source.tickCount] = sampleArena(source);
	replay.ObserveStep(0, Team::ORANGE, goalEndsEpisode, hasOpponent);
	replay.Commit(0);

	envSet.ResetArena(1);
	RLGC::StateSetter& setter = *envSet.stateSetters[1];
	ASSERT_EQ(setter.setterType, RLGC::StateSetterType::GoalReplay);
	const RLGC::ArenaSnapshot* restored = setter.RestoredSnapshot();
	ASSERT_NE(restored, nullptr);
	ASSERT_NE(restored->backendSnapshot, nullptr);
	EXPECT_EQ(envSet.arenas[1]->ball->GetState().pos, restored->ball.pos);

	// Stepping the restored arena through EnvSet must reproduce the source trajectory step for step.
	constexpr int VERIFY_STEPS = 20;
	for (int step = 1; step <= VERIFY_STEPS; step++) {
		envSet.StepFirstHalf(async);
		envSet.StepSecondHalf(actions, async);

		const uint64_t expectedTick = restored->tickCount + static_cast<uint64_t>(step * TICK_SKIP);
		const auto it = recorded.find(expectedTick);
		ASSERT_NE(it, recorded.end()) << "missing recorded tick " << expectedTick;

		const StepSample actual = sampleArena(*envSet.arenas[1]);
		EXPECT_EQ(actual.ballPos, it->second.ballPos) << "step " << step;
		EXPECT_EQ(actual.ballVel, it->second.ballVel) << "step " << step;
		EXPECT_EQ(actual.bluePos, it->second.bluePos) << "step " << step;
		EXPECT_EQ(actual.orangePos, it->second.orangePos) << "step " << step;
	}
}
