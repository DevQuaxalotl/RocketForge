#include <gtest/gtest.h>

#include "TestSupport.h"
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Learner.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

using namespace RocketForge;

namespace {
	enum class StatsCase {
		// A scalar critic with return standardization, a goal critic, HL-Gauss, PFSP, adaptive weights and a scheduled policy LR.
		ScalarCritic,

		// A per-reward critic, which saves PopArt value heads instead of return statistics.
		DecomposedCritic
	};

	const char* FixtureName(StatsCase statsCase) {
		return statsCase == StatsCase::ScalarCritic ? "scalar_critic.json" : "decomposed_critic.json";
	}

	std::filesystem::path FixturePath(StatsCase statsCase) {
		return std::filesystem::path(FORGE_SOURCE_DIR) / "ForgeTrainingTests" / "fixtures" / "running_stats" / FixtureName(statsCase);
	}

	class FixedRun final : public MetricSink {
	public:
		const std::string& RunId() const override { return _id; }

		bool Send(const Report&) override { return false; }

	private:
		const std::string _id = "fixture-run";
	};

	LearnerConfig MakeConfig(StatsCase statsCase, const std::filesystem::path& root) {
		LearnerConfig config;
		config.compute.deviceType = LearnerDeviceType::CPU;
		config.numGames = 8;
		config.randomSeed = 7;
		config.tsPerSave = 0;
		config.obsStandardization.enabled = true;
		config.skillTracker.enabled = false;
		config.rollout.timestepsPerIteration = config.rollout.batchSize = 64;
		config.rollout.microBatchSize = 32;
		config.PPO().epochs = 1;
		config.PPO().useEntropyController = true;
		config.networks.policy.layerSizes = config.networks.critic.layerSizes = {8};
		config.networks.sharedHead.layerSizes = {8};
		config.networks.sharedHead.addOutputLayer = false;
		config.runtime.checkpointFolder.clear();
		config.runtime.stopAfterIterations = 2;
		config.critic.networkCount = 2;

		config.runtime.openMetricSink = [](const MetricRun&) { return std::make_unique<FixedRun>(); };

		if (statsCase == StatsCase::ScalarCritic) {
			const uint64_t rampEnd = 1'000'000;
			config.training.policy.learningRate = ScheduledFloat::Ramp(ScheduleShape::LINEAR, 3e-4f, 1e-4f, 0, rampEnd);
			config.opponents.trainAgainstRecentVersions = true;
			config.opponents.trainAgainstRecentPercent = 1;
			config.opponents.recentSampling = RecentOpponentSampling::Hard;
			config.runtime.recentPolicyVersionsFolder = root / "versions";
			config.critic.useHlGauss.emplace();
			config.PPO().useReachability.emplace();
		} else {
			config.critic.decomposed.enabled = true;
			config.critic.useHlGauss.reset();
			config.PPO().useGoalCritic.reset();
			config.policyUpdate.normalizeAdvantages = true;
		}

		return config;
	}

	RLGC::EnvCreateResult MakeEnv(int, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
		env.arena->AddCar(RocketSim::Team::BLUE);
		env.arena->AddCar(RocketSim::Team::ORANGE);

		env.obsBuilder = new RLGC::DefaultObsPadded(1);
		env.actionParser = new RLGC::DefaultAction;
		env.stateSetter = new RLGC::KickoffState;

		const float targetReward = 0.02f, minWeight = 0.5f, maxWeight = 60.f;
		env.rewards = {
			{new RLGC::GoalReward, 1.f, RLGC::AdaptiveWeightSettings::TargetReward(targetReward, minWeight, maxWeight)},
			{new RLGC::VelocityPlayerToBallReward, 0.1f},
		};

		return env;
	}

	std::string ReadText(const std::filesystem::path& path) {
		std::ifstream file(path);
		std::stringstream text;
		text << file.rdbuf();
		return text.str();
	}

	nlohmann::json ReadJson(const std::filesystem::path& path) {
		std::ifstream file(path);
		return nlohmann::json::parse(file);
	}

	// The JSON text Learner::SaveStats writes for stats.
	std::string SavedText(const nlohmann::json& stats) {
		const int savedIndent = 4;
		return stats.dump(savedIndent);
	}
}

// The fixtures are RUNNING_STATS.json files the learner wrote after two training iterations of MakeConfig's settings;
// the scalar one also carries a transfer in progress, in the shape the learner writes it.
// Loading one and saving again must give the same text, so every field loads and the saved keys and shapes never change.
TEST(LearnerRunningStats, SavedFilesLoadAndSaveUnchanged) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	for (StatsCase statsCase : {StatsCase::ScalarCritic, StatsCase::DecomposedCritic}) {
		SCOPED_TRACE(FixtureName(statsCase));
		const std::filesystem::path root = RocketForgeTests::TestTempDir(FixtureName(statsCase));
		const nlohmann::json fixture = ReadJson(FixturePath(statsCase));

		// scheduled_values records the live schedules and is never loaded,
		// so a learner that hasn't trained yet records each schedule's start value.
		nlohmann::json expected = fixture;
		if (expected.contains("scheduled_values")) {
			for (nlohmann::json& scheduled : expected.at("scheduled_values"))
				scheduled["last_value"] = scheduled.at("target");
		}

		// The fixtures predate the entropy record's team size, and 0 is what a record without one means.
		if (expected.contains("entropy_controller"))
			expected.at("entropy_controller").emplace("players", 0);

		// They also predate the flag for a measured rate, and their rates of exactly 0 count as unmeasured.
		for (nlohmann::json& reward : expected.at("adaptive_reward_weights"))
			reward.emplace("rate_measured", false);

		Learner learner(MakeEnv, MakeConfig(statsCase, root));
		const std::vector<std::string> remappedHeads = learner.LoadStats(FixturePath(statsCase));
		learner.SaveStats(root / "resaved.json");

		EXPECT_TRUE(remappedHeads.empty());
		EXPECT_EQ(learner.TotalTimesteps(), fixture.at("total_timesteps").get<uint64_t>());
		EXPECT_EQ(learner.TotalIterations(), fixture.at("total_iterations").get<uint64_t>());
		EXPECT_EQ(learner.TransferTimesteps(), fixture.value("transfer_timesteps", uint64_t{0}));
		EXPECT_EQ(learner.TransferIterations(), fixture.value("transfer_iterations", uint64_t{0}));
		EXPECT_EQ(ReadText(root / "resaved.json"), SavedText(expected));
	}
}

// Training for a while without metrics must not cut the W&B run in two.
TEST(LearnerRunningStats, TrainingWithoutMetricsKeepsTheRunId) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::filesystem::path root = RocketForgeTests::TestTempDir();
	LearnerConfig config = MakeConfig(StatsCase::DecomposedCritic, root);
	config.runtime.checkpointFolder = root / "checkpoints";

	const auto saveAt = [&](uint64_t timesteps) {
		Learner learner(MakeEnv, config);
		learner.SetProgress(timesteps, 0);
		learner.Save();
		return ReadJson(config.runtime.checkpointFolder / std::to_string(timesteps) / RUNNING_STATS_FILE_NAME);
	};

	config.sendMetrics = false;
	EXPECT_FALSE(saveAt(128).contains("run_id")) << "a run that never sent metrics has no id";

	config.sendMetrics = true;
	EXPECT_EQ(saveAt(256).at("run_id"), "fixture-run");

	config.sendMetrics = false;
	EXPECT_EQ(saveAt(384).at("run_id"), "fixture-run");
}

// With one seed for every session, each resume would open with the same kickoffs, starts and opponent draws.
TEST(LearnerRunningStats, AResumedRunDrawsFromAnotherSeed) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::filesystem::path root = RocketForgeTests::TestTempDir();
	LearnerConfig config = MakeConfig(StatsCase::DecomposedCritic, root);
	config.runtime.checkpointFolder = root / "checkpoints";

	auto saveAt = [&](uint64_t timesteps) {
		Learner learner(MakeEnv, config);
		learner.SetProgress(timesteps, 0);
		learner.Save();
		return learner.Config().randomSeed;
	};

	EXPECT_EQ(saveAt(128), config.randomSeed) << "a run without a checkpoint keeps the seed it was given";

	const int64_t resumed = Learner(MakeEnv, config).Config().randomSeed;
	EXPECT_NE(resumed, config.randomSeed);
	EXPECT_GE(resumed, 0);
	EXPECT_EQ(saveAt(256), resumed) << "the same checkpoint gives the same seed";
	EXPECT_NE(Learner(MakeEnv, config).Config().randomSeed, resumed);
}

TEST(LearnerRunningStats, WarmStartRunsOncePerSegment) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct Case {
		const char* name;
		bool bootstrap;
		bool enabled;
		bool hasPolicyOptimizer;

		// The count the loaded checkpoint holds, 0 for none.
		int savedIterationsLeft;
		int expectedIterationsLeft;
	};

	const int iterations = 20;
	const Case cases[] = {
		{"a new segment", true, true, true, 0, iterations},
		{"a new segment from one stopped during its own", true, true, true, 7, iterations},
		{"a new segment with it off", true, false, true, 7, 0},
		{"a resume", false, true, true, 0, 0},
		{"a resume in the middle", false, true, true, 7, 7},
		{"a resume without the policy's optimizer state", false, true, false, 0, iterations},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.name);
		const std::filesystem::path root = RocketForgeTests::TestTempDir("warm_start");
		LearnerConfig config = MakeConfig(StatsCase::DecomposedCritic, root);
		config.runtime.checkpointFolder = root / "checkpoints";
		config.training.warmStart.enabled = testCase.enabled;
		config.training.warmStart.iterations = iterations;

		{
			Learner learner(MakeEnv, config);
			learner.SetProgress(128, 0);
			learner.Save();
		}

		const std::filesystem::path checkpoint = config.runtime.checkpointFolder / "128";
		nlohmann::json stats = ReadJson(checkpoint / RUNNING_STATS_FILE_NAME);
		ASSERT_FALSE(stats.contains("warm_start_iterations_left")) << "a new model has nothing to warm up from";

		if (testCase.savedIterationsLeft > 0) {
			stats["warm_start_iterations_left"] = testCase.savedIterationsLeft;
			std::ofstream(checkpoint / RUNNING_STATS_FILE_NAME) << stats;
		}

		if (!testCase.hasPolicyOptimizer)
			ASSERT_TRUE(std::filesystem::remove(checkpoint / "POLICY_OPTIM.lt"));

		config.runtime.bootstrapCheckpoint = testCase.bootstrap;
		Learner(MakeEnv, config).SaveStats(root / RUNNING_STATS_FILE_NAME);
		EXPECT_EQ(ReadJson(root / RUNNING_STATS_FILE_NAME).value("warm_start_iterations_left", 0), testCase.expectedIterationsLeft);
	}
}

TEST(LearnerRunningStats, ACriticTrunkWithoutTheGoalCriticIsRecorded) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::filesystem::path root = RocketForgeTests::TestTempDir();
	LearnerConfig config = MakeConfig(StatsCase::DecomposedCritic, root);
	config.PPO().shareCriticTrunk = true;
	Learner learner(MakeEnv, config);
	learner.SaveStats(root / RUNNING_STATS_FILE_NAME);

	const nlohmann::json stats = ReadJson(root / RUNNING_STATS_FILE_NAME);
	EXPECT_EQ(stats.at("goal_critic"), false);
	EXPECT_EQ(stats.at("critic_trunk"), true);
	EXPECT_TRUE(CheckpointFolders::CheckpointUsesCriticTrunk(root));
	EXPECT_FALSE(CheckpointFolders::CheckpointUsesGoalCritic(root));
}

// A checkpoint without a game tick count, as earlier builds saved them, gets one from the tick skips its segments recorded.
TEST(LearnerRunningStats, MissingGameTicksComeFromTheTickSkipHistory) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct Case {
		const char* name;
		std::vector<TickSkipSpan> history;
		uint64_t gameTicks;
	};

	// The fixture has 128 steps, and the resumed run's tick skip is 4.
	const std::vector<Case> cases = {
		{"no history", {}, 128 * 4},
		{"one tick skip", {{0, 8}}, 128 * 8},
		{"changed twice", {{0, 8}, {28, 6}, {100, 4}}, 28 * 8 + 72 * 6 + 28 * 4},
		{"unknown beginning", {{100, 8}}, 128 * 8},
		{"a span past the checkpoint", {{0, 8}, {200, 6}}, 128 * 8},
	};

	const std::filesystem::path root = RocketForgeTests::TestTempDir();
	nlohmann::json stats = ReadJson(FixturePath(StatsCase::DecomposedCritic));
	stats.erase("total_game_ticks");
	std::ofstream(root / "uncounted.json") << stats;

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.name);
		LearnerConfig config = MakeConfig(StatsCase::DecomposedCritic, root);
		config.tickSkip = 4;
		config.actionDelay = 0;
		config.runtime.tickSkipHistory = testCase.history;

		Learner learner(MakeEnv, config);
		learner.LoadStats(root / "uncounted.json");
		learner.SaveStats(root / "resaved.json");

		EXPECT_EQ(ReadJson(root / "resaved.json").at("total_game_ticks"), testCase.gameTicks);
	}
}

// A wrong-width or missing obs_stat resets the observation statistics instead of loading them.
TEST(LearnerRunningStats, MalformedObservationStatsReset) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::filesystem::path root = RocketForgeTests::TestTempDir();
	const nlohmann::json fixture = ReadJson(FixturePath(StatsCase::ScalarCritic));
	Learner learner(MakeEnv, MakeConfig(StatsCase::ScalarCritic, root));

	learner.SaveStats(root / "fresh.json");
	const nlohmann::json resetStats = ReadJson(root / "fresh.json").at("obs_stat");

	nlohmann::json wrongWidth = fixture;
	wrongWidth["obs_stat"]["means"].erase(0);
	nlohmann::json missing = fixture;
	missing.erase("obs_stat");

	for (const nlohmann::json& stats : {wrongWidth, missing}) {
		std::ofstream(root / "malformed.json") << stats;
		learner.LoadStats(root / "malformed.json");
		learner.SaveStats(root / "resaved.json");

		const nlohmann::json resaved = ReadJson(root / "resaved.json");
		EXPECT_EQ(resaved.at("obs_stat"), resetStats);
		EXPECT_EQ(resaved.at("total_timesteps"), fixture.at("total_timesteps"));
	}
}

// The counters have no default a resume could fall back on, so a file without them fails to load.
TEST(LearnerRunningStats, MissingCountersFail) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::filesystem::path root = RocketForgeTests::TestTempDir();
	const nlohmann::json fixture = ReadJson(FixturePath(StatsCase::ScalarCritic));
	Learner learner(MakeEnv, MakeConfig(StatsCase::ScalarCritic, root));

	for (const char* counter : {"total_timesteps", "total_iterations"}) {
		SCOPED_TRACE(counter);
		nlohmann::json stats = fixture;
		stats.erase(counter);
		std::ofstream(root / "missing.json") << stats;

		EXPECT_ANY_THROW(learner.LoadStats(root / "missing.json"));
	}
}
