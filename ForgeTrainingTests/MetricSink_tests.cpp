#include <gtest/gtest.h>

#include "TestSupport.h"
#include <RocketForgeLearner/Learner.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>

namespace {
	/** One 1v1 arena and tiny networks, training one iteration of 8 steps per Start. */
	RocketForge::LearnerConfig TinyLearnerConfig() {
		RocketForge::LearnerConfig config;
		RocketForge::ApplyVersion1Defaults(config);
		config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
		config.numGames = 1;
		config.tsPerSave = 0;
		config.rollout.timestepsPerIteration = config.rollout.batchSize = 8;
		config.rollout.microBatchSize = 4;

		config.PPO().epochs = 1;
		config.runtime.stopAfterIterations = 1;
		config.skillTracker.enabled = false;

		config.PPO().useEntropyController.reset();
		config.PPO().useReachability.reset();
		config.critic.useHlGauss.reset();
		config.networks.policy.layerSizes = config.networks.critic.layerSizes = {8};

		return config;
	}

	RLGC::EnvCreateResult MakeOneVsOneEnv(int, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
		env.arena->AddCar(RocketSim::Team::BLUE);
		env.arena->AddCar(RocketSim::Team::ORANGE);

		env.obsBuilder = new RLGC::DefaultObsPadded(1);
		env.actionParser = new RLGC::DefaultAction;
		env.stateSetter = new RLGC::KickoffState;
		env.rewards = {{new RLGC::GoalReward, 1.f}};

		return env;
	}
}

TEST(MetricSink, LocalOnlyAndDebugMetrics) {
	ASSERT_TRUE(RocketForge::MetricSink::IsLocalOnlyMetric("Skill/Next Run Timestep"));
	ASSERT_TRUE(RocketForge::MetricSink::IsLocalOnlyMetric("Progress/Game Hours"));
	ASSERT_FALSE(RocketForge::MetricSink::IsLocalOnlyMetric("Skill/Rating 1v1"));
	ASSERT_FALSE(RocketForge::MetricSink::IsLocalOnlyMetric("Progress/Total Iterations"));
	ASSERT_TRUE(RocketForge::MetricSink::IsDebugMetric("Debug/Policy Loss Abs"));
	ASSERT_FALSE(RocketForge::MetricSink::IsDebugMetric("Policy/Loss"));
}

TEST(MetricSink, RestoresRunIdentityAndRoutesStopRequests) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	class LocalRun final : public RocketForge::MetricSink {
	public:
		const std::string& RunId() const override { return _id; }

		bool Send(const RocketForge::Report& report) override { return report.Has("Stop"); }

	private:
		const std::string _id = "test-run";
	};

	RocketForge::LearnerConfig config = TinyLearnerConfig();
	config.runtime.checkpointFolder = RocketForgeTests::TestTempDir();
	std::vector<std::string> opened;

	config.runtime.openMetricSink = [&](const RocketForge::MetricRun& run) {
		EXPECT_EQ(run.project, config.metricsProjectName);
		EXPECT_EQ(run.group, config.metricsGroupName);
		EXPECT_EQ(run.name, config.metricsRunName);
		EXPECT_EQ(run.maxRepeatedTimesteps, 2 * config.rollout.timestepsPerIteration)
			<< "a crash can make training repeat two saves, and this run saves every iteration";
		opened.push_back(run.id);
		return std::make_unique<LocalRun>();
	};
	const RLGC::EnvCreateFn makeEnv = MakeOneVsOneEnv;

	// The metrics sink answers a report that carries "Stop" as a stop request from the website.
	bool sendStop = false;
	const auto stepCallback = [&](RocketForge::Learner*, const std::vector<RLGC::GameState>&, RocketForge::Report& report) {
		if (sendStop)
			report["Stop"] = 1;
	};

	{
		RocketForge::Learner learner(makeEnv, config, stepCallback);
		EXPECT_NE(learner.Config().randomSeed, -1);
		EXPECT_EQ(learner.Envs().config.randomSeed, learner.Config().randomSeed);

		learner.Start();
		EXPECT_TRUE(std::filesystem::is_directory(config.runtime.checkpointFolder / std::to_string(learner.TotalTimesteps())));
		EXPECT_FALSE(learner.StopRequested());

		sendStop = true;
		learner.Start();
		EXPECT_TRUE(learner.StopRequested());
	}
	{
		RocketForge::Learner resumed(makeEnv, config, stepCallback);
		bool stopReceived = false;
		resumed.onRemoteStopRequested = [&] { stopReceived = true; };
		resumed.Start();
		EXPECT_TRUE(stopReceived);
		EXPECT_FALSE(resumed.StopRequested());
	}

	config.runtime.resetRunIdOnLoad = true;
	{ RocketForge::Learner fresh(makeEnv, config); }
	config.sendMetrics = false;
	{ RocketForge::Learner disabled(makeEnv, config); }
	EXPECT_EQ(opened, (std::vector<std::string>{"", "test-run", ""}));
}

TEST(LearnerIterationReport, ArrivesFinishedWithTheProgressTotals) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RocketForge::LearnerConfig config = TinyLearnerConfig();
	config.sendMetrics = false;
	config.runtime.checkpointFolder = RocketForgeTests::TestTempDir();
	config.runtime.stopAfterIterations = 2;

	// Every step adds the same value, so the resolved average is that value.
	const double stepValue = 3;
	const auto stepCallback = [&](RocketForge::Learner*, const std::vector<RLGC::GameState>&, RocketForge::Report& report) {
		report.AddAvg("Test/Step Average", stepValue);
	};

	std::vector<RocketForge::Report> reports;
	config.runtime.onIterationReport = [&](const RocketForge::Report& report) { reports.push_back(report); };

	RocketForge::Learner learner(MakeOneVsOneEnv, config, stepCallback);
	learner.Start();

	ASSERT_EQ(reports.size(), 2);
	for (size_t i = 0; i < reports.size(); i++) {
		SCOPED_TRACE(i);
		const RocketForge::Report& report = reports[i];
		EXPECT_TRUE(report.avgs.empty());
		EXPECT_EQ(report["Test/Step Average"], stepValue);
		EXPECT_EQ(report["Progress/Total Iterations"], i + 1);
	}

	EXPECT_EQ(reports.back()["Progress/Total Timesteps"], learner.TotalTimesteps());
}

TEST(LearnerIterationReport, AnErrorIsLoggedWithWhatTrainingWasDoing) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const auto throwError = [] { throw std::runtime_error("test failure"); };

	struct Case {
		const char* phase;
		bool failWhileCollecting;
	};

	for (const Case& test : {Case{"collecting", true}, Case{"reporting and saving", false}}) {
		SCOPED_TRACE(test.phase);
		RocketForge::LearnerConfig config = TinyLearnerConfig();
		config.sendMetrics = false;
		config.runtime.checkpointFolder = RocketForgeTests::TestTempDir(test.phase);
		config.runtime.onIterationReport = [&](const RocketForge::Report&) { throwError(); };

		const auto stepCallback = [&](RocketForge::Learner*, const std::vector<RLGC::GameState>&, RocketForge::Report&) {
			if (test.failWhileCollecting)
				throwError();
		};
		RocketForge::Learner learner(MakeOneVsOneEnv, config, stepCallback);

		testing::internal::CaptureStdout();
		EXPECT_THROW(learner.Start(), std::runtime_error);
		const std::string log = testing::internal::GetCapturedStdout();

		const std::string expected = std::string("Training failed while ") + test.phase + ", after ";
		EXPECT_NE(log.find(expected), std::string::npos) << log;
		EXPECT_NE(log.find("timesteps: test failure"), std::string::npos) << log;
	}
}

TEST(LearnerIterationReport, GameHoursCountEachIterationAtItsOwnTickSkip) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RocketForge::LearnerConfig config = TinyLearnerConfig();
	config.sendMetrics = false;
	config.runtime.checkpointFolder = RocketForgeTests::TestTempDir();
	config.runtime.stopAfterIterations = 1;
	config.actionDelay = 0;

	double gameHours = 0;
	config.runtime.onIterationReport = [&](const RocketForge::Report& report) { gameHours = report["Progress/Game Hours"]; };

	const double ticksPerHour = 120 * 60 * 60;
	double expectedTicks = 0;
	uint64_t trainedSteps = 0;

	// Each run resumes the previous one's checkpoint at another tick skip.
	for (const int tickSkip : {8, 4, 6}) {
		SCOPED_TRACE(tickSkip);
		config.tickSkip = tickSkip;

		RocketForge::Learner learner(MakeOneVsOneEnv, config);
		ASSERT_EQ(learner.TotalTimesteps(), trainedSteps);
		config.runtime.stopAfterIterations++;
		learner.Start();

		ASSERT_GT(learner.TotalTimesteps(), trainedSteps);
		expectedTicks += static_cast<double>(learner.TotalTimesteps() - trainedSteps) * tickSkip;
		trainedSteps = learner.TotalTimesteps();
		EXPECT_DOUBLE_EQ(gameHours, expectedTicks / ticksPerHour);
	}
}
