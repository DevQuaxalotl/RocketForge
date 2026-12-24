#include "TestSupport.h"
#include <RocketForgeLearner/AddOns/Fisher/FisherController.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherPenalty.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <cmath>
#include <limits>

using namespace RocketForge;

namespace {
	FisherPenaltyConfig AdaptiveConfig() {
		FisherPenaltyConfig config;
		config.coefficient = 1e-4f;
		config.targetChannelKL = .1f;
		config.maxGradShare = .15f;
		config.adaptRate = .1f;
		config.minCoefficient = 1e-5f;
		config.maxCoefficient = 1e-2f;
		return config;
	}

	FisherPassStats Measured(double maxChannelKL, double gradShare = std::numeric_limits<double>::quiet_NaN()) {
		FisherPassStats stats;
		stats.channelScores = {{2 * maxChannelKL, 0.}};
		stats.gradShare = gradShare;
		return stats;
	}

	FisherPassStats TwoChannels(double first, double second) {
		FisherPassStats stats;
		stats.channelScores = {{first, second}};
		return stats;
	}

	double CoefficientAfter(const FisherPenaltyConfig& config, const FisherPassStats& stats) {
		FisherController controller(config);
		Report report;
		controller.Update(stats, report);
		return controller.Coefficient();
	}
}

TEST(FisherController, StepsTowardTheTargetAtABoundedRate) {
	const auto config = AdaptiveConfig();
	const double start = config.coefficient;
	struct Case { const char* label; double channelKL; double expected; };
	const Case cases[] = {
		{"far above target saturates", 10., start * std::exp(.1)},
		{"modestly above target", .1 * std::exp(.5), start * std::exp(.05)},
		{"at target", .1, start},
		{"far below target saturates", 1e-6, start * std::exp(-.1)},
	};
	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		ASSERT_NEAR(CoefficientAfter(config, Measured(testCase.channelKL)), testCase.expected, testCase.expected * 1e-6);
	}
}

TEST(FisherController, StaysWithinItsBoundsWithoutAShareMeasurement) {
	auto config = AdaptiveConfig();
	config.coefficient = config.minCoefficient;
	ASSERT_NEAR(CoefficientAfter(config, Measured(1e-6)), config.minCoefficient, 1e-12);
	config.coefficient = config.maxCoefficient;
	ASSERT_NEAR(CoefficientAfter(config, Measured(10.)), config.maxCoefficient, 1e-9);
	config.coefficient = 1.f;
	ASSERT_NEAR(FisherController(config).Coefficient(), config.maxCoefficient, 1e-9);
}

TEST(FisherController, GradientShareCapOverridesTheTargetAndTheMinimum) {
	const auto config = AdaptiveConfig();
	struct Case { const char* label; double share; double expected; };
	const Case cases[] = {
		{"below the cap leaves the target step", .01, config.coefficient * std::exp(.1)},
		{"above the cap scales the coefficient to it", .6, config.coefficient * .15 / .6},
		{"cap below the minimum still wins", 3., config.coefficient * .15 / 3.},
	};
	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		ASSERT_NEAR(CoefficientAfter(config, Measured(10., testCase.share)), testCase.expected, testCase.expected * 1e-5);
	}
}

TEST(FisherController, ShareFloorKeepsPressureOnAHealthyPolicy) {
	const auto config = AdaptiveConfig();
	FisherController controller(config);
	Report report;

	// Far below target, with a measured share of 0.1% at the starting coefficient: the floor is twenty times higher.
	const double floor = config.coefficient * config.minGradShare / .001;
	double expected = config.coefficient;
	for (int update = 0; update < 40; ++update) {
		const double share = .001 * controller.Coefficient() / config.coefficient;
		controller.Update(Measured(1e-4, share), report);
		expected = std::min(floor, expected * std::exp(config.adaptRate));
		ASSERT_NEAR(controller.Coefficient(), expected, expected * 1e-4) << "update " << update;
	}

	ASSERT_NEAR(report["Debug/Fisher Share Floor Coefficient"], floor, floor * 1e-4);

	auto floorless = config;
	floorless.minGradShare = 0;
	ASSERT_NEAR(CoefficientAfter(floorless, Measured(1e-4, .001)), config.coefficient * std::exp(-.1), 1e-12);
}

TEST(FisherController, AveragesEachChannelBeforeTakingTheMaximum) {
	const auto config = AdaptiveConfig();
	FisherController controller(config);
	Report report;
	controller.Update(FisherPassStats{}, report);
	ASSERT_EQ(controller.Coefficient(), config.coefficient);

	controller.Update(TwoChannels(1., 0.), report);
	ASSERT_NEAR(report["Optimizer/Fisher Smoothed Channel KL"], .5, 1e-12);

	// A different channel peaks in the second pass, so each channel averages to half and so does the maximum.
	controller.Update(TwoChannels(0., 1.), report);
	ASSERT_NEAR(report["Optimizer/Fisher Smoothed Channel KL"], .25, 1e-12);
}

TEST(FisherController, WeightsSamplesEquallyUntilTheHorizonThenExponentially) {
	auto config = AdaptiveConfig();
	config.smoothingUpdates = 4;
	FisherController controller(config);
	Report report;
	for (int update = 0; update < 6; ++update)
		controller.Update(TwoChannels(1., 0.), report);
	controller.Update(TwoChannels(5., 0.), report);
	ASSERT_NEAR(report["Optimizer/Fisher Smoothed Channel KL"], (1. + (5. - 1.) / 4) / 2, 1e-12);
}

TEST(FisherController, CheckpointRestoresTheSamePolicyAcrossSettingChanges) {
	const auto config = AdaptiveConfig();
	FisherController trained(config);
	Report report;
	trained.Update(Measured(10., .01), report);
	nlohmann::json state;
	auto saver = JsonArchive::MakeSaver(state);
	trained.SerializeCheckpoint(saver, "run");
	const double savedCoefficient = trained.Coefficient();

	const auto restored = [&](const FisherPenaltyConfig& settings, const std::string& identity) {
		FisherController controller(settings);
		auto loader = JsonArchive::MakeLoader(state);
		controller.SerializeCheckpoint(loader, identity);
		return controller.Coefficient();
	};
	ASSERT_EQ(restored(config, "run"), trained.Coefficient());
	auto smallerChunks = config;
	smallerChunks.rowsPerChunk = 7;
	ASSERT_EQ(restored(smallerChunks, "run"), trained.Coefficient());

	// The averages come back too, so the restored controller makes the same next decision.
	FisherController resumed(config);
	auto loader = JsonArchive::MakeLoader(state);
	resumed.SerializeCheckpoint(loader, "run");
	trained.Update(Measured(.05, .01), report);
	resumed.Update(Measured(.05, .01), report);
	ASSERT_EQ(resumed.Coefficient(), trained.Coefficient());
	ASSERT_NEAR(restored(config, "other policy"), config.coefficient, 1e-12);

	// Changed targets steer on from the carried coefficient, and changed limits clamp it.
	auto changed = config;
	changed.targetChannelKL = .2f;
	ASSERT_EQ(restored(changed, "run"), savedCoefficient);
	auto lowered = config;
	lowered.maxCoefficient = savedCoefficient / 2;
	lowered.coefficient = std::min(lowered.coefficient, lowered.maxCoefficient);
	ASSERT_EQ(restored(lowered, "run"), lowered.maxCoefficient);
}

TEST(FisherController, RejectsSettingsItCannotHonor) {
	auto config = AdaptiveConfig();
	config.gradientProbe = false;
	ASSERT_THROW(FisherController{config}, c10::Error);
	config = AdaptiveConfig();
	config.minCoefficient = .1f;
	ASSERT_THROW(FisherController{config}, c10::Error);
	config = AdaptiveConfig();
	config.minGradShare = config.maxGradShare;
	ASSERT_THROW(FisherController{config}, c10::Error);
}

TEST(FisherController, PPOUsesTheNextCoefficientOnTheFollowingUpdate) {
	RocketForge::LearnerConfig config;
	config.networks.policy.layerSizes = {4};
	config.networks.policy.activationType = ModelActivationType::TANH;
	config.networks.critic = config.networks.policy;
	config.rollout.batchSize = 8;
	config.rollout.microBatchSize = 8;
	config.PPO().epochs = 1;
	config.PPO().useGoalCritic.reset();
	config.PPO().useReachability.reset();
	config.critic.useHlGauss.reset();
	config.PPO().useSelfImitation.reset();
	config.PPO().useEntropyController.reset();
	ASSERT_TRUE(config.policyUpdate.useFisherPenalty->Adaptive());

	torch::manual_seed(29);
	PPOLearner learner(3, 4, config, torch::kCPU);
	ASSERT_TRUE(learner.fisherController);
	ExperienceBuffer experience(31, torch::kCPU);
	auto& batch = experience.data;
	batch.states = torch::randn({8, 3});
	batch.actionMasks = torch::ones({8, 4}, torch::kBool);
	batch.actions = torch::zeros({8}, torch::kLong);
	batch.logProbs = torch::full({8}, -std::log(4.f));
	batch.targetValues = torch::randn({8});
	batch.advantages = torch::randn({8});

	Report first, second;
	learner.Learn(experience, first, false);
	learner.Learn(experience, second, false);
	ASSERT_NEAR(first["Optimizer/Fisher Coefficient"], config.policyUpdate.useFisherPenalty->coefficient, 1e-12);
	ASSERT_EQ(second["Optimizer/Fisher Coefficient"], first["Debug/Fisher Next Coefficient"]);
	ASSERT_NE(first["Debug/Fisher Next Coefficient"], first["Optimizer/Fisher Coefficient"]);

	config.policyUpdate.useFisherPenalty->control = FisherControlMode::Fixed;
	ASSERT_FALSE(PPOLearner(3, 4, config, torch::kCPU).fisherController);
}
