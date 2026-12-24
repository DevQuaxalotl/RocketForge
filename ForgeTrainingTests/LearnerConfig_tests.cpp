#include <gtest/gtest.h>

#include <RocketForgeLearner/LearnerConfig.h>

#include <stdexcept>
#include <string>

TEST(LearnerConfig, DefaultPpoUsesOneMainCriticAndOptInHlGaussAndSelfImitation) {
	const RocketForge::LearnerConfig config;
	EXPECT_EQ(config.Algorithm(), RocketForge::LearnerAlgorithm::PPO);
	EXPECT_EQ(RocketForge::ResolveCriticNetworkCount(config), 1);
	EXPECT_FALSE(config.UsesHlGauss());
	EXPECT_FALSE(config.PPO().useSelfImitation);
}

TEST(LearnerConfig, Version1DefaultsMatchTheFirstPublicRelease) {
	RocketForge::LearnerConfig config;
	RocketForge::ApplyVersion1Defaults(config);
	EXPECT_FALSE(config.PPO().useEntropyController);
	EXPECT_FALSE(config.PPO().useGoalCritic);
	EXPECT_FALSE(config.PPO().useReachability);
	EXPECT_FALSE(config.policyUpdate.useFisherPenalty);
	EXPECT_FALSE(config.policyUpdate.maskEntropy);
	EXPECT_EQ(config.advantages.gamma, 0.99f);
	EXPECT_EQ(config.advantages.rewardClipRange, 10);
	EXPECT_EQ(config.networks.inference.minActionProbability, 0.0001f);
	EXPECT_EQ(config.compute.trainingPrecision, RocketForge::TrainingPrecision::FP32);
	EXPECT_EQ(config.policyUpdate.policyObjective.EffectivePPOMode(), RocketForge::PolicyObjective::ClippedPPO);
}

TEST(LearnerConfig, DefaultsLeaveTheEntropyControllerAndReachabilityOff) {
	const RocketForge::LearnerConfig config;
	EXPECT_FALSE(config.PPO().useEntropyController);
	EXPECT_TRUE(config.PPO().useGoalCritic);
	EXPECT_FALSE(config.PPO().useReachability);
	EXPECT_TRUE(config.policyUpdate.useFisherPenalty);
	EXPECT_TRUE(config.policyUpdate.maskEntropy);
	EXPECT_EQ(config.advantages.gamma, 0.998f);
	EXPECT_EQ(config.advantages.rewardClipRange, 20);
	EXPECT_EQ(config.compute.trainingPrecision, RocketForge::TrainingPrecision::FP16);
	EXPECT_EQ(config.policyUpdate.policyObjective.EffectivePPOMode(), RocketForge::PolicyObjective::CispoPositive);
}

TEST(LearnerConfig, EnablingAnOptionalFeaturePreservesItsSettingsUntilDisabled) {
	RocketForge::LearnerConfig config;
	auto& sil = config.PPO().useSelfImitation;
	config.PPO().useSelfImitation = true;
	ASSERT_TRUE(sil.has_value());
	sil->returnWarmupUpdates = 11;
	config.PPO().useSelfImitation = true;
	EXPECT_EQ(sil->returnWarmupUpdates, 11);

	config.PPO().useSelfImitation = false;
	EXPECT_FALSE(sil.has_value());
	config.PPO().useSelfImitation = true;
	ASSERT_TRUE(sil.has_value());
	EXPECT_EQ(sil->returnWarmupUpdates, RocketForge::SelfImitationConfig{}.returnWarmupUpdates);
}

TEST(LearnerConfig, PpoSettingsOnAPpgStageThrowNamingPpg) {
	RocketForge::LearnerConfig config;
	config.UsePPG();
	try {
		config.PPO();
		FAIL() << "PPO() returned on a PPG stage";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find("PPG"), std::string::npos) << error.what();
	}
}

TEST(LearnerConfig, UsePPGKeepsSettingsOutsideTheAlgorithm) {
	RocketForge::LearnerConfig config;
	config.policyUpdate.clipRange = 0.3f;
	config.rollout.batchSize = 1234;
	config.UsePPG();
	EXPECT_EQ(config.policyUpdate.clipRange, 0.3f);
	EXPECT_EQ(config.rollout.batchSize, 1234);
}

TEST(LearnerConfig, SwitchingAlgorithmResetsItsConfigButStayingKeepsIt) {
	RocketForge::LearnerConfig config;
	config.UsePPG().auxiliary.epochs = 4;
	config.UsePPG();
	EXPECT_EQ(config.PPG().auxiliary.epochs, 4);

	config.UsePPO();
	config.UsePPG();
	EXPECT_EQ(config.PPG().auxiliary.epochs, RocketForge::PPGAuxiliaryConfig{}.epochs);
}

TEST(LearnerConfig, SwitchingBackToPpoKeepsTheBehaviorVersionsDefaults) {
	RocketForge::LearnerConfig latest;
	latest.UsePPG();
	EXPECT_TRUE(latest.UsePPO().useGoalCritic.has_value());

	RocketForge::LearnerConfig version1;
	RocketForge::ApplyVersion1Defaults(version1);
	version1.UsePPG();
	EXPECT_FALSE(version1.UsePPO().useGoalCritic.has_value());
}

namespace {
	RocketForge::ModelOptimType Resolve(const RocketForge::LearnerConfig& config, RocketForge::TrainableGroup::Kind group) {
		return RocketForge::ResolveGroupOptimizer(config, group);
	}
}

TEST(LearnerConfig, PpoPolicyDefaultsToWienerAdamAndInVersion1ToAdam) {
	RocketForge::LearnerConfig config;
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::POLICY), RocketForge::ModelOptimType::WIENER_ADAM);
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::CRITIC), RocketForge::ModelOptimType::ADAM);
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::SHARED_HEAD), RocketForge::ModelOptimType::ADAM);

	RocketForge::ApplyVersion1Defaults(config);
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::POLICY), RocketForge::ModelOptimType::ADAM);
}

TEST(LearnerConfig, PpoPolicyFollowsANonAdamDefault) {
	RocketForge::LearnerConfig config;
	config.training.defaultOptimizer = RocketForge::ModelOptimType::MUON;
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::POLICY), RocketForge::ModelOptimType::MUON);
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::CRITIC), RocketForge::ModelOptimType::MUON);
}

TEST(LearnerConfig, ExplicitMuonPolicySurvivesUsePPG) {
	RocketForge::LearnerConfig config;
	config.training.policy.optimizer = RocketForge::ModelOptimType::MUON;
	config.UsePPG();
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::POLICY), RocketForge::ModelOptimType::MUON);
}

TEST(LearnerConfig, PpgPolicyDefaultsToAdam) {
	RocketForge::LearnerConfig config;
	config.UsePPG();
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::POLICY), RocketForge::ModelOptimType::ADAM);
}

TEST(LearnerConfig, AGroupsOwnChoiceWinsOverTheDefault) {
	RocketForge::LearnerConfig config;
	config.training.defaultOptimizer = RocketForge::ModelOptimType::MUON;
	config.training.critic.optimizer = RocketForge::ModelOptimType::ADAMW;
	EXPECT_EQ(Resolve(config, RocketForge::TrainableGroup::Kind::CRITIC), RocketForge::ModelOptimType::ADAMW);
}

// Self-imitation's settings were constants before they were settings; their defaults keep its behaviour.
TEST(SelfImitationConfig, DefaultsMatchTheFormerConstants) {
	const RocketForge::SelfImitationConfig config;
	EXPECT_EQ(config.coefficient, 0.05f);
	EXPECT_EQ(config.returnWarmupUpdates, 5);
	EXPECT_EQ(config.scoringWarmupUpdates, 300);
	EXPECT_EQ(config.admissionQuantile, 0.70);
	EXPECT_EQ(config.returnExpectile, 0.8f);
	EXPECT_EQ(config.scoringExpectile, 0.75f);
	EXPECT_EQ(config.returnLearningRate, 1e-4f);
	EXPECT_EQ(config.maxReturnRows, 98304);
	EXPECT_EQ(config.scoringGradClipNorm, 0.5f);
}

TEST(RolloutConfig, OptimizerStepRowsComeFromTheStage) {
	RocketForge::RolloutConfig rollout;
	rollout.batchSize = 200'000;

	rollout.microBatchSize = 50'000;
	EXPECT_EQ(rollout.OptimizerStepRows(), 50'000);

	rollout.stageMicroBatchSize = 25'000;
	EXPECT_EQ(rollout.OptimizerStepRows(), 25'000);

	// Zero means the whole batch, as it does for microBatchSize.
	rollout.stageMicroBatchSize = 0;
	EXPECT_EQ(rollout.OptimizerStepRows(), 200'000);
}
