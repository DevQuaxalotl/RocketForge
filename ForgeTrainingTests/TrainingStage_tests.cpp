#include <gtest/gtest.h>

#include <ForgeTraining.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <StageRegistry.h>
#include <Storage/BuildStorage.h>
#include <TrainingSetup/TrainingSetupSnapshot.h>
#include <TrainingStage.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/Rewards/ZeroSumReward.h>
#include <RLGymCPP/StateSetters/CombinedState.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <RLGymCPP/TerminalConditions/TimeoutCondition.h>

#include <algorithm>
#include <functional>
#include <map>

namespace {
	struct CountingStateSetter : RLGC::StateSetter {
		explicit CountingStateSetter(int& count, RLGC::StateSetterType type = RLGC::StateSetterType::Scenario)
			: count(count) { setterType = type; }

		void ResetArena(RocketSim::Arena*) override {
			count++;
		}

		int& count;
	};

	class TestStateSetterStage : public RocketForge::TrainingStage {
	public:
		TestStateSetterStage(int& regularCount, int& kickoffCount, float regularWeight)
			: TrainingStage(std::make_unique<Agent>())
			, regularCount(regularCount)
			, kickoffCount(kickoffCount)
			, regularWeight(regularWeight)
		{
			disableKickoffsForUnfairMatchups = true;
		}

	protected:
		std::vector<RocketForge::WeightedStateSetter> GetStateSetters() const override {
			return {
				{ new CountingStateSetter(regularCount), regularWeight },
				{ new CountingStateSetter(kickoffCount, RLGC::StateSetterType::Kickoff), 1.f },
			};
		}

	private:
		int& regularCount;
		int& kickoffCount;
		float regularWeight;
	};
}

TEST(TrainingStage, FiltersKickoffStateSettersForUnfairMatchups) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

	auto setter = stage.GetStateSetter(2, 1);
	for (int i = 0; i < 5; i++)
		setter->ResetArena(nullptr);

	ASSERT_EQ(regularCount, 5);
	ASSERT_EQ(kickoffCount, 0);
}

TEST(TrainingStage, KeepsKickoffStateSettersForFairMatchups) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 0.f);

	auto setter = stage.GetStateSetter(2, 2);
	setter->ResetArena(nullptr);

	ASSERT_EQ(regularCount, 0);
	ASSERT_EQ(kickoffCount, 1);
}

TEST(TrainingStage, ForceSingleStateSetterUsesSelectedOption) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);
	ForgeDebug::DebugSettings debug;
	debug.forceSingleStateSetter = true;
	debug.forceStateSetterIndex = 1;
	stage.SetDebugSettings(&debug);

	auto setter = stage.GetStateSetter(2, 1);
	for (int i = 0; i < 5; i++)
		setter->ResetArena(nullptr);

	ASSERT_EQ(regularCount, 0);
	ASSERT_EQ(kickoffCount, 5);
}

TEST(TrainingStage, NormalGameplaySetterExcludesScenario) {
	// Fair matchup: both a Scenario setter (weight 1) and a Kickoff setter (weight 1) are eligible,
	// but the normal-gameplay-only setter must reset via the Kickoff one exclusively.
	int scenarioCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(scenarioCount, kickoffCount, 1.f);

	auto setter = stage.GetNormalGameplayStateSetter(2, 2);
	ASSERT_TRUE(setter != nullptr);
	for (int i = 0; i < 5; i++)
		setter->ResetArena(nullptr);

	ASSERT_EQ(scenarioCount, 0);
	ASSERT_EQ(kickoffCount, 5);
}

TEST(TrainingStage, NormalGameplaySetterNullWhenNoneRemain) {
	// 2v1 filters out the Kickoff setter (disableKickoffsForUnfairMatchups); the only survivor is
	// Scenario, which is not normal-gameplay -> nullptr so the caller skips adaptive sampling.
	int scenarioCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(scenarioCount, kickoffCount, 1.f);

	auto setter = stage.GetNormalGameplayStateSetter(2, 1);
	ASSERT_TRUE(setter == nullptr);
}

TEST(StateSetterType, ClassifiesNormalGameplayEpisodes) {
	ASSERT_TRUE(RLGC::IsNormalGameplayEpisode(RLGC::StateSetterType::Kickoff));
	ASSERT_TRUE(RLGC::IsNormalGameplayEpisode(RLGC::StateSetterType::Random));
	ASSERT_TRUE(RLGC::IsNormalGameplayEpisode(RLGC::StateSetterType::GoalReplay));
	ASSERT_FALSE(RLGC::IsNormalGameplayEpisode(RLGC::StateSetterType::Scenario));
}

TEST(TrainingStage, AppliesAdvantageNormalizationOverrides) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

	RocketForgeTraining::StageParameterOverride normalizeOverride;
	normalizeOverride.group = "Training";
	normalizeOverride.name = "Normalize Advantages";
	normalizeOverride.value = "true";

	RocketForgeTraining::StageParameterOverride clipOverride;
	clipOverride.group = "Training";
	clipOverride.name = "Policy Grad Clip Norm";
	clipOverride.value = "1.25";

	stage.SetParameterOverrides({ normalizeOverride, clipOverride });

	ASSERT_TRUE(stage.learnerConfig.policyUpdate.normalizeAdvantages);
	ASSERT_EQ(stage.learnerConfig.training.policy.gradClipNorm, 1.25f);
}

TEST(TrainingStage, AppliesAdamEpsilonOverride) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

	RocketForgeTraining::StageParameterOverride epsilonOverride;
	epsilonOverride.group = "Training";
	epsilonOverride.name = "Adam Epsilon";
	epsilonOverride.value = "1e-5";
	stage.SetParameterOverrides({ epsilonOverride });

	ASSERT_EQ(stage.learnerConfig.training.optimizer.adamEpsilon, 1e-5f);
}

TEST(TrainingStage, AppliesMuonOverrides) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

	std::vector<RocketForgeTraining::StageParameterOverride> overrides;
	const std::pair<const char*, const char*> values[] = {
		{ "Muon Momentum", "0.9" },
		{ "Muon Nesterov", "false" },
		{ "Muon Newton-Schulz Steps", "3" },
		{ "Muon Weight Decay", "0.01" },
	};
	for (const auto& [name, value] : values) {
		RocketForgeTraining::StageParameterOverride muonOverride;
		muonOverride.group = "Training";
		muonOverride.name = name;
		muonOverride.value = value;
		overrides.push_back(muonOverride);
	}

	stage.SetParameterOverrides(overrides);

	const RocketForge::MuonConfig& muon = stage.learnerConfig.training.optimizer.muon;
	ASSERT_NEAR(muon.momentum, 0.9f, 1e-6f);
	ASSERT_FALSE(muon.nesterov);
	ASSERT_EQ(muon.newtonSchulzSteps, 3);
	ASSERT_NEAR(muon.weightDecay, 0.01f, 1e-6f);
}

TEST(TrainingStage, AppliesScheduleAndPrecisionOverrides) {
	struct Case {
		const char* group;
		const char* name;
		const char* value;
	};

	const Case cases[] = {
		{"Schedules", "PPO/Policy LR Shape", "exponential"},
		{"Schedules", "PPO/Policy LR Target", "0.0003"},
		{"Schedules", "PPO/Policy LR Amplitude", "-0.00029"},
		{"Schedules", "PPO/Policy LR Period Timesteps", "5000000"},
		{"Schedules", "PPO/Policy LR Start Timestep", "1000"},
		{"Schedules", "PPO/Entropy Scale Period Timesteps", "777"},
		{"Training", "Use TF32 Matmul", "true"},
		{"Training", "Training Precision", "FP16"},
	};

	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

	std::vector<RocketForgeTraining::StageParameterOverride> overrides;
	for (const Case& testCase : cases) {
		RocketForgeTraining::StageParameterOverride parameterOverride;
		parameterOverride.group = testCase.group;
		parameterOverride.name = testCase.name;
		parameterOverride.value = testCase.value;
		overrides.push_back(parameterOverride);
	}

	stage.SetParameterOverrides(overrides);

	const RocketForge::LearnerConfig& ppo = stage.learnerConfig;
	ASSERT_EQ(ppo.training.policy.learningRate.shape, RocketForge::ScheduleShape::EXPONENTIAL);
	ASSERT_NEAR(ppo.training.policy.learningRate.target, 0.0003f, 1e-9f);
	ASSERT_NEAR(ppo.training.policy.learningRate.amplitude, -0.00029f, 1e-9f);
	ASSERT_EQ(ppo.training.policy.learningRate.period, 5000000u);
	ASSERT_EQ(ppo.training.policy.learningRate.startTimestep, 1000u);
	ASSERT_EQ(ppo.policyUpdate.entropyScale.period, 777u);
	ASSERT_TRUE(ppo.compute.useTF32Matmul);
	ASSERT_EQ(ppo.compute.trainingPrecision, RocketForge::TrainingPrecision::FP16);
}

TEST(TrainingStage, AppliesCriticHeadLossWeightingOverride) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

	RocketForgeTraining::StageParameterOverride weightingOverride;
	weightingOverride.group = "Training";
	weightingOverride.name = "Critic Head Loss Weighting";
	weightingOverride.value = "Contribution";
	stage.SetParameterOverrides({ weightingOverride });

	ASSERT_TRUE(stage.learnerConfig.critic.decomposed.lossWeighting == RocketForge::CriticHeadLossWeighting::Contribution);
}

TEST(TrainingStage, RejectsUnknownCriticHeadLossWeighting) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

	RocketForgeTraining::StageParameterOverride weightingOverride;
	weightingOverride.group = "Training";
	weightingOverride.name = "Critic Head Loss Weighting";
	weightingOverride.value = "Squared";

	std::string message;
	try {
		stage.SetParameterOverrides({ weightingOverride });
	} catch (const std::exception& e) {
		message = e.what();
	}

	ASSERT_TRUE(message.find("must be Equal or Contribution") != std::string::npos);
}

namespace {
	class NoUpdateCallStage : public RocketForge::TrainingStage {
	public:
		explicit NoUpdateCallStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			stageName = "no-update-call";
			timestepsPerIteration = 123'000;
			learningRate = 2e-4f;
		}
	};

	class DerivedNoUpdateCallStage : public NoUpdateCallStage {
	public:
		explicit DerivedNoUpdateCallStage(std::unique_ptr<Agent> agent) : NoUpdateCallStage(std::move(agent)) {
			timestepsPerIteration = 456'000;
		}
	};

	class LearningRateRampStage : public RocketForge::TrainingStage {
	public:
		explicit LearningRateRampStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			learningRate = RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 2e-4f, 5e-5f, 1000, 2000);
		}
	};
}

TEST(TrainingStage, LearningRateRampSchedulesBothLearnerRates) {
	std::unique_ptr<LearningRateRampStage> stage = RocketForge::TrainingStage::Create<LearningRateRampStage>(std::make_unique<Agent>());
	const RocketForge::LearnerConfig& ppo = stage->learnerConfig;

	ASSERT_TRUE(ppo.training.policy.learningRate.IsScheduled());
	ASSERT_TRUE(ppo.training.critic.learningRate.IsScheduled());
	ASSERT_NEAR(ppo.training.policy.learningRate.ValueAt(1500), 1e-4f, 1e-9f);
	ASSERT_NEAR(ppo.training.critic.learningRate.ValueAt(1500), 1e-4f, 1e-9f);
}

TEST(TrainingStage, CreateAppliesStagePropertiesWithoutExplicitUpdateConfigs) {
	std::unique_ptr<NoUpdateCallStage> stage = RocketForge::TrainingStage::Create<NoUpdateCallStage>(std::make_unique<Agent>());
	EXPECT_EQ(stage->learnerConfig.rollout.timestepsPerIteration, 123'000);
	EXPECT_EQ(stage->learnerConfig.rollout.batchSize, 123'000);
	EXPECT_FLOAT_EQ(stage->learnerConfig.training.policy.learningRate, 2e-4f);
	EXPECT_EQ(stage->learnerConfig.metricsGroupName, "no-update-call");
}

TEST(TrainingStage, CreateAppliesMostDerivedStageProperties) {
	std::unique_ptr<DerivedNoUpdateCallStage> stage = RocketForge::TrainingStage::Create<DerivedNoUpdateCallStage>(std::make_unique<Agent>());
	EXPECT_EQ(stage->learnerConfig.rollout.timestepsPerIteration, 456'000);
}

TEST(TrainingStage, CreateAppliesStageNameSetInConstructor) {
	std::unique_ptr<NoUpdateCallStage> stage = RocketForge::TrainingStage::Create<NoUpdateCallStage>(std::make_unique<Agent>());
	EXPECT_EQ(stage->learnerConfig.runtime.trainingStageName, "no-update-call");
}

TEST(TrainingStage, CreateTrainsInTheAgentsGameMode) {
	std::unique_ptr<Agent> agent = std::make_unique<Agent>();
	agent->gameMode = RocketSim::GameMode::DROPSHOT;

	std::unique_ptr<NoUpdateCallStage> stage = RocketForge::TrainingStage::Create<NoUpdateCallStage>(std::move(agent));
	EXPECT_EQ(stage->learnerConfig.gameMode, (uint8_t)RocketSim::GameMode::DROPSHOT);
}

namespace {
	/** An ExampleBot stage's rewards at a team size, by name; the reward pointers are already deleted. */
	std::map<std::string, RLGC::WeightedReward> ExampleStageRewards(const std::string& stageName, int teamSize) {
		const std::unique_ptr<RocketForge::TrainingStage> stage =
			RocketForge::StageRegistry::Create(stageName, AgentRegistry::Create("example-agent"));

		std::map<std::string, RLGC::WeightedReward> rewards;

		for (const RLGC::WeightedReward& weighted : stage->GetRewards(teamSize)) {
			rewards.emplace(weighted.reward->GetName(), weighted);
			delete weighted.reward;
		}

		return rewards;
	}

	std::vector<std::string> AdaptiveRewardNames(const std::map<std::string, RLGC::WeightedReward>& rewards) {
		std::vector<std::string> names;
		for (const auto& [name, weighted] : rewards)
			if (weighted.adaptiveSettings.enabled)
				names.push_back(name);

		return names;
	}
}

TEST(ExampleBotStages, AFirstReleaseBuildContinuesWithItsVersionsLearnerDefaults) {
	std::unique_ptr<Agent> agent = AgentRegistry::Create("example-agent");
	agent->behaviorVersion = RocketForge::FIRST_BEHAVIOR_VERSION;
	const std::unique_ptr<RocketForge::TrainingStage> stage = RocketForge::StageRegistry::Create("example-basic-score", std::move(agent));

	EXPECT_FALSE(stage->learnerConfig.PPO().useGoalCritic);
	EXPECT_FALSE(stage->learnerConfig.PPO().useEntropyController);
	EXPECT_FALSE(stage->learnerConfig.policyUpdate.maskEntropy);
	EXPECT_EQ(stage->GetTerminalConditions().size(), 2u) << "no episode time limit";
}

TEST(ExampleBotStages, ANewBuildLimitsEpisodeTime) {
	const std::unique_ptr<RocketForge::TrainingStage> stage =
		RocketForge::StageRegistry::Create("example-basic-score", AgentRegistry::Create("example-agent"));
	const auto conditions = stage->GetTerminalConditions();

	EXPECT_TRUE(std::ranges::any_of(conditions, [](const auto& condition) {
		return dynamic_cast<const RLGC::TimeoutCondition*>(condition.get()) != nullptr;
	}));
}

TEST(ExampleBotStages, WeightTuningAddsPerTeamAndAdaptiveWeightsToBasicScore) {
	const std::map<std::string, RLGC::WeightedReward> basic = ExampleStageRewards("example-basic-score", 1);
	EXPECT_EQ(basic.size(), 5u);
	EXPECT_TRUE(AdaptiveRewardNames(basic).empty());

	std::vector<float> touchWeights;

	for (int teamSize = 1; teamSize <= 3; teamSize++) {
		const std::map<std::string, RLGC::WeightedReward> tuned = ExampleStageRewards("example-weight-tuning", teamSize);
		EXPECT_EQ(tuned.size(), 8u);
		EXPECT_EQ(AdaptiveRewardNames(tuned), (std::vector<std::string>{"AirReward", "PickupBoostReward", "PlayerEventBumpedPenalty"}));

		const auto touch = std::find_if(tuned.begin(), tuned.end(), [](const auto& entry) {
			return entry.first.find("TouchBallReward") != std::string::npos;
		});
		ASSERT_NE(touch, tuned.end());
		ASSERT_TRUE(basic.contains(touch->first));
		touchWeights.push_back(touch->second.weight);
	}

	EXPECT_GT(touchWeights[0], touchWeights[1]);
	EXPECT_GT(touchWeights[1], touchWeights[2]);
}

TEST(TimeoutCondition, TruncatesAfterItsTime) {
	RLGC::TimeoutCondition condition(1.f);
	RLGC::GameState state;
	state.deltaTime = 0.25f;
	condition.Reset(state);

	for (int step = 0; step < 3; step++)
		EXPECT_FALSE(condition.IsTerminal(state)) << step;
	EXPECT_TRUE(condition.IsTerminal(state));
	EXPECT_TRUE(condition.IsTruncation());

	condition.Reset(state);
	EXPECT_FALSE(condition.IsTerminal(state));
}

TEST(TrainingStage, DefaultConditionsEndAnEpisodeAfterTwoMinutes) {
	int regularCount = 0, kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);
	std::vector<std::unique_ptr<RLGC::TerminalCondition>> conditions = stage.GetTerminalConditions();

	// A car touches the ball every step, so neither the no-touch timeout nor a goal ends the episode.
	RLGC::GameState state;
	state.deltaTime = 0.5f;
	state.players.resize(1);
	state.players[0].ballTouchedStep = true;
	for (auto& condition : conditions)
		condition->Reset(state);

	int steps = 0;
	bool truncated = false;
	while (steps < 1000 && !truncated) {
		steps++;
		for (auto& condition : conditions)
			truncated |= condition->IsTerminal(state) && condition->IsTruncation();
	}
	EXPECT_EQ(steps, 240);
}

namespace {
	std::unique_ptr<Agent> MakeAgentAtVersion(int behaviorVersion) {
		auto agent = std::make_unique<Agent>();
		agent->behaviorVersion = behaviorVersion;
		return agent;
	}

	class Fp32Stage : public RocketForge::TrainingStage {
	public:
		explicit Fp32Stage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			learnerConfig.compute.trainingPrecision = RocketForge::TrainingPrecision::FP32;
		}
	};
}

TEST(TrainingStage, LearnerDefaultsFollowTheAgentsBehaviorVersion) {
	using RocketForge::PolicyObjective;
	using RocketForge::TrainingPrecision;

	struct Case {
		int version;
		bool version2Features;
		TrainingPrecision precision;
		PolicyObjective objective;
		float gamma, minActionProbability;
	};

	const Case cases[] = {
		{RocketForge::FIRST_BEHAVIOR_VERSION, false, TrainingPrecision::FP32, PolicyObjective::ClippedPPO, 0.99f, 0.0001f},
		{RocketForge::BEHAVIOR_VERSION_2, true, TrainingPrecision::FP16, PolicyObjective::CispoPositive, 0.998f, 0.f},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.version);
		const RocketForge::TrainingStage stage(MakeAgentAtVersion(testCase.version));
		const RocketForge::LearnerConfig& config = stage.learnerConfig;

		EXPECT_FALSE(config.PPO().useEntropyController.has_value());
		EXPECT_EQ(config.PPO().useGoalCritic.has_value(), testCase.version2Features);
		EXPECT_FALSE(config.PPO().useReachability.has_value());
		EXPECT_EQ(config.policyUpdate.useFisherPenalty.has_value(), testCase.version2Features);
		EXPECT_EQ(config.policyUpdate.maskEntropy, testCase.version2Features);
		EXPECT_EQ(config.advantages.gamma, testCase.gamma);
		EXPECT_EQ(config.networks.inference.minActionProbability, testCase.minActionProbability);
		EXPECT_EQ(config.training.wienerPolicyForPPO, testCase.version2Features);
		EXPECT_EQ(config.compute.trainingPrecision, testCase.precision);
		EXPECT_EQ(config.policyUpdate.policyObjective.EffectivePPOMode(), testCase.objective);
	}
}

TEST(TrainingStage, AStageSettingWinsOverADefault) {
	std::unique_ptr<Agent> agent = MakeAgentAtVersion(RocketForge::BEHAVIOR_VERSION_2);
	const std::unique_ptr<Fp32Stage> stage = RocketForge::TrainingStage::Create<Fp32Stage>(std::move(agent));

	EXPECT_EQ(stage->learnerConfig.compute.trainingPrecision, RocketForge::TrainingPrecision::FP32);
	EXPECT_TRUE(stage->learnerConfig.PPO().useGoalCritic.has_value());
}

TEST(TrainingStage, BaseConditionsTimeOutExceptInVersion1) {
	for (const int version : {RocketForge::FIRST_BEHAVIOR_VERSION, RocketForge::BEHAVIOR_VERSION_2}) {
		SCOPED_TRACE(version);
		const RocketForge::TrainingStage stage(MakeAgentAtVersion(version));
		const std::vector<std::unique_ptr<RLGC::TerminalCondition>> conditions = stage.GetTerminalConditions();

		const bool timesOut = std::any_of(conditions.begin(), conditions.end(), [](const auto& condition) {
			return dynamic_cast<const RLGC::TimeoutCondition*>(condition.get()) != nullptr;
		});
		EXPECT_EQ(timesOut, version != RocketForge::FIRST_BEHAVIOR_VERSION);
	}
}

namespace {
	RocketForgeTraining::StageParameterOverride TrainingOverride(const char* name, const char* value) {
		RocketForgeTraining::StageParameterOverride override;
		override.group = "Training";
		override.name = name;
		override.value = value;
		return override;
	}
}

TEST(TrainingStage, ExecutionOverridesWinOverTheQueueEntry) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

	stage.SetParameterOverrides({TrainingOverride("Micro Batch Size", "25000")});
	stage.SetExecutionOverrides({TrainingOverride("Micro Batch Size", "50000")});

	EXPECT_EQ(stage.learnerConfig.rollout.microBatchSize, 50000);
}

TEST(TrainingStage, ExecutionOverridesSurviveApplySegmentId) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);
	stage.SetParameterOverrides({TrainingOverride("Micro Batch Size", "25000")});
	stage.SetExecutionOverrides({TrainingOverride("Micro Batch Size", "50000")});

	stage.ApplySegmentId("v1.02");
	stage.ApplyParameterOverrides();

	EXPECT_EQ(stage.learnerConfig.rollout.microBatchSize, 50000);
}

TEST(TrainingStage, InapplicableExecutionOverrideIsSkipped) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);
	stage.learnerConfig.policyUpdate.useFisherPenalty.reset();

	EXPECT_NO_THROW(stage.SetExecutionOverrides({TrainingOverride("Fisher Rows Per Chunk", "4096")}));
	EXPECT_NO_THROW(stage.SetExecutionOverrides({{.group = "Environment", .name = "Performance Cores Only", .value = "true"}}));
	EXPECT_FALSE(stage.learnerConfig.policyUpdate.useFisherPenalty.has_value());
}

TEST(TrainingStage, OptimizerStepRowsIgnoreAMachineMicroBatchInEitherOrder) {
	for (const bool machineFirst : {false, true}) {
		SCOPED_TRACE(machineFirst);
		int regularCount = 0;
		int kickoffCount = 0;
		TestStateSetterStage stage(regularCount, kickoffCount, 1.f);

		if (machineFirst)
			stage.SetExecutionOverrides({TrainingOverride("Micro Batch Size", "100000")});
		stage.SetParameterOverrides({TrainingOverride("Micro Batch Size", "25000")});
		if (!machineFirst)
			stage.SetExecutionOverrides({TrainingOverride("Micro Batch Size", "100000")});

		EXPECT_EQ(stage.learnerConfig.rollout.microBatchSize, 100'000);
		EXPECT_EQ(stage.learnerConfig.rollout.OptimizerStepRows(), 25'000);

		stage.ApplySegmentId("v1.02");
		stage.ApplyParameterOverrides();
		EXPECT_EQ(stage.learnerConfig.rollout.microBatchSize, 100'000);
		EXPECT_EQ(stage.learnerConfig.rollout.OptimizerStepRows(), 25'000);
	}
}

TEST(TrainingStage, OptimizerStepRowsAreTheMicroBatchWithoutAMachineOverride) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);
	const RocketForge::RolloutConfig& rollout = stage.learnerConfig.rollout;

	stage.SetParameterOverrides({TrainingOverride("Micro Batch Size", "25000")});
	EXPECT_FALSE(rollout.stageMicroBatchSize.has_value());
	EXPECT_EQ(rollout.OptimizerStepRows(), 25'000);

	stage.SetExecutionOverrides({TrainingOverride("Fit Micro Batch To Memory", "false")});
	EXPECT_FALSE(rollout.stageMicroBatchSize.has_value());
	EXPECT_EQ(rollout.OptimizerStepRows(), 25'000);
}

TEST(TrainingStage, OptimizerStepRowsKeepTheStagesOwnValue) {
	int regularCount = 0;
	int kickoffCount = 0;
	TestStateSetterStage stage(regularCount, kickoffCount, 1.f);
	RocketForge::RolloutConfig& rollout = stage.learnerConfig.rollout;
	rollout.microBatchSize = 40'000;

	stage.SetExecutionOverrides({TrainingOverride("Micro Batch Size", "100000")});
	EXPECT_EQ(rollout.OptimizerStepRows(), 40'000);

	stage.ApplyParameterOverrides();
	EXPECT_EQ(rollout.microBatchSize, 100'000);
	EXPECT_EQ(rollout.OptimizerStepRows(), 40'000);

	// A value the stage writes after the machine's override replaces the remembered one.
	rollout.microBatchSize = 30'000;
	stage.ApplyParameterOverrides();
	EXPECT_EQ(rollout.microBatchSize, 100'000);
	EXPECT_EQ(rollout.OptimizerStepRows(), 30'000);
}

TEST(TrainingStage, ThreadSettingsLeaveTheSetupUnchanged) {
	const std::unique_ptr<RocketForge::TrainingStage> stage =
		RocketForgeTraining::CreateTrainingStage("example-agent", "example-basic-score", {}, {});
	ASSERT_NE(stage, nullptr);
	const std::string hash = RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(stage.get()));

	stage->SetExecutionOverrides({
		{.group = "Environment", .name = "Collection Threads", .value = "14"},
		{.group = "Environment", .name = "Idle Spin Microseconds", .value = "50"},
	});

	EXPECT_EQ(RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(stage.get())), hash);
}

namespace {
	/** Sets values that equal the base class's defaults, which must still count as set. */
	class OwnRatesStage : public RocketForge::TrainingStage {
	public:
		explicit OwnRatesStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			learnerConfig.rollout.batchSize = 50'000;
			learnerConfig.training.critic.learningRate = 1.5e-4f;
			timestepsPerIteration = 100'000;
			learningRate = 3e-4f;
		}
	};

	RocketForgeTraining::StageParameterOverride GamesOverride(const char* value) {
		return {.group = "Environment", .name = "Games", .value = value};
	}

	RocketForgeTraining::StageParameterOverride RewardWeightOverride(const char* name, const char* value) {
		return {.kind = RocketForgeTraining::StageParameterOverrideKind::RewardWeight, .name = name, .value = value};
	}

	/** Rewards, setters and an end condition whose settings a test can change. */
	class SetupRecordStage : public RocketForge::TrainingStage {
	public:
		explicit SetupRecordStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			weightedTeamSizes = {{1, 1.f}, {2, 1.f}};
		}

		float teamSpirit = 0.3f;
		float teamWeight = 2.f;
		float setterWeight = 1.f;
		float nestedWeight = 1.f;
		float timeoutSeconds = 60.f;

	protected:
		std::vector<RocketForge::RewardSpec> GetRewardSpecs() const override {
			return {
				{new RLGC::AirReward(), {1.f, teamWeight, teamWeight}},
				{new RLGC::ZeroSumReward(new RLGC::TouchBallReward(), teamSpirit), {0.f, 5.f, 5.f}},
			};
		}

		std::vector<RocketForge::WeightedStateSetter> GetStateSetters() const override {
			const std::vector<std::pair<RLGC::StateSetter*, float>> mix = {{new RLGC::KickoffState(), nestedWeight}};
			return {{new RLGC::KickoffState(), setterWeight}, {new RLGC::CombinedState(mix), 1.f}};
		}

		std::vector<std::unique_ptr<RLGC::TerminalCondition>> GetTerminalConditions() const override {
			std::vector<std::unique_ptr<RLGC::TerminalCondition>> conditions;
			conditions.push_back(std::make_unique<RLGC::TimeoutCondition>(timeoutSeconds));
			return conditions;
		}
	};

	/** Sets its rewards only per team size, so the setup's reward table lacks its 1v1 weight. */
	class RewardsByTeamSizeStage : public RocketForge::TrainingStage {
	public:
		using TrainingStage::TrainingStage;

		float soloWeight = 1.f;

		std::vector<RLGC::WeightedReward> GetRewards(int maxTeamSize) const override {
			const float teamWeight = 2.f;
			return {{new RLGC::AirReward(), maxTeamSize == 1 ? soloWeight : teamWeight}};
		}
	};

	std::unique_ptr<SetupRecordStage> MakeSetupRecordStage() {
		std::unique_ptr<Agent> agent = std::make_unique<Agent>();
		agent->maxTeamSize = 2;
		return RocketForge::TrainingStage::Create<SetupRecordStage>(std::move(agent));
	}

	/** The weights of a reward list, which this deletes. */
	std::vector<float> TakeWeights(const std::vector<RLGC::WeightedReward>& rewards) {
		std::vector<float> weights;

		for (const RLGC::WeightedReward& weighted : rewards) {
			const std::unique_ptr<RLGC::Reward> reward(weighted.reward);
			weights.push_back(weighted.weight);
		}

		return weights;
	}
}

TEST(TrainingStage, KeepsTheBatchSizeAndRatesItSets) {
	const auto stage = RocketForge::TrainingStage::Create<OwnRatesStage>(std::make_unique<Agent>());
	const RocketForge::LearnerConfig& config = stage->learnerConfig;

	const auto expectOwnValues = [&config] {
		EXPECT_EQ(config.rollout.timestepsPerIteration, 100'000);
		EXPECT_EQ(config.rollout.batchSize, 50'000);
		EXPECT_EQ(config.training.policy.learningRate.target, 3e-4f);
		EXPECT_EQ(config.training.critic.learningRate.target, 1.5e-4f);
	};
	expectOwnValues();

	stage->ApplySegmentId("v1.02");
	stage->ApplyParameterOverrides();
	expectOwnValues();

	stage->SetParameterOverrides({TrainingOverride("Learning Rate", "1e-4"), TrainingOverride("Timesteps / Iteration", "60000")});
	EXPECT_EQ(config.training.critic.learningRate.target, 1e-4f) << "an override beats the stage's own value";
	EXPECT_EQ(config.rollout.batchSize, 60'000);
}

TEST(TrainingStage, OverridesEqualToTheStagesDefaultsSurviveExecutionOverrides) {
	const auto stage = RocketForge::TrainingStage::Create<NoUpdateCallStage>(std::make_unique<Agent>());
	const RocketForge::LearnerConfig& config = stage->learnerConfig;
	ASSERT_EQ(config.rollout.batchSize, 123'000);
	ASSERT_EQ(config.training.critic.learningRate.target, 2e-4f);

	stage->SetParameterOverrides({
		TrainingOverride("Timesteps / Iteration", "200000"),
		TrainingOverride("Batch Size", "123000"),
		TrainingOverride("Learning Rate", "1e-4"),
		TrainingOverride("Critic LR", "2e-4"),
	});
	stage->SetExecutionOverrides({TrainingOverride("Micro Batch Size", "50000")});

	EXPECT_EQ(config.rollout.batchSize, 123'000);
	EXPECT_EQ(config.training.policy.learningRate.target, 1e-4f);
	EXPECT_EQ(config.training.critic.learningRate.target, 2e-4f);
}

TEST(TrainingStage, ConfigDerivedInUpdateConfigsIsNotCompounded) {
	class HalvedBatchStage : public OwnRatesStage {
	public:
		using OwnRatesStage::OwnRatesStage;

		void UpdateConfigs() override {
			OwnRatesStage::UpdateConfigs();
			learnerConfig.rollout.batchSize /= 2;
		}
	};

	const auto stage = RocketForge::TrainingStage::Create<HalvedBatchStage>(std::make_unique<Agent>());
	EXPECT_EQ(stage->learnerConfig.rollout.batchSize, 25'000);

	stage->ApplySegmentId("v1.02");
	EXPECT_EQ(stage->learnerConfig.rollout.batchSize, 25'000);
}

TEST(TrainingStage, FitsTheMachinesGamesToTheStage) {
	struct Case {
		const char* name;
		const char* machineGames;
		std::vector<RocketForgeTraining::StageParameterOverride> rowOverrides;
		bool fit;
		int expected;
		bool lowered;
	};

	// 58 steps per player is the least that is useful with the default gamma and lambda.
	const std::vector<Case> cases = {
		{"too many for 3v3 keeps the stage's own", "1024", {{.group = "Environment", .name = "Team Sizes", .value = "3v3"}}, true, 256, true
		},
		{"lowered to what 1v1 can use", "1024", {}, true, 430, true},
		{"few enough", "300", {}, true, 300, false},
		{"fewer than the stage's own", "64", {}, true, 64, false},
		{"the row's own number wins", "1024", {GamesOverride("700")}, true, 700, false},
		{"--exec is used as given", "1024", {}, false, 1024, false},
	};

	for (const Case& test : cases) {
		SCOPED_TRACE(test.name);
		std::unique_ptr<Agent> agent = std::make_unique<Agent>();
		agent->maxTeamSize = 3;
		const auto stage = RocketForge::TrainingStage::Create<NoUpdateCallStage>(std::move(agent));
		std::vector<RocketForgeTraining::StageParameterOverride> overrides = test.rowOverrides;
		overrides.push_back(TrainingOverride("Timesteps / Iteration", "50000"));
		stage->SetParameterOverrides(overrides);
		stage->SetExecutionOverrides({GamesOverride(test.machineGames)}, test.fit);
		EXPECT_NEAR(stage->learnerConfig.numGames, test.expected, 2);
		EXPECT_EQ(!stage->DescribeFittedGames().empty(), test.lowered);

		const int games = stage->learnerConfig.numGames;
		stage->ApplySegmentId("v1.02");
		stage->ApplyParameterOverrides();
		EXPECT_EQ(stage->learnerConfig.numGames, games) << "applying again must start from the stage's own number";
	}
}

TEST(TrainingStage, RewardOverrideAppliesToTheTeamSizesThatUseTheReward) {
	const std::unique_ptr<SetupRecordStage> stage = MakeSetupRecordStage();
	stage->SetParameterOverrides({RewardWeightOverride("TouchBallReward", "9")});

	EXPECT_EQ(TakeWeights(stage->GetConfiguredRewards(1)), std::vector<float>{1.f});
	EXPECT_EQ(TakeWeights(stage->GetConfiguredRewards(2)), (std::vector<float>{2.f, 9.f}));
	EXPECT_EQ(TakeWeights(stage->GetConfiguredRewards()), std::vector<float>{1.f}) << "1v1 lacks the reward, which is no error";

	std::vector<std::string> names;
	for (const auto& [name, weight] : stage->ListRewardWeights())
		names.push_back(name);
	EXPECT_EQ(names, (std::vector<std::string>{"AirReward", "TouchBallReward"}));

	stage->SetParameterOverrides({RewardWeightOverride("AirReward", "0"), RewardWeightOverride("TouchBallReward", "0")});
	EXPECT_FALSE(stage->HasAnyReward());

	stage->SetParameterOverrides({RewardWeightOverride("NoSuchReward", "9")});
	EXPECT_THROW(stage->GetConfiguredRewards(), std::exception);
}

TEST(TrainingStage, FreesTheRewardsWithoutAWeight) {
	struct CountedReward : RLGC::AirReward {
		int& live;

		explicit CountedReward(int& live) : live(live) { live++; }

		~CountedReward() override { live--; }
	};

	class PartlyWeightlessStage : public RocketForge::TrainingStage {
	public:
		using TrainingStage::TrainingStage;
		mutable int live = 0;

		std::vector<RLGC::WeightedReward> GetRewards() const override {
			return CombineRewards(
				{{new CountedReward(live), 0.f}, {new CountedReward(live), 1.f}},
				{{new CountedReward(live), 0.f}, {new CountedReward(live), 2.f}}
			);
		}
	};

	const auto stage = RocketForge::TrainingStage::Create<PartlyWeightlessStage>(std::make_unique<Agent>());

	EXPECT_EQ(TakeWeights(stage->GetConfiguredRewards()), (std::vector<float>{1.f, 0.f, 2.f}));
	EXPECT_EQ(stage->live, 0) << "combining freed the base reward it left out";

	EXPECT_TRUE(stage->HasAnyReward());
	EXPECT_EQ(stage->live, 0) << "filtering freed the new reward without a weight";
}

// Combining drops rewards without a weight, and an empty list means the built-in rewards.
TEST(TrainingStage, AStageWhoseRewardsAllWeighNothingHasNone) {
	class CombinedRewardsStage : public RocketForge::TrainingStage {
	public:
		using TrainingStage::TrainingStage;
		float weight = 0;

	protected:
		std::vector<RocketForge::RewardSpec> GetRewardSpecs() const override {
			return CombineRewardSpecs({{new RLGC::AirReward(), weight}}, {{new RLGC::TouchBallReward(), 0.f}});
		}
	};

	const auto stage = RocketForge::TrainingStage::Create<CombinedRewardsStage>(std::make_unique<Agent>());
	EXPECT_FALSE(stage->HasAnyReward());
	EXPECT_TRUE(TakeWeights(stage->GetConfiguredRewards()).empty()) << "not the built-in rewards";

	stage->weight = 2;
	EXPECT_TRUE(stage->HasAnyReward());
	EXPECT_EQ(TakeWeights(stage->GetConfiguredRewards()), std::vector<float>{2.f});
}

TEST(TrainingStage, SetupRecordNoticesWhatTheHashMisses) {
	const RocketForge::StageSetupRecord original = MakeSetupRecordStage()->RecordSetup();
	EXPECT_EQ(MakeSetupRecordStage()->RecordSetup(), original);

	struct Case {
		const char* field;
		std::function<void(SetupRecordStage&)> change;
	};

	const std::vector<Case> cases = {
		{"Rewards (Team Size 2) / AirReward", [](SetupRecordStage& stage) { stage.teamWeight = 3.f; }},
		{"Rewards (Team Size 2) / TouchBallReward", [](SetupRecordStage& stage) { stage.teamSpirit = 0.5f; }},
		{"State Setters / KickoffState", [](SetupRecordStage& stage) { stage.setterWeight = 2.f; }},
		{"State Setters / CombinedState", [](SetupRecordStage& stage) { stage.nestedWeight = 2.f; }},
		{"End Conditions / TimeoutCondition", [](SetupRecordStage& stage) { stage.timeoutSeconds = 90.f; }},
	};

	for (const Case& test : cases) {
		SCOPED_TRACE(test.field);
		const std::unique_ptr<SetupRecordStage> stage = MakeSetupRecordStage();
		test.change(*stage);
		const std::vector<RocketForge::TrainingSetupDiff> diffs = RocketForge::DiffStageSetups(original, stage->RecordSetup());
		ASSERT_EQ(diffs.size(), 1u);
		EXPECT_EQ(diffs[0].field, test.field);
	}
}

TEST(TrainingStage, SetupRecordNoticesASoloWeightTheRewardTableLacks) {
	const auto stage = RocketForge::TrainingStage::Create<RewardsByTeamSizeStage>(std::make_unique<Agent>());
	const RocketForge::StageSetupRecord original = stage->RecordSetup();
	stage->soloWeight = 4.f;

	const std::vector<RocketForge::TrainingSetupDiff> diffs = RocketForge::DiffStageSetups(original, stage->RecordSetup());
	ASSERT_EQ(diffs.size(), 1u);
	EXPECT_EQ(diffs[0].field, "Rewards (Team Size 1) / AirReward");
}
