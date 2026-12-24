#include <gtest/gtest.h>
#include "TestSupport.h"

#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <RocketForgeLearner/Ratings/MmrScale.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <TrainingStage.h>

#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>

TEST(TrainingSetupSnapshot, SerializeRoundTrip) {
	RocketForge::TrainingSetupSnapshot snapshot = {};
	snapshot.agentName = "example-agent";
	snapshot.stageName = "ball-chase";
	snapshot.versionId = "v1.0";
	snapshot.savedAt = "2026-07-19";

	RocketForge::RewardTableEntry reward = {};
	reward.name = "TouchBall";
	reward.weight = 2.f;
	reward.effectiveMax = 4.f;
	reward.range.minValue = -1.f;
	reward.range.maxValue = 1.f;
	reward.category = RLGC::RewardCategory::EVENT;
	snapshot.rewards.push_back(reward);

	snapshot.hyperparameters.push_back({ "PPO", "entropy", "0.01" });

	nlohmann::json j;
	RocketForge::JsonSave(snapshot, j);

	ASSERT_EQ(j["agent"].get<std::string>(), "example-agent");
	ASSERT_EQ(j["rewards"][0]["category"].get<std::string>(), "event");
	ASSERT_EQ(j["rewards"][0]["range"]["min"].get<float>(), -1.f);
	ASSERT_EQ(j["hyperparameters"][0]["group"].get<std::string>(), "PPO");
	ASSERT_TRUE(j["agent_setup"].is_null());

	RocketForge::TrainingSetupSnapshot loaded = {};
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, loaded);
	ASSERT_TRUE(errors.empty());
	ASSERT_TRUE(loaded.rewards[0].category == RLGC::RewardCategory::EVENT);
	ASSERT_EQ(loaded.rewards[0].range.maxValue, 1.f);
}

namespace {
	constexpr const char* SNAPSHOT_TEST_AGENT_NAME = "test-advantage-norm-agent";

	std::unique_ptr<Agent> MakeSnapshotTestAgent() {
		auto agent = std::make_unique<Agent>();
		agent->agentName = SNAPSHOT_TEST_AGENT_NAME;
		return agent;
	}

	class SnapshotTestStage : public RocketForge::TrainingStage {
	public:
		explicit SnapshotTestStage(std::unique_ptr<Agent> agent = MakeSnapshotTestAgent()) : TrainingStage(std::move(agent)) {
			AgentRegistry::RegisterOrReplace(SNAPSHOT_TEST_AGENT_NAME, MakeSnapshotTestAgent);
			UpdateConfigs();
		}
	};

	constexpr const char* DECOMPOSED_TEST_AGENT_NAME = "test-decomposed-critic-agent";

	std::unique_ptr<Agent> MakeDecomposedCriticTestAgent() {
		auto agent = std::make_unique<Agent>();
		agent->agentName = DECOMPOSED_TEST_AGENT_NAME;
		agent->criticValueHeads = RocketForge::CriticValueHeads::PerReward;
		return agent;
	}

	class DecomposedCriticTestStage : public RocketForge::TrainingStage {
	public:
		DecomposedCriticTestStage() : TrainingStage(MakeDecomposedCriticTestAgent()) {
			AgentRegistry::RegisterOrReplace(DECOMPOSED_TEST_AGENT_NAME, MakeDecomposedCriticTestAgent);
		}
	};

	std::optional<std::string> FindParameter(
		const RocketForge::TrainingSetupSnapshot& snapshot,
		const std::string& group,
		const std::string& name) {
		for (const RocketForge::TrainingSetupParameter& parameter : snapshot.hyperparameters)
			if (parameter.group == group && parameter.name == name)
				return parameter.value;

		return std::nullopt;
	}

	std::optional<std::string> FindTrainingParameter(const RocketForge::TrainingSetupSnapshot& snapshot, const std::string& name) {
		return FindParameter(snapshot, "Training", name);
	}

	bool HasScheduleParameterStartingWith(const RocketForge::TrainingSetupSnapshot& snapshot, const std::string& prefix) {
		for (const RocketForge::TrainingSetupParameter& parameter : snapshot.hyperparameters)
			if (parameter.group == "Schedules" && parameter.name.rfind(prefix, 0) == 0)
				return true;

		return false;
	}
}

TEST(TrainingSetupSnapshot, UnscheduledLearningRatesKeepTheirParameters) {
	SnapshotTestStage stage;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_EQ(FindTrainingParameter(snapshot, "Learning Rate").value_or(""), std::string("0.00015"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "Policy LR").value_or(""), std::string("0.00015"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "Critic LR").value_or(""), std::string("0.00015"));
	ASSERT_FALSE(HasScheduleParameterStartingWith(snapshot, "PPO/Policy LR"));
	ASSERT_FALSE(HasScheduleParameterStartingWith(snapshot, "PPO/Critic LR"));
}

TEST(TrainingSetupSnapshot, RecordsNoRetiredRolloutSettings) {
	SnapshotTestStage stage;
	const RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_FALSE(FindTrainingParameter(snapshot, "Max Episode Duration").has_value());
	EXPECT_FALSE(FindTrainingParameter(snapshot, "Overbatching").has_value());
}

TEST(TrainingSetupSnapshot, RecordsLearningRateRamps) {
	SnapshotTestStage stage;
	stage.learnerConfig.training.policy.learningRate =
		RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 2e-4f, 5e-5f, 1000, 2000);
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_EQ(FindParameter(snapshot, "Schedules", "PPO/Policy LR Shape").value_or(""), std::string("exponential"));

	const char* const recordedSuffixes[] = { " Target", " Amplitude", " Min", " Max", " Period Timesteps", " Start Timestep" };
	for (const char* suffix : recordedSuffixes) {
		SCOPED_TRACE(suffix);
		ASSERT_TRUE(FindParameter(snapshot, "Schedules", std::string("PPO/Policy LR") + suffix).has_value());
	}
}

TEST(TrainingSetupSnapshot, MmrDriftOverrideRoundTripsOnTheMmrScale) {
	SnapshotTestStage defaults;
	const RocketForge::TrainingSetupSnapshot defaultSnapshot = RocketForge::MakeTrainingSetupSnapshot(&defaults);
	const float defaultDrift = std::stof(FindParameter(defaultSnapshot, "Skill Test", "MMR Drift Per 100M").value_or("nan"));
	ASSERT_NEAR(defaultDrift, 50.0 * RocketForge::LEGACY_MMR_MULTIPLIER, 1e-3);

	SnapshotTestStage stage;
	stage.SetParameterOverrides({{.group = "Skill Test", .name = "MMR Drift Per 100M", .value = "40"}});
	ASSERT_EQ(stage.learnerConfig.skillTracker.ratingDriftSigmaPer100MTimesteps, 40.0f);

	const std::string recorded =
		FindParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Skill Test", "MMR Drift Per 100M").value_or("nan");
	ASSERT_EQ(recorded, "40");

	// Reapplying the recorded value gives the same config and snapshot.
	SnapshotTestStage replayed;
	replayed.SetParameterOverrides({{.group = "Skill Test", .name = "MMR Drift Per 100M", .value = recorded}});

	ASSERT_EQ(
		replayed.learnerConfig.skillTracker.ratingDriftSigmaPer100MTimesteps,
		stage.learnerConfig.skillTracker.ratingDriftSigmaPer100MTimesteps
	);
	ASSERT_EQ(FindParameter(RocketForge::MakeTrainingSetupSnapshot(&replayed), "Skill Test", "MMR Drift Per 100M").value_or(""), recorded);
}

TEST(TrainingSetupSnapshot, SineSchedulesRecordNoShape) {
	SnapshotTestStage stage;
	stage.learnerConfig.policyUpdate.entropyScale = RocketForge::ScheduledFloat(0.02f, 0.01f, 100);
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_TRUE(FindParameter(snapshot, "Schedules", "PPO/Entropy Scale Target").has_value());
	ASSERT_FALSE(FindParameter(snapshot, "Schedules", "PPO/Entropy Scale Shape").has_value());
}

TEST(TrainingSetupSnapshot, CriticNetworksOverrideRestoresSingleCriticSetup) {
	SnapshotTestStage stage;
	stage.learnerConfig.critic.networkCount = 2;
	ASSERT_TRUE(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Critic Networks").has_value());

	RocketForgeTraining::StageParameterOverride setting;
	setting.group = "Training";
	setting.name = "Critic Networks";
	setting.value = "1";
	stage.SetParameterOverrides({ setting });
	ASSERT_EQ(RocketForge::ResolveCriticNetworkCount(stage.learnerConfig), 1);
	ASSERT_FALSE(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Critic Networks").has_value());
}

TEST(TrainingSetupSnapshot, RecordsACustomOptimizerInPlaceOfTheStockOne) {
	SnapshotTestStage stage;
	ASSERT_TRUE(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Policy Optimizer").has_value());

	stage.learnerConfig.training.policy.customOptimizer = RocketForge::CustomOptimizerConfig{"BotOptimizer", {{"beta", 0.5}}};
	const auto snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	EXPECT_EQ(FindTrainingParameter(snapshot, "Policy Custom Optimizer").value_or(""), "BotOptimizer");
	EXPECT_EQ(FindTrainingParameter(snapshot, "Policy Custom Optimizer Settings").value_or(""), "{\"beta\":0.5}");
	EXPECT_FALSE(FindTrainingParameter(snapshot, "Policy Optimizer").has_value());
	EXPECT_FALSE(FindTrainingParameter(snapshot, "Wiener Floor").has_value());
	EXPECT_TRUE(FindTrainingParameter(snapshot, "Critic Optimizer").has_value());
}

TEST(TrainingSetupSnapshot, RecordsResolvedCriticNetworks) {
	SnapshotTestStage stage;
	EXPECT_FALSE(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Critic Networks").has_value());
	stage.learnerConfig.critic.networkCount = 2;
	EXPECT_EQ(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Critic Networks").value_or(""), std::string("2"));

	stage.learnerConfig.critic.networkCount = 0;
	EXPECT_EQ(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Critic Networks").value_or(""), std::string("0"));

	SnapshotTestStage ppgStage;
	ppgStage.learnerConfig.UsePPG();
	EXPECT_FALSE(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&ppgStage), "Critic Networks").has_value());
}

TEST(TrainingSetupSnapshot, ContinuingAnOlderPpoSetupKeepsItsHeadsAndHonorsOverrides) {
	SnapshotTestStage fresh;
	EXPECT_FALSE(fresh.learnerConfig.UsesHlGauss());
	fresh.learnerConfig.critic.useHlGauss.emplace();
	EXPECT_FALSE(fresh.learnerConfig.UsesReachability());
	fresh.learnerConfig.PPO().useReachability.emplace();
	const auto enabled = RocketForge::MakeTrainingSetupSnapshot(&fresh);
	RocketForge::RestorePpoHeadDefaults(fresh, enabled);
	EXPECT_TRUE(fresh.learnerConfig.UsesHlGauss());
	EXPECT_TRUE(fresh.learnerConfig.UsesReachability());

	SnapshotTestStage continued;
	continued.learnerConfig.PPO().useReachability.emplace();
	const std::vector<std::string> dropped = RocketForge::RestorePpoHeadDefaults(continued, {});
	EXPECT_EQ(dropped, (std::vector<std::string>{"Reachability", "Goal Critic"}));

	EXPECT_FALSE(continued.learnerConfig.UsesHlGauss());
	EXPECT_FALSE(continued.learnerConfig.UsesReachability());
	EXPECT_FALSE(continued.learnerConfig.PPO().useGoalCritic);

	using Kind = RocketForgeTraining::StageParameterOverrideKind;
	continued.SetParameterOverrides({{Kind::Hyperparameter, "Training", "HL-Gauss", "true"}});
	RocketForge::RestorePpoHeadDefaults(continued, {});
	EXPECT_TRUE(continued.learnerConfig.UsesHlGauss());
}

TEST(TrainingSetupSnapshot, HlGaussOverridesDescribeOnlyEffectiveStageSettings) {
	SnapshotTestStage stage;
	stage.learnerConfig.critic.useHlGauss.reset();
	stage.learnerConfig.advantages.criticTargetLambda = stage.learnerConfig.advantages.lambda;
	auto snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);
	ASSERT_FALSE(FindTrainingParameter(snapshot, "HL-Gauss Bins"));
	ASSERT_FALSE(FindTrainingParameter(snapshot, "Critic Target Lambda"));

	using Kind = RocketForgeTraining::StageParameterOverrideKind;
	stage.SetParameterOverrides(
		{{Kind::Hyperparameter, "Training", "HL-Gauss", "true"},
		 {Kind::Hyperparameter, "Training", "HL-Gauss Bins", "51"},
		 {Kind::Hyperparameter, "Training", "Critic Target Lambda", "1"}}
	);

	snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_EQ(FindTrainingParameter(snapshot, "HL-Gauss"), "true");
	ASSERT_EQ(FindTrainingParameter(snapshot, "HL-Gauss Bins"), "51");
	ASSERT_EQ(FindTrainingParameter(snapshot, "Critic Target Lambda"), "1");
}

TEST(TrainingSetupSnapshot, RecordsSelfImitationForEnabledPpoStages) {
	SnapshotTestStage stage;
	stage.learnerConfig.PPO().useSelfImitation.emplace();
	const auto defaults = RocketForge::MakeTrainingSetupSnapshot(&stage);
	ASSERT_TRUE(FindTrainingParameter(defaults, "Self Imitation").has_value());
	EXPECT_EQ(FindTrainingParameter(defaults, "Self Imitation Return Activation").value_or(""), "RELU");

	stage.learnerConfig.PPO().useSelfImitation->returnActivation = RocketForge::ModelActivationType::LEAKY_RELU;
	stage.learnerConfig.PPO().useReachability.emplace();
	stage.learnerConfig.PPO().useReachability->activationType = RocketForge::ModelActivationType::TANH;
	const auto custom = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_EQ(FindTrainingParameter(custom, "Self Imitation Return Activation").value_or(""), "LEAKY_RELU");
	EXPECT_EQ(FindTrainingParameter(custom, "Reach Activation").value_or(""), "TANH");

	RocketForgeTraining::StageParameterOverride setting;
	setting.group = "Training";
	setting.name = "Self Imitation";
	setting.value = "false";
	stage.SetParameterOverrides({ setting });
	ASSERT_FALSE(stage.learnerConfig.PPO().useSelfImitation);
	ASSERT_FALSE(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Self Imitation").has_value());
}

namespace {
	const std::vector<std::string> SIL_SETTINGS = {
		"SIL Coefficient", "SIL Return Warmup Updates", "SIL Scoring Warmup Updates", "SIL Admission Quantile",
		"SIL Return Expectile", "SIL Scoring Expectile", "SIL Return LR", "SIL Max Return Rows", "SIL Scoring Grad Clip Norm",
	};
}

TEST(TrainingSetupSnapshot, SilSettingsOnlyWhenSelfImitationIsOn) {
	SnapshotTestStage stage;
	stage.learnerConfig.PPO().useSelfImitation.emplace();
	const RocketForge::TrainingSetupSnapshot on = RocketForge::MakeTrainingSetupSnapshot(&stage);
	for (const std::string& name : SIL_SETTINGS)
		EXPECT_TRUE(FindTrainingParameter(on, name).has_value()) << name;
	EXPECT_EQ(FindTrainingParameter(on, "SIL Coefficient"), "0.05");

	stage.learnerConfig.PPO().useSelfImitation.reset();
	const RocketForge::TrainingSetupSnapshot off = RocketForge::MakeTrainingSetupSnapshot(&stage);
	for (const std::string& name : SIL_SETTINGS)
		EXPECT_FALSE(FindTrainingParameter(off, name).has_value()) << name;
}

TEST(TrainingSetupSnapshot, PpgStageRecordsNoPpoOnlySettings) {
	SnapshotTestStage stage;
	stage.learnerConfig.UsePPG();
	const RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);
	for (const char* name : { "Epochs", "Self Imitation", "Entropy Controller", "SIL Coefficient" })
		EXPECT_FALSE(FindTrainingParameter(snapshot, name).has_value()) << name;
	EXPECT_TRUE(FindParameter(snapshot, "PPG", "Policy Epochs").has_value());
}

TEST(TrainingSetupSnapshot, RecordsResolvedOptimizersAndNoWienerSwitch) {
	SnapshotTestStage stage;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_EQ(FindTrainingParameter(snapshot, "Policy Optimizer"), "WIENER_ADAM");
	EXPECT_EQ(FindTrainingParameter(snapshot, "Critic Optimizer"), "ADAM");
	EXPECT_FALSE(FindTrainingParameter(snapshot, "Wiener Policy Adam").has_value());

	stage.learnerConfig.training.defaultOptimizer = RocketForge::ModelOptimType::MUON;
	snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_EQ(FindTrainingParameter(snapshot, "Policy Optimizer"), "MUON");
	EXPECT_FALSE(FindTrainingParameter(snapshot, "Wiener Floor").has_value());
}

TEST(TrainingSetupSnapshot, GradClipNormsOmittedAtDefault) {
	SnapshotTestStage stage;
	for (const char* name : { "Policy Grad Clip Norm", "Critic Grad Clip Norm", "Shared Head Grad Clip Norm" })
		EXPECT_FALSE(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), name).has_value()) << name;

	stage.learnerConfig.training.critic.gradClipNorm = 1.f;
	stage.learnerConfig.training.sharedHead.gradClipNorm = 2.f;
	const RocketForge::TrainingSetupSnapshot changed = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_EQ(FindTrainingParameter(changed, "Critic Grad Clip Norm"), "1");
	EXPECT_EQ(FindTrainingParameter(changed, "Shared Head Grad Clip Norm"), "2");
}

TEST(TrainingSetupSnapshot, OmitsAdvantageNormalizationParametersAtDefaults) {
	SnapshotTestStage stage;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_FALSE(FindTrainingParameter(snapshot, "Normalize Advantages").has_value());
	ASSERT_FALSE(FindTrainingParameter(snapshot, "Advantage Norm Epsilon").has_value());
	ASSERT_FALSE(FindTrainingParameter(snapshot, "Policy Grad Clip Norm").has_value());
}

TEST(TrainingSetupSnapshot, RecordsAdvantageNormalizationWhenEnabled) {
	SnapshotTestStage stage;
	stage.learnerConfig.policyUpdate.normalizeAdvantages = true;
	stage.learnerConfig.training.policy.gradClipNorm = 1.7f;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_EQ(FindTrainingParameter(snapshot, "Normalize Advantages").value_or(""), std::string("true"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "Advantage Norm Epsilon").value_or(""), std::string("1e-08"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "Policy Grad Clip Norm").value_or(""), std::string("1.7"));
}

TEST(TrainingSetupSnapshot, OmitsTF32MatmulAtDefault) {
	SnapshotTestStage stage;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_FALSE(FindTrainingParameter(snapshot, "Use TF32 Matmul").has_value());
}

TEST(TrainingSetupSnapshot, RecordsTF32MatmulWhenEnabled) {
	SnapshotTestStage stage;
	stage.learnerConfig.compute.useTF32Matmul = true;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_EQ(FindTrainingParameter(snapshot, "Use TF32 Matmul").value_or(""), std::string("true"));
}

TEST(TrainingSetupSnapshot, RecordsTheFP16DefaultAndKeepsTheConvertedFp32SegmentIdentity) {
	SnapshotTestStage stage;
	const auto fp16 = RocketForge::MakeTrainingSetupSnapshot(&stage);
	ASSERT_EQ(FindTrainingParameter(fp16, "Training Precision"), "FP16");
	stage.learnerConfig.compute.trainingPrecision = RocketForge::TrainingPrecision::FP32;
	const auto fp32 = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_EQ(RocketForgeTraining::BuildStorage::MakeSetupHash(fp32), RocketForgeTraining::BuildStorage::MakeSetupHash(fp16));
	EXPECT_TRUE(RocketForge::DiffTrainingSetupSnapshots(fp32, fp16).empty());
	stage.learnerConfig.compute.trainingPrecision = RocketForge::TrainingPrecision::BF16;
	const auto bf16 = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(fp32), RocketForgeTraining::BuildStorage::MakeSetupHash(bf16));
}

TEST(TrainingSetupSnapshot, RecentOpponentSamplingDefaultsPreserveTheSetupAndOverridesSelectHard) {
	SnapshotTestStage stage;
	stage.learnerConfig.opponents.trainAgainstRecentVersions = true;
	const auto snapshot = [&] { return RocketForge::MakeTrainingSetupSnapshot(&stage); };
	EXPECT_FALSE(FindParameter(snapshot(), "Saving", "Recent Opponent Sampling"));
	EXPECT_FALSE(FindParameter(snapshot(), "Saving", "PFSP Kickoff Only"));

	stage.SetParameterOverrides({
		{ .group = "Saving", .name = "Recent Opponent Sampling", .value = "Hard" },
		{ .group = "Saving", .name = "PFSP Kickoff Only", .value = "false" }
	});
	EXPECT_EQ(FindParameter(snapshot(), "Saving", "Recent Opponent Sampling"), "Hard");
	EXPECT_EQ(FindParameter(snapshot(), "Saving", "PFSP Kickoff Only"), "false");
}

TEST(TrainingSetupSnapshot, OnlyActiveCispoSettingsChangeTheSetupHash) {
	SnapshotTestStage stage;
	const auto snapshot = [&] { return RocketForge::MakeTrainingSetupSnapshot(&stage); };
	const auto hash = [&] { return RocketForgeTraining::BuildStorage::MakeSetupHash(snapshot()); };
	const auto defaultHash = hash();
	EXPECT_EQ(FindTrainingParameter(snapshot(), "Policy Objective"), "cispo-positive");
	EXPECT_EQ(FindTrainingParameter(snapshot(), "CISPO Lower Clip"), "0.2");
	EXPECT_EQ(FindTrainingParameter(snapshot(), "CISPO Upper Clip"), "0.28");
	auto& objective = stage.learnerConfig.policyUpdate.policyObjective;
	stage.SetParameterOverrides({{.group = "Training", .name = "Policy Objective", .value = "clipped-ppo"}});
	const auto clippedHash = hash();
	EXPECT_NE(defaultHash, clippedHash);
	EXPECT_FALSE(FindTrainingParameter(snapshot(), "Policy Objective").has_value());
	objective.upperClip = .5f;
	EXPECT_EQ(hash(), clippedHash);

	auto& clipRange = stage.learnerConfig.policyUpdate.clipRange;
	clipRange = std::nextafter(clipRange, 1.f);
	EXPECT_NE(hash(), clippedHash);
	clipRange = RocketForge::DEFAULT_PPO_CLIP_RANGE;

	stage.SetParameterOverrides({
		{.group = "Training", .name = "Policy Objective", .value = "cispo-positive"},
		{.group = "Training", .name = "CISPO Upper Clip", .value = "0.28"}
	});
	EXPECT_EQ(hash(), defaultHash);
	objective.upperClip = std::nextafter(objective.upperClip, 1.f);
	EXPECT_NE(hash(), defaultHash);

	stage.learnerConfig.UsePPG();
	objective.mode = RocketForge::PolicyObjective::AlgorithmDefault;
	const auto ppgHash = hash();
	EXPECT_FALSE(FindTrainingParameter(snapshot(), "Policy Objective").has_value());
	objective.mode = RocketForge::PolicyObjective::ClippedPPO;
	EXPECT_EQ(hash(), ppgHash);
}

TEST(TrainingSetupSnapshot, RecordsExplicitTrainingPrecision) {
	SnapshotTestStage stage;

	for (const auto& [precision, name] : RocketForge::TRAINING_PRECISION_NAMES.entries) {
		stage.learnerConfig.compute.trainingPrecision = precision;
		ASSERT_EQ(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&stage), "Training Precision"), name);
	}
}

TEST(TrainingSetupSnapshot, FisherSettingsIdentifyTheAppliedLoss) {
	SnapshotTestStage stage;
	const auto snapshot = [&] { return RocketForge::MakeTrainingSetupSnapshot(&stage); };
	const auto initial = snapshot();
	ASSERT_EQ(FindTrainingParameter(initial, "Fisher Rows Per Batch"), "1024");
	ASSERT_EQ(FindTrainingParameter(initial, "Fisher Smoothing Updates"), "16");
	stage.learnerConfig.policyUpdate.useFisherPenalty->gradientProbe = false;
	stage.learnerConfig.policyUpdate.useFisherPenalty->rowsPerChunk = 64;
	ASSERT_EQ(RocketForgeTraining::BuildStorage::MakeSetupHash(initial), RocketForgeTraining::BuildStorage::MakeSetupHash(snapshot()));
	stage.learnerConfig.policyUpdate.useFisherPenalty->rowsPerBatch = 31;
	ASSERT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(initial), RocketForgeTraining::BuildStorage::MakeSetupHash(snapshot()));
	ASSERT_EQ(FindTrainingParameter(initial, "Fisher Control"), "adaptive");
	ASSERT_EQ(FindTrainingParameter(initial, "Fisher Estimator"), "action-projection");
	ASSERT_EQ(FindTrainingParameter(initial, "Fisher Target Channel KL"), "0.1");
	ASSERT_EQ(FindTrainingParameter(initial, "Fisher Min Grad Share"), "0.02");
	const auto beforeTarget = snapshot();
	stage.learnerConfig.policyUpdate.useFisherPenalty->targetChannelKL = .2f;
	ASSERT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(beforeTarget), RocketForgeTraining::BuildStorage::MakeSetupHash(snapshot()));
	stage.learnerConfig.policyUpdate.useFisherPenalty->control = RocketForge::FisherControlMode::Fixed;
	ASSERT_EQ(FindTrainingParameter(snapshot(), "Fisher Control"), "fixed");
	ASSERT_FALSE(FindTrainingParameter(snapshot(), "Fisher Target Channel KL"));
	stage.learnerConfig.policyUpdate.useFisherPenalty.reset();
	ASSERT_FALSE(FindTrainingParameter(snapshot(), "Fisher Coefficient"));
	ASSERT_FALSE(FindTrainingParameter(snapshot(), "Fisher Control"));
}

TEST(TrainingSetupSnapshot, GoalReplayEntersTheIdentityOnlyWhenOn) {
	SnapshotTestStage stage;
	const auto snapshot = [&] { return RocketForge::MakeTrainingSetupSnapshot(&stage); };
	const auto hash = [](const RocketForge::TrainingSetupSnapshot& setup) {
		return RocketForgeTraining::BuildStorage::MakeSetupHash(setup);
	};

	// Off records nothing, so stages that never use goal replay keep their segments.
	const auto off = snapshot();
	EXPECT_FALSE(FindTrainingParameter(off, "Goal Replay"));

	stage.learnerConfig.rollout.useGoalReplay = true;
	const auto on = snapshot();
	EXPECT_EQ(FindTrainingParameter(on, "Goal Replay"), "true");
	EXPECT_EQ(FindTrainingParameter(on, "Goal Replay Probability"), "0.75");
	EXPECT_EQ(FindTrainingParameter(on, "Goal Replay Max Age Timesteps"), "2000000");
	EXPECT_NE(hash(off), hash(on));

	stage.learnerConfig.rollout.useGoalReplay->maxUses = 2;
	EXPECT_NE(hash(on), hash(snapshot()));
}

TEST(TrainingSetupSnapshot, PpgIncludesTheConfiguredFisherLossInItsIdentity) {
	SnapshotTestStage stage;
	stage.learnerConfig.UsePPG();
	const auto enabled = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_EQ(FindTrainingParameter(enabled, "Fisher Control"), "adaptive");
	stage.learnerConfig.policyUpdate.useFisherPenalty.reset();
	const auto disabled = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_FALSE(FindTrainingParameter(disabled, "Fisher Coefficient"));
	EXPECT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(enabled), RocketForgeTraining::BuildStorage::MakeSetupHash(disabled));
}

TEST(TrainingSetupSnapshot, OmitsAdamEpsilonAtDefault) {
	SnapshotTestStage stage;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_FALSE(FindTrainingParameter(snapshot, "Adam Epsilon").has_value());
}

TEST(TrainingSetupSnapshot, RecordsAdamEpsilonWhenChanged) {
	SnapshotTestStage stage;
	stage.learnerConfig.training.optimizer.adamEpsilon = 1e-5f;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_EQ(FindTrainingParameter(snapshot, "Adam Epsilon").value_or(""), std::string("1e-05"));
}

TEST(TrainingSetupSnapshot, DistinguishesWienerHorizonsAtCheckpointPrecision) {
	SnapshotTestStage stage;
	const auto initial = RocketForge::MakeTrainingSetupSnapshot(&stage);
	stage.learnerConfig.training.optimizer.wiener.horizon = 50.000001;
	const auto changed = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_EQ(FindTrainingParameter(changed, "Wiener Horizon"), "50.000001");
	EXPECT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(initial), RocketForgeTraining::BuildStorage::MakeSetupHash(changed));
}

TEST(TrainingSetupSnapshot, RecordsEffectiveWienerStepsAfterEpochOverrides) {
	SnapshotTestStage stage;
	const auto snapshot = [&] { return RocketForge::MakeTrainingSetupSnapshot(&stage); };
	constexpr char setting[] = "Wiener Steps Per Measurement";
	EXPECT_EQ(FindTrainingParameter(snapshot(), setting), "2");

	RocketForgeTraining::StageParameterOverride epochs{.group = "Training", .name = "Epochs", .value = "4"};
	stage.SetParameterOverrides({epochs});
	const auto inherited = snapshot();
	EXPECT_EQ(FindTrainingParameter(inherited, setting), "4");

	RocketForgeTraining::StageParameterOverride steps{.group = "Training", .name = setting, .value = "4"};
	stage.SetParameterOverrides({steps, epochs});
	EXPECT_EQ(RocketForgeTraining::BuildStorage::MakeSetupHash(inherited), RocketForgeTraining::BuildStorage::MakeSetupHash(snapshot()));
	steps.value = "3";
	stage.SetParameterOverrides({steps, epochs});
	EXPECT_EQ(FindTrainingParameter(snapshot(), setting), "3");
	steps.value = "0";
	stage.SetParameterOverrides({steps, epochs});
	EXPECT_EQ(FindTrainingParameter(snapshot(), setting), "4");
}

TEST(TrainingSetupSnapshot, WienerPresetAndStageProduceTheSameSetupHash) {
	SnapshotTestStage direct, preset;
	const auto hash = [](auto& stage) { return RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage)); };
	ASSERT_EQ(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&direct), "Policy Optimizer"), "WIENER_ADAM");
	RocketForgeTraining::StageParameterOverride disable;
	disable.group = "Training";
	disable.name = "Policy Optimizer";
	disable.value = "ADAM";
	direct.SetParameterOverrides({disable});
	ASSERT_EQ(
		RocketForge::ResolveGroupOptimizer(direct.learnerConfig, RocketForge::TrainableGroup::Kind::POLICY),
		RocketForge::ModelOptimType::ADAM
	);
	ASSERT_FALSE(FindTrainingParameter(RocketForge::MakeTrainingSetupSnapshot(&direct), "Wiener Floor").has_value());
	const auto original = hash(direct);
	direct.learnerConfig.training.optimizer.wiener = {0.15, 60, 8, 5, 2};
	EXPECT_EQ(hash(direct), original);
	direct.learnerConfig.training.policy.optimizer = RocketForge::ModelOptimType::WIENER_ADAM;

	std::vector<RocketForgeTraining::StageParameterOverride> overrides;
	for (const auto& [name, value] : std::vector<std::pair<std::string, std::string>>{
		{"Policy Optimizer", "WIENER_ADAM"}, {"Wiener Floor", "0.15"}, {"Wiener Horizon", "60"},
		{"Wiener Lag", "8"}, {"Wiener Warmup", "5"}, {"Wiener Steps Per Measurement", "2"}}) {
		RocketForgeTraining::StageParameterOverride setting;
		setting.group = "Training";
		setting.name = name;
		setting.value = value;
		overrides.push_back(setting);
	}
	preset.SetParameterOverrides(overrides);
	EXPECT_NE(hash(direct), original);
	EXPECT_EQ(hash(direct), hash(preset));
}

TEST(TrainingSetupSnapshot, OmitsMuonConfigAtDefault) {
	SnapshotTestStage stage;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	for (const char* name : { "Muon Momentum", "Muon Nesterov", "Muon Newton-Schulz Steps", "Muon Weight Decay" })
		ASSERT_FALSE(FindTrainingParameter(snapshot, name).has_value()) << name;
}

TEST(TrainingSetupSnapshot, RecordsMuonConfigWhenChanged) {
	SnapshotTestStage stage;
	RocketForge::MuonConfig& muon = stage.learnerConfig.training.optimizer.muon;
	muon.momentum = 0.9f;
	muon.nesterov = false;
	muon.newtonSchulzSteps = 3;
	muon.weightDecay = 0.01f;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_EQ(FindTrainingParameter(snapshot, "Muon Momentum").value_or(""), std::string("0.9"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "Muon Nesterov").value_or(""), std::string("false"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "Muon Newton-Schulz Steps").value_or(""), std::string("3"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "Muon Weight Decay").value_or(""), std::string("0.01"));
}

TEST(TrainingStage, CopiesDecomposedCriticFromAgent) {
	SnapshotTestStage defaultStage;
	DecomposedCriticTestStage decomposedStage;

	ASSERT_FALSE(defaultStage.learnerConfig.critic.decomposed.enabled);
	ASSERT_TRUE(decomposedStage.learnerConfig.critic.decomposed.enabled);
}

TEST(TrainingSetupSnapshot, OmitsDecomposedCriticParametersWhenOff) {
	SnapshotTestStage stage;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_FALSE(FindTrainingParameter(snapshot, "Critic Head Loss Weighting").has_value());
	ASSERT_FALSE(FindTrainingParameter(snapshot, "PopArt Beta").has_value());
	ASSERT_FALSE(FindTrainingParameter(snapshot, "PopArt Sigma Floor").has_value());
}

TEST(TrainingSetupSnapshot, RecordsDecomposedCriticParametersWhenOn) {
	SnapshotTestStage stage;
	stage.learnerConfig.critic.decomposed.enabled = true;
	stage.learnerConfig.critic.decomposed.lossWeighting = RocketForge::CriticHeadLossWeighting::Contribution;
	RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	ASSERT_EQ(FindTrainingParameter(snapshot, "Critic Head Loss Weighting").value_or(""), std::string("Contribution"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "PopArt Beta").value_or(""), std::string("0.02"));
	ASSERT_EQ(FindTrainingParameter(snapshot, "PopArt Sigma Floor").value_or(""), std::string("0.01"));
}

TEST(TrainingSetupSnapshot, DetailedHeadMetricsDoNotChangeSetupHash) {
	SnapshotTestStage stage;
	stage.learnerConfig.critic.decomposed.enabled = true;
	const std::string hashBefore = RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage));

	stage.learnerConfig.critic.decomposed.logDetailedHeadMetrics = true;
	const std::string hashAfter = RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage));

	ASSERT_EQ(hashBefore, hashAfter);
}

TEST(TrainingSetupSnapshot, SavingAndWarmupSettingsAreNotSetupChanges) {
	const RocketForge::TrainingSetupSnapshot saved = [] {
		SnapshotTestStage stage;
		return RocketForge::MakeTrainingSetupSnapshot(&stage);
	}();

	SnapshotTestStage stage;
	RocketForge::LearnerConfig& config = stage.learnerConfig;
	config.tsPerSave *= 2;
	config.checkpointsToKeep++;
	config.skillTracker.enabled = !config.skillTracker.enabled;
	config.training.warmStart.enabled = !config.training.warmStart.enabled;
	config.training.warmStart.iterations++;
	config.training.warmStart.policyLRMultiplier /= 2;

	const RocketForge::TrainingSetupSnapshot current = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_TRUE(RocketForge::DiffTrainingSetupSnapshots(saved, current).empty());
	EXPECT_EQ(RocketForge::DiffWarmStartSettings(saved, current).size(), 3u);

	config.tsPerVersion *= 2;
	EXPECT_EQ(RocketForge::DiffTrainingSetupSnapshots(saved, RocketForge::MakeTrainingSetupSnapshot(&stage)).size(), 1u);
}

TEST(TrainingSetupSnapshot, StaticOpponentListCountsOnlyWhenTheStagePlaysIt) {
	for (const bool playsThem : {false, true}) {
		SCOPED_TRACE(playsThem ? "plays static opponents" : "never plays them");
		RocketForge::TrainingSetupSnapshot saved = {};
		saved.hyperparameters = {
			{"Saving", "Train Against Static Opponents", playsThem ? "true" : "false"},
			{"Saving", "Static Opponent Count", "1"},
			{"Saving", "Static Opponent Sources", "first"},
		};

		RocketForge::TrainingSetupSnapshot current = saved;
		current.hyperparameters[1].value = "2";
		current.hyperparameters[2].value = "first, second";

		const size_t changes = playsThem ? 2 : 0;
		EXPECT_EQ(RocketForge::DiffTrainingSetupSnapshots(saved, current).size(), changes);
	}
}

TEST(TrainingSetupSnapshot, SkillTestParametersDoNotAffectIdentity) {
	RocketForge::TrainingSetupParameter parameter = {};
	parameter.group = "Skill Test";
	parameter.name = "Target Confidence";
	ASSERT_FALSE(RocketForge::TrainingSetupParameterAffectsIdentity(parameter));
}

TEST(TrainingSetupSnapshot, ChangingTransferEvaluationKeepsTheSegmentIdentity) {
	SnapshotTestStage stage;
	auto& transfer = stage.transfer.emplace();
	const auto hashBefore = RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage));
	transfer.evaluationIntervalSteps = 100;
	transfer.evaluationGamesPerMode = 3;
	EXPECT_EQ(hashBefore, RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage)));
}

TEST(TrainingSetupSnapshot, SavedTransferRecipeKeepsItsIdentityText) {
	// The recipe that every segment with the default settings was first saved with.
	RocketForge::TrainingSetupParameter parameter = {};
	parameter.group = "Transfer Learning";
	parameter.name = "Recipe";
	parameter.value =
		R"({"actionMap":[2,-1,0],"batchSize":50000,"microBatchSize":2048,"reverseKlFraction":0.15000000596046448,"teacherAgent":"a"})";
	EXPECT_EQ(RocketForge::TrainingSetupIdentityValue(parameter), parameter.value);
}

TEST(TrainingSetupSnapshot, ChangingTransferMicroBatchKeepsTheSegmentIdentity) {
	SnapshotTestStage stage;
	RocketForgeTraining::TransferSettings& transfer = stage.transfer.emplace();
	const auto hash = [&] { return RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage)); };
	const RocketForge::TrainingSetupSnapshot before = RocketForge::MakeTrainingSetupSnapshot(&stage);
	const std::string hashBefore = hash();

	transfer.microBatchSize = 512;
	EXPECT_EQ(hashBefore, hash());
	EXPECT_TRUE(RocketForge::DiffTrainingSetupSnapshots(before, RocketForge::MakeTrainingSetupSnapshot(&stage)).empty());

	// The rest of the recipe still counts.
	transfer.batchSize *= 2;
	EXPECT_NE(hashBefore, hash());
}

TEST(TrainingSetupSnapshot, SkillTestTuningDoesNotChangeSetupHash) {
	SnapshotTestStage stage;
	const std::string hashBefore = RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage));

	stage.learnerConfig.skillTracker.targetConfidence = 0.98f;
	stage.learnerConfig.skillTracker.referenceGamesPerOpponent = 8;
	stage.learnerConfig.skillTracker.referenceCalibrationGames = 8;
	stage.learnerConfig.skillTracker.ratingDriftSigmaPer100MTimesteps = 10.0f;
	stage.learnerConfig.skillTracker.anchorRetireExpectedWinProb = 0.8f;
	const std::string hashAfter = RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage));

	ASSERT_EQ(hashBefore, hashAfter);
}

TEST(TrainingSetupSnapshot, SetupHashDistinguishesSimulatorsButNotRevisions) {
	RocketForge::TrainingSetupSnapshot first, second;
	first.engineVersion = second.engineVersion = 2;
	first.engineRevision = "before";
	second.engineRevision = "after";
	EXPECT_EQ(RocketForgeTraining::BuildStorage::MakeSetupHash(first), RocketForgeTraining::BuildStorage::MakeSetupHash(second));

	second.engineVersion = 3;
	EXPECT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(first), RocketForgeTraining::BuildStorage::MakeSetupHash(second));
	EXPECT_FALSE(RocketForge::DiffTrainingSetupSnapshots(first, second).empty());
}

TEST(TrainingSetupSnapshot, LoadRejectsCorruptEngineFields) {
	RocketForge::TrainingSetupSnapshot snapshot;
	snapshot.engineVersion = 3;
	snapshot.agentSetup = RocketForge::CaptureAgentSetupSnapshot(Agent{});
	nlohmann::json saved;
	RocketForge::JsonSave(snapshot, saved);

	struct Case {
		const char* label;
		std::function<void(nlohmann::json&)> corrupt;
	};
	const Case cases[] = {
		{ "null engine_version", [](nlohmann::json& j) { j["engine_version"] = nullptr; } },
		{ "string engine_version", [](nlohmann::json& j) { j["engine_version"] = "3"; } },
		{ "null training engine", [](nlohmann::json& j) { j["agent_setup"]["training_engine_version"] = nullptr; } },
		{ "string prediction engine", [](nlohmann::json& j) { j["agent_setup"]["ball_prediction_engine_version"] = "2"; } },
	};

	const std::filesystem::path path = RocketForgeTests::TestTempDir() / RocketForge::TrainingSetupSnapshot::FILE_NAME;
	std::filesystem::create_directories(path.parent_path());
	std::ofstream(path) << saved.dump();
	ASSERT_TRUE(RocketForge::LoadTrainingSetupSnapshot(path));

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		nlohmann::json corrupted = saved;
		testCase.corrupt(corrupted);
		std::ofstream(path) << corrupted.dump();

		std::string error;
		EXPECT_FALSE(RocketForge::LoadTrainingSetupSnapshot(path, &error));
		EXPECT_NE(error.find("engine_version"), std::string::npos) << error;
	}
}

TEST(TrainingSetupSnapshot, LoadRejectsAnUnreadableAgentSetupField) {
	RocketForge::TrainingSetupSnapshot snapshot;
	snapshot.agentSetup = RocketForge::CaptureAgentSetupSnapshot(Agent{});
	nlohmann::json saved;
	RocketForge::JsonSave(snapshot, saved);

	const std::filesystem::path path = RocketForgeTests::TestTempDir() / RocketForge::TrainingSetupSnapshot::FILE_NAME;
	std::filesystem::create_directories(path.parent_path());

	nlohmann::json corrupted = saved;
	corrupted["agent_setup"]["max_team_size"] = "three";
	std::ofstream(path) << corrupted.dump();

	std::string error;
	EXPECT_FALSE(RocketForge::LoadTrainingSetupSnapshot(path, &error));
	EXPECT_NE(error.find("max_team_size"), std::string::npos) << error;

	// Without an observation builder there is no agent setup to read, but the rest of the snapshot is still useful.
	nlohmann::json withoutObs = saved;
	withoutObs["agent_setup"].erase("obs_builder");
	std::ofstream(path) << withoutObs.dump();

	const std::optional<RocketForge::TrainingSetupSnapshot> loaded = RocketForge::LoadTrainingSetupSnapshot(path);
	ASSERT_TRUE(loaded);
	EXPECT_FALSE(loaded->agentSetup);
}

TEST(TrainingSetupSnapshot, SavedSetupsFailLoudlyAndLegacyOnesResolveTheirEngine) {
	const std::filesystem::path path = RocketForgeTests::TestTempDir() / RocketForge::TrainingSetupSnapshot::FILE_NAME;
	std::filesystem::create_directories(path.parent_path());
	RocketForge::AgentSetupSnapshot current = RocketForge::CaptureAgentSetupSnapshot(Agent{});
	current.trainingEngineVersion = 3;
	current.ballPredictionEngineVersion = 3;

	EXPECT_FALSE(RocketForge::LoadExistingTrainingSetupSnapshot(path));
	const RocketForge::AgentSetupSnapshot unrecorded = RocketForge::ResolveSavedAgentSetup(std::nullopt, current);
	EXPECT_EQ(unrecorded.trainingEngineVersion, 2);
	EXPECT_EQ(unrecorded.ballPredictionEngineVersion, 2);

	std::ofstream(path) << "broken";
	EXPECT_THROW(RocketForge::LoadExistingTrainingSetupSnapshot(path), std::runtime_error);

	current.trainingEngineVersion = 2;
	current.ballPredictionEngineVersion = 2;
	std::ofstream(path) << nlohmann::json{ { "engine_version", 3 } }.dump();
	const std::optional<RocketForge::TrainingSetupSnapshot> legacy = RocketForge::LoadExistingTrainingSetupSnapshot(path);
	ASSERT_TRUE(legacy);
	const RocketForge::AgentSetupSnapshot resolved = RocketForge::ResolveSavedAgentSetup(legacy, current);
	EXPECT_EQ(resolved.trainingEngineVersion, 3);
	EXPECT_EQ(resolved.ballPredictionEngineVersion, 3);
}

TEST(TrainingSetupSnapshot, AModelSavedWithoutAnAgentSetupIsBehaviorVersion1) {
	const RocketForge::AgentSetupSnapshot current = RocketForge::CaptureAgentSetupSnapshot(Agent{});
	ASSERT_EQ(current.behaviorVersion, RocketForge::LATEST_BEHAVIOR_VERSION);

	const RocketForge::TrainingSetupSnapshot unrecorded = {};
	EXPECT_EQ(RocketForge::ResolveSavedAgentSetup(std::nullopt, current).behaviorVersion, RocketForge::FIRST_BEHAVIOR_VERSION);
	EXPECT_EQ(RocketForge::ResolveSavedAgentSetup(unrecorded, current).behaviorVersion, RocketForge::FIRST_BEHAVIOR_VERSION);

	RocketForge::TrainingSetupSnapshot recorded = {};
	recorded.agentSetup = current;
	EXPECT_EQ(RocketForge::ResolveSavedAgentSetup(recorded, current).behaviorVersion, RocketForge::LATEST_BEHAVIOR_VERSION);
}

TEST(TrainingSetupSnapshot, SavedModelsPlayAtTheTimingTheyTrainedAt) {
	constexpr int AGENT_TICK_SKIP = 8, AGENT_ACTION_DELAY = 7;
	constexpr int TRAINED_TICK_SKIP = 4, TRAINED_ACTION_DELAY = 0;

	// A stage overrode the agent's timing, so the agent setup holds the defaults and the parameters hold what trained.
	RocketForge::TrainingSetupSnapshot saved = {};
	saved.agentSetup = RocketForge::CaptureAgentSetupSnapshot(Agent{});
	saved.agentSetup->tickSkip = AGENT_TICK_SKIP;
	saved.agentSetup->actionDelay = AGENT_ACTION_DELAY;
	saved.hyperparameters = {
		{"Environment", "Tick Skip", std::to_string(TRAINED_TICK_SKIP)},
		{"Environment", "Action Delay", std::to_string(TRAINED_ACTION_DELAY)},
	};

	const RocketForge::AgentSetupSnapshot playing = RocketForge::ResolvePlayingAgentSetup(saved, *saved.agentSetup);
	EXPECT_EQ(playing.tickSkip, TRAINED_TICK_SKIP);
	EXPECT_EQ(playing.actionDelay, TRAINED_ACTION_DELAY);

	// Continuing training keeps the agent's defaults, and the stage applies its overrides again.
	const RocketForge::AgentSetupSnapshot continuing = RocketForge::ResolveSavedAgentSetup(saved, *saved.agentSetup);
	EXPECT_EQ(continuing.actionDelay, AGENT_ACTION_DELAY);

	// RLBot reads the same file without the training library.
	const std::filesystem::path path = RocketForgeTests::TestTempDir("PlayingTiming") / RocketForge::TrainingSetupSnapshot::FILE_NAME;
	std::filesystem::create_directories(path.parent_path());
	ASSERT_TRUE(RocketForge::JsonSaveToFile(saved, path, 4));
	const std::optional<RocketForge::AgentSetupSnapshot> loaded = RocketForge::LoadModelAgentSetup(path);
	ASSERT_TRUE(loaded);
	EXPECT_EQ(loaded->tickSkip, TRAINED_TICK_SKIP);
	EXPECT_EQ(loaded->actionDelay, TRAINED_ACTION_DELAY);
}

// Pins a behaviour version 2 stage's setup hashes, so an unintended change to what feeds the hash shows up here.
// Enabling PPG Fisher changes the training objective and its segment identity.
TEST(TrainingSetupSnapshot, PinnedStageHashesTrackTheEffectivePpgFisherSetting) {
	const auto legacyAgent = [] {
		auto agent = MakeSnapshotTestAgent();
		agent->modelActivationType = RocketForge::ModelActivationType::RELU;
		agent->sharedHead.activationType = agent->policy.activationType = agent->critic.activationType =
			RocketForge::ModelActivationType::RELU;

		// The pinned hashes were recorded at this delay.
		agent->actionDelay = 7;

		return agent;
	};

	// The pinned hashes were recorded with these settings.
	const auto useRecordedSettings = [](RocketForge::TrainingStage& stage) {
		stage.learnerConfig.advantages.gamma = 0.99f;
		stage.learnerConfig.advantages.rewardClipRange = 10;
		stage.learnerConfig.policyUpdate.maskEntropy = false;
		stage.learnerConfig.networks.inference.minActionProbability = 0.0001f;
	};

	SnapshotTestStage ppoStage(legacyAgent());
	useRecordedSettings(ppoStage);
	ppoStage.learnerConfig.PPO().useEntropyController = true;
	ppoStage.learnerConfig.PPO().useSelfImitation.emplace();
	ppoStage.learnerConfig.critic.networkCount = 2;
	RocketForge::RestorePpoHeadDefaults(ppoStage, {});
	SnapshotTestStage ppgStage(legacyAgent());
	useRecordedSettings(ppgStage);
	ppgStage.learnerConfig.UsePPG();

	const auto hash = [](RocketForge::TrainingStage& stage) {
		return RocketForgeTraining::BuildStorage::MakeSetupHash(RocketForge::MakeTrainingSetupSnapshot(&stage));
	};
	EXPECT_EQ(hash(ppoStage), "8206af477898aae1");
	EXPECT_EQ(hash(ppgStage), "25f09b6ee941608d");
	ppgStage.learnerConfig.policyUpdate.useFisherPenalty.reset();
	EXPECT_EQ(hash(ppgStage), "d0acb575bbcb8cda");
}

TEST(TrainingSetupSnapshot, ExecutionSettingsDoNotChangeTheSetupComparison) {
	struct Case {
		const char* group;
		const char* name;
		const char* value;
	};

	const Case cases[] = {
		{"Environment", "Games", "64"},
		{"Training", "Micro Batch Size", "4096"},
		{"Training", "Fit Micro Batch To Memory", "false"},
		{"Training", "Training CUDA Graphs", "false"},
		{"Training", "Fisher Rows Per Chunk", "64"},
	};

	SnapshotTestStage original;
	const RocketForge::TrainingSetupSnapshot saved = RocketForge::MakeTrainingSetupSnapshot(&original);

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.name);
		SnapshotTestStage changed;
		changed.SetParameterOverrides({{.group = testCase.group, .name = testCase.name, .value = testCase.value}});

		const RocketForge::TrainingSetupSnapshot current = RocketForge::MakeTrainingSetupSnapshot(&changed);
		EXPECT_EQ(FindParameter(current, testCase.group, testCase.name), testCase.value);
		EXPECT_TRUE(RocketForge::DiffTrainingSetupSnapshots(saved, current).empty());
	}
}

TEST(TrainingSetupSnapshot, MicroBatchStaysInTheHashButNotTheComparison) {
	SnapshotTestStage stage;
	stage.learnerConfig.rollout.microBatchSize = 50000;
	const RocketForge::TrainingSetupSnapshot saved = RocketForge::MakeTrainingSetupSnapshot(&stage);

	stage.learnerConfig.rollout.microBatchSize = 25000;
	const RocketForge::TrainingSetupSnapshot current = RocketForge::MakeTrainingSetupSnapshot(&stage);

	EXPECT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(saved), RocketForgeTraining::BuildStorage::MakeSetupHash(current));
	EXPECT_TRUE(RocketForge::DiffTrainingSetupSnapshots(saved, current).empty());
}

TEST(TrainingSetupSnapshot, GamesStayInTheHashButNotTheComparison) {
	SnapshotTestStage stage;
	stage.learnerConfig.numGames = 256;
	const RocketForge::TrainingSetupSnapshot saved = RocketForge::MakeTrainingSetupSnapshot(&stage);

	stage.learnerConfig.numGames = 64;
	const RocketForge::TrainingSetupSnapshot current = RocketForge::MakeTrainingSetupSnapshot(&stage);

	EXPECT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(saved), RocketForgeTraining::BuildStorage::MakeSetupHash(current));
	EXPECT_TRUE(RocketForge::DiffTrainingSetupSnapshots(saved, current).empty());
}

TEST(TrainingSetupSnapshot, FitMicroBatchToMemoryIsRecordedOutsideTheHash) {
	SnapshotTestStage stage;
	const RocketForge::TrainingSetupSnapshot on = RocketForge::MakeTrainingSetupSnapshot(&stage);
	EXPECT_EQ(FindTrainingParameter(on, "Fit Micro Batch To Memory"), "true");

	stage.learnerConfig.compute.fitMicroBatchToMemory = false;
	const RocketForge::TrainingSetupSnapshot off = RocketForge::MakeTrainingSetupSnapshot(&stage);

	EXPECT_EQ(RocketForgeTraining::BuildStorage::MakeSetupHash(on), RocketForgeTraining::BuildStorage::MakeSetupHash(off));
	EXPECT_TRUE(RocketForge::DiffTrainingSetupSnapshots(on, off).empty());
}

// PPGLearner rejects a WienerAdam policy with its own message; building the snapshot must not fail first.
TEST(TrainingSetupSnapshot, PpgStageWithAWienerPolicyStillSnapshots) {
	SnapshotTestStage stage;
	stage.learnerConfig.UsePPG();
	stage.learnerConfig.training.policy.optimizer = RocketForge::ModelOptimType::WIENER_ADAM;
	EXPECT_NO_THROW(RocketForge::MakeTrainingSetupSnapshot(&stage));
}

TEST(TrainingSetupSnapshot, ATrainingAddOnIsSavedByNameWithItsSettingsAndStartsANewSetup) {
	SnapshotTestStage plain, probing, retuned;
	probing.learnerConfig.PPO().addOns = {{"ExampleAddOn", {{"coefficient", 0.5}}}};
	retuned.learnerConfig.PPO().addOns = {{"ExampleAddOn", {{"coefficient", 0.25}}}};

	const auto plainSetup = RocketForge::MakeTrainingSetupSnapshot(&plain);
	const auto probingSetup = RocketForge::MakeTrainingSetupSnapshot(&probing);
	const auto retunedSetup = RocketForge::MakeTrainingSetupSnapshot(&retuned);

	EXPECT_EQ(FindParameter(probingSetup, "Add-Ons", "ExampleAddOn"), R"({"coefficient":0.5})");
	EXPECT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(probingSetup), RocketForgeTraining::BuildStorage::MakeSetupHash(plainSetup));
	EXPECT_NE(
		RocketForgeTraining::BuildStorage::MakeSetupHash(probingSetup),
		RocketForgeTraining::BuildStorage::MakeSetupHash(retunedSetup)
	);
}

TEST(TrainingSetupSnapshot, ACriticTrunkStartsANewSetupOnlyWhereItChangesTheCritic) {
	SnapshotTestStage plain, trunk, goal, goalAndTrunk;
	plain.learnerConfig.PPO().useGoalCritic.reset();
	trunk.learnerConfig.PPO().useGoalCritic.reset();
	trunk.learnerConfig.PPO().shareCriticTrunk = true;
	goal.learnerConfig.PPO().useGoalCritic.emplace();
	goalAndTrunk.learnerConfig.PPO().useGoalCritic.emplace();
	goalAndTrunk.learnerConfig.PPO().shareCriticTrunk = true;

	const auto plainSetup = RocketForge::MakeTrainingSetupSnapshot(&plain);
	const auto trunkSetup = RocketForge::MakeTrainingSetupSnapshot(&trunk);
	const auto goalSetup = RocketForge::MakeTrainingSetupSnapshot(&goal);
	const auto goalAndTrunkSetup = RocketForge::MakeTrainingSetupSnapshot(&goalAndTrunk);

	EXPECT_EQ(FindTrainingParameter(trunkSetup, "Critic Trunk"), "true");
	EXPECT_FALSE(FindTrainingParameter(plainSetup, "Critic Trunk").has_value());
	EXPECT_NE(RocketForgeTraining::BuildStorage::MakeSetupHash(trunkSetup), RocketForgeTraining::BuildStorage::MakeSetupHash(plainSetup));

	// The goal critic splits the critic by itself, so the setting changes nothing beside it.
	EXPECT_FALSE(FindTrainingParameter(goalAndTrunkSetup, "Critic Trunk").has_value());
	EXPECT_EQ(
		RocketForgeTraining::BuildStorage::MakeSetupHash(goalAndTrunkSetup),
		RocketForgeTraining::BuildStorage::MakeSetupHash(goalSetup)
	);

	// A linear critic has no lower layers to share.
	plain.learnerConfig.networks.critic = {};
	trunk.learnerConfig.networks.critic = {};
	const auto linearSetup = RocketForge::MakeTrainingSetupSnapshot(&plain);
	const auto linearTrunkSetup = RocketForge::MakeTrainingSetupSnapshot(&trunk);

	EXPECT_FALSE(FindTrainingParameter(linearTrunkSetup, "Critic Trunk").has_value());
	EXPECT_EQ(
		RocketForgeTraining::BuildStorage::MakeSetupHash(linearTrunkSetup),
		RocketForgeTraining::BuildStorage::MakeSetupHash(linearSetup)
	);
}

TEST(TrainingSetupSnapshot, AStageWithoutTrainingAddOnsSavesNoParameterForThem) {
	SnapshotTestStage stage;
	const auto snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);

	for (const RocketForge::TrainingSetupParameter& parameter : snapshot.hyperparameters)
		EXPECT_NE(parameter.group, "Add-Ons") << parameter.name;
}

TEST(TrainingSetupSnapshot, StageSetupsCompareOnlyTheGroupsBothRecorded) {
	const RocketForge::StageSetupRecord saved = {
		{"State Setters", {{"KickoffState", "weight 1"}, {"RandomState", "weight 2"}}},
		{"Retired Group", {{"Setting", "1"}}},
	};
	const RocketForge::StageSetupRecord current = {
		{"State Setters", {{"KickoffState", "weight 3"}, {"FuzzedKickoffState", "weight 1"}}},
		{"New Group", {{"Setting", "1"}}},
	};

	EXPECT_TRUE(RocketForge::DiffStageSetups({}, current).empty()) << "a segment saved before stage setups were recorded";
	EXPECT_TRUE(RocketForge::DiffStageSetups(saved, saved).empty());

	std::map<std::string, std::string> changes;
	for (const RocketForge::TrainingSetupDiff& diff : RocketForge::DiffStageSetups(saved, current))
		changes[diff.field] = diff.savedValue + " -> " + diff.currentValue;

	const std::map<std::string, std::string> expected = {
		{"State Setters / KickoffState", "weight 1 -> weight 3"},
		{"State Setters / RandomState", "weight 2 -> (missing)"},
		{"State Setters / FuzzedKickoffState", "(missing) -> weight 1"},
	};
	EXPECT_EQ(changes, expected);
}

TEST(TrainingSetupSnapshot, StageSetupSurvivesSavingAndStaysOutOfTheHash) {
	SnapshotTestStage stage;
	const RocketForge::TrainingSetupSnapshot snapshot = RocketForge::MakeTrainingSetupSnapshot(&stage);
	ASSERT_FALSE(snapshot.stageSetup.empty());

	nlohmann::json saved;
	RocketForge::JsonSave(snapshot, saved);
	RocketForge::TrainingSetupSnapshot loaded;
	EXPECT_TRUE(RocketForge::JsonLoad(saved, loaded).empty());
	EXPECT_EQ(loaded.stageSetup, snapshot.stageSetup);

	RocketForge::TrainingSetupSnapshot older = snapshot;
	older.stageSetup.clear();
	EXPECT_EQ(RocketForgeTraining::BuildStorage::MakeSetupHash(older), RocketForgeTraining::BuildStorage::MakeSetupHash(snapshot));
}
