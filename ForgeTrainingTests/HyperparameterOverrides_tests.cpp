#include <gtest/gtest.h>

#include <TrainingSetup/HyperparameterOverrides.h>
#include <TrainingStage.h>

#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace RocketForge;

namespace {
	struct ExpectedOverride {
		std::string group;
		std::string name;
		OverrideValueKind kind;
	};

	/** Every group/name pair the override table must contain, with its value kind. */
	const std::vector<ExpectedOverride>& ExpectedOverrides() {
		static const std::vector<ExpectedOverride> pairs = {
		{ "Environment", "Games", OverrideValueKind::Int },
		{ "Environment", "Tick Skip", OverrideValueKind::Int },
		{ "Environment", "Action Delay", OverrideValueKind::Int },
		{ "Training", "Timesteps / Iteration", OverrideValueKind::Int },
		{ "Training", "Batch Size", OverrideValueKind::Int },
		{ "Training", "Micro Batch Size", OverrideValueKind::Int },
		{ "Training", "Epochs", OverrideValueKind::Int },
		{ "Training", "Random Seed", OverrideValueKind::Int },
		{ "Training", "Learning Rate", OverrideValueKind::Float },
		{ "Training", "Policy LR", OverrideValueKind::Float },
		{ "Training", "Critic LR", OverrideValueKind::Float },
		{ "Training", "Entropy Scale", OverrideValueKind::Float },
		{ "Training", "GAE Gamma", OverrideValueKind::Float },
		{ "Training", "GAE Lambda", OverrideValueKind::Float },
		{ "Training", "Clip Range", OverrideValueKind::Float },
		{ "Training", "Normalize Advantages", OverrideValueKind::Bool },
		{ "Training", "Policy Grad Clip Norm", OverrideValueKind::Float },
		{ "Training", "Critic Head Loss Weighting", OverrideValueKind::Choice },
		{ "Training", "Reward Clip Range", OverrideValueKind::Float },
		{ "Training", "Policy Temperature", OverrideValueKind::Float },
		{ "Training", "Min Action Probability", OverrideValueKind::Float },
		{ "Training", "Mask Entropy", OverrideValueKind::Bool },
		{ "Training", "Deterministic", OverrideValueKind::Bool },
		{ "Training", "Use Half Precision", OverrideValueKind::Bool },
		{ "Training", "Use TF32 Matmul", OverrideValueKind::Bool },
		{ "Training", "Use Half Precision Training", OverrideValueKind::Bool },
		{ "Training", "Adam Epsilon", OverrideValueKind::Float },
		{ "Training", "Optimizer Type", OverrideValueKind::Choice },
		{ "Training", "Muon Momentum", OverrideValueKind::Float },
		{ "Training", "Muon Nesterov", OverrideValueKind::Bool },
		{ "Training", "Muon Newton-Schulz Steps", OverrideValueKind::Int },
		{ "Training", "Muon Weight Decay", OverrideValueKind::Float },
		{ "Training", "Overbatching", OverrideValueKind::Bool },
		{ "Training", "Max Episode Duration", OverrideValueKind::Float },
		{ "PPG", "Policy Epochs", OverrideValueKind::Int },
		{ "PPG", "Critic Epochs", OverrideValueKind::Int },
		{ "PPG", "Aux Phase Interval", OverrideValueKind::Int },
		{ "PPG", "Aux Epochs", OverrideValueKind::Int },
		{ "PPG", "Aux Batch Size", OverrideValueKind::Int },
		{ "PPG", "Aux Policy LR", OverrideValueKind::Float },
		{ "PPG", "Aux Critic LR", OverrideValueKind::Float },
		{ "PPG", "Aux Value Loss Scale", OverrideValueKind::Float },
		{ "PPG", "Aux Policy Clone Loss Scale", OverrideValueKind::Float },
		{ "PPG", "Aux True Critic Loss Scale", OverrideValueKind::Float },
		{ "PPG", "Aux Grad Clip", OverrideValueKind::Float },
		{ "Saving", "Timesteps / Save", OverrideValueKind::Int },
		{ "Saving", "Timesteps / Version", OverrideValueKind::Int },
		{ "Saving", "Checkpoints To Keep", OverrideValueKind::Int },
		{ "Saving", "Save Policy Versions", OverrideValueKind::Bool },
		{ "Saving", "Max Recent Versions", OverrideValueKind::Int },
		{ "Saving", "Train Against Recent Versions", OverrideValueKind::Bool },
		{ "Saving", "Train Against Recent Percent", OverrideValueKind::Float },
		{ "Saving", "Recent Opponent Cohort Size", OverrideValueKind::Int },
		{ "Saving", "Recent Opponent Rotation Timesteps", OverrideValueKind::Uint },
		{ "Saving", "Train Against Static Opponents", OverrideValueKind::Bool },
		{ "Saving", "Train Against Static Percent", OverrideValueKind::Float },
		{ "Saving", "Static Opponent Cohort Size", OverrideValueKind::Int },
		{ "Saving", "Static Opponent Rotation Timesteps", OverrideValueKind::Uint },
		{ "Saving", "Warm Start Policy", OverrideValueKind::Bool },
		{ "Saving", "Warm Start Iterations", OverrideValueKind::Int },
		{ "Saving", "Warm Start Policy LR Multiplier", OverrideValueKind::Float },
		{ "Normalization", "Standardize Obs", OverrideValueKind::Bool },
		{ "Normalization", "Standardize Returns", OverrideValueKind::Bool },
		{ "Normalization", "Min Obs STD", OverrideValueKind::Float },
		{ "Normalization", "Max Obs Mean Range", OverrideValueKind::Float },
		{ "Normalization", "Max Obs Samples", OverrideValueKind::Int },
		{ "Normalization", "Max Return Samples", OverrideValueKind::Int },
		{ "Skill Test", "Target Confidence", OverrideValueKind::Float },
		{ "Skill Test", "Reference Games", OverrideValueKind::Int },
		{ "Skill Test", "Reference Calibration Games", OverrideValueKind::Int },
		{ "Skill Test", "Rating Drift Per 100M", OverrideValueKind::Float },
		{ "Skill Test", "Anchor Retire Win Prob", OverrideValueKind::Float },
		{ "Schedules", "PPO/Entropy Scale Shape", OverrideValueKind::Choice },
		{ "Schedules", "PPO/Entropy Scale Target", OverrideValueKind::Float },
		{ "Schedules", "PPO/Entropy Scale Amplitude", OverrideValueKind::Float },
		{ "Schedules", "PPO/Entropy Scale Period Timesteps", OverrideValueKind::Uint },
		{ "Schedules", "PPO/Entropy Scale Start Timestep", OverrideValueKind::Uint },
		{ "Schedules", "PPO/Policy LR Shape", OverrideValueKind::Choice },
		{ "Schedules", "PPO/Policy LR Target", OverrideValueKind::Float },
		{ "Schedules", "PPO/Policy LR Amplitude", OverrideValueKind::Float },
		{ "Schedules", "PPO/Policy LR Period Timesteps", OverrideValueKind::Uint },
		{ "Schedules", "PPO/Policy LR Start Timestep", OverrideValueKind::Uint },
		{ "Schedules", "PPO/Critic LR Shape", OverrideValueKind::Choice },
		{ "Schedules", "PPO/Critic LR Target", OverrideValueKind::Float },
		{ "Schedules", "PPO/Critic LR Amplitude", OverrideValueKind::Float },
		{ "Schedules", "PPO/Critic LR Period Timesteps", OverrideValueKind::Uint },
		{ "Schedules", "PPO/Critic LR Start Timestep", OverrideValueKind::Uint },
		};
		return pairs;
	}

	class OverrideTestStage : public TrainingStage {
	public:
		OverrideTestStage() : TrainingStage(std::make_unique<Agent>()) {}
	};

	RocketForgeTraining::StageParameterOverride MakeOverride(const std::string& group, const std::string& name, const std::string& value) {
		RocketForgeTraining::StageParameterOverride override;
		override.group = group;
		override.name = name;
		override.value = value;
		return override;
	}
}

TEST(HyperparameterOverrides, EveryExpectedPairIsInTheTableWithItsKind) {
	std::set<std::pair<std::string, std::string>> expected;
	for (const ExpectedOverride& entry : ExpectedOverrides()) {
		expected.insert({ entry.group, entry.name });
		const HyperparameterOverrideSpec* spec = FindHyperparameterOverride(entry.group, entry.name);
		ASSERT_NE(spec, nullptr) << entry.group << " / " << entry.name;
		EXPECT_EQ(spec->valueKind, entry.kind) << entry.group << " / " << entry.name;
	}

	for (const HyperparameterOverrideSpec& spec : TrainingStage::HyperparameterOverrides())
		EXPECT_TRUE(expected.count({ spec.group, spec.name }) > 0) << "unexpected " << spec.group << " / " << spec.name;

	EXPECT_EQ(FindHyperparameterOverride("Training", "Not A Setting"), nullptr);
	EXPECT_EQ(FindHyperparameterOverride("Not A Group", "Epochs"), nullptr);
}

TEST(HyperparameterOverrides, TableHasNoDuplicatePairs) {
	std::set<std::pair<std::string, std::string>> seen;
	for (const HyperparameterOverrideSpec& spec : TrainingStage::HyperparameterOverrides())
		EXPECT_TRUE(seen.insert({ spec.group, spec.name }).second) << spec.group << " / " << spec.name;
}

TEST(HyperparameterOverrides, ValueErrorsNameTheAcceptedForm) {
	const HyperparameterOverrideSpec* intSpec = FindHyperparameterOverride("Training", "Epochs");
	const HyperparameterOverrideSpec* uintSpec = FindHyperparameterOverride("Saving", "Recent Opponent Rotation Timesteps");
	const HyperparameterOverrideSpec* floatSpec = FindHyperparameterOverride("Training", "Learning Rate");
	const HyperparameterOverrideSpec* boolSpec = FindHyperparameterOverride("Training", "Mask Entropy");
	const HyperparameterOverrideSpec* choiceSpec = FindHyperparameterOverride("Schedules", "PPO/Policy LR Shape");
	ASSERT_NE(intSpec, nullptr);
	ASSERT_NE(uintSpec, nullptr);
	ASSERT_NE(floatSpec, nullptr);
	ASSERT_NE(boolSpec, nullptr);
	ASSERT_NE(choiceSpec, nullptr);

	EXPECT_NE(DescribeOverrideValueError(*intSpec, "abc").find("integer"), std::string::npos);
	EXPECT_NE(DescribeOverrideValueError(*uintSpec, "abc").find("unsigned integer"), std::string::npos);
	EXPECT_NE(DescribeOverrideValueError(*floatSpec, "1.5x").find("float"), std::string::npos);
	EXPECT_NE(DescribeOverrideValueError(*boolSpec, "maybe").find("bool"), std::string::npos);
	EXPECT_NE(DescribeOverrideValueError(*choiceSpec, "square").find("sine, linear, cosine or exponential"), std::string::npos);

	EXPECT_EQ(DescribeOverrideValueError(*intSpec, "1,000,000"), "");
	EXPECT_EQ(DescribeOverrideValueError(*floatSpec, "1e-4"), "");
	EXPECT_EQ(DescribeOverrideValueError(*boolSpec, "on"), "");
	EXPECT_EQ(DescribeOverrideValueError(*choiceSpec, "LINEAR"), "");
}

TEST(HyperparameterOverrides, ApplyWritesTheSameFieldsAsBefore) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({
		MakeOverride("Training", "Epochs", "3"),
		MakeOverride("Training", "Learning Rate", "2e-4"),
		MakeOverride("Schedules", "PPO/Policy LR Target", "1e-5"),
		MakeOverride("Saving", "Timesteps / Save", "512"),
	});

	EXPECT_EQ(stage.learnerConfig.ppo.epochs, 3);
	EXPECT_EQ(stage.GetLearningRate().target, 2e-4f);
	EXPECT_EQ(stage.learnerConfig.ppo.criticLR.target, 2e-4f);
	EXPECT_EQ(stage.learnerConfig.ppo.policyLR.target, 1e-5f);
	EXPECT_EQ(stage.learnerConfig.tsPerSave, 512);
}

TEST(HyperparameterOverrides, UnknownNameAndBadValueFailTheApply) {
	OverrideTestStage stage;
	EXPECT_THROW(stage.SetParameterOverrides({ MakeOverride("Training", "Not A Setting", "1") }), std::exception);
	EXPECT_THROW(stage.SetParameterOverrides({ MakeOverride("Training", "Epochs", "many") }), std::exception);
}

TEST(OptimizerTypeOverride, WritesThroughTheStagesAgent) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({ MakeOverride("Training", "Optimizer Type", "MUON") });

	EXPECT_EQ(stage.agent->otimType, GGL::ModelOptimType::MUON);
	EXPECT_EQ(stage.learnerConfig.ppo.policy.optimType, GGL::ModelOptimType::MUON);
	EXPECT_EQ(stage.learnerConfig.ppo.critic.optimType, GGL::ModelOptimType::MUON);
	EXPECT_EQ(stage.learnerConfig.ppo.sharedHead.optimType, GGL::ModelOptimType::MUON);
}

TEST(OptimizerTypeOverride, AcceptsAnyCase) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({ MakeOverride("Training", "Optimizer Type", "muon") });
	EXPECT_EQ(stage.agent->otimType, GGL::ModelOptimType::MUON);
}

TEST(OptimizerTypeOverride, RejectsAnUnknownName) {
	const HyperparameterOverrideSpec* spec = FindHyperparameterOverride("Training", "Optimizer Type");
	ASSERT_NE(spec, nullptr);

	const std::string error = DescribeOverrideValueError(*spec, "SGD");
	EXPECT_FALSE(error.empty());
	for (const char* choice : { "ADAM", "ADAMW", "ADAGRAD", "RMSPROP", "MAGSGD", "MUON" })
		EXPECT_NE(error.find(choice), std::string::npos) << choice;
}
