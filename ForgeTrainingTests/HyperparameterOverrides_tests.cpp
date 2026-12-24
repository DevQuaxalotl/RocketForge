#include "CustomOptimizer/PlainAdam.h"
#include "TrainingAddOn/ReturnProbe.h"

#include <gtest/gtest.h>

#include <SaveConverter/SettingsMigrations.h>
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
			{"Environment", "Games", OverrideValueKind::Int},
			{"Environment", "Game Mode", OverrideValueKind::Choice},
			{"Environment", "Max Team Size", OverrideValueKind::Int},
			{"Environment", "Team Sizes", OverrideValueKind::Text},
			{"Environment", "Obs Builder", OverrideValueKind::Choice},
			{"Environment", "Action Parser", OverrideValueKind::Choice},
			{"Environment", "Use Ball Prediction", OverrideValueKind::Bool},
			{"Environment", "Tick Skip", OverrideValueKind::Int},
			{"Environment", "Action Delay", OverrideValueKind::Int},

			{"Training", "Timesteps / Iteration", OverrideValueKind::Int},
			{"Training", "Batch Size", OverrideValueKind::Int},
			{"Training", "Micro Batch Size", OverrideValueKind::Int},
			{"Training", "Epochs", OverrideValueKind::Int},
			{"Training", "Random Seed", OverrideValueKind::Int},
			{"Training", "Learning Rate", OverrideValueKind::Float},
			{"Training", "Policy LR", OverrideValueKind::Float},
			{"Training", "Critic LR", OverrideValueKind::Float},

			{"Training", "Entropy Scale", OverrideValueKind::Float},
			{"Training", "Entropy Controller", OverrideValueKind::Choice},
			{"Training", "Entropy Window Timesteps", OverrideValueKind::Int},
			{"Training", "Entropy Arena Groups", OverrideValueKind::Int},
			{"Training", "Entropy Target Ratio", OverrideValueKind::Float},
			{"Training", "Entropy Gain Per Million Steps", OverrideValueKind::Float},
			{"Training", "Entropy Minimum Coefficient", OverrideValueKind::Float},
			{"Training", "Entropy Maximum Coefficient", OverrideValueKind::Float},

			{"Training", "Entropy Upper Gate", OverrideValueKind::Float},
			{"Training", "Entropy Lower Gate", OverrideValueKind::Float},
			{"Training", "GAE Gamma", OverrideValueKind::Float},
			{"Training", "GAE Lambda", OverrideValueKind::Float},
			{"Training", "Clip Range", OverrideValueKind::Float},
			{"Training", "Policy Objective", OverrideValueKind::Choice},
			{"Training", "CISPO Lower Clip", OverrideValueKind::Float},
			{"Training", "CISPO Upper Clip", OverrideValueKind::Float},

			{"Training", "Reachability", OverrideValueKind::Bool},
			{"Training", "Reach Reward Gate", OverrideValueKind::Bool},
			{"Training", "Reach Car State", OverrideValueKind::Bool},
			{"Training", "Reach Activation", OverrideValueKind::Choice},
			{"Training", "Reach LR", OverrideValueKind::Float},
			{"Training", "Reach Loss Weight", OverrideValueKind::Float},
			{"Training", "Reach Diagnostic Interval", OverrideValueKind::Int},
			{"Training", "Reach Encoder Coupling", OverrideValueKind::Bool},
			{"Training", "Reach Detached Steps", OverrideValueKind::Uint},
			{"Training", "Reach Ramp Steps", OverrideValueKind::Uint},
			{"Training", "Reach Grad Share", OverrideValueKind::Float},
			{"Training", "Goal Critic", OverrideValueKind::Bool},

			{"Training", "Goal Critic Beta", OverrideValueKind::Float},
			{"Training", "Goal Critic LR", OverrideValueKind::Float},
			{"Training", "Goal Gamma At Eight Ticks", OverrideValueKind::Float},
			{"Training", "Critic Networks", OverrideValueKind::Int},
			{"Training", "Goal Replay", OverrideValueKind::Bool},
			{"Training", "Goal Replay Probability", OverrideValueKind::Float},
			{"Training", "Goal Replay First Lead Seconds", OverrideValueKind::Float},
			{"Training", "Goal Replay Bucket Seconds", OverrideValueKind::Float},
			{"Training", "Goal Replay Buckets", OverrideValueKind::Int},
			{"Training", "Goal Replay States Per Bucket", OverrideValueKind::Int},
			{"Training", "Goal Replay Max Uses", OverrideValueKind::Int},
			{"Training", "Goal Replay Max Age Timesteps", OverrideValueKind::Int},
			{"Training", "Fisher Penalty", OverrideValueKind::Bool},
			{"Training", "HL-Gauss", OverrideValueKind::Bool},
			{"Training", "HL-Gauss Bins", OverrideValueKind::Int},
			{"Training", "HL-Gauss Support", OverrideValueKind::Float},

			{"Training", "HL-Gauss Sigma Ratio", OverrideValueKind::Float},
			{"Training", "HL-Gauss Warm Passes", OverrideValueKind::Int},
			{"Training", "HL-Gauss Tolerance", OverrideValueKind::Float},
			{"Training", "HL-Gauss LR", OverrideValueKind::Float},
			{"Training", "HL-Gauss Fresh Start", OverrideValueKind::Bool},
			{"Training", "Critic Target Lambda", OverrideValueKind::Float},
			{"Training", "Fisher Coefficient", OverrideValueKind::Float},
			{"Training", "Fisher Rows Per Batch", OverrideValueKind::Int},

			{"Training", "Fisher Rows Per Chunk", OverrideValueKind::Int},
			{"Training", "Fisher Gradient Probe", OverrideValueKind::Bool},
			{"Training", "Fisher Estimator", OverrideValueKind::Choice},
			{"Training", "Fisher Control", OverrideValueKind::Choice},
			{"Training", "Fisher Target Channel KL", OverrideValueKind::Float},
			{"Training", "Fisher Max Grad Share", OverrideValueKind::Float},
			{"Training", "Fisher Min Grad Share", OverrideValueKind::Float},
			{"Training", "Fisher Adapt Rate", OverrideValueKind::Float},

			{"Training", "Fisher Smoothing Updates", OverrideValueKind::Int},
			{"Training", "Fisher Minimum Coefficient", OverrideValueKind::Float},
			{"Training", "Fisher Maximum Coefficient", OverrideValueKind::Float},
			{"Training", "Self Imitation Return Activation", OverrideValueKind::Choice},
			{"Training", "Self Imitation", OverrideValueKind::Bool},
			{"Training", "Normalize Advantages", OverrideValueKind::Bool},
			{"Training", "Policy Grad Clip Norm", OverrideValueKind::Float},
			{"Training", "Critic Head Loss Weighting", OverrideValueKind::Choice},

			{"Training", "Reward Clip Range", OverrideValueKind::Float},
			{"Training", "Policy Temperature", OverrideValueKind::Float},
			{"Training", "Min Action Probability", OverrideValueKind::Float},
			{"Training", "Mask Entropy", OverrideValueKind::Bool},
			{"Training", "1v1 Entropy Scale", OverrideValueKind::Float},
			{"Training", "2v2 Entropy Scale", OverrideValueKind::Float},
			{"Training", "3v3 Entropy Scale", OverrideValueKind::Float},
			{"Training", "Deterministic", OverrideValueKind::Bool},
			{"Training", "Use TF32 Matmul", OverrideValueKind::Bool},
			{"Training", "Training CUDA Graphs", OverrideValueKind::Bool},
			{"Training", "Fit Micro Batch To Memory", OverrideValueKind::Bool},
			{"Training", "Training Precision", OverrideValueKind::Choice},

			{"Training", "Adam Epsilon", OverrideValueKind::Float},
			{"Training", "Optimizer Type", OverrideValueKind::Choice},
			{"Training", "Policy Optimizer", OverrideValueKind::Choice},
			{"Training", "Algorithm", OverrideValueKind::Choice},
			{"Training", "Critic Grad Clip Norm", OverrideValueKind::Float},
			{"Training", "Shared Head Grad Clip Norm", OverrideValueKind::Float},
			{"Training", "SIL Coefficient", OverrideValueKind::Float},
			{"Training", "SIL Return Warmup Updates", OverrideValueKind::Int},

			{"Training", "SIL Scoring Warmup Updates", OverrideValueKind::Int},
			{"Training", "SIL Admission Quantile", OverrideValueKind::Float},
			{"Training", "SIL Return Expectile", OverrideValueKind::Float},
			{"Training", "SIL Scoring Expectile", OverrideValueKind::Float},
			{"Training", "SIL Return LR", OverrideValueKind::Float},
			{"Training", "SIL Max Return Rows", OverrideValueKind::Int},
			{"Training", "SIL Scoring Grad Clip Norm", OverrideValueKind::Float},
			{"Training", "Wiener Floor", OverrideValueKind::Float},

			{"Training", "Wiener Horizon", OverrideValueKind::Float},
			{"Training", "Wiener Lag", OverrideValueKind::Int},
			{"Training", "Wiener Warmup", OverrideValueKind::Int},
			{"Training", "Wiener Steps Per Measurement", OverrideValueKind::Int},
			{"Training", "Muon Momentum", OverrideValueKind::Float},
			{"Training", "Muon Nesterov", OverrideValueKind::Bool},
			{"Training", "Muon Newton-Schulz Steps", OverrideValueKind::Int},
			{"Training", "Muon Weight Decay", OverrideValueKind::Float},

			{"PPG", "Policy Epochs", OverrideValueKind::Int},
			{"PPG", "Critic Epochs", OverrideValueKind::Int},
			{"PPG", "Aux Phase Interval", OverrideValueKind::Int},
			{"PPG", "Aux Epochs", OverrideValueKind::Int},
			{"PPG", "Aux Batch Size", OverrideValueKind::Int},
			{"PPG", "Aux Policy LR", OverrideValueKind::Float},

			{"PPG", "Aux Critic LR", OverrideValueKind::Float},
			{"PPG", "Aux Value Loss Scale", OverrideValueKind::Float},
			{"PPG", "Aux Policy Clone Loss Scale", OverrideValueKind::Float},
			{"PPG", "Aux True Critic Loss Scale", OverrideValueKind::Float},
			{"PPG", "Aux Grad Clip", OverrideValueKind::Float},

			{"Saving", "Timesteps / Save", OverrideValueKind::Int},
			{"Saving", "Timesteps / Version", OverrideValueKind::Int},
			{"Saving", "Checkpoints To Keep", OverrideValueKind::Int},
			{"Saving", "Save Policy Versions", OverrideValueKind::Bool},
			{"Saving", "Max Recent Versions", OverrideValueKind::Int},
			{"Saving", "Train Against Recent Versions", OverrideValueKind::Bool},

			{"Saving", "Train Against Recent Percent", OverrideValueKind::Float},
			{"Saving", "Recent Opponent Sampling", OverrideValueKind::Choice},
			{"Saving", "PFSP Kickoff Only", OverrideValueKind::Bool},
			{"Saving", "Recent Opponent Cohort Size", OverrideValueKind::Int},
			{"Saving", "Recent Opponent Rotation Timesteps", OverrideValueKind::Uint},
			{"Saving", "Train Against Static Opponents", OverrideValueKind::Bool},

			{"Saving", "Train Against Static Percent", OverrideValueKind::Float},
			{"Saving", "Static Opponent Cohort Size", OverrideValueKind::Int},
			{"Saving", "Static Opponent Rotation Timesteps", OverrideValueKind::Uint},
			{"Saving", "Warm Start Policy", OverrideValueKind::Bool},
			{"Saving", "Warm Start Iterations", OverrideValueKind::Int},
			{"Saving", "Warm Start Policy LR Multiplier", OverrideValueKind::Float},

			{"Normalization", "Standardize Obs", OverrideValueKind::Bool},
			{"Normalization", "Standardize Returns", OverrideValueKind::Bool},
			{"Normalization", "Min Obs STD", OverrideValueKind::Float},
			{"Normalization", "Max Obs Mean Range", OverrideValueKind::Float},
			{"Normalization", "Max Obs Samples", OverrideValueKind::Int},
			{"Normalization", "Max Return Samples", OverrideValueKind::Int},

			{"Skill Test", "Target Confidence", OverrideValueKind::Float},
			{"Skill Test", "Reference Games", OverrideValueKind::Int},
			{"Skill Test", "Reference Calibration Games", OverrideValueKind::Int},
			{"Skill Test", "MMR Drift Per 100M", OverrideValueKind::Float},
			{"Skill Test", "Anchor Retire Win Prob", OverrideValueKind::Float},
			{"Skill Test", "Deterministic", OverrideValueKind::Bool},

			{"Schedules", "PPO/Entropy Scale Shape", OverrideValueKind::Choice},
			{"Schedules", "PPO/Entropy Scale Target", OverrideValueKind::Float},
			{"Schedules", "PPO/Entropy Scale Amplitude", OverrideValueKind::Float},
			{"Schedules", "PPO/Entropy Scale Period Timesteps", OverrideValueKind::Uint},
			{"Schedules", "PPO/Entropy Scale Start Timestep", OverrideValueKind::Uint},
			{"Schedules", "PPO/Policy LR Shape", OverrideValueKind::Choice},
			{"Schedules", "PPO/Policy LR Target", OverrideValueKind::Float},
			{"Schedules", "PPO/Policy LR Amplitude", OverrideValueKind::Float},

			{"Schedules", "PPO/Policy LR Period Timesteps", OverrideValueKind::Uint},
			{"Schedules", "PPO/Policy LR Start Timestep", OverrideValueKind::Uint},
			{"Schedules", "PPO/Critic LR Shape", OverrideValueKind::Choice},
			{"Schedules", "PPO/Critic LR Target", OverrideValueKind::Float},
			{"Schedules", "PPO/Critic LR Amplitude", OverrideValueKind::Float},
			{"Schedules", "PPO/Critic LR Period Timesteps", OverrideValueKind::Uint},
			{"Schedules", "PPO/Critic LR Start Timestep", OverrideValueKind::Uint},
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

TEST(HyperparameterOverrides, PerformanceCoresOnlyIsAProcessSettingStagesDoNotOffer) {
	const auto setting = [](const char* value) {
		return RocketForgeTraining::StageParameterOverride{.group = "Environment", .name = "Performance Cores Only", .value = value};
	};

	EXPECT_TRUE(IsExecutionSetting("Environment", "Performance Cores Only"));
	EXPECT_EQ(FindHyperparameterOverride("Environment", "Performance Cores Only"), nullptr);
	EXPECT_EQ(DescribeExecutionOverrideError(setting("on")), "");
	EXPECT_NE(DescribeExecutionOverrideError(setting("16")), "");

	EXPECT_NE(DescribeExecutionOverrideError({.group = "Environment", .name = "Games", .value = "0"}), "");
	EXPECT_FALSE(ReadProcessSettings({}).performanceCoresOnly);
	EXPECT_TRUE(ReadProcessSettings({setting("on")}).performanceCoresOnly);
	EXPECT_FALSE(ReadProcessSettings({setting("true"), setting("false")}).performanceCoresOnly);
}

TEST(HyperparameterOverrides, ReadsTheProcessSettings) {
	const auto processSetting = [](const char* name, const char* value) {
		return RocketForgeTraining::StageParameterOverride{.group = "Environment", .name = name, .value = value};
	};

	const ProcessSettings defaults = ReadProcessSettings({});
	EXPECT_FALSE(defaults.performanceCoresOnly);
	EXPECT_EQ(defaults.collectionThreads, 0);
	EXPECT_EQ(defaults.idleSpinMicroseconds, 0);

	const ProcessSettings read = ReadProcessSettings({
		processSetting("Collection Threads", "8"),
		processSetting("Collection Threads", "14"),
		processSetting("Idle Spin Microseconds", "50"),
	});
	EXPECT_EQ(read.collectionThreads, 14);
	EXPECT_EQ(read.idleSpinMicroseconds, 50);

	EXPECT_EQ(DescribeExecutionOverrideError(processSetting("Collection Threads", "0")), "");
	EXPECT_EQ(DescribeExecutionOverrideError(processSetting("Collection Threads", "1024")), "");
	EXPECT_NE(DescribeExecutionOverrideError(processSetting("Collection Threads", "-1")), "");
	EXPECT_NE(DescribeExecutionOverrideError(processSetting("Collection Threads", "1025")), "");
	EXPECT_NE(DescribeExecutionOverrideError(processSetting("Idle Spin Microseconds", "-1")), "");
	EXPECT_EQ(FindHyperparameterOverride("Environment", "Collection Threads"), nullptr);
	EXPECT_EQ(FindHyperparameterOverride("Environment", "Idle Spin Microseconds"), nullptr);
}

TEST(HyperparameterOverrides, ListsExactlyTheExecutionSettings) {
	const std::set<std::pair<std::string, std::string>> expected = {
		{"Environment", "Games"},
		{"Training", "Micro Batch Size"},
		{"Training", "Fit Micro Batch To Memory"},
		{"Training", "Training CUDA Graphs"},
		{"Training", "Fisher Rows Per Chunk"},
	};

	for (const HyperparameterOverrideSpec& spec : TrainingStage::HyperparameterOverrides()) {
		const bool listed = expected.count({spec.group, spec.name}) > 0;
		EXPECT_EQ(spec.executionSetting, listed) << spec.group << " / " << spec.name;
		EXPECT_EQ(IsExecutionSetting(spec.group, spec.name), listed) << spec.group << " / " << spec.name;
	}

	EXPECT_FALSE(IsExecutionSetting("Training", "Not A Setting"));
}

TEST(HyperparameterOverrides, ExecutionOverrideErrorNamesIdentitySettings) {
	struct Case {
		const char* label;
		RocketForgeTraining::StageParameterOverride override;
		bool accepted;
	};

	using Kind = RocketForgeTraining::StageParameterOverrideKind;
	const Case cases[] = {
		{"execution setting", {Kind::Hyperparameter, "Training", "Micro Batch Size", "1000"}, true},
		{"identity setting", {Kind::Hyperparameter, "Training", "Batch Size", "1000"}, false},
		{"reward weight", {Kind::RewardWeight, "", "TouchBall", "2"}, false},
		{"bad value", {Kind::Hyperparameter, "Training", "Micro Batch Size", "abc"}, false},
		{"unknown setting", {Kind::Hyperparameter, "Training", "Not A Setting", "1"}, false},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		const std::string error = DescribeExecutionOverrideError(testCase.override);
		EXPECT_EQ(error.empty(), testCase.accepted) << error;
	}

	EXPECT_NE(
		DescribeExecutionOverrideError({Kind::Hyperparameter, "Training", "Batch Size", "1000"}).find("Batch Size"),
		std::string::npos
	);
}

TEST(HyperparameterOverrides, RetiredHyperparametersAreRecognisedAndNotOverridable) {
	EXPECT_TRUE(IsRetiredHyperparameter("Training", "Use Half Precision"));
	EXPECT_TRUE(IsRetiredHyperparameter("Training", "Wiener Policy Adam"));
	EXPECT_FALSE(IsRetiredHyperparameter("Training", "Use Half Precision Training"));
	EXPECT_FALSE(IsRetiredHyperparameter("Training", "Not A Setting"));
	EXPECT_EQ(FindHyperparameterOverride("Training", "Use Half Precision"), nullptr);
	const std::vector<std::string> precisions = {"FP32", "BF16", "FP16"};
	ASSERT_EQ(FindHyperparameterOverride("Training", "Training Precision")->choices, precisions);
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

TEST(HyperparameterOverrides, NumbersThatCannotBeMeantAreRejected) {
	struct Case {
		const char* group;
		const char* name;
		const char* value;
		bool valid;
	};

	const Case cases[] = {
		{"Saving", "Recent Opponent Rotation Timesteps", "-1", false},
		{"Saving", "Recent Opponent Rotation Timesteps", "25_000_000", true},
		{"Saving", "Timesteps / Save", "-1", false},
		{"Saving", "Timesteps / Save", "0", true},
		{"Saving", "Warm Start Iterations", "-1", false},
		{"Saving", "Warm Start Iterations", "0", true},
		{"Training", "Learning Rate", "nan", false},
		{"Training", "Learning Rate", "inf", false},
		{"Training", "Learning Rate", "0,5", false},
		{"Training", "Learning Rate", "0,500", false},
		{"Training", "Learning Rate", "1,50", false},
		{"Training", "Learning Rate", "1000,000", false},
		{"Training", "Learning Rate", "1,000.5", true},
		{"Training", "Timesteps / Iteration", "100,000", true},
		{"Training", "Timesteps / Iteration", "0", false},
		{"Training", "Timesteps / Iteration", "5000000000", false},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(std::string(testCase.name) + " = " + testCase.value);
		const HyperparameterOverrideSpec* spec = FindHyperparameterOverride(testCase.group, testCase.name);
		ASSERT_NE(spec, nullptr);
		EXPECT_EQ(DescribeOverrideValueError(*spec, testCase.value).empty(), testCase.valid);
	}
}

TEST(HyperparameterOverrides, ValidatesFisherAndWienerRangesBeforeApplyingAPreset) {
	struct Case { const char* name; const char* valid; const char* invalid; };
	const Case cases[] = {
		{"Fisher Coefficient", "0.0001", "nan"},
		{"Fisher Coefficient", "0.008", "-0.01"},
		{"Fisher Rows Per Batch", "1", "0"},
		{"Fisher Rows Per Chunk", "1", "-512"},
		{"Fisher Target Channel KL", "0.05", "0"},
		{"Fisher Max Grad Share", "0.3", "-0.1"},
		{"Fisher Min Grad Share", "0", "-0.01"},
		{"Fisher Adapt Rate", "0.05", "inf"},
		{"Fisher Smoothing Updates", "1", "0"},
		{"Fisher Minimum Coefficient", "1e-7", "0"},
		{"Fisher Maximum Coefficient", "0.1", "nan"},
		{"Wiener Floor", "1e-50", "1.00000001"},
		{"Wiener Floor", "1", "nan"},
		{"Wiener Horizon", "2", "1.9"},
		{"Wiener Horizon", "50", "1e100"},
		{"Wiener Lag", "0", "-1"},
		{"Wiener Warmup", "1", "0"},
		{"Wiener Steps Per Measurement", "0", "2.5"},
		{"Wiener Steps Per Measurement", "3", "-1"}
	};
	for (const Case& test : cases) {
		SCOPED_TRACE(test.name);
		const auto* spec = FindHyperparameterOverride("Training", test.name);
		ASSERT_NE(spec, nullptr);
		EXPECT_TRUE(DescribeOverrideValueError(*spec, test.valid).empty());
		EXPECT_FALSE(DescribeOverrideValueError(*spec, test.invalid).empty());
	}
}

TEST(HyperparameterOverrides, ApplyWritesTheSameFieldsAsBefore) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({
		MakeOverride("Training", "Epochs", "3"),
		MakeOverride("Training", "Learning Rate", "2e-4"),
		MakeOverride("Schedules", "PPO/Policy LR Target", "1e-5"),
		MakeOverride("Saving", "Timesteps / Save", "512"),
	});

	EXPECT_EQ(stage.learnerConfig.PPO().epochs, 3);
	EXPECT_EQ(stage.GetLearningRate().target, 2e-4f);
	EXPECT_EQ(stage.learnerConfig.training.critic.learningRate.target, 2e-4f);
	EXPECT_EQ(stage.learnerConfig.training.policy.learningRate.target, 1e-5f);
	EXPECT_EQ(stage.learnerConfig.tsPerSave, 512);
}

TEST(HyperparameterOverrides, TurnsOnEntropyControlAndSetsItsWindow) {
	OverrideTestStage stage;
	EXPECT_FALSE(stage.learnerConfig.PPO().useEntropyController.has_value());
	stage.SetParameterOverrides(
		{MakeOverride("Training", "Entropy Controller", "shadow"),
		 MakeOverride("Training", "Entropy Window Timesteps", "50000000"),
		 MakeOverride("Training", "Entropy Gain Per Million Steps", "0.002"),
		 MakeOverride("Training", "Entropy Upper Gate", "0.75")}
	);
	const auto& control = *stage.learnerConfig.PPO().useEntropyController;
	EXPECT_EQ(control.mode, RocketForge::EntropyControlMode::Shadow);
	EXPECT_EQ(control.windowTimesteps, 50'000'000);
	EXPECT_DOUBLE_EQ(control.gainPerMillionSteps, .002);
	EXPECT_DOUBLE_EQ(control.maxEntropy, .75);
}

TEST(HyperparameterOverrides, RejectsInvalidPolicyClipOffsets) {
	OverrideTestStage stage;
	for (const char* invalid : {"-0.1", "1.01", "nan", "0.1x"})
		EXPECT_THROW(stage.SetParameterOverrides({MakeOverride("Training", "CISPO Lower Clip", invalid)}), std::exception);
	for (const char* invalid : {"-0.1", "inf", "nan"}) {
		EXPECT_THROW(stage.SetParameterOverrides({MakeOverride("Training", "CISPO Upper Clip", invalid)}), std::exception);
		EXPECT_THROW(stage.SetParameterOverrides({MakeOverride("Training", "Clip Range", invalid)}), std::exception);
	}
}

TEST(HyperparameterOverrides, AnyNegativeCheckpointCountKeepsAllAndZeroIsRejected) {
	for (const char* keepAll : {"-1", "-5"}) {
		OverrideTestStage stage;
		stage.SetParameterOverrides({MakeOverride("Saving", "Checkpoints To Keep", keepAll)});
		EXPECT_LT(stage.learnerConfig.checkpointsToKeep, 0) << keepAll;
	}

	OverrideTestStage stage;
	EXPECT_THROW(stage.SetParameterOverrides({MakeOverride("Saving", "Checkpoints To Keep", "0")}), std::exception);
}

TEST(HyperparameterOverrides, UnknownNameAndBadValueFailTheApply) {
	OverrideTestStage stage;
	EXPECT_THROW(stage.SetParameterOverrides({ MakeOverride("Training", "Not A Setting", "1") }), std::exception);
	EXPECT_THROW(stage.SetParameterOverrides({ MakeOverride("Training", "Epochs", "many") }), std::exception);
}

TEST(OptimizerTypeOverride, SetsTheDefaultOfEveryGroup) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({ MakeOverride("Training", "Optimizer Type", "MUON") });

	EXPECT_EQ(stage.learnerConfig.training.defaultOptimizer, RocketForge::ModelOptimType::MUON);
	for (RocketForge::TrainableGroup::Kind group :
		 {RocketForge::TrainableGroup::Kind::POLICY,
		  RocketForge::TrainableGroup::Kind::CRITIC,
		  RocketForge::TrainableGroup::Kind::SHARED_HEAD})
		EXPECT_EQ(RocketForge::ResolveGroupOptimizer(stage.learnerConfig, group), RocketForge::ModelOptimType::MUON);
}

TEST(OptimizerTypeOverride, LeavesWienerAdamToThePolicy) {
	OverrideTestStage stage;
	EXPECT_THROW(stage.SetParameterOverrides({ MakeOverride("Training", "Optimizer Type", "WIENER_ADAM") }), std::exception);
}

TEST(OptimizerTypeOverride, AcceptsAnyCase) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({ MakeOverride("Training", "Optimizer Type", "muon") });
	EXPECT_EQ(stage.learnerConfig.training.defaultOptimizer, RocketForge::ModelOptimType::MUON);
}

TEST(OptimizerTypeOverride, RejectsAnUnknownName) {
	const HyperparameterOverrideSpec* spec = FindHyperparameterOverride("Training", "Optimizer Type");
	ASSERT_NE(spec, nullptr);

	const std::string error = DescribeOverrideValueError(*spec, "SGD");
	EXPECT_FALSE(error.empty());
	for (const char* choice : { "ADAM", "ADAMW", "ADAGRAD", "RMSPROP", "MAGSGD", "MUON" })
		EXPECT_NE(error.find(choice), std::string::npos) << choice;
}


namespace {
	std::vector<RocketForgeTraining::StageParameterOverride> Migrated(std::vector<RocketForgeTraining::StageParameterOverride> overrides) {
		MigrateHyperparameterOverrides(overrides);
		return overrides;
	}

	std::string ValueOf(const std::vector<RocketForgeTraining::StageParameterOverride>& overrides, const std::string& name) {
		for (const auto& override : overrides)
			if (override.group == "Training" && override.name == name)
				return override.value;
		return "<absent>";
	}

	/** The message ApplyParameterOverrides throws for these overrides, or empty when they apply. */
	std::string TargetError(TrainingStage& stage, std::vector<RocketForgeTraining::StageParameterOverride> overrides) {
		try {
			stage.SetParameterOverrides(overrides);
		} catch (const OverrideTargetError& error) {
			return error.what();
		}
		return {};
	}
}

TEST(HyperparameterOverrides, HistogramAndReachSettingsRequireEnabledHeads) {
	for (const auto& [feature, parameter] : {std::pair{"HL-Gauss", "HL-Gauss Bins"}, {"Reachability", "Reach Diagnostic Interval"}}) {
		SCOPED_TRACE(feature);
		OverrideTestStage stage;
		EXPECT_FALSE(TargetError(stage, {MakeOverride("Training", parameter, "8"), MakeOverride("Training", feature, "false")}).empty());
		EXPECT_TRUE(TargetError(stage, {MakeOverride("Training", parameter, "8"), MakeOverride("Training", feature, "true")}).empty());
	}
}

TEST(HyperparameterOverrides, ReachCouplingStepsRequireCoupling) {
	OverrideTestStage stage;
	EXPECT_FALSE(
		TargetError(stage, {MakeOverride("Training", "Reachability", "true"), MakeOverride("Training", "Reach Ramp Steps", "8")}).empty()
	);
	EXPECT_TRUE(TargetError(
					stage,
					{MakeOverride("Training", "Reachability", "true"),
					 MakeOverride("Training", "Reach Encoder Coupling", "true"),
					 MakeOverride("Training", "Reach Ramp Steps", "8")}
	)
					.empty());

	// The coupling switch applies after Reachability and before its settings, wherever the list puts it.
	EXPECT_TRUE(TargetError(
					stage,
					{MakeOverride("Training", "Reach Ramp Steps", "8"),
					 MakeOverride("Training", "Reach Encoder Coupling", "true"),
					 MakeOverride("Training", "Reachability", "true")}
	)
					.empty());
	EXPECT_TRUE(
		TargetError(stage, {MakeOverride("Training", "Reachability", "false"), MakeOverride("Training", "Reach Encoder Coupling", "false")})
			.empty()
	);
}

TEST(HyperparameterOverrides, HeadSettingsValidateTheEffectiveConfiguration) {
	OverrideTestStage stage;
	stage.learnerConfig.critic.useHlGauss.emplace();
	EXPECT_FALSE(TargetError(stage, {MakeOverride("Training", "HL-Gauss Bins", "1")}).empty());

	stage.learnerConfig.critic.useHlGauss->bins = 101;
	stage.learnerConfig.PPO().useReachability.emplace();
	EXPECT_TRUE(TargetError(stage, {MakeOverride("Training", "Reach Diagnostic Interval", "8")}).empty());
	EXPECT_FALSE(TargetError(stage, {MakeOverride("Training", "Reach Diagnostic Interval", "4294967296")}).empty());
	EXPECT_FALSE(TargetError(stage, {MakeOverride("Training", "Reach LR", "0")}).empty());

	EXPECT_TRUE(
		TargetError(stage, {MakeOverride("Training", "Reachability", "false"), MakeOverride("Training", "Reach Reward Gate", "false")})
			.empty()
	);
	EXPECT_FALSE(TargetError(stage, {MakeOverride("Training", "Reach Reward Gate", "true")}).empty());
}

TEST(HyperparameterOverrides, GoalReplaySettingsNeedGoalReplayOnAndSuitEveryAlgorithm) {
	OverrideTestStage stage;
	EXPECT_FALSE(TargetError(stage, {MakeOverride("Training", "Goal Replay Max Uses", "8")}).empty());

	// The switch applies before its settings, whatever order the list gives, and isn't tied to PPO.
	stage.SetParameterOverrides({
		MakeOverride("Training", "Goal Replay Max Uses", "8"),
		MakeOverride("Training", "Goal Replay", "true"),
		MakeOverride("Training", "Algorithm", "PPG"),
	});
	ASSERT_TRUE(stage.learnerConfig.rollout.useGoalReplay);
	EXPECT_EQ(stage.learnerConfig.rollout.useGoalReplay->maxUses, 8);

	struct Case {
		const char* name;
		const char* valid;
		const char* invalid;
	};

	const Case cases[] = {
		{"Goal Replay Probability", "1", "1.5"},
		{"Goal Replay First Lead Seconds", "0", "-1"},
		{"Goal Replay Bucket Seconds", "2.5", "0"},
		{"Goal Replay Buckets", "16", "17"},
		{"Goal Replay States Per Bucket", "1", "0"},
		{"Goal Replay Max Uses", "1", "0"},
		{"Goal Replay Max Age Timesteps", "1", "-5"},
	};

	for (const Case& test : cases) {
		SCOPED_TRACE(test.name);
		const auto* spec = FindHyperparameterOverride("Training", test.name);
		ASSERT_NE(spec, nullptr);
		EXPECT_EQ(spec->algorithm, std::nullopt);
		EXPECT_TRUE(DescribeOverrideValueError(*spec, test.valid).empty());
		EXPECT_FALSE(DescribeOverrideValueError(*spec, test.invalid).empty());
	}
}

TEST(HyperparameterOverrides, HistogramOverrideRejectsADecomposedCritic) {
	OverrideTestStage stage;
	stage.learnerConfig.critic.decomposed.enabled = true;
	EXPECT_FALSE(TargetError(stage, {MakeOverride("Training", "HL-Gauss", "true")}).empty());
	EXPECT_TRUE(TargetError(stage, {MakeOverride("Training", "HL-Gauss", "false")}).empty());
}

TEST(HyperparameterOverrides, AlgorithmOverrideIsAppliedFirst) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({
		MakeOverride("PPG", "Aux Epochs", "4"),
		MakeOverride("Training", "Algorithm", "PPG"),
	});
	ASSERT_EQ(stage.learnerConfig.Algorithm(), LearnerAlgorithm::PPG);
	EXPECT_EQ(stage.learnerConfig.PPG().auxiliary.epochs, 4);
}

TEST(HyperparameterOverrides, AlgorithmOverrideKeepsTheMatchingAlgorithmsSettings) {
	OverrideTestStage stage;
	stage.learnerConfig.UsePPG().auxiliary.epochs = 9;
	stage.SetParameterOverrides({ MakeOverride("Training", "Algorithm", "ppg") });
	EXPECT_EQ(stage.learnerConfig.PPG().auxiliary.epochs, 9);
}

TEST(HyperparameterOverrides, PpoOnlyOverrideOnAPpgStageIsRejected) {
	OverrideTestStage stage;
	const std::string error = TargetError(stage, { MakeOverride("Training", "Algorithm", "PPG"), MakeOverride("Training", "Epochs", "3") });
	EXPECT_NE(error.find("Epochs"), std::string::npos) << error;
	EXPECT_NE(error.find("PPG"), std::string::npos) << error;
	EXPECT_EQ(DescribeAlgorithmMismatch(*FindHyperparameterOverride("PPG", "Aux Epochs"), LearnerAlgorithm::PPO).empty(), false);
	EXPECT_TRUE(DescribeAlgorithmMismatch(*FindHyperparameterOverride("Training", "Clip Range"), LearnerAlgorithm::PPG).empty());
}

TEST(HyperparameterOverrides, SilOverrideNeedsSelfImitation) {
	OverrideTestStage stage;
	const std::string error = TargetError(stage, { MakeOverride("Training", "SIL Coefficient", "0.1"), MakeOverride("Training", "Self Imitation", "false") });
	EXPECT_NE(error.find("Self Imitation"), std::string::npos) << error;
}

TEST(HyperparameterOverrides, SilOverridesWriteItsSettings) {
	OverrideTestStage stage;
	stage.SetParameterOverrides(
		{MakeOverride("Training", "SIL Coefficient", "0.1"),
		 MakeOverride("Training", "SIL Max Return Rows", "1024"),
		 MakeOverride("Training", "Self Imitation", "true")}
	);
	EXPECT_EQ(stage.learnerConfig.PPO().useSelfImitation->coefficient, 0.1f);
	EXPECT_EQ(stage.learnerConfig.PPO().useSelfImitation->maxReturnRows, 1024);
}

TEST(HyperparameterOverrides, SelfImitationSwitchClearsAndRestoresIt) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({ MakeOverride("Training", "Self Imitation", "false") });
	EXPECT_FALSE(stage.learnerConfig.PPO().useSelfImitation.has_value());
	stage.SetParameterOverrides({ MakeOverride("Training", "Self Imitation", "true") });
	EXPECT_TRUE(stage.learnerConfig.PPO().useSelfImitation.has_value());
}

TEST(HyperparameterOverrides, EntropyControllerOffClearsIt) {
	OverrideTestStage stage;
	stage.learnerConfig.PPO().useEntropyController = true;
	stage.SetParameterOverrides({ MakeOverride("Training", "Entropy Controller", "off") });
	EXPECT_FALSE(stage.learnerConfig.PPO().useEntropyController.has_value());
}

TEST(HyperparameterOverrides, PolicyOptimizerDefaultClearsTheChoice) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({ MakeOverride("Training", "Policy Optimizer", "MUON") });
	EXPECT_EQ(stage.learnerConfig.training.policy.optimizer, RocketForge::ModelOptimType::MUON);
	stage.SetParameterOverrides({ MakeOverride("Training", "Policy Optimizer", "default") });
	EXPECT_FALSE(stage.learnerConfig.training.policy.optimizer.has_value());
}

TEST(HyperparameterOverrides, WienerPolicyAdamTrueBecomesWienerAdam) {
	const auto migrated = Migrated({ MakeOverride("Training", "Wiener Policy Adam", "true") });
	EXPECT_EQ(ValueOf(migrated, "Wiener Policy Adam"), "<absent>");
	EXPECT_EQ(ValueOf(migrated, "Policy Optimizer"), "WIENER_ADAM");
}

TEST(HyperparameterOverrides, WienerPolicyAdamFalseFollowsOptimizerType) {
	EXPECT_EQ(ValueOf(Migrated({ MakeOverride("Training", "Wiener Policy Adam", "false") }), "Policy Optimizer"), "ADAM");
	EXPECT_EQ(ValueOf(Migrated({
		MakeOverride("Training", "Wiener Policy Adam", "off"),
		MakeOverride("Training", "Optimizer Type", "MUON"),
	}), "Policy Optimizer"), "MUON");
}

TEST(HyperparameterOverrides, MigratesTwinCritics) {
	EXPECT_EQ(ValueOf(Migrated({ MakeOverride("Training", "Twin Critics", "true") }), "Critic Networks"), "2");
	const auto single = Migrated({ MakeOverride("Training", "Twin Critics", "false") });
	EXPECT_EQ(ValueOf(single, "Critic Networks"), "1");
	EXPECT_EQ(ValueOf(single, "Twin Critics"), "<absent>");
}

TEST(HyperparameterOverrides, MigratesZeroFisherCoefficient) {
	const auto off = Migrated({ MakeOverride("Training", "Fisher Coefficient", "0") });
	EXPECT_EQ(ValueOf(off, "Fisher Penalty"), "false");
	EXPECT_EQ(ValueOf(off, "Fisher Coefficient"), "<absent>");
	EXPECT_EQ(ValueOf(Migrated({ MakeOverride("Training", "Fisher Coefficient", "0.0002") }), "Fisher Coefficient"), "0.0002");
}

TEST(HyperparameterOverrides, ZeroFisherCoefficientWithOtherFisherFieldsStillLoads) {
	const auto migrated = Migrated({ MakeOverride("Training", "Fisher Coefficient", "0"), MakeOverride("Training", "Fisher Rows Per Batch", "64") });
	EXPECT_EQ(ValueOf(migrated, "Fisher Rows Per Batch"), "<absent>");
	OverrideTestStage stage;
	EXPECT_EQ(TargetError(stage, migrated), "");
	EXPECT_FALSE(stage.learnerConfig.policyUpdate.useFisherPenalty.has_value());
}

TEST(HyperparameterOverrides, FisherFieldWhileOffIsAnError) {
	OverrideTestStage stage;
	const std::string error = TargetError(stage, { MakeOverride("Training", "Fisher Rows Per Batch", "10"), MakeOverride("Training", "Fisher Penalty", "false") });
	EXPECT_NE(error.find("Fisher Penalty"), std::string::npos) << error;
}

TEST(HyperparameterOverrides, GoalCriticOnPpgIsAnError) {
	OverrideTestStage stage;
	const std::string error = TargetError(stage, { MakeOverride("Training", "Algorithm", "PPG"), MakeOverride("Training", "Goal Critic", "true") });
	EXPECT_NE(error.find("Goal Critic"), std::string::npos) << error;
	EXPECT_NE(error.find("PPG"), std::string::npos) << error;
}

TEST(HyperparameterOverrides, PpgRejectsPpoValueAndReachabilitySettings) {
	for (const auto& name : {"HL-Gauss", "Critic Target Lambda", "Reachability"}) {
		OverrideTestStage stage;
		const std::string error = TargetError(stage, {MakeOverride("Training", "Algorithm", "PPG"), MakeOverride("Training", name, "1")});
		EXPECT_NE(error.find(name), std::string::npos) << error;
		EXPECT_NE(error.find("PPG"), std::string::npos) << error;
	}
}

TEST(HyperparameterOverrides, GoalCriticSettingsApplyAfterItsSwitch) {
	OverrideTestStage stage;
	stage.SetParameterOverrides({ MakeOverride("Training", "Goal Critic Beta", "0.5"), MakeOverride("Training", "Goal Critic", "true") });
	ASSERT_TRUE(stage.learnerConfig.PPO().useGoalCritic.has_value());
	EXPECT_EQ(stage.learnerConfig.PPO().useGoalCritic->beta, 0.5f);
}

TEST(HyperparameterOverrides, ExtraCriticNetworksOnPpgIsAnError) {
	OverrideTestStage stage;
	const std::string error = TargetError(stage, { MakeOverride("Training", "Critic Networks", "2"), MakeOverride("Training", "Algorithm", "PPG") });
	EXPECT_NE(error.find("Critic Networks"), std::string::npos) << error;
	EXPECT_NE(error.find("PPG"), std::string::npos) << error;

	OverrideTestStage single;
	EXPECT_EQ(TargetError(single, { MakeOverride("Training", "Critic Networks", "1"), MakeOverride("Training", "Algorithm", "PPG") }), "");
}

TEST(HyperparameterOverrides, CriticNetworksCanBeZeroButNotNegative) {
	const auto* spec = FindHyperparameterOverride("Training", "Critic Networks");
	ASSERT_NE(spec, nullptr);
	EXPECT_FALSE(DescribeOverrideValueError(*spec, "-1").empty());
	EXPECT_TRUE(DescribeOverrideValueError(*spec, "0").empty());

	OverrideTestStage stage;
	EXPECT_EQ(TargetError(stage, {MakeOverride("Training", "Critic Networks", "0")}), "");
	const std::string error =
		TargetError(stage, {MakeOverride("Training", "Critic Networks", "0"), MakeOverride("Training", "Algorithm", "PPG")});
	EXPECT_NE(error.find("PPG trains one critic network"), std::string::npos) << error;
}

TEST(HyperparameterOverrides, APolicyOptimizerReplacesTheStagesCustomOne) {
	for (const char* value : {"ADAMW", "default"}) {
		SCOPED_TRACE(value);
		OverrideTestStage stage;
		stage.learnerConfig.training.policy.customOptimizer = RocketForge::CustomOptimizerConfig{"BotOptimizer"};
		stage.SetParameterOverrides({MakeOverride("Training", "Policy Optimizer", value)});
		EXPECT_FALSE(stage.learnerConfig.training.policy.customOptimizer.has_value());
	}
}

TEST(HyperparameterOverrides, ZeroFisherCoefficientIsRejected) {
	const auto* spec = FindHyperparameterOverride("Training", "Fisher Coefficient");
	ASSERT_NE(spec, nullptr);
	const std::string error = DescribeOverrideValueError(*spec, "0");
	EXPECT_NE(error.find("Fisher Penalty"), std::string::npos) << error;
}

TEST(HyperparameterOverrides, MigrationDropsHalfPrecisionInference) {
	const auto migrated = Migrated({ MakeOverride("Training", "Use Half Precision", "true"), MakeOverride("Training", "Epochs", "3") });
	ASSERT_EQ(migrated.size(), 1u);
	EXPECT_EQ(migrated[0].name, "Epochs");
}

TEST(HyperparameterOverrides, RetiresBothInferenceLabelsWhilePreservingBf16Training) {
	for (const char* name : {"Use Half Precision", "Use BF16 Inference"}) {
		const auto migrated =
			Migrated({MakeOverride("Training", name, "true"), MakeOverride("Training", "Use Half Precision Training", "true")});
		ASSERT_EQ(migrated.size(), 1u);
		OverrideTestStage stage;
		stage.SetParameterOverrides(migrated);
		EXPECT_EQ(stage.learnerConfig.compute.trainingPrecision, RocketForge::TrainingPrecision::BF16);
	}
}

TEST(HyperparameterOverrides, RetiredRolloutSettingsAreDropped) {
	for (const char* name : { "Max Episode Duration", "Overbatching" }) {
		EXPECT_TRUE(IsRetiredHyperparameter("Training", name)) << name;
		EXPECT_EQ(FindHyperparameterOverride("Training", name), nullptr) << name;
	}

	const auto migrated = Migrated({ MakeOverride("Training", "Max Episode Duration", "300"), MakeOverride("Training", "Overbatching", "true"),
		MakeOverride("Training", "Epochs", "3") });
	ASSERT_EQ(migrated.size(), 1u);
	EXPECT_EQ(migrated[0].name, "Epochs");
}

TEST(HyperparameterOverrides, AnAddOnsListedSettingsAreOverridableOnAStageThatTrainsWithIt) {
	using ForgeTests::ReturnProbe;
	const HyperparameterOverrideSpec* coefficient = FindHyperparameterOverride("Add-Ons", "TestReturnProbe/coefficient");
	const HyperparameterOverrideSpec* hidden = FindHyperparameterOverride("Add-Ons", "TestReturnProbe/hidden");
	ASSERT_NE(coefficient, nullptr);
	ASSERT_NE(hidden, nullptr);
	EXPECT_EQ(coefficient->valueKind, OverrideValueKind::Float);
	EXPECT_EQ(hidden->valueKind, OverrideValueKind::Int);
	EXPECT_EQ(FindHyperparameterOverride("Add-Ons", "TestReturnProbe/unlisted"), nullptr);

	EXPECT_EQ(DescribeOverrideValueError(*coefficient, "0.25"), "");
	EXPECT_EQ(DescribeOverrideValueError(*coefficient, "-1"), "must be at least 0, got \"-1\"");
	EXPECT_EQ(DescribeOverrideValueError(*hidden, "wide"), "must be an integer, got \"wide\"");

	OverrideTestStage plain;
	EXPECT_TRUE(CustomSettingsOf(plain.learnerConfig).empty());
	EXPECT_THROW(plain.SetParameterOverrides({MakeOverride("Add-Ons", "TestReturnProbe/hidden", "32")}), OverrideTargetError);

	OverrideTestStage stage;
	stage.learnerConfig.PPO().addOns = {{ReturnProbe::NAME, {{"hidden", 8}}}};
	const std::vector<StageCustomSetting> settings = CustomSettingsOf(stage.learnerConfig);
	ASSERT_EQ(settings.size(), ReturnProbe::Settings().size());
	EXPECT_EQ(settings[0].spec, coefficient);
	EXPECT_EQ(settings[0].value, "0.5");
	EXPECT_EQ(settings[1].value, "8");
	EXPECT_EQ(settings[2].value, "0.001");
	EXPECT_EQ(settings[3].value, "true");

	stage.SetParameterOverrides({MakeOverride("Add-Ons", "TestReturnProbe/hidden", "32")});
	EXPECT_EQ(stage.learnerConfig.PPO().addOns[0].settings, (nlohmann::json{{"hidden", 32}}));
}

TEST(HyperparameterOverrides, AnAddOnNumberWrittenAsAnIntegerEqualsTheSameOverride) {
	OverrideTestStage stage;
	const nlohmann::json written = {{"coefficient", 100000}};
	stage.learnerConfig.PPO().addOns = {{"TestReturnProbe", written}};

	stage.SetParameterOverrides({MakeOverride("Add-Ons", "TestReturnProbe/coefficient", "100000")});

	EXPECT_EQ(stage.learnerConfig.PPO().addOns[0].settings.dump(), written.dump());
}

TEST(HyperparameterOverrides, AnAddOnSettingOverriddenToItsOwnValueLeavesTheSetupUnchanged) {
	OverrideTestStage stage;
	const nlohmann::json written = {{"hidden", 8}};
	stage.learnerConfig.PPO().addOns = {{ForgeTests::ReturnProbe::NAME, written}};

	stage.SetParameterOverrides(
		{MakeOverride("Add-Ons", "TestReturnProbe/hidden", "8"),
		 MakeOverride("Add-Ons", "TestReturnProbe/learningRate", "1e-3"),
		 MakeOverride("Add-Ons", "TestReturnProbe/capture", "true")}
	);

	EXPECT_EQ(stage.learnerConfig.PPO().addOns[0].settings, written);
}

TEST(HyperparameterOverrides, ACustomOptimizersListedSettingsAreOverridableForEachGroupThatTrainsWithIt) {
	using ForgeTests::PlainAdam;
	const char* const GROUP = "Custom Optimizers";
	const HyperparameterOverrideSpec* epsilon = FindHyperparameterOverride(GROUP, "Critic/TestPlainAdam/epsilon");
	ASSERT_NE(epsilon, nullptr);
	EXPECT_EQ(epsilon->valueKind, OverrideValueKind::Float);
	EXPECT_EQ(DescribeOverrideValueError(*epsilon, "-1"), "must be at least 0, got \"-1\"");
	EXPECT_EQ(FindHyperparameterOverride(GROUP, "Critic/TestPlainAdam/capture"), nullptr);

	OverrideTestStage stage;
	RocketForge::TrainableGroupConfigs& training = stage.learnerConfig.training;
	training.policy.customOptimizer = RocketForge::CustomOptimizerConfig{PlainAdam::NAME, {{"epsilon", 0.5}}};
	training.critic.customOptimizer = RocketForge::CustomOptimizerConfig{PlainAdam::NAME};
	const std::vector<StageCustomSetting> settings = CustomSettingsOf(stage.learnerConfig);
	ASSERT_EQ(settings.size(), 2u);
	EXPECT_EQ(settings[0].spec, FindHyperparameterOverride(GROUP, "Policy/TestPlainAdam/epsilon"));
	EXPECT_EQ(settings[0].value, "0.5");
	EXPECT_EQ(settings[1].spec, epsilon);

	stage.SetParameterOverrides(
		{MakeOverride(GROUP, "Policy/TestPlainAdam/epsilon", "0.5"), MakeOverride(GROUP, "Critic/TestPlainAdam/epsilon", "0.25")}
	);
	EXPECT_EQ(training.policy.customOptimizer->settings, (nlohmann::json{{"epsilon", 0.5}}));
	EXPECT_EQ(training.critic.customOptimizer->settings, (nlohmann::json{{"epsilon", 0.25}}));

	OverrideTestStage other;
	other.learnerConfig.training.critic.customOptimizer = RocketForge::CustomOptimizerConfig{PlainAdam::NAME};
	EXPECT_THROW(other.SetParameterOverrides({MakeOverride(GROUP, "Policy/TestPlainAdam/epsilon", "0.5")}), OverrideTargetError);
}

TEST(TrainingStage, ItsOwnStepMetricsAddToTheBuiltInOnes) {
	OverrideTestStage stage;
	RLGC::GameState state;
	state.goalScored = true;
	state.ball.vel = {3000.f, 0.f, 4000.f};

	Report builtIn;
	stage.MakeStepCallback()(nullptr, {state}, builtIn);
	builtIn.Finish();
	EXPECT_EQ(builtIn["Gameplay/Goal Speed"], 5000);

	stage.stepCallbackFunc = [](Learner*, const std::vector<RLGC::GameState>& states, Report& report) {
		report.AddAvg("My Bot/Arenas", static_cast<float>(states.size()));
	};
	Report both;
	stage.MakeStepCallback()(nullptr, {state}, both);
	both.Finish();
	EXPECT_EQ(both["Gameplay/Goal Speed"], 5000);
	EXPECT_EQ(both["My Bot/Arenas"], 1);
}

TEST(HyperparameterOverrides, SpecificSettingsWinOverGeneralOnesInAnyOrder) {
	const std::vector<RocketForgeTraining::StageParameterOverride> overrides = {
		MakeOverride("Training", "Learning Rate", "2e-4"),
		MakeOverride("Training", "Critic LR", "4e-4"),
		MakeOverride("Training", "Timesteps / Iteration", "80000"),
		MakeOverride("Training", "Batch Size", "20000"),
		MakeOverride("Training", "Entropy Scale", "0.03"),
		MakeOverride("Training", "2v2 Entropy Scale", "0.01"),
		MakeOverride("Schedules", "PPO/Policy LR Amplitude", "1e-5"),
	};
	const std::vector<RocketForgeTraining::StageParameterOverride> reversed(overrides.rbegin(), overrides.rend());

	for (const auto& order : {overrides, reversed}) {
		SCOPED_TRACE(order.front().name);
		OverrideTestStage stage;
		stage.learnerConfig.policyUpdate.entropyScale1v1 = 0.5f;
		stage.SetParameterOverrides(order);

		const RocketForge::LearnerConfig& config = stage.learnerConfig;
		EXPECT_EQ(config.training.policy.learningRate.target, 2e-4f);
		EXPECT_EQ(config.training.policy.learningRate.amplitude, 1e-5f);
		EXPECT_EQ(config.training.critic.learningRate.target, 4e-4f);
		EXPECT_EQ(config.rollout.timestepsPerIteration, 80'000);
		EXPECT_EQ(config.rollout.batchSize, 20'000);
		EXPECT_EQ(config.policyUpdate.entropyScale.target, 0.03f);
		EXPECT_FALSE(config.policyUpdate.entropyScale1v1.has_value()) << "the stage's own value would hide the override";
		EXPECT_EQ(config.policyUpdate.entropyScale2v2, 0.01f);
	}
}
