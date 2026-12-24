#include <gtest/gtest.h>

#include <RocketForgeLearner/LearnerIteration.h>
#include <RocketForgeLearner/Training/PerModeEntropy.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {
	constexpr int ONE_V_ONE = 2;
	constexpr int ONE_V_TWO = 3;
	constexpr int TWO_V_TWO = 4;
	constexpr int THREE_V_THREE = 6;

	std::vector<int64_t> Rows(const torch::Tensor& rows) {
		return RocketForge::TENSOR_TO_VEC<int64_t>(rows.to(torch::kInt64));
	}

	/**
	 * A rollout of random distributions over six actions, some masked, whose odd rows don't train.
	 * Its recorded entropies are PolicyEntropy of probs, as collection records them.
	 */
	struct EntropyRollout {
		torch::Tensor probs, masks, actions;
		RocketForge::RolloutTensors tensors;
	};

	EntropyRollout MakeEntropyRollout(const std::vector<int64_t>& trainingRowCounts) {
		const int64_t trainingRows = static_cast<int64_t>(trainingRowCounts.size());
		const int64_t physicalRows = 2 * trainingRows;
		const int64_t numActions = 6;
		torch::manual_seed(29);

		EntropyRollout rollout;
		const double maskedShare = 0.3;
		rollout.masks = (torch::rand({physicalRows, numActions}) > maskedShare).to(torch::kUInt8);
		rollout.masks.select(1, 0).fill_(1);
		rollout.probs = torch::softmax(torch::randn({physicalRows, numActions}) * 2, -1) * rollout.masks;
		rollout.probs /= rollout.probs.sum(-1, true);
		rollout.actions = torch::zeros({physicalRows}, torch::kInt64);

		const int64_t step = 2;
		RocketForge::RolloutTensors& tensors = rollout.tensors;
		tensors.entropies = RocketForge::PolicyEntropy(rollout.probs);
		tensors.actionMasks = rollout.masks;
		tensors.validIndices = torch::arange(0, physicalRows, step, torch::kInt64);
		tensors.playerCounts = torch::tensor(trainingRowCounts).to(torch::kInt8);
		return rollout;
	}
}

TEST(PerModeEntropy, GateScaleIsTheShareOfEachRowsMaximum) {
	// Two of four actions are valid in each row, and the policy splits evenly between them.
	const torch::Tensor probs = torch::tensor({{0.5f, 0.5f, 0.f, 0.f}, {0.f, 0.5f, 0.f, 0.5f}});
	const torch::Tensor masks = torch::tensor({{1, 1, 0, 0}, {0, 1, 0, 1}}, torch::kUInt8);
	const torch::Tensor entropy = RocketForge::PolicyEntropy(probs);
	const double tolerance = 1e-5;

	const bool maskEntropy = true;
	const RocketForge::RowEntropy masked = RocketForge::RowEntropies(entropy, masks, maskEntropy);
	const RocketForge::RowEntropy unmasked = RocketForge::RowEntropies(entropy, masks, !maskEntropy);

	// An even split over the valid actions is the most entropy each row allows.
	EXPECT_NEAR(masked.gate.mean().item<double>(), 1.0, tolerance);
	EXPECT_NEAR(unmasked.gate.mean().item<double>(), 1.0, tolerance);
	EXPECT_NEAR(masked.training.mean().item<double>(), 1.0, tolerance);

	// Unmasked training divides by the log of all four actions instead.
	EXPECT_NEAR(unmasked.training.mean().item<double>(), std::log(2.0) / std::log(4.0), tolerance);
}

TEST(PerModeEntropy, TeamCoefficientsAreUndefinedWithoutTeamScales) {
	const torch::Tensor counts = torch::tensor({ONE_V_ONE, TWO_V_TWO, THREE_V_THREE}, torch::kInt8);
	RocketForge::PolicyUpdateConfig config;
	config.entropyScale = 0.02f;

	EXPECT_FALSE(RocketForge::TeamEntropyCoefficients(counts, config).defined());
}

TEST(PerModeEntropy, TeamCoefficientsFollowEachRowsTeamSize) {
	const torch::Tensor counts = torch::tensor({ONE_V_ONE, TWO_V_TWO, THREE_V_THREE, ONE_V_TWO, THREE_V_THREE}, torch::kInt8);
	RocketForge::PolicyUpdateConfig config;
	config.entropyScale = 0.02f;
	config.entropyScale2v2 = 0.016f;
	config.entropyScale3v3 = 0.008f;

	const torch::Tensor coefficients = RocketForge::TeamEntropyCoefficients(counts, config);

	// 1v1 has no coefficient of its own here, so it uses Entropy Scale; 1v2 uses its larger team's 2v2 coefficient.
	EXPECT_EQ(RocketForge::TENSOR_TO_VEC<float>(coefficients), (std::vector<float>{0.02f, 0.016f, 0.008f, 0.016f, 0.008f}));
}

TEST(PerModeEntropy, UnevenMatchupsUseTheLargerTeamsMode) {
	const int twoVThree = 5;

	EXPECT_EQ(RocketForge::EntropyModePlayers(ONE_V_ONE), ONE_V_ONE);
	EXPECT_EQ(RocketForge::EntropyModePlayers(ONE_V_TWO), TWO_V_TWO);
	EXPECT_EQ(RocketForge::EntropyModePlayers(twoVThree), THREE_V_THREE);

	const torch::Tensor counts = torch::tensor({ONE_V_TWO, twoVThree, TWO_V_TWO}, torch::kInt8);
	EXPECT_EQ(Rows(RocketForge::EntropyModePlayerCounts(counts)), (std::vector<int64_t>{TWO_V_TWO, THREE_V_THREE, TWO_V_TWO}));
}

TEST(PerModeEntropy, ReportMatchesEvaluatingEachModesTrainingRows) {
	const std::vector<int64_t> counts = {ONE_V_ONE, THREE_V_THREE, ONE_V_ONE, ONE_V_TWO, THREE_V_THREE, ONE_V_ONE, ONE_V_TWO};
	const EntropyRollout rollout = MakeEntropyRollout(counts);
	const torch::Tensor& rows = rollout.tensors.validIndices;
	const torch::Tensor playerCounts = rollout.tensors.playerCounts.to(torch::kInt64);
	const double tolerance = 1e-6;

	for (const bool maskEntropy : {true, false}) {
		SCOPED_TRACE(maskEntropy ? "masked" : "unmasked");
		RocketForge::Report report;
		RocketForge::ReportPerModeEntropy(rollout.tensors, maskEntropy, report);

		// The policy update's own measure, over each mode's training rows.
		const bool shareOfMax = true;
		const torch::Tensor probs = rollout.probs.index_select(0, rows), masks = rollout.masks.index_select(0, rows);
		const torch::Tensor actions = rollout.actions.index_select(0, rows);
		const torch::Tensor training = RocketForge::EvaluatePolicyActions(probs, actions, masks, maskEntropy).entropy;
		const torch::Tensor gate = RocketForge::EvaluatePolicyActions(probs, actions, masks, shareOfMax).entropy;

		for (const int players : {ONE_V_ONE, ONE_V_TWO, THREE_V_THREE}) {
			const std::string mode = RocketForge::TeamSizeLabel(players);
			SCOPED_TRACE(mode);
			const torch::Tensor inMode = playerCounts == players;
			ASSERT_TRUE(report.Has("Policy/Entropy " + mode));
			EXPECT_NEAR(report["Policy/Entropy " + mode], training.masked_select(inMode).mean().item<double>(), tolerance);
			EXPECT_NEAR(report["Policy/Gate Entropy " + mode], gate.masked_select(inMode).mean().item<double>(), tolerance);
		}
	}
}

TEST(PerModeEntropy, SingleModeRolloutsReportNothing) {
	const std::vector<int64_t> counts = {TWO_V_TWO, TWO_V_TWO, TWO_V_TWO};
	const EntropyRollout rollout = MakeEntropyRollout(counts);
	const bool maskEntropy = true;
	RocketForge::Report report;

	RocketForge::ReportPerModeEntropy(rollout.tensors, maskEntropy, report);

	EXPECT_FALSE(report.Has("Policy/Entropy " + RocketForge::TeamSizeLabel(TWO_V_TWO)));
}
