#include <gtest/gtest.h>

#include <RocketForgeLearner/Advantages/GAE.h>
#include <RocketForgeLearner/Advantages/AdvantageStage.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

#include <cmath>
#include <vector>

TEST(GAE, NormalTerminalDoesNotRequireNextValuePrediction) {
	torch::Tensor rewards = torch::tensor(std::vector<float>{ 3.f });
	torch::Tensor terminals = torch::tensor(std::vector<int8_t>{ (int8_t)RLGC::TerminalType::NORMAL });
	torch::Tensor valPreds = torch::tensor(std::vector<float>{ 5.f });

	torch::Tensor advantages;
	torch::Tensor targetValues;
	torch::Tensor returns;
	float rewClipPortion = 0.f;

	RocketForge::GAE::
		Compute(rewards, terminals, valPreds, torch::Tensor(), advantages, targetValues, returns, rewClipPortion, 1.f, 1.f, 0.f, 0.f);

	ASSERT_TRUE(std::abs(advantages[0].item<float>() + 2.f) < 0.0001f);
	ASSERT_TRUE(std::abs(targetValues[0].item<float>() - 3.f) < 0.0001f);
	ASSERT_TRUE(std::abs(returns[0].item<float>() - 3.f) < 0.0001f);
}

TEST(GAE, IndependentValueLambdaChangesOnlyCriticTargetsAndBootstrapsTimeouts) {
	const auto rewards = torch::tensor({2.f, 6.f, -4.f});
	const auto terminals = torch::tensor(std::vector<int8_t>{
		(int8_t)RLGC::TerminalType::NOT_TERMINAL,
		(int8_t)RLGC::TerminalType::TRUNCATED,
		(int8_t)RLGC::TerminalType::NORMAL
	});
	const auto values = torch::zeros({3});
	const auto bootstrap = torch::tensor({8.f});

	torch::Tensor policyAdv, coupled, returns, sameAdv, independent, sameReturns;
	float clip, sameClip;

	RocketForge::GAE::Compute(rewards, terminals, values, bootstrap, policyAdv, coupled, returns, clip, 0.5f, 0.f, 2.f, 2.f);
	RocketForge::GAE::Compute(rewards, terminals, values, bootstrap, sameAdv, independent, sameReturns, sameClip, 0.5f, 0.f, 2.f, 2.f, 1.f);

	ASSERT_TRUE(torch::equal(policyAdv, sameAdv));
	ASSERT_TRUE(torch::equal(returns, sameReturns));
	ASSERT_EQ(clip, sameClip);
	ASSERT_TRUE(torch::equal(coupled, torch::tensor({1.f, 6.f, -2.f})));
	ASSERT_TRUE(torch::equal(independent, torch::tensor({4.f, 6.f, -2.f})));
}

TEST(GAE, PropagatesWithinEpisodesAndStopsAtNormalTerminals) {
	torch::Tensor rewards = torch::tensor(std::vector<float>{ 1.f, 2.f, 3.f, 4.f });
	torch::Tensor terminals = torch::tensor(std::vector<int8_t>{
		(int8_t)RLGC::TerminalType::NOT_TERMINAL,
		(int8_t)RLGC::TerminalType::NORMAL,
		(int8_t)RLGC::TerminalType::NOT_TERMINAL,
		(int8_t)RLGC::TerminalType::NORMAL
	});
	torch::Tensor valPreds = torch::zeros({ 4 });

	torch::Tensor advantages;
	torch::Tensor targetValues;
	torch::Tensor returns;
	float rewClipPortion = 0.f;

	RocketForge::GAE::
		Compute(rewards, terminals, valPreds, torch::Tensor(), advantages, targetValues, returns, rewClipPortion, 1.f, 1.f, 1.f, 0.f);

	ASSERT_TRUE(std::abs(advantages[0].item<float>() - 3.f) < 0.0001f);
	ASSERT_TRUE(std::abs(advantages[1].item<float>() - 2.f) < 0.0001f);
	ASSERT_TRUE(std::abs(advantages[2].item<float>() - 7.f) < 0.0001f);
	ASSERT_TRUE(std::abs(advantages[3].item<float>() - 4.f) < 0.0001f);
	ASSERT_TRUE(std::abs(returns[0].item<float>() - 3.f) < 0.0001f);
	ASSERT_TRUE(std::abs(returns[2].item<float>() - 7.f) < 0.0001f);
}

TEST(GAE, PropagatesTruncationBootstrapWithinEpisodeOnly) {
	torch::Tensor rewards = torch::zeros({ 4 });
	torch::Tensor terminals = torch::tensor(std::vector<int8_t>{
		(int8_t)RLGC::TerminalType::NOT_TERMINAL,
		(int8_t)RLGC::TerminalType::TRUNCATED,
		(int8_t)RLGC::TerminalType::NOT_TERMINAL,
		(int8_t)RLGC::TerminalType::TRUNCATED
	});
	torch::Tensor valPreds = torch::zeros({ 4 });
	torch::Tensor truncValPreds = torch::tensor(std::vector<float>{ 10.f, 20.f });

	torch::Tensor advantages;
	torch::Tensor targetValues;
	torch::Tensor returns;
	float rewClipPortion = 0.f;

	RocketForge::GAE::
		Compute(rewards, terminals, valPreds, truncValPreds, advantages, targetValues, returns, rewClipPortion, 1.f, 1.f, 1.f, 0.f);

	ASSERT_TRUE(std::abs(advantages[0].item<float>() - 10.f) < 0.0001f);
	ASSERT_TRUE(std::abs(advantages[1].item<float>() - 10.f) < 0.0001f);
	ASSERT_TRUE(std::abs(advantages[2].item<float>() - 20.f) < 0.0001f);
	ASSERT_TRUE(std::abs(advantages[3].item<float>() - 20.f) < 0.0001f);
	ASSERT_TRUE(std::abs(returns[0].item<float>()) < 0.0001f);
	ASSERT_TRUE(std::abs(returns[2].item<float>()) < 0.0001f);
}

TEST(GAE, UnstandardizedRewardsReportNoClipPortion) {
	torch::Tensor rewards = torch::tensor(std::vector<float>{ 3.f });
	torch::Tensor terminals = torch::tensor(std::vector<int8_t>{ (int8_t)RLGC::TerminalType::NORMAL });
	torch::Tensor valPreds = torch::zeros({ 1 });

	torch::Tensor advantages;
	torch::Tensor targetValues;
	torch::Tensor returns;
	float rewClipPortion = 0.f;

	RocketForge::GAE::
		Compute(rewards, terminals, valPreds, torch::Tensor(), advantages, targetValues, returns, rewClipPortion, 1.f, 1.f, 0.f, 1.f);

	ASSERT_TRUE(std::abs(rewClipPortion) < 0.0001f);
}

TEST(GAE, AllowsExplicitBootstrapValueForIncompleteFinalStep) {
	torch::Tensor rewards = torch::tensor(std::vector<float>{ 1.f });
	torch::Tensor terminals = torch::tensor(std::vector<int8_t>{ (int8_t)RLGC::TerminalType::NOT_TERMINAL });
	torch::Tensor valPreds = torch::tensor(std::vector<float>{ 2.f, 5.f });

	torch::Tensor advantages;
	torch::Tensor targetValues;
	torch::Tensor returns;
	float rewClipPortion = 0.f;

	RocketForge::GAE::
		Compute(rewards, terminals, valPreds, torch::Tensor(), advantages, targetValues, returns, rewClipPortion, 1.f, 1.f, 1.f, 0.f);

	ASSERT_TRUE(std::abs(advantages[0].item<float>() - 4.f) < 0.0001f);
	ASSERT_TRUE(std::abs(targetValues[0].item<float>() - 6.f) < 0.0001f);
}

TEST(AdvantageStage, CutBootstrapsBothLambdasAndFitsOnlyRawReturnsForTheFollowingRollout) {
	RocketForge::LearnerConfig config;
	config.advantages.gamma = .5f;
	config.advantages.lambda = 0;
	config.advantages.rewardClipRange = 0;
	config.advantages.criticTargetLambda = 1;
	const bool valueTrunk = false;
	RocketForge::AdvantageStage stage(config, {1, RocketForge::CriticNeeds::Units::Scaled, valueTrunk});
	RocketForge::RolloutTensors rows;
	rows.terminals = torch::tensor(std::vector<int8_t>{
		(int8_t)RLGC::TerminalType::NOT_TERMINAL,
		(int8_t)RLGC::TerminalType::TRUNCATED,
		(int8_t)RLGC::TerminalType::NORMAL
	});
	RocketForge::RewardStreams streams{torch::tensor({2.f, 6.f, -4.f}), {}, {}};
	RocketForge::RolloutValues values{torch::zeros({3}), torch::tensor({8.f})};
	RocketForge::Report report;
	const bool scaledRewards = false;

	const RocketForge::ReturnScale rewardUnits{1, false};
	const auto unscaled = stage.Estimate(rows, values, streams, rewardUnits, scaledRewards, report);
	EXPECT_TRUE(torch::equal(unscaled.advantages, torch::tensor({2.f, 10.f, -4.f})));
	EXPECT_TRUE(torch::equal(unscaled.targetValues, torch::tensor({7.f, 10.f, -4.f})));
	EXPECT_TRUE(torch::equal(unscaled.returns, torch::tensor({5.f, 6.f, -4.f})));

	// A new model's first rollout is scaled by the spread of its own returns: 5, 6 and -4.
	const auto first = stage.Estimate(rows, values, streams, scaledRewards, report);
	const float ownScale = std::sqrt(91.f / 3.f);
	EXPECT_TRUE(torch::equal(first.returns, unscaled.returns));
	EXPECT_FLOAT_EQ(first.returnScale, ownScale);
	EXPECT_FLOAT_EQ(first.advantages[0].item<float>(), 2.f / ownScale);
	EXPECT_FALSE(first.returnScaleReady);

	torch::manual_seed(17);
	stage.ObserveReturns(first, report);
	ASSERT_TRUE(stage.Scale().ready);
	EXPECT_FLOAT_EQ(report["Critic/Returns STD"], ownScale);

	const auto next = stage.Estimate(rows, values, streams, scaledRewards, report);
	EXPECT_TRUE(torch::equal(next.returns, first.returns));
	EXPECT_FLOAT_EQ(next.advantages[0].item<float>(), 2.f / stage.Scale().stddev);

	nlohmann::json saved;
	stage.SaveStats(saved);
	RocketForge::AdvantageStage restored(config, {1, RocketForge::CriticNeeds::Units::Scaled, valueTrunk});
	restored.LoadStats(saved);
	EXPECT_FLOAT_EQ(restored.Scale().stddev, stage.Scale().stddev);
	EXPECT_TRUE(restored.Scale().ready);
}

TEST(AdvantageStage, RewardsAreClippedOnlyWhenReturnsAreStandardized) {
	for (const bool standardize : {true, false}) {
		SCOPED_TRACE(standardize);
		RocketForge::LearnerConfig config;
		config.advantages.standardizeReturns = standardize;
		config.advantages.rewardClipRange = 10;
		const bool valueTrunk = false;
		const RocketForge::AdvantageStage stage(config, {1, RocketForge::CriticNeeds::Units::Scaled, valueTrunk});

		RocketForge::RolloutTensors rows;
		rows.terminals = torch::tensor(std::vector<int8_t>{(int8_t)RLGC::TerminalType::NORMAL});
		const RocketForge::RewardStreams streams{torch::tensor({150.f}), {}, {}};
		const RocketForge::RolloutValues values{torch::zeros({1}), {}};
		RocketForge::Report report;
		const bool scaledRewards = true;

		const RocketForge::RolloutAdvantages result = stage.Estimate(rows, values, streams, scaledRewards, report);
		const float expected = standardize ? 10.f : 150.f;
		EXPECT_FLOAT_EQ(result.targetValues[0].item<float>(), expected);
		EXPECT_FLOAT_EQ(result.scaledRewards[0].item<float>(), expected);
	}
}
