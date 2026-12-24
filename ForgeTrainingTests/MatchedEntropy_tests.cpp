#include <ModelBenchmark/MatchedEntropy.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>

#include <gtest/gtest.h>

#include <cmath>

using namespace RocketForgeTraining::ModelBenchmarkInternal;

namespace {
	constexpr float NO_PROBABILITY_FLOOR = 0.0f;

	// Close enough that a solved temperature plays like the exact one.
	constexpr float ENTROPY_TOLERANCE = 1e-3f;

	torch::Tensor Masks(std::initializer_list<std::initializer_list<int>> rows) {
		std::vector<uint8_t> values;
		int64_t width = 0;

		for (const auto& row : rows) {
			width = (int64_t)row.size();
			for (int value : row)
				values.push_back((uint8_t)value);
		}

		return torch::from_blob(values.data(), {(int64_t)rows.size(), width}, torch::kUInt8).clone();
	}
}

TEST(MatchedEntropy, SharesRunFromZeroForCertainToOneForUniformOverValidActions) {
	const torch::Tensor masks = Masks({{1, 1, 1, 1}, {1, 1, 0, 0}});

	const torch::Tensor uniform = torch::tensor({0.25f, 0.25f, 0.25f, 0.25f, 0.5f, 0.5f, 0.0f, 0.0f}).view({2, 4});
	EXPECT_NEAR(MeanEntropyShare(uniform, masks), 1.0f, ENTROPY_TOLERANCE);

	const torch::Tensor certain = torch::tensor({1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}).view({2, 4});
	EXPECT_NEAR(MeanEntropyShare(certain, masks), 0.0f, ENTROPY_TOLERANCE);
}

TEST(MatchedEntropy, LeavesOutRowsWithOneValidAction) {
	const torch::Tensor masks = Masks({{1, 1}, {1, 0}});
	const torch::Tensor probs = torch::tensor({0.5f, 0.5f, 1.0f, 0.0f}).view({2, 2});
	EXPECT_NEAR(MeanEntropyShare(probs, masks), 1.0f, ENTROPY_TOLERANCE);

	const torch::Tensor noChoice = Masks({{1, 0}});
	EXPECT_EQ(MeanEntropyShare(torch::tensor({1.0f, 0.0f}).view({1, 2}), noChoice), 0.0f);
}

TEST(MatchedEntropy, SolvedTemperatureGivesTheTargetEntropy) {
	torch::manual_seed(1);
	const int rows = 64;
	const int actions = 90;

	// Spread like a trained policy's logits, with about a third of the actions masked in each row.
	const float logitScale = 3.0f;
	const float maskedShare = 0.3f;
	const torch::Tensor logits = torch::randn({rows, actions}) * logitScale;
	const torch::Tensor masks = (torch::rand({rows, actions}) > maskedShare).to(torch::kUInt8);

	auto entropyAt = [&](float temperature) {
		return MeanEntropyShare(RocketForge::PolicyProbsFromLogits(logits, masks, temperature, NO_PROBABILITY_FLOOR), masks);
	};

	for (const float target : {0.2f, 0.5f, 0.8f}) {
		SCOPED_TRACE(target);
		const float temperature = SolveMatchedTemperature(entropyAt, target);
		EXPECT_NEAR(entropyAt(temperature), target, ENTROPY_TOLERANCE);
	}

	// A sharper policy needs a higher temperature to reach the same entropy.
	const float sharpening = 2.0f;
	const torch::Tensor sharperLogits = logits * sharpening;
	auto sharperEntropyAt = [&](float temperature) {
		return MeanEntropyShare(RocketForge::PolicyProbsFromLogits(sharperLogits, masks, temperature, NO_PROBABILITY_FLOOR), masks);
	};

	const float target = 0.5f;
	EXPECT_GT(SolveMatchedTemperature(sharperEntropyAt, target), SolveMatchedTemperature(entropyAt, target));
}

TEST(MatchedEntropy, TargetsOutOfReachGiveTheNearerEndOfTheRange) {
	auto alwaysHalf = [](float) { return 0.5f; };
	EXPECT_LT(SolveMatchedTemperature(alwaysHalf, 0.1f), 0.1f);
	EXPECT_GT(SolveMatchedTemperature(alwaysHalf, 0.9f), 5.0f);
}
