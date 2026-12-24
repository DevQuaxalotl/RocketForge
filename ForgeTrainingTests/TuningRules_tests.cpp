#include <gtest/gtest.h>

#include "MachineTuning/TuningRules.h"

#include <optional>
#include <vector>

using namespace RocketForge::MachineTuning;

TEST(TuningRules, CandidateWins) {
	const struct {
		const char* label;
		std::vector<double> current, candidate;
		std::optional<bool> expected;
	} cases[] = {
		{"no rounds", {}, {}, std::nullopt},
		{"too few rounds", {100, 100}, {110, 110}, std::nullopt},
		{"three clear wins", {100, 100, 100}, {104, 104, 104}, true},
		{"faster but under 3%", {100, 100, 100}, {102, 102, 102}, false},
		{"one lost round needs two more", {100, 100, 100}, {110, 110, 99}, std::nullopt},
		{"still one to go", {100, 100, 100, 100}, {110, 110, 99, 110}, std::nullopt},
		{"four of five", {100, 100, 100, 100, 100}, {110, 110, 99, 110, 110}, true},
		{"four of five but under 3%", {100, 100, 100, 100, 100}, {110, 102, 99, 102, 102}, false},
		{"two lost rounds can't reach four of five", {100, 100}, {99, 99}, false},
		{"rounds are compared pairwise", {100, 130, 100}, {110, 120, 110}, std::nullopt},
	};

	for (const auto& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		EXPECT_EQ(CandidateWins(testCase.current, testCase.candidate), testCase.expected);
	}
}

TEST(TuningRules, FinalCheckNeedsThreeWinsAndThreePercent) {
	const std::vector<double> original = {100, 100, 100, 100};

	EXPECT_TRUE(FinalCheckPasses(original, std::vector<double>{104, 104, 104, 99}));
	EXPECT_FALSE(FinalCheckPasses(original, std::vector<double>{110, 110, 99, 99}));
	EXPECT_FALSE(FinalCheckPasses(original, std::vector<double>{102, 102, 102, 102}));
}

TEST(TuningRules, ChooseArenas) {
	// 384 is the smallest within 2% of the fastest.
	EXPECT_EQ(ChooseArenas({{256, {160}}, {384, {200}}, {512, {203}}}, 256), 384);

	// 256 is the current count and within 3%.
	EXPECT_EQ(ChooseArenas({{256, {198}}, {384, {200}}, {512, {203}}}, 256), 256);

	// The medians are 200 and 203.
	EXPECT_EQ(ChooseArenas({{384, {150, 200, 201}}, {512, {203, 204, 100}}}, 512), 512);
}

TEST(TuningRules, Candidates) {
	EXPECT_EQ(ArenaCandidates(300, 8, 512), (std::vector<int>{128, 192, 256, 300, 384, 512}));
	EXPECT_EQ(ArenaCandidates(1024, 200, 384), (std::vector<int>{256, 384, 1024}));

	EXPECT_EQ(MicroBatchCandidates(200'001), (std::vector<int64_t>{200'001, 100'001, 50'001, 25'001}));
	EXPECT_EQ(MicroBatchCandidates(2), (std::vector<int64_t>{2, 1}));

	EXPECT_EQ(ThreadCandidates({.automaticThreads = 24, .physicalCores = 16}, 0), (std::vector<int>{22, 16}));
	EXPECT_EQ(ThreadCandidates({.automaticThreads = 24, .physicalCores = 16}, 24), (std::vector<int>{22, 16}));
	EXPECT_EQ(ThreadCandidates({.automaticThreads = 24, .physicalCores = 16}, 8), (std::vector<int>{0, 22, 16}));
	EXPECT_TRUE(ThreadCandidates({.automaticThreads = 1, .physicalCores = 1}, 0).empty());

	EXPECT_EQ(IdleSpinCandidates(0), (std::vector<int>{50, 200}));
	EXPECT_EQ(IdleSpinCandidates(75), (std::vector<int>{0, 50, 200}));
}

TEST(TuningRules, ScalesWithTheStepsPerArena) {
	EXPECT_EQ(WarmupIterations(585), 5);
	EXPECT_EQ(WarmupIterations(32), 10);

	// Without a reading, the minimum is all there is to go on.
	EXPECT_EQ(WarmupIterations(0), 5);
}

TEST(TuningRules, EachArenaKeepsThreeGaeLookaheadsOfSteps) {
	struct Case {
		const char* label;
		double stepsPerArena;
		double gaeLookaheadSteps;
		int highest;
	};

	constexpr int ARENAS = 256;
	const Case cases[] = {
		{"no lookahead leaves 32 steps", 64, 0, 512},
		{"long rollouts", 585, 0, 4680},
		{"a short lookahead still leaves 32 steps", 64, 5, 512},
		{"gamma 0.995 and lambda 0.95", 303, RocketForge::GaeLookaheadSteps(0.995, 0.95), 1415},
		{"a lookahead that never ends", 303, RocketForge::GaeLookaheadSteps(1, 1), 0},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		EXPECT_EQ(RocketForge::HighestArenas(ARENAS, testCase.stepsPerArena, testCase.gaeLookaheadSteps), testCase.highest);
	}

	ASSERT_NEAR(RocketForge::GaeLookaheadSteps(0.995, 0.95), 18.26, 0.01);
}

TEST(TuningRules, AverageCarsFollowTheArenasEachTeamSizeGets) {
	// Equal weights give 1v1 six arenas for every three of 2v2 and two of 3v3.
	const float equalWeight = 1.f;
	EXPECT_NEAR(
		RocketForge::AverageCarsPerArena({{1, equalWeight}, {2, equalWeight}, {3, equalWeight}}),
		(6 * 2 + 3 * 4 + 2 * 6) / 11.0,
		1e-6
	);
	EXPECT_DOUBLE_EQ(RocketForge::AverageCarsPerArena({{3, equalWeight}}), 6);
}
