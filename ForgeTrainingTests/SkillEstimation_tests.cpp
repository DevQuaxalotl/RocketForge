#include <gtest/gtest.h>

#include <RocketForgeLearner/Ratings/SkillEstimation.h>
#include <RocketForgeLearner/Ratings/DropshotSkillFloors.h>
#include <RLGymCPP/Gamestates/DropshotTileLayout.h>
#include <RocketForgeLearner/Ratings/SkillFixedSeries.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <vector>

TEST(SkillEstimation, EstimateRatingGapIsZeroForEvenRecord)
{
	RocketForge::SkillTrackerConfig config = {};
	RocketForge::SkillEstimate gap = RocketForge::EstimateRatingGap(32, 32, config);
	ASSERT_NEAR(gap.mu, 0.0f, 5.0f);
	ASSERT_LT(gap.sigma, config.initialSigma);
}

TEST(SkillEstimation, EstimateRatingGapIsAntisymmetric)
{
	RocketForge::SkillTrackerConfig config = {};
	ASSERT_NEAR(RocketForge::EstimateRatingGap(40, 24, config).mu, -RocketForge::EstimateRatingGap(24, 40, config).mu, 1.0f);
	ASSERT_GT(RocketForge::EstimateRatingGap(40, 24, config).mu, 0.0f);
}

TEST(SkillEstimation, EstimateRatingGapNarrowsWithMoreGames)
{
	RocketForge::SkillTrackerConfig config = {};
	ASSERT_LT(RocketForge::EstimateRatingGap(64, 64, config).sigma, RocketForge::EstimateRatingGap(16, 16, config).sigma);
}

TEST(SkillEstimation, EstimateRatingGapStaysFiniteForSweep)
{
	RocketForge::SkillTrackerConfig config = {};
	RocketForge::SkillEstimate gap = RocketForge::EstimateRatingGap(64, 0, config);
	ASSERT_TRUE(std::isfinite(gap.mu));
	ASSERT_GT(gap.mu, 0.0f);
}

TEST(SkillEstimation, EstimateRatingGapReturnsPriorWithNoGames)
{
	RocketForge::SkillTrackerConfig config = {};
	RocketForge::SkillEstimate gap = RocketForge::EstimateRatingGap(0, 0, config);
	ASSERT_EQ(gap.mu, 0.0f);
	ASSERT_EQ(gap.sigma, config.initialSigma);
}

TEST(SkillEstimation, IsWinProbabilityLopsidedIsOneSided)
{
	ASSERT_TRUE(RocketForge::IsWinProbabilityLopsided(0.95f, 0.90f));
	ASSERT_TRUE(RocketForge::IsWinProbabilityLopsided(0.05f, 0.90f));
	ASSERT_FALSE(RocketForge::IsWinProbabilityLopsided(0.70f, 0.90f));
}

TEST(SkillEstimation, CombineCalibrationSamplesIgnoresLopsidedSamples)
{
	RocketForge::SkillTrackerConfig config = {};
	const float evenGapSigma = RocketForge::EstimateRatingGap(32, 32, config).sigma;
	const std::vector<RocketForge::CalibrationSample> samples = {
		{1000.0f, RocketForge::SkillEstimate{20.0f, evenGapSigma}},
		{1500.0f, RocketForge::EstimateRatingGap(64, 0, config)},
	};

	const std::optional<float> rating = RocketForge::CombineCalibrationSamples(samples, config);

	ASSERT_TRUE(rating.has_value());
	ASSERT_NEAR(*rating, 1020.0f, 1e-3f);
}

TEST(SkillEstimation, CombineCalibrationSamplesIsEmptyWhenAllLopsided)
{
	RocketForge::SkillTrackerConfig config = {};
	const std::vector<RocketForge::CalibrationSample> samples = {
		{1000.0f, RocketForge::EstimateRatingGap(64, 0, config)},
		{1200.0f, RocketForge::EstimateRatingGap(0, 64, config)},
	};

	ASSERT_FALSE(RocketForge::CombineCalibrationSamples(samples, config).has_value());
}

TEST(SkillEstimation, EstimateFixedOpponentMMRIsAboveOpponentForWinningRecord)
{
	RocketForge::SkillTrackerConfig config = {};
	const RocketForge::FixedSeriesRecord currentPolicyRecord = {40, 24, 0};

	const std::optional<RocketForge::SkillEstimate> mmr = RocketForge::EstimateFixedOpponentMMR(1000.0f, currentPolicyRecord, config);

	ASSERT_TRUE(mmr.has_value());
	ASSERT_GT(mmr->mu, 1000.0f);
	ASSERT_FALSE(RocketForge::EstimateFixedOpponentMMR(1000.0f, RocketForge::FixedSeriesRecord{0, 0, 8}, config).has_value());
}

TEST(SkillEstimation, CalibrationRatesWinningReferenceAboveBenchmark)
{
	RocketForge::SkillTrackerConfig config = {};
	const RocketForge::FixedSeriesRecord referenceRecord = {40, 24, 0};

	const std::optional<RocketForge::CalibrationSample> sample = RocketForge::MakeCalibrationSample(1000.0f, referenceRecord, config);
	ASSERT_TRUE(sample.has_value());

	const std::optional<float> rating = RocketForge::CombineCalibrationSamples({*sample}, config);
	ASSERT_TRUE(rating.has_value());
	ASSERT_GT(*rating, 1000.0f);
	ASSERT_FALSE(RocketForge::MakeCalibrationSample(1000.0f, RocketForge::FixedSeriesRecord{0, 0, 8}, config).has_value());
}

TEST(DropshotSkillFloors, ReplaysMirroredClustersAndBalancesEveryFourSeeds) {
	using namespace RocketForge;
	using namespace RocketSim;

	const std::vector<uint64_t> seeds = {12, 13, 14, 15, 16, 17, 18, 19};
	std::vector<PolicyMatchSnapshot> starts(seeds.size()), replay(seeds.size());
	const auto prior = RocketSim::Math::GetRandEngine();
	DropshotSkillFloors::Prepare(starts, seeds);
	DropshotSkillFloors::Prepare(replay, seeds);
	ASSERT_EQ(RocketSim::Math::GetRandEngine(), prior);

	const std::map<int, int> expected = {{0, 0}, {5, 10}, {10, 20}, {20, 25}};
	std::map<int, int> actual;
	constexpr int HALF = RLConst::Dropshot::NUM_TILES_PER_TEAM;
	constexpr float NEIGHBOR_LIMIT = RLConst::Dropshot::TILE_WIDTH_X * 1.1f;

	for (size_t i = 0; i < starts.size(); i++) {
		SCOPED_TRACE(i);
		ASSERT_TRUE(starts[i].dropshotTiles);
		ASSERT_TRUE(replay[i].dropshotTiles);
		const auto& floor = starts[i].dropshotTiles->states;
		int broken = 0, cracked = 0;

		for (int tile = 0; tile < HALF; tile++) {
			const auto state = floor[0][tile].damageState;
			ASSERT_EQ(state, floor[1][tile].damageState);
			ASSERT_EQ(state, replay[i].dropshotTiles->states[0][tile].damageState);
			broken += state == DropshotTileState::STATE_BROKEN;
			cracked += state == DropshotTileState::STATE_DAMAGED;
			if (state == DropshotTileState::STATE_FULL)
				continue;

			bool neighbor = false;
			const auto& location = RLGC::DropshotTileLayout::GetTileLocation(HALF + tile);

			for (int other = 0; other < HALF; other++) {
				if (tile != other && floor[0][other].damageState != DropshotTileState::STATE_FULL &&
					location.Dist2D(RLGC::DropshotTileLayout::GetTileLocation(HALF + other)) < NEIGHBOR_LIMIT)
					neighbor = true;
			}

			ASSERT_TRUE(neighbor);
		}

		actual[broken] = cracked;

		if ((i + 1) % DropshotSkillFloors::CONDITIONS == 0) {
			ASSERT_EQ(actual, expected);
			actual.clear();
		}
	}
}

TEST(SkillFixedSeries, BuildFixedSeriesGamesBalancesSidesAndRoundsUpToEven)
{
	std::vector<RocketForge::FixedSeriesGame> games = RocketForge::BuildFixedSeriesGames(2, 5, 7, 1);
	ASSERT_EQ(games.size(), size_t(12));
	for (int opponent = 0; opponent < 2; opponent++) {
		int blue = 0, orange = 0;
		for (const RocketForge::FixedSeriesGame& game : games)
			if (game.opponentIdx == opponent)
				(game.subjectTeam == RocketSim::Team::BLUE ? blue : orange)++;
		ASSERT_EQ(blue, 3);
		ASSERT_EQ(orange, 3);
	}
}

TEST(SkillFixedSeries, BuildFixedSeriesGamesUsesSameSeedsForEveryOpponentAndCall)
{
	const int opponentCount = 3;
	std::vector<RocketForge::FixedSeriesGame> games = RocketForge::BuildFixedSeriesGames(opponentCount, 6, 7, 2);
	std::vector<RocketForge::FixedSeriesGame> repeated = RocketForge::BuildFixedSeriesGames(opponentCount, 6, 7, 2);
	ASSERT_EQ(games.size(), repeated.size());
	for (size_t i = 0; i < games.size(); i++) {
		ASSERT_EQ(games[i].opponentIdx, repeated[i].opponentIdx);
		ASSERT_EQ(games[i].subjectTeam, repeated[i].subjectTeam);
		ASSERT_EQ(games[i].kickoffSeed, repeated[i].kickoffSeed);
	}

	std::vector<std::vector<uint64_t>> seedsByOpponent(opponentCount);
	for (int opponent = 0; opponent < opponentCount; opponent++) {
		std::map<uint64_t, std::pair<int, int>> sidesBySeed;
		for (const RocketForge::FixedSeriesGame& game : games) {
			if (game.opponentIdx != opponent)
				continue;

			seedsByOpponent[opponent].push_back(game.kickoffSeed);
			std::pair<int, int>& sides = sidesBySeed[game.kickoffSeed];
			(game.subjectTeam == RocketSim::Team::BLUE ? sides.first : sides.second)++;
		}

		ASSERT_EQ(sidesBySeed.size(), size_t(3));
		for (const auto& [seed, sides] : sidesBySeed) {
			ASSERT_EQ(sides.first, 1);
			ASSERT_EQ(sides.second, 1);
		}

		std::sort(seedsByOpponent[opponent].begin(), seedsByOpponent[opponent].end());
	}

	for (int opponent = 1; opponent < opponentCount; opponent++)
		ASSERT_EQ(seedsByOpponent[opponent], seedsByOpponent[0]);

	const uint64_t firstSeed = 7 + 2 * 1'000'003;
	ASSERT_EQ(seedsByOpponent[0].front(), firstSeed);
	ASSERT_EQ(seedsByOpponent[0].back(), firstSeed + 2);
}

TEST(SkillFixedSeries, BuildFixedSeriesGamesIsEmptyWhenDisabled)
{
	ASSERT_TRUE(RocketForge::BuildFixedSeriesGames(3, 0, 7, 1).empty());
}

TEST(SkillFixedSeries, TallyFixedSeriesGameCountsFromSubjectSide)
{
	using RocketSim::Team;

	struct Case {
		std::string label;
		Team subjectTeam;
		bool goalScored;
		Team scoringTeam;
		RocketForge::FixedSeriesRecord expected;
	};
	const Case cases[] = {
		{ "blue scores for", Team::BLUE, true, Team::BLUE, { 1, 0, 0 } },
		{ "blue concedes", Team::BLUE, true, Team::ORANGE, { 0, 1, 0 } },
		{ "blue no score", Team::BLUE, false, Team::ORANGE, { 0, 0, 1 } },
		{ "orange scores for", Team::ORANGE, true, Team::ORANGE, { 1, 0, 0 } },
		{ "orange concedes", Team::ORANGE, true, Team::BLUE, { 0, 1, 0 } },
		{ "orange no score", Team::ORANGE, false, Team::ORANGE, { 0, 0, 1 } },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		RocketForge::FixedSeriesRecord record = {};
		RocketForge::TallyFixedSeriesGame(record, testCase.subjectTeam, testCase.goalScored, testCase.scoringTeam);
		ASSERT_EQ(record.wins, testCase.expected.wins);
		ASSERT_EQ(record.losses, testCase.expected.losses);
		ASSERT_EQ(record.noScoreGames, testCase.expected.noScoreGames);
	}
}
