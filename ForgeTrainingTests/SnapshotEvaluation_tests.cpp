#include "TestSupport.h"

#include <ModelBenchmark/ModelBenchmarkRoster.h>
#include <ModelBenchmark/SnapshotEvaluation.h>
#include <ModelBenchmark/StartLibrary.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

using namespace RocketForgeTraining;
namespace fs = std::filesystem;

namespace {
	RocketForge::PolicyMatchSnapshot MakeState(float ballX, float blueBoost) {
		RocketForge::PolicyMatchSnapshot state;
		state.ball.pos = {ballX, 100.0f, 93.0f};
		state.ball.vel = {10.0f, -20.0f, 0.0f};

		RocketForge::PolicyMatchCarSnapshot blue;
		blue.team = RocketSim::Team::BLUE;
		blue.state.pos = {0.0f, -2000.0f, 17.0f};
		blue.state.boost = blueBoost;
		blue.state.isOnGround = true;
		blue.state.wheelsWithContact[2] = true;

		RocketForge::PolicyMatchCarSnapshot orange;
		orange.team = RocketSim::Team::ORANGE;
		orange.state.pos = {0.0f, 2000.0f, 17.0f};
		orange.state.boost = 33.0f;

		state.cars = {blue, orange};
		return state;
	}

	StartLibrary MakeLibrary(int stateCount) {
		StartLibrary library;
		library.teamSize = 1;
		library.engineVersion = 2;
		library.minCaptureSeconds = 1.0f;
		library.maxCaptureSeconds = 9.0f;
		library.seed = 7;
		library.sourceModels = {"a", "b"};
		for (int i = 0; i < stateCount; i++)
			library.states.push_back(MakeState(100.0f * i, 10.0f + i));

		return library;
	}

	void WriteText(const fs::path& path, const std::string& text) {
		fs::create_directories(path.parent_path());
		std::ofstream(path) << text;
	}

	constexpr int SUBJECT = 2;

	/** One mirrored pair between subject 2 and the anchor; winners of -1 mean the game ended without a goal. */
	std::vector<ModelBenchmarkGameMetadata> MakePair(uint64_t startId, int firstWinner, int secondWinner, int anchorIdx = 0) {
		std::vector<ModelBenchmarkGameMetadata> games;

		for (int winner : {firstWinner, secondWinner}) {
			ModelBenchmarkGameMetadata game;
			game.snapshotId = startId;
			game.modelA = games.empty() ? anchorIdx : SUBJECT;
			game.modelB = games.empty() ? SUBJECT : anchorIdx;
			game.winner = winner;
			game.goalScored = winner >= 0;
			games.push_back(game);
		}

		return games;
	}

	/** Pairs against one anchor; each entry is a start's subject wins out of its two scored games. */
	std::vector<ModelBenchmarkGameMetadata> MakeAnchorGames(int anchorIdx, const std::map<uint64_t, int>& subjectWinsByStart) {
		std::vector<ModelBenchmarkGameMetadata> games;

		for (const auto& [startId, subjectWins] : subjectWinsByStart) {
			const int firstWinner = subjectWins >= 1 ? SUBJECT : anchorIdx;
			const int secondWinner = subjectWins >= 2 ? SUBJECT : anchorIdx;
			const std::vector<ModelBenchmarkGameMetadata> pair = MakePair(startId, firstWinner, secondWinner, anchorIdx);
			games.insert(games.end(), pair.begin(), pair.end());
		}

		return games;
	}

	/** sqrt(n / (n - 1) * sum of z^2), the cluster standard error over the starts' deviations z. */
	double ExpectedClusterError(const std::vector<double>& deviations) {
		const double startCount = (double)deviations.size();
		double squaredDeviations = 0.0;
		for (double deviation : deviations)
			squaredDeviations += deviation * deviation;

		return std::sqrt(startCount / (startCount - 1.0) * squaredDeviations);
	}

	SnapshotSubject MakeSubject(const fs::path& checkpoint, const std::string& versionId) {
		SnapshotSubject subject;
		subject.model.agentName = "agent";
		subject.model.versionId = versionId;
		subject.model.checkpointPath = checkpoint;
		subject.model.fingerprint = "saved";
		return subject;
	}
}

TEST(StartLibrary, RoundTripsStatesAndSettings) {
	const StartLibrary library = MakeLibrary(3);
	const fs::path path = RocketForgeTests::TestTempDir("start-library") / "library.json";
	WriteStartLibrary(path, library);

	const StartLibrary loaded = ReadStartLibrary(path);
	EXPECT_EQ(loaded.teamSize, 1);
	EXPECT_EQ(loaded.engineVersion, 2);
	EXPECT_FLOAT_EQ(loaded.minCaptureSeconds, 1.0f);
	EXPECT_FLOAT_EQ(loaded.maxCaptureSeconds, 9.0f);
	EXPECT_EQ(loaded.seed, 7u);
	EXPECT_EQ(loaded.sourceModels, library.sourceModels);
	ASSERT_EQ(loaded.states.size(), size_t(3));
	EXPECT_FLOAT_EQ(loaded.states[2].ball.pos.x, 200.0f);
	EXPECT_FLOAT_EQ(loaded.states[2].ball.vel.y, -20.0f);
	ASSERT_EQ(loaded.states[1].cars.size(), size_t(2));
	EXPECT_EQ(loaded.states[1].cars[1].team, RocketSim::Team::ORANGE);
	EXPECT_FLOAT_EQ(loaded.states[1].cars[0].state.boost, 11.0f);
	EXPECT_TRUE(loaded.states[1].cars[0].state.isOnGround);
	EXPECT_TRUE(loaded.states[1].cars[0].state.wheelsWithContact[2]);
	EXPECT_EQ(StartLibraryHash(loaded), StartLibraryHash(library));
}

TEST(StartLibrary, HashFollowsTheStatesOnly) {
	const StartLibrary library = MakeLibrary(3);

	StartLibrary relabelled = library;
	relabelled.seed = 99;
	relabelled.sourceModels = {"c"};
	EXPECT_EQ(StartLibraryHash(relabelled), StartLibraryHash(library));

	StartLibrary moved = library;
	moved.states[1].ball.pos.z += 1.0f;
	EXPECT_NE(StartLibraryHash(moved), StartLibraryHash(library));
}

TEST(StartLibrary, RejectsFilesThatAreNotUsableLibraries) {
	const fs::path folder = RocketForgeTests::TestTempDir("start-library-errors");
	nlohmann::json valid = nlohmann::json::parse(std::ifstream([&] {
		const fs::path path = folder / "valid.json";
		WriteStartLibrary(path, MakeLibrary(2));
		return path;
	}()));

	nlohmann::json wrongKind = valid;
	wrongKind["kind"] = "something-else";
	nlohmann::json empty = valid;
	empty["states"] = nlohmann::json::array();
	nlohmann::json wrongCars = valid;
	wrongCars["teamSize"] = 2;
	nlohmann::json unknownEngine = valid;
	unknownEngine["engineVersion"] = 7;

	const std::vector<std::pair<std::string, std::string>> cases = {
		{"missing", ""},
		{"not json", "{ nope"},
		{"wrong kind", wrongKind.dump()},
		{"no states", empty.dump()},
		{"car count", wrongCars.dump()},
		{"unknown engine", unknownEngine.dump()},
	};

	for (const auto& [name, text] : cases) {
		SCOPED_TRACE(name);
		const fs::path path = folder / (name + ".json");
		if (!text.empty())
			WriteText(path, text);

		EXPECT_THROW(ReadStartLibrary(path), std::runtime_error);
	}
}

TEST(StartLibrary, PairsWalkEveryStateBeforeRepeating) {
	const StartLibrary library = MakeLibrary(5);
	const uint64_t runSeed = 1234;

	std::set<float> seen;
	for (uint64_t pairIndex = 0; pairIndex < library.states.size(); pairIndex++)
		seen.insert(SelectLibraryStart(library, runSeed, pairIndex).ball.pos.x);

	EXPECT_EQ(seen.size(), library.states.size());

	const uint64_t nextLap = library.states.size();
	EXPECT_EQ(&SelectLibraryStart(library, runSeed, nextLap), &SelectLibraryStart(library, runSeed, 0));

	std::set<const RocketForge::PolicyMatchSnapshot*> firstStates;
	for (uint64_t seed = 0; seed < 20; seed++)
		firstStates.insert(&SelectLibraryStart(library, seed, 0));

	EXPECT_GT(firstStates.size(), size_t(1));
}

TEST(StartLibrary, RejectsGamesOfAnotherEngineOrTeamSize) {
	const StartLibrary library = MakeLibrary(2);
	const int oneVsOne = 1;
	const int twoVsTwo = 2;

	EXPECT_NO_THROW(RequireStartLibraryFits(library, RocketSim::EngineId::V2, oneVsOne));

	struct Case {
		const char* label;
		RocketSim::EngineId engine;
		int teamSize;
		const char* expectedText;
	};

	const Case cases[] = {
		{"engine", RocketSim::EngineId::V3, oneVsOne, "RocketSim v3"},
		{"team size", RocketSim::EngineId::V2, twoVsTwo, "2v2"},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		try {
			RequireStartLibraryFits(library, testCase.engine, testCase.teamSize);
			FAIL() << "the library started games it doesn't fit";
		} catch (const std::runtime_error& error) {
			EXPECT_NE(std::string(error.what()).find(testCase.expectedText), std::string::npos) << error.what();
		}
	}
}

TEST(StartLibrary, TakesCapturedStatesInGameOrderOrFailsWhenTooFewGamesReachedThem) {
	std::map<uint64_t, RocketForge::PolicyMatchSnapshot> capturedByGame;
	capturedByGame[9] = MakeState(900.0f, 10.0f);
	capturedByGame[2] = MakeState(200.0f, 10.0f);
	capturedByGame[5] = MakeState(500.0f, 10.0f);
	const int gamesPlayed = 6;
	const int fewerStates = 2;
	const int moreStates = 4;

	const std::vector<RocketForge::PolicyMatchSnapshot> states = TakeCapturedStates(capturedByGame, fewerStates, gamesPlayed);
	ASSERT_EQ(states.size(), size_t(fewerStates));
	EXPECT_FLOAT_EQ(states[0].ball.pos.x, 200.0f);
	EXPECT_FLOAT_EQ(states[1].ball.pos.x, 500.0f);

	try {
		TakeCapturedStates(capturedByGame, moreStates, gamesPlayed);
		FAIL() << "four states came from three captures";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find("only 3 of 6 games"), std::string::npos) << error.what();
	}
}

TEST(SnapshotEvaluation, ReadsTimestepsFromStatsThenRunningStatsThenTheName) {
	const fs::path folder = RocketForgeTests::TestTempDir("snapshot-timesteps");

	WriteText(folder / "v1.05_300_stage" / "STATS.json", R"({ "timesteps": 111 })");
	WriteText(folder / "v1.05_300_stage" / "RUNNING_STATS.json", R"({ "total_timesteps": 222 })");
	WriteText(folder / "400" / "RUNNING_STATS.json", R"({ "total_timesteps": 222 })");
	WriteText(folder / "v1.05_300_stage-no-stats" / "POLICY.lt", "");
	WriteText(folder / "no-number" / "POLICY.lt", "");

	const std::vector<std::pair<std::string, std::optional<uint64_t>>> cases = {
		{"v1.05_300_stage", 111},
		{"400", 222},
		{"v1.05_300_stage-no-stats", 300},
		{"no-number", std::nullopt},
	};

	for (const auto& [name, expected] : cases) {
		SCOPED_TRACE(name);
		EXPECT_EQ(SnapshotTimesteps(folder / name), expected);
	}
}

TEST(SnapshotEvaluation, ExpandsSnapshotFoldersOldestFirstInsideTheRange) {
	const fs::path checkpoints = RocketForgeTests::TestTempDir("snapshot-folders") / "v1.02_stage" / "checkpoints";
	for (const char* name : {"300", "100", "200"})
		WriteText(checkpoints / name / "POLICY.lt", "");

	WriteText(checkpoints / "250" / "RUNNING_STATS.json", "{}");
	WriteText(checkpoints / "latest" / "POLICY.lt", "");

	SnapshotFolderSettings folder;
	folder.agentName = "agent";
	folder.buildName = "Build";
	folder.folder = checkpoints;
	folder.trainingSetupPath = "setup.json";
	folder.minTimesteps = 150;

	const std::vector<SnapshotSubject> subjects = ExpandSnapshotFolder(folder);
	ASSERT_EQ(subjects.size(), size_t(2));
	EXPECT_EQ(subjects[0].timesteps, std::optional<uint64_t>(200));
	EXPECT_EQ(subjects[1].timesteps, std::optional<uint64_t>(300));
	EXPECT_EQ(subjects[0].model.versionId, "v1.02_stage/200");
	EXPECT_EQ(subjects[0].model.agentName, "agent");
	EXPECT_EQ(subjects[0].model.buildName, "Build");
	EXPECT_EQ(subjects[0].model.trainingSetupPath, fs::path("setup.json"));
	EXPECT_FALSE(subjects[0].model.primary);

	// With no range, the snapshot whose timesteps aren't known is scored too, after the rest.
	folder.minTimesteps = 0;
	const std::vector<SnapshotSubject> everySnapshot = ExpandSnapshotFolder(folder);
	ASSERT_EQ(everySnapshot.size(), size_t(4));
	EXPECT_EQ(everySnapshot[3].model.versionId, "v1.02_stage/latest");
	EXPECT_FALSE(everySnapshot[3].timesteps.has_value());

	folder.folder = checkpoints.parent_path() / "missing";
	EXPECT_THROW(ExpandSnapshotFolder(folder), std::runtime_error);
}

TEST(SnapshotEvaluation, ScoresScoredGamesWithOneErrorSamplePerStart) {
	std::vector<ModelBenchmarkGameMetadata> games;
	for (const auto& pair : {MakePair(1, 2, 2), MakePair(2, 2, 0), MakePair(3, 0, 0), MakePair(4, 2, -1)})
		games.insert(games.end(), pair.begin(), pair.end());

	ModelBenchmarkGameMetadata otherAnchor;
	otherAnchor.modelA = 1;
	otherAnchor.modelB = 2;
	otherAnchor.winner = 2;
	otherAnchor.goalScored = true;
	games.push_back(otherAnchor);

	const AnchorScore score = ScoreAgainstAnchor(games, 2, 0);
	EXPECT_EQ(score.wins, 4);
	EXPECT_EQ(score.losses, 3);
	EXPECT_EQ(score.noResults, 1);
	ASSERT_NEAR(score.winShare, 4.0 / 7.0, 1e-12);

	// Each start's wins minus the win share times its scored games: 6/7, -1/7, -8/7 and 3/7.
	const double squaredDeviations = (36.0 + 1.0 + 64.0 + 9.0) / 49.0;
	const double startCount = 4.0;
	const double expectedError = std::sqrt(startCount / (startCount - 1.0) * squaredDeviations) / 7.0;
	ASSERT_NEAR(score.standardError, expectedError, 1e-12);

	const AnchorScore none = ScoreAgainstAnchor(games, 2, 5);
	EXPECT_EQ(none.wins + none.losses + none.noResults, 0);
	EXPECT_EQ(none.winShare, 0.0);
}

TEST(SnapshotEvaluation, PoolsAnchorsWithEqualWeight) {
	// Against anchor 0 the subject wins 3 of 4 scored games, against anchor 1 2 of 8, and anchor 5 never played it.
	std::vector<ModelBenchmarkGameMetadata> games = MakeAnchorGames(0, {{1, 2}, {2, 1}});
	const std::vector<ModelBenchmarkGameMetadata> anchorOneGames = MakeAnchorGames(1, {{1, 1}, {2, 0}, {3, 0}, {4, 1}});
	games.insert(games.end(), anchorOneGames.begin(), anchorOneGames.end());

	const PooledScore pooled = PoolAnchorScores(games, SUBJECT, {0, 1, 5});
	ASSERT_NEAR(pooled.winShare, 0.5, 1e-12);

	// Each start's deviation, half from each anchor: (2 - 1.5) / 4 and (1 - 0.5) / 8 for start 1, and so on.
	const double expectedError = ExpectedClusterError({3.0 / 32.0, -3.0 / 32.0, -1.0 / 32.0, 1.0 / 32.0});
	ASSERT_NEAR(pooled.standardError, expectedError, 1e-12);

	const PooledScore nothing = PoolAnchorScores(games, SUBJECT, {5});
	EXPECT_EQ(nothing.winShare, 0.0);
	EXPECT_EQ(nothing.standardError, 0.0);
}

TEST(SnapshotEvaluation, PooledErrorCountsEachStartOnceAcrossAnchors) {
	// The subject does equally well from each start against both anchors, so the anchors' errors don't average out.
	const std::map<uint64_t, int> subjectWinsByStart = {{1, 2}, {2, 2}, {3, 0}, {4, 1}};
	std::vector<ModelBenchmarkGameMetadata> games = MakeAnchorGames(0, subjectWinsByStart);
	const std::vector<ModelBenchmarkGameMetadata> anchorOneGames = MakeAnchorGames(1, subjectWinsByStart);
	games.insert(games.end(), anchorOneGames.begin(), anchorOneGames.end());

	const AnchorScore anchorZero = ScoreAgainstAnchor(games, SUBJECT, 0);
	const AnchorScore anchorOne = ScoreAgainstAnchor(games, SUBJECT, 1);
	ASSERT_NEAR(anchorOne.standardError, anchorZero.standardError, 1e-12);

	const PooledScore pooled = PoolAnchorScores(games, SUBJECT, {0, 1});
	const double independentError = std::hypot(anchorZero.standardError, anchorOne.standardError) / 2.0;
	ASSERT_NEAR(pooled.standardError, anchorZero.standardError, 1e-12);
	EXPECT_GT(pooled.standardError, independentError);
}

TEST(SnapshotEvaluation, OneScoredStartLeavesTheErrorUnknown) {
	const std::vector<ModelBenchmarkGameMetadata> games = MakePair(1, SUBJECT, 0);

	const AnchorScore score = ScoreAgainstAnchor(games, SUBJECT, 0);
	ASSERT_NEAR(score.winShare, 0.5, 1e-12);
	EXPECT_TRUE(std::isnan(score.standardError));
	EXPECT_TRUE(std::isnan(PoolAnchorScores(games, SUBJECT, {0}).standardError));
}

TEST(SnapshotEvaluation, LoadsSettingsWithDefaultsAndRejectsBadFiles) {
	const fs::path folder = RocketForgeTests::TestTempDir("snapshot-evaluation-settings");
	WriteText(folder / "minimal.json", R"({
		"startLibrary": "starts.json",
		"anchors": [ { "agentName": "agent", "versionId": "v1.00" } ],
		"snapshotFolders": [ { "agentName": "agent", "folder": "snapshots" } ]
	})");

	const SnapshotEvaluationSettings settings = LoadSnapshotEvaluationSettings(folder / "minimal.json");
	EXPECT_EQ(settings.starts, SnapshotStarts::Library);
	EXPECT_EQ(settings.startLibrary, fs::path("starts.json"));
	EXPECT_FALSE(settings.teamSize.has_value());
	EXPECT_TRUE(settings.sampleActions);
	EXPECT_EQ(settings.matchedEntropy, 0.0f);
	EXPECT_EQ(settings.gamesPerPair, 1000);
	EXPECT_EQ(settings.numArenas, 500);
	EXPECT_EQ(settings.seed, 1u);
	EXPECT_FALSE(settings.engineVersion.has_value());
	ASSERT_EQ(settings.anchors.size(), size_t(1));
	EXPECT_EQ(settings.anchors[0].versionId, "v1.00");
	ASSERT_EQ(settings.snapshotFolders.size(), size_t(1));
	EXPECT_EQ(settings.snapshotFolders[0].folder, fs::path("snapshots"));
	EXPECT_EQ(settings.snapshotFolders[0].minTimesteps, 0u);
	EXPECT_EQ(settings.snapshotFolders[0].maxTimesteps, std::numeric_limits<uint64_t>::max());

	const std::vector<std::pair<std::string, std::string>> badFiles = {
		{"mistyped", R"({ "gamesPerPair": "many" })"},
		{"no games", R"({ "gamesPerPair": 0 })"},
		{"too many games", R"({ "gamesPerPair": 2147483647 })"},
		{"entropy of 1", R"({ "matchedEntropy": 1.0 })"},
		{"negative entropy", R"({ "matchedEntropy": -0.1 })"},
		{"matched entropy without sampling", R"({ "sampleActions": false, "matchedEntropy": 0.5 })"},
		{"no arenas", R"({ "numArenas": 0 })"},
		{"unknown engine", R"({ "engineVersion": 7 })"},
		{"folder without a path", R"({ "snapshotFolders": [ { "agentName": "agent" } ] })"},
		{"folder without an agent", R"({ "snapshotFolders": [ { "folder": "snapshots" } ] })"},
	};

	// Each file names a library, so the one bad field is what it's rejected for.
	for (const auto& [name, text] : badFiles) {
		SCOPED_TRACE(name);
		WriteText(folder / (name + ".json"), R"({ "startLibrary": "starts.json", )" + text.substr(1));
		EXPECT_THROW(LoadSnapshotEvaluationSettings(folder / (name + ".json")), std::runtime_error);
	}

	EXPECT_THROW(LoadSnapshotEvaluationSettings(folder / "missing.json"), std::runtime_error);
}

TEST(SnapshotEvaluation, NeedsALibraryForLibraryStartsAndMatchedEntropyOnly) {
	const fs::path folder = RocketForgeTests::TestTempDir("snapshot-evaluation-starts");
	WriteText(folder / "kickoffs.json", R"({ "starts": "kickoffs", "teamSize": 2 })");

	const SnapshotEvaluationSettings kickoffs = LoadSnapshotEvaluationSettings(folder / "kickoffs.json");
	EXPECT_EQ(kickoffs.starts, SnapshotStarts::Kickoffs);
	EXPECT_TRUE(kickoffs.startLibrary.empty());
	EXPECT_EQ(kickoffs.teamSize, 2);

	const std::vector<std::pair<std::string, std::string>> badFiles = {
		{"library starts without a library", R"({ "starts": "library" })"},
		{"matched entropy without a library", R"({ "starts": "kickoffs", "matchedEntropy": 0.3 })"},
		{"unknown starts", R"({ "starts": "random" })"},
		{"no cars", R"({ "starts": "kickoffs", "teamSize": 0 })"},
		{"too many cars", R"({ "starts": "kickoffs", "teamSize": 4 })"},
	};

	for (const auto& [name, text] : badFiles) {
		SCOPED_TRACE(name);
		WriteText(folder / (name + ".json"), text);
		EXPECT_THROW(LoadSnapshotEvaluationSettings(folder / (name + ".json")), std::runtime_error);
	}
}

TEST(SnapshotEvaluation, KickoffStartsPlayTheSettingsTeamSizeOrTheLibrarys) {
	SnapshotEvaluationSettings evaluation;
	evaluation.starts = SnapshotStarts::Kickoffs;

	const ModelBenchmarkSettings oneVsOne = MakeSnapshotEvaluationBenchmark(evaluation, {}, nullptr);
	EXPECT_TRUE(oneVsOne.run1v1);
	EXPECT_FALSE(oneVsOne.run2v2);
	EXPECT_EQ(oneVsOne.engineVersion, ModelBenchmarkSettings().engineVersion);

	evaluation.teamSize = 3;
	const ModelBenchmarkSettings threeVsThree = MakeSnapshotEvaluationBenchmark(evaluation, {}, nullptr);
	EXPECT_FALSE(threeVsThree.run1v1);
	EXPECT_TRUE(threeVsThree.run3v3);

	// A library that only calibrates matched entropy still sets the team size, and must hold states of the size the games play.
	const StartLibrary library = MakeLibrary(2);
	EXPECT_THROW(MakeSnapshotEvaluationBenchmark(evaluation, {}, &library), std::runtime_error);

	evaluation.teamSize.reset();
	EXPECT_EQ(SnapshotEvaluationTeamSize(evaluation, &library), library.teamSize);
	EXPECT_TRUE(MakeSnapshotEvaluationBenchmark(evaluation, {}, &library).run1v1);
}

TEST(SnapshotEvaluation, SplitsScoresByWhetherTheGoalCameOffTheKickoff) {
	// Start 1: the subject wins both games, both on kickoff goals.
	// Start 2: it loses one game on a kickoff goal and wins the other in open play.
	// Start 3: it loses both in open play. Start 4 ends without a goal.
	std::vector<ModelBenchmarkGameMetadata> games;
	for (const auto& pair : {MakePair(1, SUBJECT, SUBJECT), MakePair(2, 0, SUBJECT), MakePair(3, 0, 0), MakePair(4, -1, -1)})
		games.insert(games.end(), pair.begin(), pair.end());

	const ModelBenchmarkGoalTiming kickoff = ModelBenchmarkGoalTiming::Kickoff;
	const ModelBenchmarkGoalTiming openPlay = ModelBenchmarkGoalTiming::PostKickoff;
	const ModelBenchmarkGoalTiming timings[] = {kickoff, kickoff, kickoff, openPlay, openPlay, openPlay};
	for (size_t gameIdx = 0; gameIdx < std::size(timings); gameIdx++)
		games[gameIdx].goalTiming = timings[gameIdx];

	const AnchorScore kickoffScore = ScoreAgainstAnchor(games, SUBJECT, 0, kickoff);
	EXPECT_EQ(kickoffScore.wins, 2);
	EXPECT_EQ(kickoffScore.losses, 1);
	EXPECT_EQ(kickoffScore.noResults, 0);
	EXPECT_NEAR(kickoffScore.winShare, 2.0 / 3.0, 1e-12);

	const AnchorScore openPlayScore = ScoreAgainstAnchor(games, SUBJECT, 0, openPlay);
	EXPECT_EQ(openPlayScore.wins, 1);
	EXPECT_EQ(openPlayScore.losses, 2);
	EXPECT_EQ(openPlayScore.noResults, 0);

	// The two parts add up to the whole, apart from games without a goal.
	const AnchorScore whole = ScoreAgainstAnchor(games, SUBJECT, 0);
	EXPECT_EQ(whole.wins, kickoffScore.wins + openPlayScore.wins);
	EXPECT_EQ(whole.losses, kickoffScore.losses + openPlayScore.losses);
	EXPECT_EQ(whole.noResults, 2);

	EXPECT_NEAR(PoolAnchorScores(games, SUBJECT, {0}, openPlay).winShare, 1.0 / 3.0, 1e-12);
}

TEST(SnapshotEvaluation, RunsOnTheLibrarysEngineUnlessTheSettingsNameAnother) {
	StartLibrary library = MakeLibrary(2);
	library.engineVersion = 3;
	SnapshotEvaluationSettings evaluation;

	const ModelBenchmarkSettings fromLibrary = MakeSnapshotEvaluationBenchmark(evaluation, {}, &library);
	EXPECT_EQ(fromLibrary.engineVersion, 3);
	EXPECT_TRUE(fromLibrary.run1v1);
	EXPECT_FALSE(fromLibrary.run2v2);

	evaluation.engineVersion = 3;
	EXPECT_EQ(MakeSnapshotEvaluationBenchmark(evaluation, {}, &library).engineVersion, 3);

	evaluation.engineVersion = 2;
	EXPECT_THROW(MakeSnapshotEvaluationBenchmark(evaluation, {}, &library), std::runtime_error);
}

TEST(SnapshotEvaluation, ListsAnchorsThenSubjectsEvenWhenTheirEntriesWouldBeSkipped) {
	const fs::path folder = RocketForgeTests::TestTempDir("snapshot-evaluation-roster");
	for (const char* name : {"anchor-a", "anchor-b", "subject-a", "subject-b"})
		fs::create_directories(folder / name);

	SnapshotEvaluationSettings evaluation;
	evaluation.anchors.push_back(MakeSubject(folder / "anchor-a", "anchor-a").model);
	AgentRegistry::RegisterOrReplace(evaluation.anchors[0].agentName, [] { return std::make_unique<Agent>(); });
	evaluation.anchors.push_back(MakeSubject(folder / "anchor-b", "anchor-b").model);
	evaluation.anchors[1].included = false;

	std::vector<SnapshotSubject> subjects = {
		MakeSubject(folder / "subject-a", "subject-a"),
		MakeSubject(folder / "subject-b", "subject-b")
	};
	subjects[1].model.resultsOnly = true;

	const StartLibrary library = MakeLibrary(2);
	const ModelBenchmarkSettings settings = MakeSnapshotEvaluationBenchmark(evaluation, subjects, &library);
	const bool allPrimary = false;
	ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, allPrimary);
	ASSERT_TRUE(roster.errors.empty()) << roster.errors.front();
	ASSERT_EQ(roster.config.models.size(), size_t(4));

	const char* const expectedOrder[] = {"anchor-a", "anchor-b", "subject-a", "subject-b"};

	for (size_t modelIdx = 0; modelIdx < roster.config.models.size(); modelIdx++) {
		SCOPED_TRACE(expectedOrder[modelIdx]);
		EXPECT_EQ(roster.config.models[modelIdx].versionId, expectedOrder[modelIdx]);
		EXPECT_EQ(roster.config.models[modelIdx].primary, modelIdx < 2);
	}

	const int anchorCount = 2;
	const int teamSize = 1;
	const int gamesPerPair = 10;
	AddSnapshotEvaluationPairs(roster.config, anchorCount, (int)subjects.size(), teamSize, gamesPerPair);
	EXPECT_TRUE(roster.config.usePairBudgets);

	std::set<std::pair<int, int>> pairs;

	for (const ModelBenchmarkPairBudget& budget : roster.config.pairBudgets) {
		EXPECT_EQ(budget.mode, teamSize);
		EXPECT_EQ(budget.games, gamesPerPair);
		pairs.insert({budget.modelA, budget.modelB});
	}

	const std::set<std::pair<int, int>> expectedPairs = {{0, 2}, {1, 2}, {0, 3}, {1, 3}};
	EXPECT_EQ(pairs, expectedPairs);

	const int oneSubjectTooMany = (int)subjects.size() + 1;
	EXPECT_THROW(AddSnapshotEvaluationPairs(roster.config, anchorCount, oneSubjectTooMany, teamSize, gamesPerPair), std::runtime_error);
}
