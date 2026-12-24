#include "TestSupport.h"
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Opponents/RecentOpponentPfsp.h>
#include <RocketForgeLearner/Opponents/OpponentCohort.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <fstream>

using namespace RocketForge;
using namespace RLGC;

TEST(RecentOpponentPfsp, EqualTeamMixSeparatesReversedMatchupsAndVersionLineages) {
	const PolicyVersionKey first{ "v1", 100 }, second{ "v2", 100 };
	RecentOpponentPfsp pfsp;
	pfsp.Observe({ first, { 1, 3 } }, { 1, 4 });
	pfsp.Observe({ second, { 1, 3 } }, { 4, 1 });
	pfsp.Observe({ first, { 3, 1 } }, { 4, 1 });
	pfsp.Observe({ second, { 3, 1 } }, { 1, 4 });

	const auto shortHanded = pfsp.PrepareDistribution({ first, second }, { { { 1, 3 }, 1 } });
	ASSERT_NEAR(shortHanded.at(first) / shortHanded.at(second), 4.0, 1e-9);
	const auto both = pfsp.PrepareDistribution({ first, second }, { { { 1, 3 }, 1 }, { { 3, 1 }, 1 } });
	ASSERT_NEAR(both.at(first), 0.5, 1e-9);
	ASSERT_NEAR(both.at(second), 0.5, 1e-9);
	const auto duplicate = pfsp.PrepareDistribution({ first, second, first }, { { { 1, 3 }, 1 }, { { 3, 1 }, 1 } });
	EXPECT_EQ(duplicate, both);
}

// Pins the whole Hard path, goal tallies to draw shares to the stack's seeded draws, so a change anywhere along it shows.
TEST(RecentOpponentPfsp, SeededHardDrawsFavourTheHardestVersion) {
	const PolicyVersionKey hardest{ "v", 100 }, even{ "v", 200 }, easiest{ "v", 300 };
	const std::vector<PolicyVersionKey> versions = { hardest, even, easiest };
	const PfspTeamSizes oneVersusOne = { 1, 1 };
	RecentOpponentPfsp pfsp;
	pfsp.Observe({ hardest, oneVersusOne }, { 20, 80 });
	pfsp.Observe({ even, oneVersusOne }, { 50, 50 });
	pfsp.Observe({ easiest, oneVersusOne }, { 80, 20 });
	const PfspDistribution shares = pfsp.PrepareDistribution(versions, { { oneVersusOne, 1 } });

	RecentOpponentStack stack(3, 1, 27);
	std::vector<uint64_t> drawn;
	std::map<uint64_t, int> counts;
	for (uint64_t step = 0; step < 2000; step++) {
		stack.Update(versions, {}, step, &shares);
		const uint64_t timesteps = stack.SelectForEpisode().value().timesteps;
		if (drawn.size() < 20)
			drawn.push_back(timesteps);
		counts[timesteps]++;
	}

	const std::vector<uint64_t> expected = { 200, 200, 300, 300, 200, 100, 100, 100, 100, 100, 100, 100, 100, 100, 200, 200, 100, 200, 100, 100 };
	EXPECT_EQ(drawn, expected);
	EXPECT_GT(counts[100], counts[200]);
	EXPECT_GT(counts[200], counts[300]);
}

TEST(RecentOpponentPfsp, OneGoalNarrowsTheSamplingPriorWithoutMakingTheMatchupCertain) {
	const PfspMatchup matchup = { { "test", 100 }, { 1, 1 } };
	RecentOpponentPfsp pfsp;
	pfsp.Observe(matchup, { 0, 1 });
	ASSERT_NEAR(pfsp.Estimate(matchup).goalShare, 0, 1e-9);
	ASSERT_NEAR(pfsp.Estimate(matchup).SamplingGoalShare(), 0.4, 1e-9);
	pfsp.Observe(matchup, { 0, 995 });
	ASSERT_NEAR(pfsp.Estimate(matchup).SamplingGoalShare(), 0.002, 1e-9);
}

TEST(RecentOpponentPfsp, SkipsScorelessRolloutsAndUsesAnObservationHalfLife) {
	const PfspMatchup matchup = { { "v1", 0 }, { 1, 1 } };
	RecentOpponentPfsp pfsp;
	pfsp.Observe(matchup, {});
	ASSERT_EQ(pfsp.Estimate(matchup).observations, 0u);
	ASSERT_NEAR(pfsp.Estimate(matchup).goalShare, 0.5, 1e-9);
	for (int i = 0; i < 20; ++i)
		pfsp.Observe(matchup, { 100, 0 });
	for (int i = 0; i < 10; ++i)
		pfsp.Observe(matchup, { 0, 1 });
	ASSERT_NEAR(pfsp.Estimate(matchup).goalShare, 0.5, 1e-9);

	pfsp.PrepareDistribution({}, {});
	ASSERT_EQ(pfsp.Estimate(matchup).observations, 0u);
}

TEST(RecentOpponentPfsp, WorstShareCoversVersionsThatSatOutTheIteration) {
	const PfspTeamSizes oneVersusOne = {1, 1}, twoVersusTwo = {2, 2};
	const PolicyVersionKey hardest{"v", 100}, easiest{"v", 200};
	RecentOpponentPfsp pfsp;
	pfsp.Observe({hardest, oneVersusOne}, {20, 80});
	pfsp.Observe({hardest, twoVersusTwo}, {10, 90});

	const uint64_t samples = 1000;
	const std::map<PfspMatchup, PfspTally> played = {{{easiest, oneVersusOne}, {80, 20, samples}}};
	const PfspDistribution noDrawShares = {};
	Report report;
	pfsp.FinishIteration(played, noDrawShares, report);

	EXPECT_DOUBLE_EQ(report["Opponents/PFSP Goal Share 1v1"], 0.8);
	EXPECT_DOUBLE_EQ(report["Opponents/PFSP Worst Goal Share 1v1"], 0.2);
	EXPECT_FALSE(report.Has("Opponents/PFSP Worst Goal Share 2v2"));
}

TEST(RecentOpponentPfsp, CheckpointKeepsEvidenceAcrossStagesOfTheSameBuild) {
	const PfspMatchup matchup = { { "v1.01", 500 }, { 2, 3 } };
	RecentOpponentPfsp pfsp;
	pfsp.Observe(matchup, { 3, 1 });
	nlohmann::json state;
	auto save = JsonArchive::MakeSaver(state);
	pfsp.SerializeCheckpoint(save, "build", true);

	RecentOpponentPfsp restored;
	auto load = JsonArchive::MakeLoader(state);
	restored.SerializeCheckpoint(load, "build", true);
	ASSERT_NEAR(restored.Estimate(matchup).goalShare, 0.75, 1e-9);
	ASSERT_EQ(restored.Estimate(matchup).observations, 1u);
	restored.SerializeCheckpoint(load, "build", false);
	ASSERT_EQ(restored.Estimate(matchup).observations, 0u);
	restored.SerializeCheckpoint(load, "another-build", true);
	ASSERT_EQ(restored.Estimate(matchup).observations, 0u);

	// A recorded stage doesn't limit where the estimates restore.
	auto staged = state;
	staged["stage"] = "earlier-stage";
	auto stagedLoad = JsonArchive::MakeLoader(staged);
	restored.SerializeCheckpoint(stagedLoad, "build", true);
	ASSERT_EQ(restored.Estimate(matchup).observations, 1u);

	for (const char* key : {"build", "kickoff_only"}) {
		SCOPED_TRACE(key);
		auto incomplete = state;
		incomplete.erase(key);
		auto partial = JsonArchive::MakeLoader(incomplete);
		restored.SerializeCheckpoint(partial, "build", true);
		EXPECT_EQ(restored.Estimate(matchup).observations, 0u);
	}
	for (const char* key : { "timesteps", "observations", "goals", "learner_players", "opponent_players" }) {
		SCOPED_TRACE(key);
		auto corrupt = state;
		corrupt["entries"][0][key] = -1;
		auto malformed = JsonArchive::MakeLoader(corrupt);
		restored.SerializeCheckpoint(malformed, "build", true);
		EXPECT_EQ(restored.Estimate(matchup).observations, 0u);
		nlohmann::json roundTrip;
		auto out = JsonArchive::MakeSaver(roundTrip);
		restored.SerializeCheckpoint(out, "build", true);
		EXPECT_TRUE(roundTrip.at("entries").empty());
	}
	const auto legacy = nlohmann::json::object();
	auto empty = JsonArchive::MakeLoader(legacy);
	pfsp.SerializeCheckpoint(empty, "build", true);
	ASSERT_EQ(pfsp.Estimate(matchup).observations, 0u);
}

namespace {
	class ScoringStart final : public KickoffState {
	public:
		ScoringStart(int arenaIndex) : _arenaIndex(arenaIndex) {
			if (_arenaIndex == 3)
				setterType = StateSetterType::Scenario;
		}

		bool UsesFocusCar() const override { return _arenaIndex != 6; }

		void ResetArena(RocketSim::Arena* arena) override {
			KickoffState::ResetArena(arena);
			const auto learnerSide = _arenaIndex == 0 || _arenaIndex == 5 ? Team::BLUE : Team::ORANGE;
			for (const auto* car : arena->GetCars())
				if (_arenaIndex != 6 && car->team == learnerSide)
					trainingFocusCarId = car->id;

			// Place the ball beyond the chosen goal line so attribution is independent of the sampled actions.
			auto ball = arena->ball->GetState();
			ball.pos = { 0, _arenaIndex == 1 ? -5350.f : 5350.f, 150 };
			arena->ball->SetState(ball);
		}

	private:
		int _arenaIndex;
	};

	class OverrideParser final : public DefaultAction {
	public:
		bool HasRuntimeActionOverride() const override { return true; }
	};

	class StepLimit final : public TerminalCondition {
	public:
		explicit StepLimit(int limit) : _limit(limit) {}
		void Reset(const GameState&) override { _steps = 0; }
		bool IsTerminal(const GameState&) override { return ++_steps >= _limit; }
		bool IsTruncation() override { return false; }

	private:
		int _limit;
		int _steps = 0;
	};
}

/** Reachability off, on with the goal reward gated, or on with no gated reward. */
enum class GateSelection { Disabled, Marked, Empty };

/**
 * Trains two iterations of 8 scripted arenas against one recent version and checks the PFSP credit and stats round trip.
 * With reachability on, also checks the reach metrics that the gate selection implies.
 */
static void CheckRecentOpponentCollection(GateSelection selection) {
	const bool reachEnabled = selection != GateSelection::Disabled;
	const auto root = RocketForgeTests::TestTempDir("pfsp-collection");
	auto create = [selection](int index, const EnvCreateConfig&) {
		EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
		env.arena->AddCar(Team::BLUE);
		if (index != 5)
			env.arena->AddCar(Team::ORANGE);
		env.stateSetter = new ScoringStart(index);
		env.obsBuilder = new DefaultObsPadded(1);
		env.actionParser = index == 4 || index == 6 ? new OverrideParser : new DefaultAction;
		env.terminalConditions = { new StepLimit(index == 7 ? 5 : 1) };
		env.rewards = { { new GoalReward, 1 } };
		env.rewards.front().reachGated = selection == GateSelection::Marked;
		return env;
	};

	RocketForge::LearnerConfig config;
	RocketForge::ApplyVersion1Defaults(config);
	config.numGames = 8;
	config.randomSeed = 42;
	config.sendMetrics = false;
	config.obsStandardization.enabled = true;
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	config.skillTracker.enabled = false;
	config.PPO().useEntropyController.reset();
	config.opponents.trainAgainstRecentVersions = true;
	config.opponents.trainAgainstRecentPercent = 1;
	if (reachEnabled) {
		config.PPO().useReachability.emplace();
		config.PPO().useReachability->gateEnabled = true;
		config.PPO().useReachability->diagnosticInterval = 0;
	} else {
		config.PPO().useReachability.reset();
	}
	config.opponents.recentSampling = RecentOpponentSampling::Hard;
	config.runtime.checkpointFolder.clear();
	config.runtime.recentPolicyVersionsFolder = root / "versions";
	config.runtime.stopAfterIterations = 2;
	config.rollout.timestepsPerIteration = config.rollout.batchSize = config.rollout.microBatchSize = 14;
	config.PPO().epochs = 1;
	config.networks.policy.layerSizes = config.networks.critic.layerSizes = { 8 };
	config.networks.sharedHead.layerSizes = { 8 };
	config.networks.sharedHead.addOutputLayer = false;
	int reports = 0;
	config.runtime.onIterationReport = [&](const Report& report) {
		++reports;
		// Arena 5 trains its solo car. Arena 6 has no focus restriction and trains only the live side.
		EXPECT_EQ(report["Progress/Collected Timesteps"], 16);
		EXPECT_EQ(report["Debug/PFSP Version Samples v1_0"], 14);
		if (reachEnabled)
			EXPECT_TRUE(std::isfinite(report["Reach/Aux Loss"]));
		if (selection == GateSelection::Marked)
			EXPECT_GE(report["Reach/Scored Rows"], config.rollout.timestepsPerIteration);

		if (selection == GateSelection::Empty) {
			EXPECT_FALSE(report.Has("Reach/Scored Rows"));
			EXPECT_EQ(report["Reach/Gated Avg Step Reward"], report["Rewards/Average Step Reward"]);
		}
		// The learner scores 4; arena 7 stays inside the goal across the rollout boundary, so the opponent scores 3, then 2.
		EXPECT_DOUBLE_EQ(report["Opponents/PFSP Goal Share 1v1"], reports == 1 ? 4.0 / 7 : 4.0 / 6);
		EXPECT_EQ(report["Debug/PFSP Eligible Goals"], reports == 1 ? 7 : 6);
	};

	Learner learner(create, config);
	learner.Versions()->AddVersion(learner.TrainingAlgorithm().ClonePolicy(), 0).sourceVersionId = "v1";
	learner.Start();
	ASSERT_EQ(reports, 2);
	learner.SaveStats(root / "stats.json");
	std::ifstream saved(root / "stats.json");
	const auto stats = nlohmann::json::parse(saved);
	EXPECT_EQ(stats.at("obs_stat").at("count"), 32);
	ASSERT_EQ(stats.at("pfsp").at("entries").size(), 1u);
	EXPECT_EQ(stats.at("pfsp").at("entries").at(0).at("observations"), 2);

	auto legacy = stats;
	legacy.erase("pfsp");
	std::ofstream(root / "legacy.json") << legacy;
	learner.LoadStats(root / "legacy.json");
	learner.SaveStats(root / "reset.json");
	std::ifstream reset(root / "reset.json");
	EXPECT_TRUE(nlohmann::json::parse(reset).at("pfsp").at("entries").empty());

	learner.LoadStats(root / "stats.json");
	learner.SaveStats(root / "resumed.json");
	std::ifstream resumed(root / "resumed.json");
	EXPECT_EQ(nlohmann::json::parse(resumed).at("pfsp"), stats.at("pfsp"));
}

TEST(RecentOpponentPfsp, CollectorCreditsPolicyKickoffsFromBothSidesAndExportsOnlyLearnerSamples) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	CheckRecentOpponentCollection(GateSelection::Disabled);
}

TEST(Reachability, RecentOpponentsKeepHindsightWithinTheLivePlayersSegments) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	CheckRecentOpponentCollection(GateSelection::Marked);
}

TEST(ReachGate, EmptySelectionKeepsRewardsAndSkipsScoringWithDiagnosticsOff) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	CheckRecentOpponentCollection(GateSelection::Empty);
}
