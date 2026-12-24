#include "TestSupport.h"
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Opponents/OpponentArenas.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Versions/PolicyVersionManager.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>

using namespace RocketForge;
using namespace RLGC;

namespace {
	std::vector<ArenaFormat> SameFormat(int arenas, int blue, int orange, bool focus = false) {
		return std::vector<ArenaFormat>(arenas, ArenaFormat{ blue, orange, focus });
	}

	int CountOpponentArenas(const std::vector<uint8_t>& opponentArenas, size_t begin = 0, size_t end = SIZE_MAX) {
		int count = 0;
		for (size_t index = begin; index < std::min(end, opponentArenas.size()); index++)
			count += opponentArenas[index];
		return count;
	}

	/** The share of learner samples that face an opponent: an opponent arena trains n/2 of its n cars, self-play all n. */
	double OpponentSampleShare(const std::vector<ArenaFormat>& arenas, const std::vector<uint8_t>& opponentArenas) {
		double opponentSamples = 0, samples = 0;
		for (size_t index = 0; index < arenas.size(); index++) {
			const double cars = arenas[index].blue + arenas[index].orange;
			if (opponentArenas[index]) {
				opponentSamples += cars / 2;
				samples += cars / 2;
			} else {
				samples += cars;
			}
		}

		return opponentSamples / samples;
	}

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

	/** Runs 3 iterations over 4 arenas of 1v1 with short episodes, against a pool of one recent version unless addVersion is false. */
	std::vector<double> RollingRecentFractions(float recentPercent, bool addVersion) {
		const auto root = RocketForgeTests::TestTempDir("opponent-arena-roles");
		auto create = [](int, const EnvCreateConfig&) {
			EnvCreateResult env{};
			env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
			env.arena->AddCar(Team::BLUE);
			env.arena->AddCar(Team::ORANGE);
			env.stateSetter = new KickoffState();
			env.obsBuilder = new DefaultObsPadded(1);
			env.actionParser = new DefaultAction;
			env.terminalConditions = { new StepLimit(3) };
			env.rewards = { { new GoalReward, 1 } };
			return env;
		};

		RocketForge::LearnerConfig config;
		RocketForge::ApplyVersion1Defaults(config);
		config.numGames = 4;
		config.randomSeed = 7;
		config.sendMetrics = false;
		config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
		config.skillTracker.enabled = false;
		config.PPO().useEntropyController.reset();
		config.critic.networkCount = 1;
		config.policyUpdate.useFisherPenalty.reset();
		config.opponents.trainAgainstRecentVersions = true;
		config.opponents.trainAgainstRecentPercent = recentPercent;
		config.runtime.checkpointFolder.clear();
		config.runtime.recentPolicyVersionsFolder = root / "versions";
		config.runtime.stopAfterIterations = 3;
		config.rollout.timestepsPerIteration = config.rollout.batchSize = config.rollout.microBatchSize = 24;
		config.PPO().epochs = 1;
		config.networks.policy.layerSizes = config.networks.critic.layerSizes = { 8 };
		config.networks.sharedHead.layerSizes = { 8 };
		config.networks.sharedHead.addOutputLayer = false;

		std::vector<double> fractions;
		config.runtime.onIterationReport = [&](const Report& report) { fractions.push_back(report["Opponents/Recent Sample Fraction"]); };

		Learner learner(create, config);
		if (addVersion)
			learner.Versions()->AddVersion(learner.TrainingAlgorithm().ClonePolicy(), 0).sourceVersionId = "v1";
		learner.Start();
		return fractions;
	}
}

TEST(OpponentArenaRoles, ApportionsAcrossGroups) {
	const OpponentShares recentOnly = OpponentShares::FromConfig(0.3f, 0.f);

	const std::vector<uint8_t> single = AllocateOpponentArenas(SameFormat(16, 1, 1), recentOnly, 0);
	EXPECT_EQ(CountOpponentArenas(single), 7);

	// 8 arenas over three team sizes: rounding each group alone would leave almost no opponents.
	std::vector<ArenaFormat> mixed = SameFormat(4, 1, 1);
	for (const ArenaFormat& format : SameFormat(2, 2, 2))
		mixed.push_back(format);
	for (const ArenaFormat& format : SameFormat(2, 3, 3))
		mixed.push_back(format);

	const std::vector<uint8_t> opponentArenas = AllocateOpponentArenas(mixed, recentOnly, 0);
	const double exactArenas = 8 * 2 * 0.3 / 1.3;
	EXPECT_NEAR(CountOpponentArenas(opponentArenas), exactArenas, 1.0);

	// One arena more or less moves the share by at most what one arena's cars are worth.
	EXPECT_NEAR(OpponentSampleShare(mixed, opponentArenas), 0.3, 0.12);
}

TEST(OpponentArenaRoles, SmallShareGetsOneArenaPerGroup) {
	const OpponentShares small = OpponentShares::FromConfig(0.02f, 0.f);
	EXPECT_EQ(CountOpponentArenas(AllocateOpponentArenas(SameFormat(8, 1, 1), small, 0)), 1);

	std::vector<ArenaFormat> mixed = SameFormat(6, 1, 1);
	for (const ArenaFormat& format : SameFormat(2, 2, 2))
		mixed.push_back(format);

	const std::vector<uint8_t> opponentArenas = AllocateOpponentArenas(mixed, OpponentShares::FromConfig(0.05f, 0.f), 0);
	EXPECT_EQ(CountOpponentArenas(opponentArenas, 0, 6), 1);
	EXPECT_EQ(CountOpponentArenas(opponentArenas, 6, 8), 1);

	EXPECT_EQ(CountOpponentArenas(AllocateOpponentArenas(SameFormat(8, 1, 1), OpponentShares::FromConfig(0.f, 0.f), 0)), 0);
}

TEST(OpponentArenaRoles, OpponentArenasSpreadOverGroup) {
	const std::vector<uint8_t> opponentArenas = AllocateOpponentArenas(SameFormat(8, 1, 1), OpponentShares::FromConfig(0.2f, 0.f), 0);

	std::vector<int> indices;
	for (int index = 0; index < 8; index++)
		if (opponentArenas[index])
			indices.push_back(index);

	ASSERT_EQ(indices.size(), 3u);
	EXPECT_NE(indices[0] + 1, indices[1]);
	EXPECT_NE(indices[1] + 1, indices[2]);
}

TEST(OpponentArenaRoles, IncompatibleStaticGroupGetsNoStaticShare) {
	const OpponentShares staticOnly = OpponentShares::FromConfig(0.f, 0.4f);

	std::vector<ArenaFormat> arenas = SameFormat(8, 1, 1);
	for (const ArenaFormat& format : SameFormat(8, 3, 3))
		arenas.push_back(format);

	const std::vector<uint8_t> opponentArenas = AllocateOpponentArenas(arenas, staticOnly, 1);
	EXPECT_GT(CountOpponentArenas(opponentArenas, 0, 8), 0);
	EXPECT_EQ(CountOpponentArenas(opponentArenas, 8, 16), 0);
}

TEST(OpponentArenaRoles, OneSidedAndFocusArenasStayOutOfTheAllocation) {
	std::vector<ArenaFormat> arenas = SameFormat(4, 1, 0);
	for (const ArenaFormat& format : SameFormat(4, 1, 1, true))
		arenas.push_back(format);

	EXPECT_EQ(CountOpponentArenas(AllocateOpponentArenas(arenas, OpponentShares::FromConfig(1.f, 0.f), 0)), 0);
}

TEST(OpponentArenas, CountsSidesThatCanPlay) {
	struct Case {
		const char* label;
		int blue, orange;
		OpponentSides sides;
		double columns;
	};

	// Each team draw is equally likely: the learner's team trains where an opponent can play the other side, all cars where none can.
	const Case cases[] = {
		{ "1v1, both sides", 1, 1, { true, true }, 1 },
		{ "1v2, both sides", 1, 2, { true, true }, 1.5 },
		{ "1v2, smaller side only", 1, 2, { true, false }, 2.5 },
		{ "1v2, neither side", 1, 2, { false, false }, 3 },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		EXPECT_DOUBLE_EQ(CountTrainedColumns({ { testCase.blue, testCase.orange, false } }, { testCase.sides }), testCase.columns);
	}
}

TEST(OpponentArenas, AllocationHitsTheShareWithOneSideUsable) {
	// A static opponent fits only the 1-car team: an opponent arena faces it in the draws where the learner has 2 cars,
	// and trains all 3 cars in the others, so it trains 2.5 columns of which 1 faces an opponent.
	const std::vector<ArenaFormat> arenas = SameFormat(40, 1, 2);
	const int opponentArenas = CountOpponentArenas(AllocateOpponentArenas(arenas, OpponentShares::FromConfig(0.f, 0.3f), 1));

	const double share = opponentArenas * 1.0 / ((40 - opponentArenas) * 3.0 + opponentArenas * 2.5);
	const double oneArena = 1.0 / (40 * 2.5);
	EXPECT_NEAR(share, 0.3, oneArena);
}

TEST(OpponentArenas, FocusChanceSkipsUnusableStatics) {
	// With no static opponent for this focus arena, only the recent share of 0.2 gives it an opponent.
	const OpponentShares shares = OpponentShares::FromConfig(0.2f, 0.3f);
	EXPECT_EQ(ChooseOpponentKind(0.25f, true, false, shares, false, true), OpponentChoice::SELF_PLAY);
	EXPECT_EQ(ChooseOpponentKind(0.1f, true, false, shares, false, true), OpponentChoice::RECENT);
	EXPECT_EQ(ChooseOpponentKind(0.25f, true, false, shares, true, true), OpponentChoice::STATIC);
}

TEST(OpponentArenaRoles, KindDrawnPerEpisode) {
	const OpponentShares shares = OpponentShares::FromConfig(0.2f, 0.1f);

	struct Case {
		const char* label;
		float roll;
		bool focusArena, opponentArena, staticUsable, recentUsable;
		OpponentChoice expected;
	};

	// In an opponent arena the roll picks the kind (static below 1/3); a focus arena first needs a roll below f = 0.3.
	const Case cases[] = {
		{ "self-play arena", 0.1f, false, false, true, true, OpponentChoice::SELF_PLAY },
		{ "opponent arena, static roll", 0.2f, false, true, true, true, OpponentChoice::STATIC },
		{ "opponent arena, recent roll", 0.5f, false, true, true, true, OpponentChoice::RECENT },
		{ "static incompatible falls to recent", 0.2f, false, true, false, true, OpponentChoice::RECENT },
		{ "empty recent pool falls to static", 0.5f, false, true, true, false, OpponentChoice::STATIC },
		{ "nothing usable is self-play", 0.5f, false, true, false, false, OpponentChoice::SELF_PLAY },
		{ "focus arena above f", 0.4f, true, false, true, true, OpponentChoice::SELF_PLAY },
		{ "focus arena, static", 0.05f, true, false, true, true, OpponentChoice::STATIC },
		{ "focus arena, recent", 0.25f, true, false, true, true, OpponentChoice::RECENT },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		EXPECT_EQ(ChooseOpponentKind(testCase.roll, testCase.focusArena, testCase.opponentArena, shares, testCase.staticUsable, testCase.recentUsable),
			testCase.expected);
	}
}

TEST(OpponentArenaRoles, FocusArenaRollsPerEpisode) {
	const OpponentShares shares = OpponentShares::FromConfig(0.3f, 0.f);
	int opponents = 0;
	const int episodes = 1000;
	for (int episode = 0; episode < episodes; episode++) {
		const float roll = (episode + 0.5f) / episodes;
		opponents += ChooseOpponentKind(roll, true, false, shares, false, true) != OpponentChoice::SELF_PLAY;
	}

	EXPECT_EQ(opponents, 300);
}

TEST(OpponentArenaRoles, PfspFormatsFollowRoles) {
	std::vector<ArenaFormat> arenas = SameFormat(2, 1, 1);
	arenas.push_back({ 2, 1, false });
	arenas.push_back({ 1, 1, true });
	const std::vector<uint8_t> opponentArenas = { 1, 0, 1, 1 };

	const std::map<PfspTeamSizes, int> formats = CountPfspFormats(arenas, &opponentArenas);
	const std::map<PfspTeamSizes, int> expected = { { { 1, 1 }, 2 }, { { 2, 1 }, 1 }, { { 1, 2 }, 1 } };
	EXPECT_EQ(formats, expected);

	const std::map<PfspTeamSizes, int> everyArena = { { { 1, 1 }, 6 }, { { 2, 1 }, 1 }, { { 1, 2 }, 1 } };
	EXPECT_EQ(CountPfspFormats(arenas, nullptr), everyArena);
}

TEST(OpponentArenaRoles, RolesStayFixedAcrossEpisodes) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	// 4 arenas at 0.3 recent: 2·0.3·4/1.3 = 1.85, so 2 opponent arenas, which train 2 of every 6 learner samples on every step.
	for (double fraction : RollingRecentFractions(0.3f, true))
		EXPECT_NEAR(fraction, 1.0 / 3, 1e-6);
}

TEST(OpponentArenaRoles, EmptyPoolFallsBackToSelfPlay) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	for (double fraction : RollingRecentFractions(0.3f, false))
		EXPECT_EQ(fraction, 0);
}
