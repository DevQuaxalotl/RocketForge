#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>
#include <RocketSim/Includes.h>

#include <cmath>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace RocketSim;

namespace {
	using ModeAndEngine = std::tuple<GameMode, EngineId>;

	constexpr int TEAM_SIZE = 1;

	std::string ModeAndEngineName(const ::testing::TestParamInfo<ModeAndEngine>& info) {
		const auto [mode, engine] = info.param;

		return RocketForge::FormatGameModeName(mode) + (engine == EngineId::V2 ? "V2" : "V3");
	}

	void DriveForward(Arena& arena, int ticks) {
		CarControls controls;
		controls.throttle = 1;
		controls.boost = true;

		for (Car* car : arena._cars)
			car->controls = controls;

		arena.Step(ticks);
	}

	/** Puts one of shootingTeam's cars at speed behind a ball in front of the other team's goal, with the other car out of the way. */
	void PlaceShot(Arena& arena, Team shootingTeam) {
		const float ballDistance = 3000, carGap = 600, carSpeed = 2000;
		const float direction = shootingTeam == Team::BLUE ? 1.0f : -1.0f;

		// v2 freezes a ball that starts with no velocity at all, so it gets a nudge, as Snowday's kickoff does.
		BallState ball = arena.ball->GetState();
		ball.pos.y = direction * ballDistance;
		ball.vel.z = -1;
		arena.ball->SetState(ball);

		for (Car* car : arena._cars) {
			CarState state;
			const bool shoots = car->team == shootingTeam;

			// The other car waits in a corner of the shooter's half.
			state.pos = shoots ? Vec(0, direction * (ballDistance - carGap), RLConst::CAR_SPAWN_REST_Z)
							   : Vec(2500, -direction * 3000, RLConst::CAR_SPAWN_REST_Z);
			state.rotMat = Angle(direction * static_cast<float>(M_PI) / 2, 0, 0).ToRotMat();
			state.isOnGround = true;

			if (shoots)
				state.vel = Vec(0, direction * carSpeed, 0);

			car->SetState(state);
		}
	}

	struct ShotSetter : RLGC::StateSetter {
		void ResetArena(Arena* arena) override { PlaceShot(*arena, Team::BLUE); }
	};

	struct NoObs : RLGC::ObsBuilder {
		RLGC::FList BuildObs(const RLGC::Player&, const RLGC::GameState&) override { return {0}; }
	};

	struct NoControls : RLGC::ActionParser {
		RLGC::Action ParseAction(int, const RLGC::Player&, const RLGC::GameState&) override { return {}; }

		int GetActionAmount() override { return 1; }
	};
}

/** Match starts and goals in the modes that share Soccar's arena but not its ball. */
class GameModeMatches : public ::testing::TestWithParam<ModeAndEngine> {
protected:
	void SetUp() override {
		ROCKETFORGE_REQUIRE_ROCKETSIM();
		ROCKETFORGE_REQUIRE_ENGINE(Engine());
	}

	GameMode Mode() const { return std::get<0>(GetParam()); }

	EngineId Engine() const { return std::get<1>(GetParam()); }

	std::unique_ptr<Arena> MakeArena() const {
		return RocketForge::MakePolicyMatchArena(TEAM_SIZE, CAR_CONFIG_OCTANE, CAR_CONFIG_OCTANE, Engine(), Mode());
	}

	std::vector<RocketForge::PolicyMatchSnapshot> SampleKickoffs() const {
		std::vector<uint64_t> seeds(16);
		std::iota(seeds.begin(), seeds.end(), uint64_t(0));

		return RocketForge::SamplePolicyMatchStartStates(
			RocketForge::PolicyMatchStartType::Kickoff,
			TEAM_SIZE,
			CAR_CONFIG_OCTANE,
			seeds,
			Engine(),
			Mode()
		);
	}
};

/** Every mode whose kickoff depends on more than where the ball and cars start. */
class GameModeKickoffs : public GameModeMatches {
protected:
	void SetUp() override {
		GameModeMatches::SetUp();
		if (IsSkipped())
			return;

		if (Mode() == GameMode::HOOPS)
			ROCKETFORGE_REQUIRE_HOOPS_MESHES();
	}
};

TEST_P(GameModeKickoffs, ReplayTheSameInAnArenaThatAlreadyPlayed) {
	const int playedTicks = 200;
	const int replayTicks = 60;
	const float tolerance = 1.0f;

	// A ball in the middle of a Heatseeker rally, which a new game must not inherit
	BallState rallyBall;
	rallyBall.pos = Vec(500, 1000, 600);
	rallyBall.vel = Vec(300, 2000, 100);
	rallyBall.angVel = Vec(1, 2, 3);
	rallyBall.hsInfo.yTargetDir = 1;
	rallyBall.hsInfo.curTargetSpeed = 4000;
	rallyBall.hsInfo.timeSinceHit = 0.5f;

	const std::unique_ptr<Arena> reused = MakeArena();
	reused->ResetToRandomKickoff();

	for (const RocketForge::PolicyMatchSnapshot& start : SampleKickoffs()) {
		const std::unique_ptr<Arena> fresh = MakeArena();
		reused->ball->SetState(rallyBall);
		DriveForward(*reused, playedTicks);

		for (Arena* arena : {fresh.get(), reused.get()}) {
			RocketForge::ApplyPolicyMatchSnapshot(arena, start);
			DriveForward(*arena, replayTicks);
		}

		const RocketForge::PolicyMatchSnapshot expected = RocketForge::CapturePolicyMatchSnapshot(fresh.get());
		const RocketForge::PolicyMatchSnapshot actual = RocketForge::CapturePolicyMatchSnapshot(reused.get());

		EXPECT_LT(actual.ball.pos.Dist(expected.ball.pos), tolerance);
		EXPECT_EQ(actual.ball.hsInfo.yTargetDir, expected.ball.hsInfo.yTargetDir);
		EXPECT_FLOAT_EQ(actual.ball.hsInfo.curTargetSpeed, expected.ball.hsInfo.curTargetSpeed);
		EXPECT_FLOAT_EQ(actual.ball.hsInfo.timeSinceHit, expected.ball.hsInfo.timeSinceHit);
		ASSERT_EQ(actual.cars.size(), expected.cars.size());

		for (size_t i = 0; i < actual.cars.size(); i++)
			EXPECT_LT(actual.cars[i].state.pos.Dist(expected.cars[i].state.pos), tolerance);
	}
}

TEST_P(GameModeMatches, KickoffsUseTheModesOwnBall) {
	bool towardBlue = false, towardOrange = false;

	for (const RocketForge::PolicyMatchSnapshot& start : SampleKickoffs()) {
		if (Mode() == GameMode::HEATSEEKER) {
			// Heatseeker serves the ball to one side, so a fair matchup needs both serves and a side swap.
			(start.ball.pos.y < 0 ? towardBlue : towardOrange) = true;
			EXPECT_GT(start.ball.vel.z, 0);
			continue;
		}

		const int settleTicks = 240;
		const float puckRestHeight = RLConst::Snowday::PUCK_HEIGHT / 2;
		const float tolerance = 10.0f; // Far below the roughly 60 uu between a resting puck and a resting Soccar ball

		const std::unique_ptr<Arena> arena = MakeArena();
		RocketForge::ApplyPolicyMatchSnapshot(arena.get(), start);
		arena->Step(settleTicks);
		EXPECT_NEAR(arena->ball->GetState().pos.z, puckRestHeight, tolerance);
	}

	if (Mode() == GameMode::HEATSEEKER) {
		EXPECT_TRUE(towardBlue);
		EXPECT_TRUE(towardOrange);
	}
}

/** Demolished cars respawn at random spots, which a repeated game has to repeat. */
TEST(PolicyMatchStarts, ReplayedStartsRepeatTheirRespawns) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_ENGINE(EngineId::V3);

	const std::vector<uint64_t> seeds = {0, 1, 2, 3, 4, 5};
	const std::vector<RocketForge::PolicyMatchSnapshot> starts = RocketForge::SamplePolicyMatchStartStates(
		RocketForge::PolicyMatchStartType::Kickoff,
		TEAM_SIZE,
		CAR_CONFIG_OCTANE,
		seeds,
		EngineId::V3,
		GameMode::SOCCAR
	);

	// Demolishes every car a few times over and lists where each one came back.
	const auto respawnSpots = [](Arena& arena, const RocketForge::PolicyMatchSnapshot& start) {
		const int demolitions = 6;
		const int respawnTicks = 2;
		RocketForge::ApplyPolicyMatchSnapshot(&arena, start);
		std::vector<float> spots;

		for (int i = 0; i < demolitions; i++) {
			for (Car* car : arena.GetCars()) {
				CarState demolished = car->GetState();
				demolished.isDemoed = true;
				demolished.demoRespawnTimer = arena.tickTime;
				car->SetState(demolished);
			}

			arena.Step(respawnTicks);

			for (Car* car : arena.GetCars()) {
				EXPECT_FALSE(car->GetState().isDemoed);
				spots.push_back(std::round(car->GetState().pos.x));
			}
		}

		return spots;
	};

	const std::unique_ptr<Arena> first =
		RocketForge::MakePolicyMatchArena(TEAM_SIZE, CAR_CONFIG_OCTANE, CAR_CONFIG_OCTANE, EngineId::V3, GameMode::SOCCAR);
	const std::unique_ptr<Arena> second =
		RocketForge::MakePolicyMatchArena(TEAM_SIZE, CAR_CONFIG_OCTANE, CAR_CONFIG_OCTANE, EngineId::V3, GameMode::SOCCAR);

	// The second arena plays the starts in the other order, so its generator is elsewhere before each one.
	std::vector<std::vector<float>> firstSpots, secondSpots;
	for (const RocketForge::PolicyMatchSnapshot& start : starts)
		firstSpots.push_back(respawnSpots(*first, start));

	for (size_t i = starts.size(); i > 0; i--)
		secondSpots.insert(secondSpots.begin(), respawnSpots(*second, starts[i - 1]));

	EXPECT_EQ(firstSpots, secondSpots);

	const std::set<std::vector<float>> different(firstSpots.begin(), firstSpots.end());
	EXPECT_GT(different.size(), 1u);
}

TEST_P(GameModeMatches, EitherTeamCanScoreFromATouch) {
	const int maxTicks = 600;

	for (const Team shootingTeam : {Team::BLUE, Team::ORANGE}) {
		SCOPED_TRACE(shootingTeam == Team::BLUE ? "blue shoots" : "orange shoots");

		const std::unique_ptr<Arena> arena = MakeArena();
		PlaceShot(*arena, shootingTeam);

		for (int tick = 0; tick < maxTicks && !arena->IsBallScored(); tick++)
			arena->Step(1);

		ASSERT_TRUE(arena->IsBallScored());

		const BallState scored = arena->ball->GetState();
		EXPECT_EQ(RS_OPPOSITE_TEAM(RS_TEAM_FROM_Y(scored.pos.y)), shootingTeam);

		if (Mode() == GameMode::HEATSEEKER)
			EXPECT_EQ(scored.hsInfo.yTargetDir, shootingTeam == Team::BLUE ? 1.0f : -1.0f);
	}
}

TEST_P(GameModeMatches, TrainingCreditsTheScorer) {
	const int maxSteps = 100;
	const bool async = false;

	RLGC::EnvSetConfig config = {};
	config.numArenas = 1;
	config.tickSkip = 8;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, static_cast<uint8_t>(Mode()));
	config.envCreateFn = [this](int, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult result = {};
		result.arena = MakeArena().release();
		result.obsBuilder = new NoObs;
		result.actionParser = new NoControls;
		result.stateSetter = new ShotSetter;
		return result;
	};

	RLGC::EnvSet envSet(config);
	const RLGC::GameState& state = envSet.state.gameStates[0];

	for (int step = 0; step < maxSteps && !state.goalScored; step++)
		envSet.StepSecondHalf(RLGC::IList(envSet.state.numPlayers, 0), async);

	ASSERT_TRUE(state.goalScored);
	for (const RLGC::Player& player : state.players)
		EXPECT_EQ(player.eventState.goal, player.team == Team::BLUE);
}

INSTANTIATE_TEST_SUITE_P(
	ModesAndEngines,
	GameModeMatches,
	::testing::Combine(::testing::Values(GameMode::SNOWDAY, GameMode::HEATSEEKER), ::testing::Values(EngineId::V2, EngineId::V3)),
	ModeAndEngineName
);

INSTANTIATE_TEST_SUITE_P(
	ModesAndEngines,
	GameModeKickoffs,
	::testing::Combine(
		::testing::Values(GameMode::HOOPS, GameMode::SNOWDAY, GameMode::HEATSEEKER),
		::testing::Values(EngineId::V2, EngineId::V3)
	),
	ModeAndEngineName
);
