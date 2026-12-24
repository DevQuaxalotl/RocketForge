#include <gtest/gtest.h>
#include "TestSupport.h"

#include <SimulationAnalysis/SnapshotReplay.h>

#include <RocketSim/Arena.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

using namespace RocketForge::SimulationAnalysis;

namespace
{
	/** A snapshot of a one-car v2 arena with its engine key removed, as snapshots saved before the key existed read. */
	std::string SnapshotWithoutEngine()
	{
		RocketSim::ArenaConfig config = {};
		config.engine = RocketSim::EngineId::V2;
		std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR, config));
		arena->AddCar(RocketSim::Team::BLUE);
		std::string snapshot = SerializeGameStateSnapshot(RLGC::GameState(arena.get()));

		const std::string key = ";engine=2";
		snapshot.erase(snapshot.find(key), key.size());
		return snapshot;
	}
}

TEST(SnapshotReplay, SnapshotsRecordTheirArenasEngine)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	RocketSim::ArenaConfig config = {};
	config.engine = RocketSim::EngineId::V2;
	std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR, config));
	arena->AddCar(RocketSim::Team::BLUE);

	const std::string snapshot = SerializeGameStateSnapshot(RLGC::GameState(arena.get()));
	EXPECT_NE(snapshot.find(";engine=2;"), std::string::npos) << snapshot;

	RocketSim::EngineId engine = RocketSim::EngineId::V3;
	ParseGameStateSnapshot(snapshot, std::nullopt, engine);
	EXPECT_EQ(engine, RocketSim::EngineId::V2);
}

TEST(SnapshotReplay, SnapshotsWithoutAnEngineUseTheAgentsEngineOrThrow)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const std::string snapshot = SnapshotWithoutEngine();
	ASSERT_EQ(snapshot.find("engine="), std::string::npos);

	RocketSim::EngineId engine = RocketSim::EngineId::V2;
	ParseGameStateSnapshot(snapshot, RocketSim::EngineId::V3, engine);
	EXPECT_EQ(engine, RocketSim::EngineId::V3);

	EXPECT_THROW(ParseGameStateSnapshot(snapshot, std::nullopt, engine), std::runtime_error);
}

TEST(SnapshotReplay, DropshotSnapshotsKeepTheFloorAndTheBallsCharge) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_ENGINE(RocketSim::EngineId::V3);
	ROCKETFORGE_REQUIRE_DROPSHOT_MESHES();

	RocketSim::ArenaConfig config = {};
	config.engine = RocketSim::EngineId::V3;
	const std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::DROPSHOT, config));
	RocketSim::Car* car = arena->AddCar(RocketSim::Team::BLUE);
	const int elapsedTicks = 200;
	arena->Step(elapsedTicks);

	RocketSim::DropshotTilesState floor = {};
	floor.states[0][5].damageState = RocketSim::DropshotTileState::STATE_DAMAGED;
	floor.states[1][40].damageState = RocketSim::DropshotTileState::STATE_BROKEN;
	arena->SetDropshotTilesState(floor);

	RocketSim::BallState ball;
	ball.pos = RocketSim::Vec(300, 400, 900);
	ball.dsInfo.chargeLevel = 3;
	ball.dsInfo.accumulatedHitForce = 1234.5f;
	ball.dsInfo.yTargetDir = -1;
	ball.dsInfo.hasDamaged = true;
	ball.dsInfo.lastDamageTick = elapsedTicks - 5;
	arena->ball->SetState(ball);

	const RLGC::GameState recorded(arena.get());
	const std::string snapshot = SerializeGameStateSnapshot(recorded);

	SnapshotReplaySeed seed = {};
	seed.state = ParseGameStateSnapshot(snapshot, std::nullopt, seed.engine);
	seed.tracedCarId = car->id;
	EXPECT_EQ(seed.state.dropshotTiles, recorded.dropshotTiles);
	EXPECT_EQ(seed.state.dropshotTilesInv, recorded.dropshotTilesInv);

	RocketSim::Car* tracedCar = nullptr;
	const std::unique_ptr<RocketSim::Arena> replay = BuildArenaFromSnapshot(seed, car->config, tracedCar);
	EXPECT_EQ(RLGC::GameState(replay.get()).dropshotTiles, recorded.dropshotTiles);

	const RocketSim::BallState::DropshotInfo restored = replay->ball->GetState().dsInfo;
	EXPECT_EQ(restored.chargeLevel, ball.dsInfo.chargeLevel);
	EXPECT_FLOAT_EQ(restored.accumulatedHitForce, ball.dsInfo.accumulatedHitForce);
	EXPECT_EQ(restored.yTargetDir, ball.dsInfo.yTargetDir);
	EXPECT_TRUE(restored.hasDamaged);
	EXPECT_EQ(restored.lastDamageTick, ball.dsInfo.lastDamageTick);

	// Version 2 had no floor, so its Dropshot snapshots are refused instead of replaying on a new one.
	std::string old = snapshot;
	old.replace(old.find("v=3"), 3, "v=2");
	EXPECT_THROW(ParseGameStateSnapshot(old, std::nullopt, seed.engine), std::runtime_error);
}

TEST(SnapshotReplay, VersionTwoSoccarSnapshotsStillLoad) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	RocketSim::ArenaConfig config = {};
	config.engine = RocketSim::EngineId::V2;
	const std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR, config));
	arena->AddCar(RocketSim::Team::BLUE);
	std::string snapshot = SerializeGameStateSnapshot(RLGC::GameState(arena.get()));

	// Turns it into what version 2 wrote: no ball_mode or tiles section.
	snapshot.replace(snapshot.find("v=3"), 3, "v=2");
	const size_t modeStart = snapshot.find(";ball_mode=");
	snapshot.erase(modeStart, snapshot.find(";pads=") - modeStart);

	RocketSim::EngineId engine = RocketSim::EngineId::V3;
	const RLGC::GameState state = ParseGameStateSnapshot(snapshot, std::nullopt, engine);
	EXPECT_EQ(engine, RocketSim::EngineId::V2);
	EXPECT_EQ(state.players.size(), 1u);
	EXPECT_TRUE(state.dropshotTiles.empty());
}
