#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>
#include <RLGymCPP/StateSetters/ArenaSnapshot.h>
#include <RLGymCPP/StateSetters/KickoffState.h>

#include <bit>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace RocketSim;

namespace {
	/** Field names where two values differ in any bit, so -0 and 0 or two NaNs with different payloads count as different. */
	struct Differences {
		std::vector<std::string> fields;

		void Check(const std::string& name, float a, float b) {
			if (std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b))
				fields.push_back(name);
		}

		void Check(const std::string& name, const Vec& a, const Vec& b) {
			Check(name + ".x", a.x, b.x);
			Check(name + ".y", a.y, b.y);
			Check(name + ".z", a.z, b.z);
		}

		void Check(const std::string& name, const RotMat& a, const RotMat& b) {
			Check(name + ".forward", a.forward, b.forward);
			Check(name + ".right", a.right, b.right);
			Check(name + ".up", a.up, b.up);
		}

		template <typename T>
		void CheckExact(const std::string& name, const T& a, const T& b) {
			if (a != b)
				fields.push_back(name);
		}

		void CheckPhys(const std::string& prefix, const PhysState& a, const PhysState& b) {
			Check(prefix + "pos", a.pos, b.pos);
			Check(prefix + "rotMat", a.rotMat, b.rotMat);
			Check(prefix + "vel", a.vel, b.vel);
			Check(prefix + "angVel", a.angVel, b.angVel);
		}

		void CheckControls(const std::string& prefix, const CarControls& a, const CarControls& b) {
			Check(prefix + "throttle", a.throttle, b.throttle);
			Check(prefix + "steer", a.steer, b.steer);
			Check(prefix + "pitch", a.pitch, b.pitch);
			Check(prefix + "yaw", a.yaw, b.yaw);
			Check(prefix + "roll", a.roll, b.roll);
			CheckExact(prefix + "boost", a.boost, b.boost);
			CheckExact(prefix + "jump", a.jump, b.jump);
			CheckExact(prefix + "handbrake", a.handbrake, b.handbrake);
		}

		/**
		 * Every CarState field but tickCountSinceUpdate, which counts ticks since the last SetState.
		 * expected's hit ticks are compared shifted by tickShift, the destination arena's lead in tick count.
		 */
		void CheckCar(const std::string& prefix, const CarState& actual, const CarState& expected, uint64_t tickShift) {
			CheckPhys(prefix, actual, expected);
			CheckExact(prefix + "isOnGround", actual.isOnGround, expected.isOnGround);
			CheckExact(prefix + "wasOnGroundDuringStep", actual.wasOnGroundDuringStep, expected.wasOnGroundDuringStep);
			CheckExact(prefix + "groundContactGraceUsed", actual.groundContactGraceUsed, expected.groundContactGraceUsed);
			CheckExact(prefix + "obsOnGround", actual.obsOnGround, expected.obsOnGround);
			for (int wheel = 0; wheel < 4; wheel++)
				CheckExact(
					prefix + "wheelsWithContact" + std::to_string(wheel),
					actual.wheelsWithContact[wheel],
					expected.wheelsWithContact[wheel]
				);

			CheckExact(prefix + "hasJumped", actual.hasJumped, expected.hasJumped);
			CheckExact(prefix + "hasDoubleJumped", actual.hasDoubleJumped, expected.hasDoubleJumped);
			CheckExact(prefix + "hasFlipped", actual.hasFlipped, expected.hasFlipped);
			Check(prefix + "flipRelTorque", actual.flipRelTorque, expected.flipRelTorque);
			Check(prefix + "jumpTime", actual.jumpTime, expected.jumpTime);
			Check(prefix + "flipTime", actual.flipTime, expected.flipTime);
			CheckExact(prefix + "isFlipping", actual.isFlipping, expected.isFlipping);
			CheckExact(prefix + "isJumping", actual.isJumping, expected.isJumping);
			Check(prefix + "airTime", actual.airTime, expected.airTime);
			Check(prefix + "airTimeSinceJump", actual.airTimeSinceJump, expected.airTimeSinceJump);

			Check(prefix + "boost", actual.boost, expected.boost);
			Check(prefix + "timeSinceBoosted", actual.timeSinceBoosted, expected.timeSinceBoosted);
			CheckExact(prefix + "isBoosting", actual.isBoosting, expected.isBoosting);
			Check(prefix + "boostingTime", actual.boostingTime, expected.boostingTime);
			CheckExact(prefix + "isSupersonic", actual.isSupersonic, expected.isSupersonic);
			Check(prefix + "supersonicTime", actual.supersonicTime, expected.supersonicTime);
			Check(prefix + "handbrakeVal", actual.handbrakeVal, expected.handbrakeVal);
			CheckExact(prefix + "isAutoFlipping", actual.isAutoFlipping, expected.isAutoFlipping);
			Check(prefix + "autoFlipTimer", actual.autoFlipTimer, expected.autoFlipTimer);
			Check(prefix + "autoFlipTorqueScale", actual.autoFlipTorqueScale, expected.autoFlipTorqueScale);

			CheckExact(prefix + "worldContact.hasContact", actual.worldContact.hasContact, expected.worldContact.hasContact);
			Check(prefix + "worldContact.contactNormal", actual.worldContact.contactNormal, expected.worldContact.contactNormal);
			CheckExact(prefix + "carContact.otherCarID", actual.carContact.otherCarID, expected.carContact.otherCarID);
			Check(prefix + "carContact.cooldownTimer", actual.carContact.cooldownTimer, expected.carContact.cooldownTimer);
			CheckExact(prefix + "isDemoed", actual.isDemoed, expected.isDemoed);
			Check(prefix + "demoRespawnTimer", actual.demoRespawnTimer, expected.demoRespawnTimer);

			const BallHitInfo& hit = actual.ballHitInfo;
			const BallHitInfo& expectedHit = expected.ballHitInfo;
			const auto shifted = [tickShift](uint64_t tick) { return tick == ~0ull ? tick : tick + tickShift; };
			CheckExact(prefix + "ballHitInfo.isValid", hit.isValid, expectedHit.isValid);
			Check(prefix + "ballHitInfo.relativePosOnBall", hit.relativePosOnBall, expectedHit.relativePosOnBall);
			Check(prefix + "ballHitInfo.ballPos", hit.ballPos, expectedHit.ballPos);
			Check(prefix + "ballHitInfo.extraHitVel", hit.extraHitVel, expectedHit.extraHitVel);
			CheckExact(prefix + "ballHitInfo.tickCountWhenHit", hit.tickCountWhenHit, shifted(expectedHit.tickCountWhenHit));
			const uint64_t expectedExtraImpulseTick =
				expectedHit.tickCountWhenExtraImpulseApplied == 0 ? 0 : shifted(expectedHit.tickCountWhenExtraImpulseApplied);
			CheckExact(
				prefix + "ballHitInfo.tickCountWhenExtraImpulseApplied",
				hit.tickCountWhenExtraImpulseApplied,
				expectedExtraImpulseTick
			);

			CheckControls(prefix + "lastControls.", actual.lastControls, expected.lastControls);
			CheckExact(prefix + "jumpResetBlockTicks", actual.jumpResetBlockTicks, expected.jumpResetBlockTicks);
		}

		/** The ball, every car and every pad of two arenas with the same cars in the same order. */
		void CheckArena(Arena& actual, Arena& expected, uint64_t tickShift) {
			CheckExact("tickCount", actual.tickCount, expected.tickCount + tickShift);
			CheckPhys("ball.", actual.ball->GetState(), expected.ball->GetState());

			for (size_t i = 0; i < actual._cars.size(); i++) {
				const std::string prefix = "car" + std::to_string(i) + ".";
				CheckCar(prefix, actual._cars[i]->GetState(), expected._cars[i]->GetState(), tickShift);
				CheckControls(prefix + "controls.", actual._cars[i]->controls, expected._cars[i]->controls);
			}

			for (size_t i = 0; i < actual._boostPads.size(); i++) {
				const BoostPadState pad = actual._boostPads[i]->GetState(), expectedPad = expected._boostPads[i]->GetState();
				const std::string prefix = "pad" + std::to_string(i) + ".";
				CheckExact(prefix + "isActive", pad.isActive, expectedPad.isActive);
				Check(prefix + "cooldown", pad.cooldown, expectedPad.cooldown);
			}
		}

		std::string Describe() const {
			std::string text;
			for (const std::string& field : fields)
				text += field + " ";
			return text;
		}
	};

	/** A grounded car's reset that leaves it in the air with its flip available again, mid-way through other timers. */
	CarState MakeFlipResetCar() {
		CarState state;
		state.pos = Vec(-300, 200, 900);
		state.rotMat = RotMat::LookAt(Vec(0.6f, 0.8f, 0), Vec(0, 0, 1));
		state.vel = Vec(350, 900, 120);
		state.angVel = Vec(0.4f, -0.3f, 0.2f);
		state.isOnGround = false;
		state.obsOnGround = false;
		state.wasOnGroundDuringStep = false;
		state.hasJumped = true;
		state.hasDoubleJumped = false;
		state.hasFlipped = false;
		state.airTime = 1.7f;
		state.airTimeSinceJump = 0.4f;
		state.flipTime = 0.21f;
		state.flipRelTorque = Vec(0.3f, -0.6f, 0);
		state.autoFlipTimer = 0.15f;
		state.autoFlipTorqueScale = 0.8f;
		state.boost = 47.5f;
		state.timeSinceBoosted = 0.6f;
		state.lastControls.throttle = 0.5f;
		state.lastControls.pitch = 0.25f;
		state.lastControls.boost = true;
		return state;
	}

	/** Gives every snapshot test two arenas of the engine under test, the same cars in the same order. */
	class ArenaSnapshotEngines : public ::testing::TestWithParam<EngineId> {
	protected:
		void SetUp() override {
			ROCKETFORGE_REQUIRE_ROCKETSIM();
			ROCKETFORGE_REQUIRE_ENGINE(GetParam());
		}

		std::unique_ptr<Arena> MakeArena() {
			ArenaConfig config;
			config.engine = GetParam();
			std::unique_ptr<Arena> arena(Arena::Create(GameMode::SOCCAR, config));
			arena->AddCar(Team::BLUE);
			arena->AddCar(Team::ORANGE);
			return arena;
		}
	};

	/** Maps each action index to fixed controls, so a script of indices drives, boosts, jumps and flips. */
	struct ScriptedActionParser : RLGC::ActionParser {
		std::vector<RLGC::Action> actions = {
			{1, 0, 0, 0, 0, 0, 1, 0}, // boost forward
			{1, 1, 0, 0, 0, 0, 0, 0}, // turn right
			{1, -0.5f, 0, 0, 0, 0, 0, 1}, // powerslide left
			{1, 0, 0, 0, 0, 1, 0, 0}, // jump
			{1, 0, -1, 0, 0, 1, 0, 0}, // jump with the nose down: a front flip once airborne
			{0, 0, 0.5f, 1, -1, 0, 1, 0}, // air roll with boost
			{-1, 0, 0, 0, 0, 0, 0, 0}, // reverse
			{0, 0, 0, 0, 0, 0, 0, 0}, // coast
		};

		RLGC::Action ParseAction(int actionIdx, const RLGC::Player&, const RLGC::GameState&) override { return actions[actionIdx]; }

		int GetActionAmount() override { return static_cast<int>(actions.size()); }
	};

	/** Starts at a kickoff until armed with a snapshot, then restores that snapshot on the next reset. */
	struct SnapshotOrKickoffState : RLGC::StateSetter {
		const RLGC::ArenaSnapshot* armed = nullptr;
		const RLGC::ArenaSnapshot* restored = nullptr;

		void ResetArena(Arena* arena) override {
			restored = std::exchange(armed, nullptr);
			if (restored)
				restored->RestoreArena(*arena);
			else
				arena->ResetToRandomKickoff();
		}

		const RLGC::ArenaSnapshot* RestoredSnapshot() const override { return restored; }
	};

	constexpr int TICK_SKIP = 8;
	constexpr int ACTION_DELAY = 7;
}

INSTANTIATE_TEST_SUITE_P(Engines, ArenaSnapshotEngines, ::testing::Values(EngineId::V2, EngineId::V3), [](const auto& info) {
	return info.param == EngineId::V2 ? "V2" : "V3";
});

TEST_P(ArenaSnapshotEngines, RestoresAFlipResetCarThatFlipsLikeTheOriginal) {
	std::unique_ptr<Arena> source = MakeArena(), destination = MakeArena();

	// The destination drives around first, so any state a restore leaves behind differs from the source's.
	destination->_cars[0]->controls.throttle = 1;
	destination->_cars[0]->controls.steer = 1;
	const int destinationLeadTicks = 600;
	destination->Step(destinationLeadTicks);

	Car* sourceCar = source->_cars[0];
	sourceCar->SetState(MakeFlipResetCar());
	sourceCar->controls.pitch = 0.25f;
	sourceCar->controls.boost = true;

	RLGC::ArenaSnapshot snapshot;
	snapshot.Capture(*source, RLGC::GameState(source.get()), nullptr);
	snapshot.RestoreArena(*destination);

	const uint64_t tickShift = destination->tickCount - source->tickCount;
	Differences restored;
	restored.CheckArena(*destination, *source, tickShift);
	EXPECT_TRUE(restored.fields.empty()) << restored.Describe();

	// Jump with the nose down, then let go: the restored flip must start, and play out, exactly as the original's.
	const int flipTicks = 90;
	int divergedTick = -1;
	bool flipped = false;
	Differences continued;

	for (int tick = 0; tick < flipTicks && divergedTick < 0; tick++) {
		for (Arena* arena : {source.get(), destination.get()}) {
			arena->_cars[0]->controls.jump = tick < 2;
			arena->_cars[0]->controls.pitch = -1;
			arena->Step();
		}

		flipped = flipped || destination->_cars[0]->GetState().isFlipping;
		continued.CheckArena(*destination, *source, tickShift);
		if (!continued.fields.empty())
			divergedTick = tick;
	}

	EXPECT_EQ(divergedTick, -1) << "tick " << divergedTick << ": " << continued.Describe();
	EXPECT_TRUE(flipped);
	EXPECT_TRUE(destination->_cars[0]->GetState().hasFlipped);
}

TEST_P(ArenaSnapshotEngines, ContinuesTickForTickThroughTheActionDelay) {
	// Arena 0 plays on; arena 1 is reset into arena 0's snapshot at a step boundary and must then match it tick for tick.
	SnapshotOrKickoffState setters[2];
	RLGC::DefaultObs obsBuilder;
	ScriptedActionParser parser;

	RLGC::EnvSetConfig config = {};
	config.numArenas = 2;
	config.tickSkip = TICK_SKIP;
	config.actionDelay = ACTION_DELAY;
	config.saveRewards = false;
	config.randomSeed = 11;
	config.envCreateCfg = RLGC::EnvCreateConfig(config.numArenas, (uint8_t)GameMode::SOCCAR);
	config.envCreateCfg.engine = GetParam();
	config.envCreateFn = [&](int index, const RLGC::EnvCreateConfig& create) {
		ArenaConfig arenaConfig;
		arenaConfig.engine = create.engine;

		RLGC::EnvCreateResult result = {};
		result.arena = Arena::Create(create.mode, arenaConfig);
		result.arena->AddCar(Team::BLUE);
		result.arena->AddCar(Team::ORANGE);
		result.obsBuilder = &obsBuilder;
		result.actionParser = &parser;
		result.stateSetter = &setters[index];
		return result;
	};

	RLGC::EnvSet envSet(config);
	Arena& source = *envSet.arenas[0];
	Arena& destination = *envSet.arenas[1];
	const int playersPerArena = static_cast<int>(source._cars.size());
	const std::vector<RLGC::ActionParser*> parsers(envSet.state.numPlayers, &parser);

	std::mt19937 script(23);
	std::uniform_int_distribution<int> pickAction(0, parser.GetActionAmount() - 1);
	RLGC::IList actions(envSet.state.numPlayers);
	const auto step = [&] {
		envSet.StepFirstHalf(false, parsers);
		envSet.StepSecondHalf(actions, parsers, false);
	};

	// Every player picks its own actions first, so the two arenas' engines hold different leftovers when the restore happens.
	const int divergeSteps = 150;

	for (int i = 0; i < divergeSteps; i++) {
		for (int& action : actions)
			action = pickAction(script);
		step();
	}

	RLGC::ArenaSnapshot snapshot;
	snapshot.Capture(source, envSet.state.gameStates[0], &envSet.policyActions[0]);

	const uint64_t destinationLead = 1000;
	destination.tickCount = source.tickCount + destinationLead;
	setters[1].armed = &snapshot;
	envSet.ResetArena(1);

	const int obsSize = static_cast<int>(envSet.state.obs.size[1]);
	const auto compare = [&](Differences& differences) {
		differences.CheckArena(destination, source, destinationLead);

		const RLGC::GameState& expected = envSet.state.gameStates[0];
		const RLGC::GameState& actual = envSet.state.gameStates[1];
		differences.Check("deltaTime", actual.deltaTime, expected.deltaTime);
		differences.CheckExact("lastTouchCarID", actual.lastTouchCarID, expected.lastTouchCarID);
		differences.CheckExact("boostPadTimers", actual.boostPadTimers, expected.boostPadTimers);

		for (int i = 0; i < playersPerArena; i++) {
			const std::string prefix = "player" + std::to_string(i) + ".";
			const RLGC::Player& player = actual.players[i];
			const RLGC::Player& expectedPlayer = expected.players[i];
			differences.CheckControls(prefix + "prevAction.", CarControls(player.prevAction), CarControls(expectedPlayer.prevAction));
			differences.CheckExact(prefix + "ballTouchedStep", player.ballTouchedStep, expectedPlayer.ballTouchedStep);
			differences.CheckExact(prefix + "ballTouchedTick", player.ballTouchedTick, expectedPlayer.ballTouchedTick);
			differences
				.CheckControls(prefix + "policyAction.", CarControls(envSet.policyActions[1][i]), CarControls(envSet.policyActions[0][i]));

			for (int feature = 0; feature < obsSize; feature++) {
				const float value = envSet.state.obs.At(playersPerArena + i, feature);
				differences.Check(prefix + "obs" + std::to_string(feature), value, envSet.state.obs.At(i, feature));
			}
		}
	};

	Differences restored;
	compare(restored);
	EXPECT_TRUE(restored.fields.empty()) << restored.Describe();

	// Six seconds of identical inputs (extended if needed until a flip occurs),
	// starting with the delay ticks that still hold the snapshot's actions.
	const int continueSteps = 90;
	const int maxContinueSteps = 240;
	bool padTaken = false, flipped = false;
	int divergedStep = -1;
	Differences continued;

	for (int i = 0; (i < continueSteps || (!flipped && i < maxContinueSteps)) && divergedStep < 0; i++) {
		for (int player = 0; player < playersPerArena; player++)
			actions[player] = actions[playersPerArena + player] = pickAction(script);
		step();

		for (const BoostPad* pad : source._boostPads)
			padTaken = padTaken || !pad->GetState().isActive;
		for (Car* car : source._cars)
			flipped = flipped || car->GetState().isFlipping;

		compare(continued);
		if (!continued.fields.empty())
			divergedStep = i;
	}

	EXPECT_EQ(divergedStep, -1) << "step " << divergedStep << ": " << continued.Describe();

	// The script must have covered what the restore has to carry: pad timers and flips.
	EXPECT_TRUE(padTaken);
	EXPECT_TRUE(flipped);
}

TEST_P(ArenaSnapshotEngines, CloneStepsLikeTheOriginal) {
	// v3 copies its own arena, so its copies are exact.
	// v2 is copied through its state setters, which leave out what Bullet keeps between ticks:
	// a wheel about to land on another car misses it for a tick, since the copy's collision bounds are out of date.
	// So nearly every copy stays close for a while, but not each one.
	const bool exact = GetParam() == EngineId::V3;
	const int comparedTicks = exact ? 60 : 8;
	constexpr float POSITION_ERROR = 0.1f;

	constexpr int KICKOFF_SEED = 5;
	constexpr unsigned SCRIPT_SEED = 31;
	constexpr int ROUNDS = 40;
	constexpr int TICKS_BETWEEN_COPIES = 37;
	constexpr int ACTION_TICKS = 8;
	constexpr uint64_t NO_TICK_SHIFT = 0;

	std::unique_ptr<Arena> source = MakeArena();
	source->ResetToRandomKickoff(KICKOFF_SEED);

	// Ids no arena would hand out by itself, so a copy has them only by taking them over.
	constexpr uint32_t FIRST_ID = 40;
	source->_carIDMap.clear();

	for (size_t car = 0; car < source->_cars.size(); car++) {
		source->_cars[car]->id = FIRST_ID + (uint32_t)car;
		source->_carIDMap[source->_cars[car]->id] = source->_cars[car];
	}

	ScriptedActionParser parser;
	std::mt19937 script(SCRIPT_SEED);
	std::uniform_int_distribution<int> pickAction(0, parser.GetActionAmount() - 1);

	// Steps the source and its copies one tick, with new actions when they are due.
	const auto step = [&](const std::vector<Arena*>& copies) {
		if (source->tickCount % ACTION_TICKS == 0) {
			for (size_t car = 0; car < source->_cars.size(); car++) {
				source->_cars[car]->controls = static_cast<CarControls>(parser.actions[pickAction(script)]);
				for (Arena* copy : copies)
					copy->_cars[car]->controls = source->_cars[car]->controls;
			}
		}

		source->Step();
		for (Arena* copy : copies)
			copy->Step();
	};

	const std::vector<Arena*> noCopies;
	std::unique_ptr<Arena> reused;
	int nextTickMatches = 0;
	int closeCopies = 0;
	int copiesMade = 0;

	for (int round = 0; round < ROUNDS; round++) {
		SCOPED_TRACE(::testing::Message() << "round " << round);

		for (int tick = 0; tick < TICKS_BETWEEN_COPIES; tick++)
			step(noCopies);

		const std::unique_ptr<Arena> cloned(source->Clone());
		source->CloneInto(reused);
		const std::vector<Arena*> copies = {cloned.get(), reused.get()};
		std::vector<bool> stayedClose(copies.size(), true);
		copiesMade += (int)copies.size();

		for (Arena* copy : copies) {
			ASSERT_EQ(copy->GetEngine(), source->GetEngine());
			ASSERT_EQ(copy->_cars.size(), source->_cars.size());

			for (size_t car = 0; car < source->_cars.size(); car++) {
				ASSERT_EQ(copy->_cars[car]->id, source->_cars[car]->id);
				ASSERT_EQ(copy->GetCar(source->_cars[car]->id), copy->_cars[car]);
			}

			Differences copied;
			copied.CheckArena(*copy, *source, NO_TICK_SHIFT);
			ASSERT_TRUE(copied.fields.empty()) << copied.Describe();
		}

		// Stepped side by side, they can only agree if the copies share no state with the source.
		for (int tick = 0; tick < comparedTicks; tick++) {
			step(copies);

			for (size_t i = 0; i < copies.size(); i++) {
				SCOPED_TRACE(::testing::Message() << (i == 0 ? "cloned" : "reused") << " copy, tick " << tick);

				Differences continued;
				continued.CheckArena(*copies[i], *source, NO_TICK_SHIFT);
				nextTickMatches += tick == 0 && continued.fields.empty();

				if (exact)
					ASSERT_TRUE(continued.fields.empty()) << continued.Describe();

				for (size_t car = 0; car < source->_cars.size(); car++)
					stayedClose[i] =
						stayedClose[i] && copies[i]->_cars[car]->GetState().pos.Dist(source->_cars[car]->GetState().pos) < POSITION_ERROR;
			}
		}

		closeCopies += (int)std::count(stayedClose.begin(), stayedClose.end(), true);
	}

	EXPECT_GE(nextTickMatches, copiesMade * 3 / 4);
	EXPECT_GE(closeCopies, copiesMade * 9 / 10);
}

TEST_P(ArenaSnapshotEngines, CloneCopiesDropshotTiles) {
	ROCKETFORGE_REQUIRE_DROPSHOT_MESHES();

	constexpr int BROKEN_TILE = 12;
	constexpr int OPEN_TILE = 30;

	ArenaConfig config;
	config.engine = GetParam();
	const std::unique_ptr<Arena> source(Arena::Create(GameMode::DROPSHOT, config));
	std::unique_ptr<Arena> reused;

	// The second round changes the tiles that a reused copy holds from the first.
	for (const uint8_t damage : {DropshotTileState::STATE_DAMAGED, DropshotTileState::STATE_BROKEN}) {
		SCOPED_TRACE((int)damage);

		DropshotTilesState tiles = source->GetDropshotTilesState();
		tiles.states[(int)Team::BLUE][BROKEN_TILE].damageState = damage;
		tiles.states[(int)Team::ORANGE][OPEN_TILE].damageState = damage;
		source->SetDropshotTilesState(tiles);

		const std::unique_ptr<Arena> cloned(source->Clone());
		source->CloneInto(reused);

		for (const Arena* copy : {cloned.get(), reused.get()}) {
			const DropshotTilesState copied = copy->GetDropshotTilesState();

			for (int team = 0; team < RLConst::Dropshot::TEAM_AMOUNT; team++) {
				for (int tile = 0; tile < RLConst::Dropshot::NUM_TILES_PER_TEAM; tile++)
					ASSERT_EQ(copied.states[team][tile].damageState, tiles.states[team][tile].damageState);
			}
		}
	}
}

TEST(ArenaSnapshot, V3HoopsSnapshotPreservesKickoffLaunchDelay) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_ENGINE(EngineId::V3);
	ROCKETFORGE_REQUIRE_HOOPS_MESHES();

	ArenaConfig config;
	config.engine = EngineId::V3;
	std::unique_ptr<Arena> source(Arena::Create(GameMode::HOOPS, config));
	std::unique_ptr<Arena> destination(Arena::Create(GameMode::HOOPS, config));

	for (Arena* arena : {source.get(), destination.get()}) {
		arena->AddCar(Team::BLUE);
		arena->AddCar(Team::ORANGE);
		arena->ResetToRandomKickoff(7);
	}

	destination->Step(200);
	source->Step(10);

	RLGC::ArenaSnapshot snapshot;
	snapshot.Capture(*source, RLGC::GameState(source.get()), nullptr);
	snapshot.RestoreArena(*destination);

	const uint64_t tickShift = destination->tickCount - source->tickCount;
	bool launched = false;

	for (int tick = 0; tick < 90; tick++) {
		source->Step(1);
		destination->Step(1);
		launched = launched || source->ball->GetState().vel.z > 0;

		Differences diff;
		diff.CheckArena(*destination, *source, tickShift);
		ASSERT_TRUE(diff.fields.empty()) << "tick " << tick << ": " << diff.Describe();
	}

	EXPECT_TRUE(launched);
}

TEST(ArenaSnapshot, V3SnapshotShiftsBallHitTickAcrossTickShift) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_ENGINE(EngineId::V3);

	ArenaConfig config;
	config.engine = EngineId::V3;
	std::unique_ptr<Arena> source(Arena::Create(GameMode::SOCCAR, config));
	std::unique_ptr<Arena> destination(Arena::Create(GameMode::SOCCAR, config));

	Car* sourceCar = source->AddCar(Team::BLUE);
	destination->AddCar(Team::BLUE);

	// Place the car directly behind the ball and drive forward until it registers a touch.
	BallState ball = {};
	ball.pos = {0, 0, 93};
	source->ball->SetState(ball);

	CarState car = {};
	car.pos = {0, -400, 17};
	car.rotMat = Angle(M_PI / 2, 0, 0).ToRotMat();
	car.boost = 100;
	sourceCar->SetState(car);
	sourceCar->controls.throttle = 1;
	sourceCar->controls.boost = true;

	bool hit = false;
	for (int tick = 0; tick < 120; tick++) {
		source->Step(1);
		if (sourceCar->GetState().ballHitInfo.isValid) {
			hit = true;
			break;
		}
	}
	ASSERT_TRUE(hit);

	destination->Step(200);

	RLGC::ArenaSnapshot snapshot;
	snapshot.Capture(*source, RLGC::GameState(source.get()), nullptr);
	snapshot.RestoreArena(*destination);

	const uint64_t tickShift = destination->tickCount - source->tickCount;
	ASSERT_GT(tickShift, 0u);

	const CarState sourceAfter = sourceCar->GetState();
	const CarState destAfter = destination->GetCars()[0]->GetState();
	ASSERT_TRUE(destAfter.ballHitInfo.isValid);
	EXPECT_EQ(destAfter.ballHitInfo.tickCountWhenHit, sourceAfter.ballHitInfo.tickCountWhenHit + tickShift);

	for (int tick = 0; tick < 30; tick++) {
		source->Step(1);
		destination->Step(1);

		Differences diff;
		diff.CheckArena(*destination, *source, tickShift);
		ASSERT_TRUE(diff.fields.empty()) << "tick " << tick << ": " << diff.Describe();
	}
}
