#include <gtest/gtest.h>

#include "CustomSimEngine/FlatFieldBackend.h"
#include "TestSupport.h"

#include <RocketSim/EngineRegistry.h>

#include <memory>
#include <stdexcept>
#include <string>

using namespace RocketSim;

TEST(EngineRegistry, V2IsAlwaysAvailable)
{
	const EngineInfo& v2 = GetEngineInfo(EngineId::V2);
	EXPECT_TRUE(v2.available);
	EXPECT_EQ(v2.displayName, "RocketSim v2");
	EXPECT_EQ(v2.revision, "vendored");
	EXPECT_NO_THROW(RequireEngine(EngineId::V2));
}

TEST(EngineRegistry, VersionsRoundTripAndUnknownThrows)
{
	EXPECT_EQ(EngineFromVersion(2), EngineId::V2);
	EXPECT_EQ(EngineFromVersion(3), EngineId::V3);
	EXPECT_THROW(EngineFromVersion(7), std::invalid_argument);
}

TEST(EngineRegistry, UnavailableEngineThrowsItsReason)
{
	Testing::ScopedEngineUnavailable off(EngineId::V3, "test reason");

	try {
		RequireEngine(EngineId::V3);
		FAIL();
	} catch (const EngineUnavailableError& error) {
		EXPECT_EQ(std::string(error.what()), "test reason");
		EXPECT_EQ(error.engine, EngineId::V3);
	}
}

TEST(EngineRegistry, ReasonIsEmptyExactlyWhenAvailable)
{
	for (const EngineInfo& info : Engines())
		EXPECT_EQ(info.available, info.unavailableReason.empty()) << info.displayName;
}

TEST(EngineRegistry, VersionsAreTheStockNumbersOrTheAddedRange) {
	struct Case {
		int version;
		bool isEngineVersion;
	};

	const Case cases[] = {
		{0, false},
		{1, false},
		{2, true},
		{3, true},
		{4, false},
		{FIRST_CUSTOM_ENGINE_ID - 1, false},
		{FIRST_CUSTOM_ENGINE_ID, true},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.version);
		EXPECT_EQ(IsEngineVersion(testCase.version), testCase.isEngineVersion);
	}

	EXPECT_EQ(EngineDisplayName(2), "RocketSim v2");
	EXPECT_EQ(EngineDisplayName(3), "RocketSim v3");
}

TEST(EngineRegistry, RegistrationRefusesADefinitionThatCannotWork) {
	// The id of the last engine in this program, which is one a test file registered.
	const EngineInfo taken = Engines().back();
	ASSERT_GE(static_cast<int>(taken.id), FIRST_CUSTOM_ENGINE_ID) << "no added engine is linked into the tests";

	const auto makeArena = [](GameMode, const ArenaConfig&, float, const uint64_t&) {
		return std::unique_ptr<EngineBackend::ArenaBackend>();
	};
	const int freeId = 990;

	struct Case {
		const char* label;
		int id;
		std::string displayName;
		bool hasCreateArena;
	};

	const Case cases[] = {
		{"an id kept for the stock engines", FIRST_CUSTOM_ENGINE_ID - 1, "Reserved", true},
		{"an id another engine has", static_cast<int>(taken.id), "Twin", true},
		{"no display name", freeId, "", true},
		{"no way to make an arena", freeId, "No arena", false},
	};

	const size_t engineCount = Engines().size();

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		EngineDefinition definition;
		definition.id = testCase.id;
		definition.displayName = testCase.displayName;
		if (testCase.hasCreateArena)
			definition.createArena = makeArena;

		EXPECT_THROW(RegisterEngine(definition), std::runtime_error);
	}

	EXPECT_EQ(Engines().size(), engineCount);
}

TEST(EngineRegistry, AnAddedEngineThatCannotRunReportsItsReason) {
	// Registered once for the process, so a repeated run doesn't register it twice.
	static const int unavailableId = [] {
		EngineDefinition definition;
		definition.id = 991;
		definition.displayName = "Unavailable test engine";
		definition.unavailableReason = "its data folder is missing";
		RegisterEngine(definition);

		return definition.id;
	}();
	const EngineId unavailable = static_cast<EngineId>(unavailableId);

	EXPECT_FALSE(GetEngineInfo(unavailable).available);
	EXPECT_FALSE(HasCollisionMeshes(unavailable, GameMode::SOCCAR));

	ArenaConfig config = {};
	config.engine = unavailable;

	try {
		Arena::Create(GameMode::SOCCAR, config);
		FAIL() << "an engine that can't run made an arena";
	} catch (const EngineUnavailableError& error) {
		EXPECT_EQ(std::string(error.what()), "its data folder is missing");
		EXPECT_EQ(error.engine, unavailable);
	}
}

TEST(EngineRegistry, AnAddedEngineWhoseLoadFailsBecomesUnavailableAndTheRestStillLoad) {
	ROCKETFORGE_REQUIRE_COLLISION_MESHES();

	// Registered once for the process, so a repeated run doesn't register it twice.
	static const int failingId = [] {
		EngineDefinition definition;
		definition.id = 992;
		definition.displayName = "Failing test engine";
		definition.createArena = [](GameMode, const ArenaConfig&, float, const uint64_t&) {
			return std::unique_ptr<EngineBackend::ArenaBackend>();
		};
		definition.init = [](const std::filesystem::path&, bool) { throw std::runtime_error("its tables are the wrong version"); };
		RegisterEngine(definition);

		return definition.id;
	}();
	const EngineId failing = static_cast<EngineId>(failingId);

	const bool silent = true;
	ASSERT_NO_THROW(Init(RocketForgeTests::RepoCollisionMeshRoot(), silent));

	EXPECT_FALSE(GetEngineInfo(failing).available);
	EXPECT_EQ(GetEngineInfo(failing).unavailableReason, "its tables are the wrong version");
	EXPECT_THROW(RequireEngine(failing), EngineUnavailableError);

	EXPECT_EQ(GetStage(), RocketSimStage::INITIALIZED);
	EXPECT_NO_THROW(RequireEngine(EngineId::V2));
}

TEST(EngineRegistry, AnEngineThatReturnsNoArenaFailsByName) {
	static const int emptyId = [] {
		EngineDefinition definition;
		definition.id = 993;
		definition.displayName = "Empty test engine";
		definition.createArena = [](GameMode, const ArenaConfig&, float, const uint64_t&) {
			return std::unique_ptr<EngineBackend::ArenaBackend>();
		};
		RegisterEngine(definition);

		return definition.id;
	}();

	ArenaConfig config = {};
	config.engine = static_cast<EngineId>(emptyId);

	try {
		Arena::Create(GameMode::SOCCAR, config);
		FAIL() << "an engine that returned no arena made one";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find("Empty test engine"), std::string::npos) << error.what();
	}
}

TEST(EngineRegistry, AnEngineWithoutDropshotThrowsWhenAskedForItsTiles) {
	const float tickRate = 120;
	ForgeTests::FlatFieldBackend backend(GameMode::SOCCAR, ArenaConfig{}, tickRate);
	EngineBackend::ArenaBackend& engine = backend;

	EXPECT_THROW(engine.GetTiles(), std::logic_error);
	EXPECT_THROW(engine.SetTiles(DropshotTilesState{}), std::logic_error);
}
