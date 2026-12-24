#include <gtest/gtest.h>

#include "Storage/SettingsFileLock.h"
#include "TestSupport.h"

#include "Settings/ForgePresets.h"
#include "Settings/ForgeSettings.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const char* const PRESET_AGENT = "forge-presets-test-agent";
	const char* const OTHER_PRESET_AGENT = "forge-presets-other-test-agent";

	/** Registers agentName over a fresh temp agent folder (<folder>/Models) and returns that agent folder. */
	fs::path RegisterPresetAgent(const std::string& agentName, const std::string& label)
	{
		const fs::path agentRoot = RocketForgeTests::TestTempDir(label) / "Agent";
		const fs::path modelsRoot = agentRoot / "Models";
		fs::create_directories(modelsRoot);

		AgentRegistry::RegisterOrReplace(agentName, [agentName, modelsRoot] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = agentName;
			agent->modelPath = modelsRoot;
			return agent;
		});

		return agentRoot;
	}

	ForgeSettings MakeQueueWithProgress(const std::string& agentName)
	{
		ForgeSettings settings;
		settings.agentName = agentName;

		StageSettings stage;
		stage.stageName = "ball-chase";
		stage.targetTotalTimesteps = 1000;
		stage.branchName = "sweep";
		stage.createdSegmentId = "v1.0_ball-chase";
		settings.stages = { stage };

		return settings;
	}

	ForgeSettings MakeParamTestWithProgress(const std::string& agentName)
	{
		ForgeSettings settings;
		settings.agentName = agentName;

		ParamTestSettings paramTest;
		paramTest.chain = { { "ball-chase", 1000 } };
		paramTest.arms.resize(2);
		paramTest.arms[0].name = "baseline";
		paramTest.arms[0].segmentIds = { "v1.0_ball-chase" };
		paramTest.arms[1].name = "wide";
		paramTest.arms[1].skipped = true;
		settings.paramTest = paramTest;

		return settings;
	}

	void SavePreset(const std::string& agentName, const std::string& presetName, const ForgeSettings& settings)
	{
		EXPECT_TRUE(RocketForge::JsonSaveToFile(settings, GetPresetSettingsPath(agentName, presetName)));
	}

	ForgeSettings LoadPreset(const std::string& agentName, const std::string& presetName)
	{
		const ForgeSettingsLoadResult loaded = LoadForgeSettings(GetPresetSettingsPath(agentName, presetName));
		EXPECT_TRUE(loaded.ok);
		return loaded.value;
	}

	std::string ReadFileBytes(const fs::path& path)
	{
		std::ifstream in(path, std::ios::binary);
		std::ostringstream bytes;
		bytes << in.rdbuf();
		return bytes.str();
	}

	void WritePresetFile(const std::string& agentName, const std::string& presetName)
	{
		fs::create_directories(GetPresetsFolder(agentName));
		std::ofstream(GetPresetSettingsPath(agentName, presetName)) << "{}";
	}

}

TEST(ForgePresets, MainIsTheAgentsSettingsFile)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetMain");

	EXPECT_EQ(GetPresetSettingsPath(PRESET_AGENT, MAIN_PRESET_NAME), GetDefaultForgeSettingsPath(PRESET_AGENT));
}

TEST(ForgePresets, NamedPresetLivesInThePresetsFolder)
{
	const fs::path agentRoot = RegisterPresetAgent(PRESET_AGENT, "PresetNamed");

	EXPECT_EQ(GetPresetsFolder(PRESET_AGENT), agentRoot / "presets");
	EXPECT_EQ(GetPresetSettingsPath(PRESET_AGENT, "lr sweep"), agentRoot / "presets" / "lr sweep.json");
}

TEST(ForgePresets, ListPutsMainFirstThenSortedNames)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetListSorted");

	EXPECT_EQ(ListPresetNames(PRESET_AGENT), std::vector<std::string>{ MAIN_PRESET_NAME });

	WritePresetFile(PRESET_AGENT, "zeta");
	WritePresetFile(PRESET_AGENT, "alpha");
	WritePresetFile(PRESET_AGENT, "mid-1.5");

	const std::vector<std::string> expected = { MAIN_PRESET_NAME, "alpha", "mid-1.5", "zeta" };
	EXPECT_EQ(ListPresetNames(PRESET_AGENT), expected);
}

TEST(ForgePresets, ListIgnoresFilesWithInvalidNames)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetListInvalid");

	const fs::path presetsFolder = GetPresetsFolder(PRESET_AGENT);
	fs::create_directories(presetsFolder / "folder.json");
	std::ofstream(presetsFolder / "notes.txt") << "x";
	std::ofstream(presetsFolder / "bad+name.json") << "{}";
	std::ofstream(presetsFolder / "main.json") << "{}";
	std::ofstream(presetsFolder / "good.json") << "{}";

	const std::vector<std::string> expected = { MAIN_PRESET_NAME, "good" };
	EXPECT_EQ(ListPresetNames(PRESET_AGENT), expected);
}

TEST(ForgePresets, RejectsPathLikeNames)
{
	struct Case {
		const char* label;
		std::string name;
		bool valid;
	};

	const Case cases[] = {
		{ "parent traversal", "../x", false },
		{ "forward slash", "a/b", false },
		{ "backslash", "a\\b", false },
		{ "empty", "", false },
		{ "dot", ".", false },
		{ "dot dot", "..", false },
		{ "json suffix", "x.json", false },
		{ "upper-case json suffix", "x.JSON", false },
		{ "colon", "c:x", false },
		{ "letters digits and separators", "lr sweep_2-b.1", true },
		{ "main", MAIN_PRESET_NAME, true },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		EXPECT_EQ(IsValidPresetName(testCase.name), testCase.valid);
	}
}

TEST(ForgePresets, SelectedPresetIsStoredPerAgent)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetSelectedFirst");
	RegisterPresetAgent(OTHER_PRESET_AGENT, "PresetSelectedSecond");
	WritePresetFile(PRESET_AGENT, "fast");
	WritePresetFile(OTHER_PRESET_AGENT, "slow");

	const fs::path appStatePath = RocketForgeTests::TestTempDir("PresetSelectedState") / "forge_app_state.json";

	EXPECT_EQ(LoadSelectedPreset(PRESET_AGENT, appStatePath), MAIN_PRESET_NAME);

	SaveSelectedPreset(PRESET_AGENT, "fast", appStatePath);
	SaveSelectedPreset(OTHER_PRESET_AGENT, "slow", appStatePath);

	EXPECT_EQ(LoadSelectedPreset(PRESET_AGENT, appStatePath), "fast");
	EXPECT_EQ(LoadSelectedPreset(OTHER_PRESET_AGENT, appStatePath), "slow");
}

TEST(ForgePresets, SavingTheSelectedAgentKeepsSelectedPresets)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetKeepsKeys");
	WritePresetFile(PRESET_AGENT, "fast");

	const fs::path appStatePath = RocketForgeTests::TestTempDir("PresetKeepsKeysState") / "forge_app_state.json";

	SaveSelectedPreset(PRESET_AGENT, "fast", appStatePath);
	SaveLastSelectedAgent(PRESET_AGENT, appStatePath);

	EXPECT_EQ(LoadLastSelectedAgent(appStatePath), PRESET_AGENT);
	EXPECT_EQ(LoadSelectedPreset(PRESET_AGENT, appStatePath), "fast");

	SaveSelectedPreset(PRESET_AGENT, MAIN_PRESET_NAME, appStatePath);

	EXPECT_EQ(LoadLastSelectedAgent(appStatePath), PRESET_AGENT);
}

TEST(ForgePresets, MissingSelectedPresetFileFallsBackToMain)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetMissingFile");
	WritePresetFile(PRESET_AGENT, "gone");

	const fs::path appStatePath = RocketForgeTests::TestTempDir("PresetMissingFileState") / "forge_app_state.json";
	SaveSelectedPreset(PRESET_AGENT, "gone", appStatePath);
	ASSERT_EQ(LoadSelectedPreset(PRESET_AGENT, appStatePath), "gone");

	fs::remove(GetPresetSettingsPath(PRESET_AGENT, "gone"));

	EXPECT_EQ(LoadSelectedPreset(PRESET_AGENT, appStatePath), MAIN_PRESET_NAME);
}

TEST(ForgePresets, DuplicateClearsProgressInTheCopyOnly)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetDuplicateQueue");
	SavePreset(PRESET_AGENT, "source", MakeQueueWithProgress(PRESET_AGENT));

	std::string error;
	ASSERT_TRUE(DuplicatePreset(PRESET_AGENT, "source", "copy", &error)) << error;

	const ForgeSettings copy = LoadPreset(PRESET_AGENT, "copy");
	ASSERT_EQ(copy.stages.size(), 1u);
	EXPECT_TRUE(copy.stages[0].createdSegmentId.empty());
	EXPECT_EQ(copy.stages[0].branchName, "main");

	const ForgeSettings source = LoadPreset(PRESET_AGENT, "source");
	ASSERT_EQ(source.stages.size(), 1u);
	EXPECT_EQ(source.stages[0].createdSegmentId, "v1.0_ball-chase");
}

TEST(ForgePresets, DuplicateOfAParamTestClearsArmBookkeeping)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetDuplicateParamTest");
	SavePreset(PRESET_AGENT, "source", MakeParamTestWithProgress(PRESET_AGENT));

	std::string error;
	ASSERT_TRUE(DuplicatePreset(PRESET_AGENT, "source", "copy", &error)) << error;

	const ForgeSettings copy = LoadPreset(PRESET_AGENT, "copy");
	ASSERT_TRUE(copy.paramTest.has_value());
	ASSERT_EQ(copy.paramTest->arms.size(), 2u);
	for (const ParamTestArm& arm : copy.paramTest->arms) {
		// A cleared arm may keep one empty slot per chain stage; what matters is that no segment is recorded.
		EXPECT_TRUE(std::all_of(arm.segmentIds.begin(), arm.segmentIds.end(), [](const std::string& id) { return id.empty(); }));
		EXPECT_FALSE(arm.skipped);
	}

	const ForgeSettings source = LoadPreset(PRESET_AGENT, "source");
	ASSERT_TRUE(source.paramTest.has_value());
	EXPECT_EQ(source.paramTest->arms[0].segmentIds, std::vector<std::string>{ "v1.0_ball-chase" });
	EXPECT_TRUE(source.paramTest->arms[1].skipped);
}

TEST(ForgePresets, CreateRefusesAnExistingOrInvalidName)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetCreate");
	const ForgeSettings content = MakeQueueWithProgress(PRESET_AGENT);

	std::string error;
	ASSERT_TRUE(CreatePreset(PRESET_AGENT, "fresh", content, &error)) << error;
	EXPECT_EQ(LoadPreset(PRESET_AGENT, "fresh").stages[0].createdSegmentId, "v1.0_ball-chase");

	error.clear();
	EXPECT_FALSE(CreatePreset(PRESET_AGENT, "fresh", content, &error));
	EXPECT_FALSE(error.empty());

	error.clear();
	EXPECT_FALSE(CreatePreset(PRESET_AGENT, "../escape", content, &error));
	EXPECT_FALSE(error.empty());

	error.clear();
	EXPECT_FALSE(DuplicatePreset(PRESET_AGENT, "fresh", "fresh", &error));
	EXPECT_FALSE(error.empty());

	error.clear();
	EXPECT_FALSE(DuplicatePreset(PRESET_AGENT, "missing", "other", &error));
	EXPECT_FALSE(error.empty());
}

TEST(ForgePresets, MainCannotBeRenamedDeletedOrOverwritten)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetMainGuard");

	// Main's content differs from what the refused CreatePreset would write, so an overwrite shows in its bytes.
	ForgeSettings mainContent = MakeQueueWithProgress(PRESET_AGENT);
	mainContent.stages[0].targetTotalTimesteps = 4242;
	SavePreset(PRESET_AGENT, MAIN_PRESET_NAME, mainContent);
	SavePreset(PRESET_AGENT, "other", MakeQueueWithProgress(PRESET_AGENT));

	const std::string mainBytesBefore = ReadFileBytes(GetPresetSettingsPath(PRESET_AGENT, MAIN_PRESET_NAME));

	struct Case {
		const char* label;
		std::function<bool(std::string*)> call;
	};

	const Case cases[] = {
		{ "create main", [](std::string* error) {
			return CreatePreset(PRESET_AGENT, MAIN_PRESET_NAME, MakeQueueWithProgress(PRESET_AGENT), error); } },
		{ "duplicate onto main", [](std::string* error) { return DuplicatePreset(PRESET_AGENT, "other", MAIN_PRESET_NAME, error); } },
		{ "rename onto main", [](std::string* error) { return RenamePreset(PRESET_AGENT, "other", MAIN_PRESET_NAME, error); } },
		{ "rename main", [](std::string* error) { return RenamePreset(PRESET_AGENT, MAIN_PRESET_NAME, "moved", error); } },
		{ "delete main", [](std::string* error) { return DeletePreset(PRESET_AGENT, MAIN_PRESET_NAME, error); } },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);

		std::string error;
		EXPECT_FALSE(testCase.call(&error));
		EXPECT_FALSE(error.empty());
	}

	EXPECT_EQ(ReadFileBytes(GetPresetSettingsPath(PRESET_AGENT, MAIN_PRESET_NAME)), mainBytesBefore);
	EXPECT_FALSE(fs::exists(GetPresetSettingsPath(PRESET_AGENT, "moved")));

	// Main is still a valid copy source, and the copy starts clean.
	std::string error;
	ASSERT_TRUE(DuplicatePreset(PRESET_AGENT, MAIN_PRESET_NAME, "from-main", &error)) << error;
	EXPECT_TRUE(LoadPreset(PRESET_AGENT, "from-main").stages[0].createdSegmentId.empty());
}

TEST(ForgePresets, RenameMovesTheFile)
{
	RegisterPresetAgent(PRESET_AGENT, "PresetRename");
	SavePreset(PRESET_AGENT, "old", MakeQueueWithProgress(PRESET_AGENT));
	SavePreset(PRESET_AGENT, "taken", MakeQueueWithProgress(PRESET_AGENT));

	std::string error;
	EXPECT_FALSE(RenamePreset(PRESET_AGENT, "old", "taken", &error));
	EXPECT_FALSE(error.empty());
	EXPECT_FALSE(RenamePreset(PRESET_AGENT, "absent", "new", &error));

	error.clear();
	ASSERT_TRUE(RenamePreset(PRESET_AGENT, "old", "new", &error)) << error;
	EXPECT_FALSE(fs::exists(GetPresetSettingsPath(PRESET_AGENT, "old")));
	EXPECT_EQ(LoadPreset(PRESET_AGENT, "new").stages[0].createdSegmentId, "v1.0_ball-chase");

	ASSERT_TRUE(DeletePreset(PRESET_AGENT, "new", &error)) << error;
	EXPECT_FALSE(fs::exists(GetPresetSettingsPath(PRESET_AGENT, "new")));
	EXPECT_FALSE(DeletePreset(PRESET_AGENT, "new", &error));
}

TEST(ForgePresets, APresetInUseIsNotRenamedOrDeleted) {
	RegisterPresetAgent(PRESET_AGENT, "PresetInUse");
	SavePreset(PRESET_AGENT, "running", MakeQueueWithProgress(PRESET_AGENT));
	const SettingsFileLock run(GetPresetSettingsPath(PRESET_AGENT, "running"));

	std::string error;
	EXPECT_FALSE(RenamePreset(PRESET_AGENT, "running", "new", &error));
	EXPECT_NE(error.find("in use by a training run"), std::string::npos) << error;

	error.clear();
	EXPECT_FALSE(DeletePreset(PRESET_AGENT, "running", &error));
	EXPECT_FALSE(error.empty());
	EXPECT_TRUE(fs::exists(GetPresetSettingsPath(PRESET_AGENT, "running")));
}
