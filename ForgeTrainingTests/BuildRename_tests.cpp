#include <gtest/gtest.h>

#include "TestSupport.h"

#include "Settings/ForgeDebugSettings.h"
#include "Settings/ForgePresets.h"
#include "Storage/BuildStorage.h"
#include "Storage/SettingsFileLock.h"
#include "Storage/TrainingBuildLock.h"
#include "TrainingSetup/BuildRename.h"
#include "TrainingSetup/MultiModeExportConfig.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;
using namespace RocketForgeTraining;

namespace {
	const std::string RENAMED_AGENT = "build-rename-test-agent";
	const std::string OTHER_AGENT = "build-rename-other-test-agent";

	/**
	 * A rename visits every registered agent's presets and builds,
	 * so without this the tests would read, and could rewrite, the files of the bots in this checkout.
	 * The checkout's Model Benchmark setup is still read, but it can't name a test agent, so it is never rewritten.
	 */
	class BuildRename : public testing::Test {
	protected:
		BuildRename() : _registered(AgentRegistry::Exchange({})) {}

		~BuildRename() override { AgentRegistry::Exchange(std::move(_registered)); }

	private:
		std::map<std::string, AgentFactory> _registered;
	};

	/** Registers agentName over a temp folder with one build, and returns its Models folder. */
	fs::path RegisterAgentWithBuild(const std::string& agentName, const std::string& buildName) {
		const fs::path models = RocketForgeTests::TestTempDir(agentName) / "Agent" / "Models";
		AgentRegistry::RegisterOrReplace(agentName, [agentName, models] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = agentName;
			agent->modelPath = models;
			return agent;
		});

		BuildStorage(models, buildName).EnsureBuildExists();
		fs::create_directories(GetPresetsFolder(agentName));
		return models;
	}

	void WriteJson(const fs::path& path, const json& document) {
		fs::create_directories(path.parent_path());
		std::ofstream(path) << document.dump(2);
	}

	json ReadJson(const fs::path& path) {
		std::ifstream file(path);
		return json::parse(file);
	}

	json SelectionEntry(const std::string& agent, const std::string& build, const std::string& stage, const fs::path& checkpoint) {
		return {
			{"source_agent", agent},
			{"source_build", build},
			{"source_stage", stage},
			{"source_version_id", "v1.00"},
			{"display_name", agent + " / " + build + " / " + stage + " / v1.00"},
			{"checkpoint_path", checkpoint.generic_string()},
		};
	}

	/** A preset that has trained a segment in buildName. */
	json PresetIn(const std::string& agentName, const std::string& buildName) {
		return {
			{"schemaVersion", 1},
			{"agentName", agentName},
			{"buildName", buildName},
			{"stages", json::array({{{"stageName", "starter"}, {"createdSegmentId", "v1.00"}}})},
		};
	}
}

TEST_F(BuildRename, UpdatesEveryFileThatNamesTheBuild) {
	const fs::path models = RegisterAgentWithBuild(RENAMED_AGENT, "Main");
	const fs::path otherModels = RegisterAgentWithBuild(OTHER_AGENT, "Main");
	const fs::path oldCheckpoint = models / "Main" / "segments" / "v1.00_starter" / "checkpoints" / "100";
	const fs::path newCheckpoint = models / "Renamed" / "segments" / "v1.00_starter" / "checkpoints" / "100";

	const fs::path mainPreset = GetPresetSettingsPath(RENAMED_AGENT, MAIN_PRESET_NAME);
	const fs::path otherBuildPreset = GetPresetSettingsPath(RENAMED_AGENT, "other-build");
	const fs::path otherAgentPreset = GetPresetSettingsPath(OTHER_AGENT, MAIN_PRESET_NAME);
	const fs::path debugSettings = GetDefaultForgeDebugSettingsPath(RENAMED_AGENT);
	const fs::path opponents = otherModels / "Main" / BuildStorage::STATIC_OPPONENTS_FILE_NAME;
	const fs::path exportMeta = models / RLBOT_MULTI_MODE_FOLDER_NAME / "combo" / RLBOT_MULTI_MODE_META_FILE_NAME;

	WriteJson(mainPreset, PresetIn(RENAMED_AGENT, "Main"));
	WriteJson(otherBuildPreset, PresetIn(RENAMED_AGENT, "Other"));
	json transferPreset = PresetIn(OTHER_AGENT, "Main");
	transferPreset["stages"][0]["transfer"] = {{"teacherCheckpoint", oldCheckpoint.string()}};
	WriteJson(otherAgentPreset, transferPreset);
	WriteJson(
		debugSettings,
		{{"buildName", "Main"},
		 {"debug", {{"staticOpponentSelectionKey", RocketForge::MakeStaticSelectionKey(RENAMED_AGENT, "Main", "starter", "v1.00")}}}}
	);
	WriteJson(
		opponents,
		{{"static_opponents",
		  json::array(
			  {SelectionEntry(RENAMED_AGENT, "Main", "starter", oldCheckpoint),
			   SelectionEntry(OTHER_AGENT, "Main", "starter", "elsewhere/100")}
		  )}}
	);
	WriteJson(exportMeta, {{"spec", {{"default_segment", {{"build", "Main"}, {"segment", "v1.00"}}}}}});

	EXPECT_EQ(RenameAgentBuild(RENAMED_AGENT, "Main", "Renamed"), std::vector<std::string>());

	EXPECT_FALSE(fs::exists(models / "Main"));
	EXPECT_EQ(BuildStorage(models, "Renamed").LoadBuild().buildName, "Renamed");

	EXPECT_EQ(ReadJson(mainPreset), PresetIn(RENAMED_AGENT, "Renamed")) << "the queue's progress must survive";
	EXPECT_EQ(ReadJson(otherBuildPreset), PresetIn(RENAMED_AGENT, "Other"));
	transferPreset["stages"][0]["transfer"]["teacherCheckpoint"] = fs::path(newCheckpoint).make_preferred().string();
	EXPECT_EQ(ReadJson(otherAgentPreset), transferPreset) << "another agent's build of the same name stays";

	const json debug = ReadJson(debugSettings);
	EXPECT_EQ(debug.at("buildName"), "Renamed");
	EXPECT_EQ(
		debug.at("debug").at("staticOpponentSelectionKey"),
		RocketForge::MakeStaticSelectionKey(RENAMED_AGENT, "Renamed", "starter", "v1.00")
	);

	const json entries = ReadJson(opponents).at("static_opponents");
	EXPECT_EQ(entries.at(0), SelectionEntry(RENAMED_AGENT, "Renamed", "starter", newCheckpoint));
	EXPECT_EQ(entries.at(1), SelectionEntry(OTHER_AGENT, "Main", "starter", "elsewhere/100"));

	EXPECT_EQ(ReadJson(exportMeta).at("spec").at("default_segment").at("build"), "Renamed");
}

TEST_F(BuildRename, FilesThatNameTheDefaultBuildByOmissionAreUpdated) {
	const fs::path models = RegisterAgentWithBuild(RENAMED_AGENT, RocketForge::DEFAULT_BUILD_NAME);
	json preset = PresetIn(RENAMED_AGENT, RocketForge::DEFAULT_BUILD_NAME);
	preset.erase("buildName");
	WriteJson(GetPresetSettingsPath(RENAMED_AGENT, MAIN_PRESET_NAME), preset);
	WriteJson(GetDefaultForgeDebugSettingsPath(RENAMED_AGENT), {{"segmentId", ""}});

	json entry = SelectionEntry(RENAMED_AGENT, RocketForge::DEFAULT_BUILD_NAME, "starter", "elsewhere/100");
	entry.erase("source_build");
	json imported = SelectionEntry(RENAMED_AGENT, RocketForge::DEFAULT_BUILD_NAME, "__imported_models__", "elsewhere/200");
	json selection = {{"static_opponents", json::array({entry, imported})}};
	const RenamedBuild renamed =
		{RENAMED_AGENT, RocketForge::DEFAULT_BUILD_NAME, "Renamed", models / RocketForge::DEFAULT_BUILD_NAME, models / "Renamed"};

	EXPECT_TRUE(RenameBuildReferences(selection, renamed));
	EXPECT_EQ(selection["static_opponents"][0]["source_build"], "Renamed");
	EXPECT_EQ(selection["static_opponents"][1], imported) << "an imported model isn't in any build";

	EXPECT_EQ(RenameAgentBuild(RENAMED_AGENT, RocketForge::DEFAULT_BUILD_NAME, "Renamed"), std::vector<std::string>());
	EXPECT_EQ(ReadJson(GetPresetSettingsPath(RENAMED_AGENT, MAIN_PRESET_NAME)).at("buildName"), "Renamed");
	EXPECT_FALSE(ReadJson(GetDefaultForgeDebugSettingsPath(RENAMED_AGENT)).contains("buildName"));
}

TEST_F(BuildRename, PathsMoveOnlyWithTheirWholeFolderName) {
	const fs::path models = RocketForgeTests::TestTempDir() / "Models";
	const RenamedBuild renamed = {RENAMED_AGENT, "Main", "Renamed", models / "Main", models / "Renamed"};

	struct Case {
		std::string label;
		std::string saved;
		std::string expected;
	};

	const std::string root = models.generic_string();
	std::string windowsRoot = root;
	std::replace(windowsRoot.begin(), windowsRoot.end(), '/', '\\');

	for (const Case& testCase : std::vector<Case>{
			 {"inside", root + "/Main/segments/a", root + "/Renamed/segments/a"},
			 {"the folder itself", root + "/Main", root + "/Renamed"},
			 {"backslashes", windowsRoot + "\\Main\\segments\\a", windowsRoot + "\\Renamed\\segments\\a"},
			 {"a longer build name", root + "/Main2/segments/a", root + "/Main2/segments/a"},
			 {"another folder", "elsewhere/Main/segments/a", "elsewhere/Main/segments/a"},
		 }) {
		SCOPED_TRACE(testCase.label);
		json document = {{"checkpoint_path", testCase.saved}};
		EXPECT_EQ(RenameBuildReferences(document, renamed), testCase.saved != testCase.expected);
		EXPECT_EQ(document.at("checkpoint_path"), testCase.expected);
	}
}

TEST_F(BuildRename, ABuildInUseIsLeftAlone) {
	const fs::path models = RegisterAgentWithBuild(RENAMED_AGENT, "Main");
	const fs::path preset = GetPresetSettingsPath(RENAMED_AGENT, MAIN_PRESET_NAME);
	WriteJson(preset, PresetIn(RENAMED_AGENT, "Main"));

	const TrainingBuildLock otherTrainer(models / "Main");
	EXPECT_THROW(RenameAgentBuild(RENAMED_AGENT, "Main", "Renamed"), std::runtime_error);

	EXPECT_TRUE(fs::exists(models / "Main"));
	EXPECT_EQ(ReadJson(preset), PresetIn(RENAMED_AGENT, "Main"));
}

TEST_F(BuildRename, ReportsOnlyTheLockedPresetsThatNameTheBuild) {
	RegisterAgentWithBuild(RENAMED_AGENT, "Main");
	const fs::path named = GetPresetSettingsPath(RENAMED_AGENT, "named");
	const fs::path unrelated = GetPresetSettingsPath(RENAMED_AGENT, "unrelated");
	WriteJson(named, PresetIn(RENAMED_AGENT, "Main"));
	WriteJson(unrelated, PresetIn(RENAMED_AGENT, "Other"));

	const SettingsFileLock namedLock(named);
	const SettingsFileLock unrelatedLock(unrelated);
	const std::vector<std::string> problems = RenameAgentBuild(RENAMED_AGENT, "Main", "Renamed");

	ASSERT_EQ(problems.size(), 1u);
	EXPECT_NE(problems[0].find("named.json"), std::string::npos) << problems[0];
}
