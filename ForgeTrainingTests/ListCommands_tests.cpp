#include <gtest/gtest.h>

#include "Cli/CliErrors.h"
#include "Commands/Commands.h"
#include "Settings/ForgePresets.h"
#include "Settings/ForgeSettings.h"
#include "Storage/BuildStorage.h"
#include "TestSupport.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const char* const LIST_AGENT = "list-command-test-agent";
	const char* const LIST_BUILD = "V1";

	/** Registers an agent whose Models folder is a fresh temp tree, and returns that folder. */
	fs::path RegisterListFixtureAgent()
	{
		const fs::path modelsRoot = RocketForgeTests::TestTempDir("list_commands") / "Agent" / "Models";
		fs::create_directories(modelsRoot);

		AgentRegistry::RegisterOrReplace(LIST_AGENT, [modelsRoot] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = LIST_AGENT;
			agent->modelPath = modelsRoot;
			return agent;
		});

		return modelsRoot;
	}

	/** Saves a segment whose checkpoints/ holds one folder per entry of durable and temp_checkpoints/ one per entry of autosaves. */
	void SaveSegment(
		const BuildStorage& storage,
		const std::string& segmentId,
		const std::vector<int>& durable,
		const std::vector<int>& autosaves)
	{
		TrainingSegmentMetadata segment;
		segment.segmentId = segmentId;
		segment.folderName = storage.MakeSegmentFolderName(segmentId, "example-basic-score");
		segment.buildName = LIST_BUILD;
		segment.stageName = "example-basic-score";

		for (int timesteps : durable)
			RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / std::to_string(timesteps));
		for (int timesteps : autosaves)
			RocketForgeTests::MakeCheckpointFolder(storage.SegmentTempCheckpointsRoot(segment.folderName) / std::to_string(timesteps));

		storage.SaveSegment(segment);
	}

	/** Points stream at target until destroyed, so a throwing test can't leave the stream redirected. */
	class StreamRedirect {
	public:
		StreamRedirect(std::ostream& stream, std::ostream& target) : _stream(stream), _previous(stream.rdbuf(target.rdbuf())) {}
		~StreamRedirect() { _stream.rdbuf(_previous); }

		StreamRedirect(const StreamRedirect&) = delete;
		StreamRedirect& operator=(const StreamRedirect&) = delete;

	private:
		std::ostream& _stream;
		std::streambuf* _previous;
	};

	CliArgs ParseListArgs(const std::vector<std::string>& arguments)
	{
		for (const CliCommand& command : InspectCommands()) {
			if (command.name == "list")
				return CliArgs::Parse(arguments, command.options);
		}

		throw std::runtime_error("no list command registered");
	}

	/** One `list presets` row, looked up by preset name. */
	const std::vector<std::string>& FindPresetRow(const ListOutput& output, const std::string& presetName)
	{
		for (const std::vector<std::string>& row : output.rows) {
			if (!row.empty() && row[0] == presetName)
				return row;
		}

		throw std::runtime_error("no preset row named " + presetName);
	}

	/** A two-entry queue on build V1 whose first entry has recorded its segment. */
	ForgeSettings MakeQueuePreset()
	{
		ForgeSettings settings = MakeDefaultForgeSettings(LIST_AGENT, "example-basic-score");
		settings.buildName = LIST_BUILD;
		settings.stages[0].createdSegmentId = "v1.00";
		settings.stages.push_back(settings.stages[0]);
		settings.stages[1].createdSegmentId.clear();

		return settings;
	}

	/** A two-stage chain with three arms on build Sweep: one finished, one skipped, one part-way. */
	ForgeSettings MakeParamTestPreset()
	{
		ParamTestChainStage first;
		first.stageName = "example-basic-score";
		first.targetTotalTimesteps = 1000;
		ParamTestChainStage second = first;
		second.targetTotalTimesteps = 2000;

		ParamTestArm finished;
		finished.name = "finished";
		finished.segmentIds = { "v1.00", "v1.01" };
		ParamTestArm skipped;
		skipped.name = "skipped";
		skipped.segmentIds = { "v2.00", "" };
		skipped.skipped = true;
		ParamTestArm partWay;
		partWay.name = "part-way";
		partWay.segmentIds = { "v3.00", "" };

		ParamTestSettings paramTest;
		paramTest.chain = { first, second };
		paramTest.arms = { finished, skipped, partWay };

		ForgeSettings settings;
		settings.agentName = LIST_AGENT;
		settings.buildName = "Sweep";
		settings.paramTest = paramTest;

		return settings;
	}

}

TEST(ListCommands, SegmentsMarkTheActiveSegment)
{
	const fs::path modelsRoot = RegisterListFixtureAgent();
	BuildStorage storage(modelsRoot, LIST_BUILD);
	storage.EnsureBuildExists();
	SaveSegment(storage, "v1.00", { 100 }, {});
	SaveSegment(storage, "v1.01", { 200 }, {});

	BuildMetadata build = storage.LoadBuild();
	build.activeSegmentId = "v1.01";
	storage.SaveBuild(build);

	TrainingSegmentMetadata exported = *storage.LoadSegmentById("v1.00");
	exported.eligibleRLBot = true;
	storage.SaveSegment(exported);

	// The summary only reports an export whose files are all on disk.
	const fs::path rlbotRoot = storage.SegmentRoot(exported.folderName) / "rlbot";
	fs::create_directories(rlbotRoot);
	for (const char* fileName : { "bot.toml", "run.bat", "RLBot.exe" })
		std::ofstream(rlbotRoot / fileName) << "x";

	const ListOutput output = ListSubject("segments", ParseListArgs({ "segments", "--agent", LIST_AGENT, "--build", LIST_BUILD }));

	ASSERT_EQ(output.rows.size(), 2u);
	ASSERT_EQ(output.headers.size(), output.rows[0].size());
	EXPECT_EQ(output.rows[0][0], "v1.00");
	EXPECT_EQ(output.rows[1][0], "v1.01");
	EXPECT_EQ(output.rows[1].back(), "*");
	EXPECT_EQ(output.rows[0].back(), "");

	ASSERT_EQ(output.json.size(), 2u);
	EXPECT_FALSE(output.json[0]["active"].get<bool>());
	EXPECT_TRUE(output.json[1]["active"].get<bool>());
	EXPECT_TRUE(output.json[0]["exported"].get<bool>());
	EXPECT_FALSE(output.json[1]["exported"].get<bool>());
}

TEST(ListCommands, CheckpointsSeparateAutosaves)
{
	const fs::path modelsRoot = RegisterListFixtureAgent();
	BuildStorage storage(modelsRoot, LIST_BUILD);
	storage.EnsureBuildExists();
	SaveSegment(storage, "v1.00", { 100 }, { 200 });

	const ListOutput output = ListSubject(
		"checkpoints", ParseListArgs({ "checkpoints", "--agent", LIST_AGENT, "--build", LIST_BUILD, "--segment", "v1.00" }));

	ASSERT_EQ(output.rows.size(), 2u);
	EXPECT_EQ(output.rows[0][0], "100");
	EXPECT_EQ(output.rows[0][1], "checkpoint");
	EXPECT_EQ(output.rows[1][0], "200");
	EXPECT_EQ(output.rows[1][1], "autosave");
	EXPECT_EQ(output.json[1]["kind"].get<std::string>(), "autosave");
}

TEST(ListCommands, StageOptionsListSettersAndTeamSizes)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	// Without --agent, the agent last picked in the GUI builds the stage, and it may be too small for the stage's 3v3.
	const ListOutput output =
		ListSubject("stage-options", ParseListArgs({"stage-options", "--agent", "example-agent", "--stage", "example-basic-score"}));

	bool foundSetter = false;
	bool foundOneVsOne = false;
	for (const std::vector<std::string>& row : output.rows) {
		foundSetter = foundSetter || row[0] == "state-setter";
		foundOneVsOne = foundOneVsOne || (row[0] == "team-size" && row[1] == "0" && row[2] == "1v1");
	}

	EXPECT_TRUE(foundSetter);
	EXPECT_TRUE(foundOneVsOne);
}

TEST(ListCommands, StageOptionsRequireAStage)
{
	EXPECT_THROW(ListSubject("stage-options", ParseListArgs({ "stage-options" })), CliUsageError);
}

TEST(ListCommands, EnginesListsTheStockEnginesFirst) {
	const ListOutput output = ListSubject("engines", ParseListArgs({"engines"}));

	ASSERT_GE(output.rows.size(), 2u);
	EXPECT_EQ(output.rows[0][0], "2");
	EXPECT_EQ(output.rows[0][1], "RocketSim v2");
	EXPECT_EQ(output.rows[1][0], "3");
	EXPECT_EQ(output.rows[1][1], "RocketSim v3");
	EXPECT_EQ(output.json.size(), output.rows.size());
}

TEST(ListCommands, JsonModeKeepsStdoutMachineReadable)
{
	std::ostringstream out;
	std::ostringstream err;
	{
		const StreamRedirect redirectOut(std::cout, out);
		const StreamRedirect redirectErr(std::cerr, err);
		EXPECT_EQ(RunListCommand(ParseListArgs({ "imported-models", "--json", "--agent", "example-agent" })), 0);
	}

	EXPECT_TRUE(nlohmann::json::parse(out.str(), nullptr, false).is_array()) << out.str();
	EXPECT_EQ(out.str().find("agent:"), std::string::npos) << out.str();
	EXPECT_NE(err.str().find("agent: example-agent"), std::string::npos) << err.str();
}

TEST(ListCommands, UnknownSubjectSuggestsOne)
{
	try {
		ListSubject("segment", ParseListArgs({ "segment" }));
		FAIL() << "expected CliUsageError";
	} catch (const CliUsageError& error) {
		EXPECT_NE(std::string(error.what()).find("segments"), std::string::npos) << error.what();
	}
}

TEST(ListCommands, ListsRegisteredAgentsAndStages)
{
	const ListOutput agents = ListSubject("agents", ParseListArgs({ "agents" }));
	const ListOutput stages = ListSubject("stages", ParseListArgs({ "stages" }));

	bool foundExampleAgent = false;
	for (const std::vector<std::string>& row : agents.rows)
		foundExampleAgent = foundExampleAgent || row[0] == "example-agent";

	bool foundExampleStage = false;
	for (const std::vector<std::string>& row : stages.rows)
		foundExampleStage = foundExampleStage || row[0] == "example-basic-score";

	EXPECT_TRUE(foundExampleAgent);
	EXPECT_TRUE(foundExampleStage);
}

TEST(ListCommands, PresetsShowsKindBuildAndProgress)
{
	RegisterListFixtureAgent();
	fs::create_directories(GetPresetsFolder(LIST_AGENT));
	ASSERT_TRUE(RocketForge::JsonSaveToFile(MakeQueuePreset(), GetPresetSettingsPath(LIST_AGENT, MAIN_PRESET_NAME)));
	ASSERT_TRUE(RocketForge::JsonSaveToFile(MakeParamTestPreset(), GetPresetSettingsPath(LIST_AGENT, "lr sweep")));

	const ListOutput output = ListSubject("presets", ParseListArgs({ "presets", "--agent", LIST_AGENT }));

	const std::vector<std::string> expectedHeaders = { "preset", "kind", "build", "arms", "progress", "default" };
	ASSERT_EQ(output.headers, expectedHeaders);
	ASSERT_EQ(output.rows.size(), 2u);
	EXPECT_EQ(output.rows[0][0], MAIN_PRESET_NAME);

	const std::vector<std::string> expectedMain = { MAIN_PRESET_NAME, "queue", LIST_BUILD, "", "1/2 entries", "*" };
	EXPECT_EQ(FindPresetRow(output, MAIN_PRESET_NAME), expectedMain);

	const std::vector<std::string> expectedSweep = { "lr sweep", "param test", "Sweep", "3", "1 done, 1 skipped, 3 arms", "" };
	EXPECT_EQ(FindPresetRow(output, "lr sweep"), expectedSweep);

	ASSERT_EQ(output.json.size(), 2u);
	EXPECT_EQ(output.json[1]["name"].get<std::string>(), "lr sweep");
	EXPECT_EQ(output.json[1]["kind"].get<std::string>(), "param test");
	EXPECT_EQ(output.json[1]["arms"].get<int>(), 3);
	EXPECT_EQ(output.json[1]["path"].get<std::string>(), GetPresetSettingsPath(LIST_AGENT, "lr sweep").string());
	EXPECT_TRUE(output.json[0]["default"].get<bool>());
	EXPECT_TRUE(output.json[0]["arms"].is_null());
}

TEST(ListCommands, PresetsShowsTheDefaultBuildWhenTheFileNamesNone)
{
	RegisterListFixtureAgent();
	ForgeSettings unnamedBuild = MakeQueuePreset();
	unnamedBuild.buildName.clear();
	ASSERT_TRUE(RocketForge::JsonSaveToFile(unnamedBuild, GetPresetSettingsPath(LIST_AGENT, MAIN_PRESET_NAME)));

	const ListOutput output = ListSubject("presets", ParseListArgs({ "presets", "--agent", LIST_AGENT }));

	const std::string expectedBuild = BuildNameOrDefault(unnamedBuild);
	ASSERT_FALSE(expectedBuild.empty());
	EXPECT_EQ(FindPresetRow(output, MAIN_PRESET_NAME)[2], expectedBuild);
	EXPECT_EQ(output.json[0]["build"].get<std::string>(), expectedBuild);
}

TEST(ListCommands, PresetsReportsAnInvalidFileWithoutFailing)
{
	RegisterListFixtureAgent();
	ASSERT_TRUE(RocketForge::JsonSaveToFile(MakeQueuePreset(), GetPresetSettingsPath(LIST_AGENT, MAIN_PRESET_NAME)));
	fs::create_directories(GetPresetsFolder(LIST_AGENT));
	std::ofstream(GetPresetSettingsPath(LIST_AGENT, "broken")) << "{ not json";

	const ListOutput output = ListSubject("presets", ParseListArgs({ "presets", "--agent", LIST_AGENT }));

	ASSERT_EQ(output.rows.size(), 2u);

	const std::vector<std::string>& broken = FindPresetRow(output, "broken");
	EXPECT_EQ(broken[1], "invalid");
	EXPECT_FALSE(broken[4].empty());
	EXPECT_EQ(FindPresetRow(output, MAIN_PRESET_NAME)[1], "queue");
}
