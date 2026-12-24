#include <gtest/gtest.h>

#include "AgentModelPaths.h"
#include "Cli/CliArgs.h"
#include "Cli/CliErrors.h"
#include "Cli/CommandTable.h"
#include "Commands/Commands.h"
#include "Settings/ForgeSettings.h"
#include "Storage/BuildStorage.h"
#include "Storage/SettingsFileLock.h"
#include "Storage/TrainingBuildLock.h"
#include "TestSupport.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const char* const PRESET_AGENT = "preset-command-test-agent";
	const char* const PRESET_BUILD = "V1";
	const char* const PRESET_STAGE = "example-ball-chase";

	/** A temp agent with an empty build V1 and a settings file path inside the agent's folder. */
	struct PresetAgent {
		fs::path root = RocketForgeTests::TestTempDir();
		fs::path modelsRoot = root / "Models";
		fs::path settingsPath = root / "preset.json";

		PresetAgent()
		{
			fs::create_directories(modelsRoot);

			const fs::path models = modelsRoot;
			AgentRegistry::RegisterOrReplace(PRESET_AGENT, [models] {
				std::unique_ptr<Agent> agent = std::make_unique<Agent>();
				agent->agentName = PRESET_AGENT;
				agent->modelPath = models;
				return agent;
			});

			BuildStorage(modelsRoot, PRESET_BUILD).EnsureBuildExists();
		}

		void Save(const ForgeSettings& settings) const { EXPECT_TRUE(RocketForge::JsonSaveToFile(settings, settingsPath)); }

		ForgeSettings Load() const
		{
			const ForgeSettingsLoadResult loaded = LoadForgeSettings(settingsPath);
			EXPECT_TRUE(loaded.ok);
			return loaded.value;
		}

		std::string Text() const
		{
			std::ifstream file(settingsPath);
			std::ostringstream text;
			text << file.rdbuf();
			return text.str();
		}

		std::vector<std::string> Arguments(const std::vector<std::string>& extra) const
		{
			std::vector<std::string> arguments = { "--agent", PRESET_AGENT, "--file", settingsPath.string() };
			arguments.insert(arguments.end(), extra.begin(), extra.end());
			return arguments;
		}
	};

	ForgeSettings MakeQueue(const std::vector<std::string>& recordedSegmentIds)
	{
		ForgeSettings settings = MakeDefaultForgeSettings(PRESET_AGENT, PRESET_STAGE);
		settings.buildName = PRESET_BUILD;

		StageSettings entry = settings.stages.at(0);
		settings.stages.clear();

		for (const std::string& segmentId : recordedSegmentIds) {
			entry.createdSegmentId = segmentId;
			settings.stages.push_back(entry);
		}

		return settings;
	}

	ParamTestArm MakeArm(const std::string& name, const std::vector<std::string>& segmentIds, bool skipped = false)
	{
		ParamTestArm arm;
		arm.name = name;
		arm.segmentIds = segmentIds;
		arm.skipped = skipped;
		return arm;
	}

	ForgeSettings MakeParamTest(const std::vector<ParamTestArm>& arms)
	{
		ForgeSettings settings;
		settings.agentName = PRESET_AGENT;
		settings.buildName = PRESET_BUILD;

		ParamTestSettings paramTest;
		for (uint64_t target : { 100, 200 }) {
			ParamTestChainStage stage;
			stage.stageName = PRESET_STAGE;
			stage.targetTotalTimesteps = target;
			paramTest.chain.push_back(stage);
		}

		paramTest.arms = arms;
		settings.paramTest = paramTest;

		return settings;
	}

	CliArgs ParseFor(const char* commandName, const std::vector<std::string>& arguments)
	{
		for (const CliCommand& command : AllCommands()) {
			if (command.name == commandName)
				return CliArgs::Parse(arguments, command.options);
		}

		throw std::runtime_error(std::string("no command ") + commandName);
	}

	struct CommandRun {
		int exitCode = 0;
		std::string out;
	};

	CommandRun RunReset(const std::vector<std::string>& arguments, bool interactive = false, const std::string& input = "")
	{
		std::istringstream in(input);
		std::ostringstream out;

		CommandRun run;
		run.exitCode = RunResetProgressCommand(ParseFor("reset-progress", arguments), interactive, in, out);
		run.out = out.str();

		return run;
	}

	CommandRun RunParamTest(const std::vector<std::string>& arguments, const fs::path& benchmarkSettingsPath)
	{
		std::ostringstream out;

		CommandRun run;
		run.exitCode = RunParamTestCommand(ParseFor("param-test", arguments), benchmarkSettingsPath, out);
		run.out = out.str();

		return run;
	}

}

TEST(ResetProgress, ArmOnAQueuePresetIsAUsageError)
{
	const PresetAgent agent;
	agent.Save(MakeQueue({ "v1.00" }));

	EXPECT_THROW(RunReset(agent.Arguments({ "--arm", "baseline", "--yes" })), CliUsageError);
}

TEST(ResetProgress, UnknownArmListsTheArmNames)
{
	const PresetAgent agent;
	agent.Save(MakeParamTest({ MakeArm("baseline", { "v1.00" }), MakeArm("muon", {}) }));

	try {
		RunReset(agent.Arguments({ "--arm", "missing", "--yes" }));
		FAIL() << "expected CliUsageError";
	} catch (const CliUsageError& error) {
		const std::string message = error.what();
		EXPECT_NE(message.find("unknown arm 'missing'"), std::string::npos) << message;
		EXPECT_NE(message.find("baseline"), std::string::npos) << message;
		EXPECT_NE(message.find("muon"), std::string::npos) << message;
	}
}

TEST(ResetProgress, RefusesNonInteractivelyWithoutYes)
{
	const PresetAgent agent;
	agent.Save(MakeQueue({ "v1.00" }));
	const std::string before = agent.Text();

	const CommandRun run = RunReset(agent.Arguments({}));

	EXPECT_EQ(run.exitCode, 2) << run.out;
	EXPECT_EQ(agent.Text(), before);
}

TEST(ResetProgress, DeclinedLeavesTheFileUnchanged)
{
	const PresetAgent agent;
	agent.Save(MakeQueue({ "v1.00" }));
	const std::string before = agent.Text();

	const CommandRun run = RunReset(agent.Arguments({}), true, "n\n");

	EXPECT_EQ(run.exitCode, 1) << run.out;
	EXPECT_EQ(agent.Text(), before);
}

TEST(ResetProgress, ClearsAQueueAndSaysWhatEachEntryGoesBackTo)
{
	const PresetAgent agent;
	agent.Save(MakeQueue({ "v1.00", "", "v1.02" }));

	const CommandRun run = RunReset(agent.Arguments({ "--yes" }));

	ASSERT_EQ(run.exitCode, 0) << run.out;
	EXPECT_NE(run.out.find("1. example-ball-chase  v1.00"), std::string::npos) << run.out;
	EXPECT_NE(run.out.find("3. example-ball-chase  v1.02"), std::string::npos) << run.out;
	EXPECT_NE(run.out.find("Every entry goes back to the start, branch and target it had before the queue ran."), std::string::npos) << run.out;
	EXPECT_NE(
		run.out.find("Entries recorded by an older version go back to branch main instead, and each chain start to starting from scratch."),
		std::string::npos) << run.out;
	EXPECT_NE(run.out.find(std::string("Trained segments stay in build ") + PRESET_BUILD + "."), std::string::npos) << run.out;
	EXPECT_NE(run.out.find("Reset 2 entries."), std::string::npos) << run.out;

	for (const StageSettings& entry : agent.Load().stages)
		EXPECT_TRUE(entry.createdSegmentId.empty());
}

TEST(ResetProgress, ClearsOneArmAndKeepsTheOthers)
{
	const PresetAgent agent;
	agent.Save(MakeParamTest({ MakeArm("baseline", { "v1.00", "v1.01" }), MakeArm("muon arm", { "v2.00" }, true) }));

	const CommandRun run = RunReset(agent.Arguments({ "--arm", "muon arm", "--yes" }));

	ASSERT_EQ(run.exitCode, 0) << run.out;
	EXPECT_NE(run.out.find("muon arm"), std::string::npos) << run.out;
	EXPECT_NE(run.out.find("skipped"), std::string::npos) << run.out;
	EXPECT_NE(run.out.find("Reset 1 arm(s)."), std::string::npos) << run.out;

	const ForgeSettings saved = agent.Load();
	ASSERT_TRUE(saved.paramTest.has_value());
	EXPECT_EQ(saved.paramTest->arms[0].segmentIds, (std::vector<std::string>{ "v1.00", "v1.01" }));
	EXPECT_EQ(saved.paramTest->arms[1].segmentIds, (std::vector<std::string>{ "", "" }));
	EXPECT_FALSE(saved.paramTest->arms[1].skipped);
}

TEST(ResetProgress, NothingRecordedExitsZeroWithoutAskingOrLocking)
{
	const PresetAgent agent;
	agent.Save(MakeQueue({ "" }));
	fs::remove_all(BuildStorage(agent.modelsRoot, PRESET_BUILD).BuildRoot());

	const CommandRun run = RunReset(agent.Arguments({}));

	EXPECT_EQ(run.exitCode, 0) << run.out;
	EXPECT_NE(run.out.find("Nothing to reset."), std::string::npos) << run.out;
	EXPECT_FALSE(fs::exists(BuildStorage(agent.modelsRoot, PRESET_BUILD).BuildRoot()));
}

TEST(ResetProgress, ParamTestWithNothingRecordedSaysSo)
{
	const PresetAgent agent;
	agent.Save(MakeParamTest({ MakeArm("baseline", {}), MakeArm("muon", { "", "" }) }));

	const CommandRun run = RunReset(agent.Arguments({}));

	EXPECT_EQ(run.exitCode, 0) << run.out;
	EXPECT_NE(run.out.find("Nothing to reset."), std::string::npos) << run.out;
}

TEST(ResetProgress, ClearsEveryArmWithoutArm)
{
	const PresetAgent agent;
	agent.Save(MakeParamTest({ MakeArm("baseline", { "v1.00" }), MakeArm("muon", { "v2.00" }, true), MakeArm("idle", {}) }));

	const CommandRun run = RunReset(agent.Arguments({ "--yes" }));

	ASSERT_EQ(run.exitCode, 0) << run.out;
	EXPECT_NE(run.out.find("Reset 2 arm(s)."), std::string::npos) << run.out;

	const ForgeSettings saved = agent.Load();
	for (const ParamTestArm& arm : saved.paramTest->arms) {
		EXPECT_FALSE(arm.skipped) << arm.name;
		for (const std::string& segmentId : arm.segmentIds)
			EXPECT_TRUE(segmentId.empty()) << arm.name;
	}
}

TEST(ResetProgress, RefusesWhileTheBuildIsLocked)
{
	const PresetAgent agent;
	agent.Save(MakeQueue({ "v1.00" }));
	const std::string before = agent.Text();

	const TrainingBuildLock lock(BuildStorage(agent.modelsRoot, PRESET_BUILD).BuildRoot());

	try {
		RunReset(agent.Arguments({ "--yes" }));
		FAIL() << "expected CliRuntimeError";
	} catch (const CliRuntimeError& error) {
		EXPECT_NE(std::string(error.what()).find("build is in use by a running trainer"), std::string::npos) << error.what();
	}

	EXPECT_EQ(agent.Text(), before);
}

TEST(ResetProgress, RefusesWhileARunOfAnotherBuildUsesThePreset) {
	const PresetAgent agent;
	agent.Save(MakeQueue({"v1.00"}));
	const std::string before = agent.Text();

	const SettingsFileLock run(agent.settingsPath);
	EXPECT_THROW(RunReset(agent.Arguments({"--yes"})), std::runtime_error);
	EXPECT_EQ(agent.Text(), before);
}

TEST(ParamTestCommand, BenchmarkSetupOnAQueueIsAUsageError)
{
	const PresetAgent agent;
	agent.Save(MakeQueue({ "v1.00" }));
	const fs::path benchmarkPath = agent.root / "benchmark.json";

	EXPECT_THROW(RunParamTest(agent.Arguments({ "benchmark-setup" }), benchmarkPath), CliUsageError);
	EXPECT_FALSE(fs::exists(benchmarkPath));
}

TEST(ParamTestCommand, BenchmarkSetupNeedsAFinishedArm)
{
	const PresetAgent agent;
	agent.Save(MakeParamTest({ MakeArm("baseline", {}) }));
	const fs::path benchmarkPath = agent.root / "benchmark.json";

	EXPECT_THROW(RunParamTest(agent.Arguments({ "benchmark-setup" }), benchmarkPath), CliRuntimeError);
	EXPECT_FALSE(fs::exists(benchmarkPath));
}

namespace {
	/** Saves the "baseline" arm's two segments, v1.00 at 100 and v1.01 at 200 timesteps, into the agent's build. */
	void SaveFinishedBaselineArm(const PresetAgent& agent)
	{
		const BuildStorage storage(agent.modelsRoot, PRESET_BUILD);
		const std::vector<std::pair<std::string, uint64_t>> segments = { { "v1.00", 100 }, { "v1.01", 200 } };
		for (const auto& [segmentId, timesteps] : segments) {
			TrainingSegmentMetadata segment;
			segment.segmentId = segmentId;
			segment.stageName = PRESET_STAGE;
			segment.folderName = storage.MakeSegmentFolderName(segmentId, PRESET_STAGE);
			storage.SaveSegment(segment);

			RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / std::to_string(timesteps));
		}
	}
}

TEST(ParamTestCommand, BenchmarkSetupWritesTheFinishedArms)
{
	const PresetAgent agent;
	agent.Save(MakeParamTest({ MakeArm("baseline", { "v1.00", "v1.01" }), MakeArm("muon", {}) }));
	SaveFinishedBaselineArm(agent);

	const fs::path benchmarkPath = agent.root / "benchmark.json";
	const CommandRun run = RunParamTest(agent.Arguments({ "benchmark-setup" }), benchmarkPath);

	ASSERT_EQ(run.exitCode, 0) << run.out;
	EXPECT_NE(run.out.find("baseline  v1.01  200"), std::string::npos) << run.out;
	EXPECT_NE(run.out.find("muon"), std::string::npos) << run.out;
	EXPECT_NE(run.out.find(benchmarkPath.string()), std::string::npos) << run.out;
	EXPECT_TRUE(fs::exists(benchmarkPath));
}

TEST(ParamTestCommand, BenchmarkSetupReadsTheResolvedAgentsBuild)
{
	const PresetAgent agent;
	ForgeSettings settings = MakeParamTest({ MakeArm("baseline", { "v1.00", "v1.01" }) });
	settings.agentName = "example-agent";
	agent.Save(settings);
	SaveFinishedBaselineArm(agent);

	const fs::path benchmarkPath = agent.root / "benchmark.json";
	const CommandRun run = RunParamTest(agent.Arguments({ "benchmark-setup" }), benchmarkPath);

	ASSERT_EQ(run.exitCode, 0) << run.out;
	EXPECT_NE(run.out.find("baseline  v1.01  200"), std::string::npos) << run.out;

	const ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(benchmarkPath);
	ASSERT_TRUE(loaded.ok);
	ASSERT_EQ(loaded.value.selectedModels.size(), size_t(1));
	EXPECT_EQ(loaded.value.selectedModels[0].agentName, PRESET_AGENT);
}

TEST(ParamTestCommand, StartSegmentAloneIsNotAFinishedArm)
{
	const PresetAgent agent;
	ForgeSettings settings = MakeParamTest({ MakeArm("baseline", {}) });
	settings.paramTest->start.mode = ParamTestStart::Mode::Segment;
	settings.paramTest->start.sourceStage = PRESET_STAGE;
	settings.paramTest->start.sourceSegmentId = "v0.01";
	agent.Save(settings);

	const BuildStorage storage(agent.modelsRoot, PRESET_BUILD);
	TrainingSegmentMetadata segment;
	segment.segmentId = "v0.01";
	segment.stageName = PRESET_STAGE;
	segment.folderName = storage.MakeSegmentFolderName(segment.segmentId, PRESET_STAGE);
	storage.SaveSegment(segment);
	RocketForgeTests::MakeCheckpointFolder(storage.SegmentCheckpointsRoot(segment.folderName) / "50");

	const fs::path benchmarkPath = agent.root / "benchmark.json";

	EXPECT_THROW(RunParamTest(agent.Arguments({ "benchmark-setup" }), benchmarkPath), CliRuntimeError);
	EXPECT_FALSE(fs::exists(benchmarkPath));
}

TEST(ParamTestCommand, UnknownActionIsAUsageError)
{
	const PresetAgent agent;
	agent.Save(MakeParamTest({ MakeArm("baseline", {}) }));
	const fs::path benchmarkPath = agent.root / "benchmark.json";

	EXPECT_THROW(RunParamTest(agent.Arguments({ "frobnicate" }), benchmarkPath), CliUsageError);
	EXPECT_THROW(RunParamTest(agent.Arguments({}), benchmarkPath), CliUsageError);
}
