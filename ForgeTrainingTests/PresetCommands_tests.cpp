#include <gtest/gtest.h>

#include "AgentModelPaths.h"
#include "Cli/CliArgs.h"
#include "Cli/CliErrors.h"
#include "Cli/CommandTable.h"
#include "Commands/Commands.h"
#include "Settings/ForgeSettings.h"
#include "Storage/BuildStorage.h"
#include "Storage/TrainingBuildLock.h"
#include "TestSupport.h"

#include <GigaLearnInfer/Agent.h>
#include <GigaLearnInfer/AgentRegistry.h>
#include <GigaLearnInfer/JsonArchive.h>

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
			AgentRegistry::Register(PRESET_AGENT, [models] {
				std::unique_ptr<Agent> agent = std::make_unique<Agent>();
				agent->agentName = PRESET_AGENT;
				agent->modelPath = models;
				return agent;
			});

			BuildStorage(modelsRoot, PRESET_BUILD).EnsureBuildExists();
		}

		void Save(const ForgeSettings& settings) const { EXPECT_TRUE(GGL::JsonSaveToFile(settings, settingsPath)); }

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
