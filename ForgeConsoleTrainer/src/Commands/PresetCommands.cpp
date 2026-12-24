#include "Commands.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"
#include "Cli/Confirm.h"

#include "ParamTesting/ParamTestBenchmarkSetup.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"
#include "Storage/SettingsFileLock.h"
#include "Storage/TrainingBuildLock.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>

using namespace std;
using namespace RocketForge;
using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const char* const ARM_OPTION = "--arm";
	const char* const BENCHMARK_SETUP_ACTION = "benchmark-setup";

	/**
	 * The preset must already exist: these commands act on recorded progress, which a missing file can't hold.
	 * Like `train`, the resolved agent replaces the file's agentName.
	 */
	ForgeSettings LoadExistingPreset(const fs::path& settingsPath, const string& agentName)
	{
		if (!fs::exists(settingsPath))
			throw CliUsageError("settings file not found: " + settingsPath.string());

		const ForgeSettingsLoadResult loaded = LoadForgeSettings(settingsPath);
		if (!loaded.ok) {
			string message = "could not load " + settingsPath.string();
			for (const JsonError& error : loaded.errors)
				message += "\n  " + error.ToString();

			throw CliRuntimeError(message);
		}

		ForgeSettings settings = loaded.value;
		settings.agentName = agentName;
		return settings;
	}

	bool ArmHasProgress(const ParamTestArm& arm)
	{
		return arm.skipped || !LatestArmSegmentId(arm).empty();
	}

	string JoinSegmentIds(const ParamTestArm& arm)
	{
		string joined;
		for (const string& segmentId : arm.segmentIds) {
			if (segmentId.empty())
				continue;

			joined += (joined.empty() ? "" : ", ") + segmentId;
		}

		return joined;
	}

	/** Throws CliUsageError for an --arm the preset can't honor. */
	void ValidateArmOption(const ForgeSettings& settings, const optional<string>& armName)
	{
		if (!armName.has_value())
			return;

		if (!settings.paramTest.has_value())
			throw CliUsageError("--arm only applies to a param test; this preset is a queue");

		const vector<ParamTestArm>& arms = settings.paramTest->arms;
		if (any_of(arms.begin(), arms.end(), [&](const ParamTestArm& arm) { return arm.name == *armName; }))
			return;

		string names;
		for (const ParamTestArm& arm : arms)
			names += (names.empty() ? "" : ", ") + arm.name;

		throw CliUsageError("unknown arm '" + *armName + "'. Arms: " + names);
	}

	/** One line per arm a reset would clear; affectedCount is how many arms that is. */
	string DescribeParamTestProgress(const ForgeSettings& settings, const optional<string>& armName, size_t& affectedCount)
	{
		ostringstream text;
		affectedCount = 0;

		for (const ParamTestArm& arm : settings.paramTest->arms) {
			if ((armName.has_value() && arm.name != *armName) || !ArmHasProgress(arm))
				continue;

			++affectedCount;
			text << arm.name << "  " << JoinSegmentIds(arm) << (arm.skipped ? "  (skipped)" : "") << "\n";
		}

		return text.str();
	}

	struct ProgressDescription {
		string text;
		size_t affectedCount = 0;
	};

	ProgressDescription DescribeProgress(const ForgeSettings& settings, const optional<string>& armName)
	{
		ProgressDescription description;
		if (settings.paramTest.has_value())
			description.text = DescribeParamTestProgress(settings, armName, description.affectedCount);
		else {
			const QueueProgressDescription queueProgress = DescribeQueueProgress(settings);
			description.text = queueProgress.text;
			description.affectedCount = queueProgress.recordedCount;
		}

		return description;
	}

	/** Maps a refused or declined confirmation to its exit code; nothing is changed for either. */
	int ExitCodeFor(ConfirmResult result, ostream& out)
	{
		if (result == ConfirmResult::RefusedNonInteractive)
			return 2;

		out << "Cancelled. Nothing was changed.\n";

		return 1;
	}

	const char* const RESET_PROGRESS_USAGE =
		"Usage: ForgeConsoleTrainer reset-progress [--agent <name>] [--preset <name> | --file <path>] [--arm <name>] [--yes]\n"
		"\n"
		"Clears the progress a preset has recorded in its settings file, so the next `train` starts it over.\n"
		"For a queue, every entry's recorded segment is forgotten, and each entry goes back to the start, branch and target it had before the queue ran.\n"
		"For a param test, the recorded segments and skipped flag of every arm (or of --arm) are cleared.\n"
		"Trained segments stay in the build, and the preset's other settings are untouched.\n"
		"Confirms first, and refuses without --yes when stdin is not a terminal.\n"
		"Refused while a trainer holds the build or the preset.\n"
		"\n"
		"Options:\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n"
		"  --file <path>     Settings file to use instead of the preset's (relative paths resolve from the working directory)\n"
		"  --arm <name>      Param test only: reset just this arm\n"
		"  --yes             Skip the confirmation\n";

	const char* const PARAM_TEST_USAGE =
		"Usage: ForgeConsoleTrainer param-test benchmark-setup [--agent <name>] [--preset <name> | --file <path>]\n"
		"\n"
		"benchmark-setup: writes a param test's finished arms into the shared Model Benchmarking setup\n"
		"(the file `model-benchmark` runs), labeled by arm name, plus the start segment as \"start\" when the test begins from one.\n"
		"Replaces the setup's model list and keeps its other settings.\n"
		"An arm is finished when its last chain stage reached the last chain target; the others are listed as excluded.\n"
		"Fails, writing nothing, when no arm is finished.\n"
		"\n"
		"Options:\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n"
		"  --file <path>     Settings file to use instead of the preset's (relative paths resolve from the working directory)\n";

}

int RocketForge::Cli::RunResetProgressCommand(const CliArgs& args, bool interactive, istream& in, ostream& out)
{
	const string agentName = ResolveAgent(args);
	const fs::path settingsPath = ResolveSettingsPath(args, agentName);
	const optional<string> armName = args.Get(ARM_OPTION);

	ForgeSettings settings = LoadExistingPreset(settingsPath, agentName);
	ValidateArmOption(settings, armName);

	const string buildName = BuildNameOrDefault(settings);
	const vector<pair<string, string>> resolved = {
		{ "agent", agentName }, { "preset", ResolvedPresetLabel(args, agentName) }, { "settings", settingsPath.string() }, { "build", buildName }
	};

	// Locking creates the build folder, so a preset that records nothing is answered before it.
	if (DescribeProgress(settings, armName).affectedCount == 0) {
		PrintResolved(out, resolved);
		out << "Nothing to reset.\n";
		return 0;
	}

	const unique_ptr<TrainingBuildLock> buildLock = LockAgentBuild(agentName, buildName);
	const SettingsFileLock settingsLock(settingsPath);

	// Read again under the locks: a trainer may have recorded progress before they were free.
	settings = LoadExistingPreset(settingsPath, agentName);

	PrintResolved(out, resolved);

	const bool paramTest = settings.paramTest.has_value();
	const ProgressDescription progress = DescribeProgress(settings, armName);

	if (progress.affectedCount == 0) {
		out << "Nothing to reset.\n";
		return 0;
	}

	const string summary = progress.text + "Trained segments stay in build " + buildName + ".";
	const ConfirmResult confirmed = ConfirmDestructive(summary, args.Has("--yes"), interactive, in, out);
	if (confirmed != ConfirmResult::Confirmed)
		return ExitCodeFor(confirmed, out);

	if (paramTest)
		ResetParamTestProgress(settings, armName.value_or(""));
	else
		ResetQueueProgress(settings);

	string saveError;
	if (!RocketForge::JsonSaveToFile(settings, settingsPath, &saveError))
		throw CliRuntimeError("failed to save " + settingsPath.string() + ": " + saveError);

	out << (paramTest ? "Reset " + to_string(progress.affectedCount) + " arm(s).\n" : "Reset " + to_string(progress.affectedCount) + " entries.\n");

	return 0;
}

int RocketForge::Cli::RunResetProgressCommand(const CliArgs& args)
{
	return RunResetProgressCommand(args, StdinIsInteractive(), cin, cout);
}

int RocketForge::Cli::RunParamTestCommand(const CliArgs& args, const fs::path& benchmarkSettingsPath, ostream& out)
{
	if (args.Positionals().empty() || args.Positionals()[0] != BENCHMARK_SETUP_ACTION)
		throw CliUsageError(string("expected the action `") + BENCHMARK_SETUP_ACTION + "`");

	const string agentName = ResolveAgent(args);
	const fs::path settingsPath = ResolveSettingsPath(args, agentName);
	const ForgeSettings settings = LoadExistingPreset(settingsPath, agentName);

	if (!settings.paramTest.has_value())
		throw CliUsageError("this preset is a queue, not a param test");

	PrintResolved(out, { { "agent", agentName }, { "preset", ResolvedPresetLabel(args, agentName) }, { "build", BuildNameOrDefault(settings) } });

	const ParamTestBenchmarkSetup setup = BuildParamTestBenchmarkSetup(settings);

	for (const string& excluded : setup.excludedArms)
		out << "Excluded " << excluded << "\n";

	const string blocker = ParamTestBenchmarkSetupBlocker(setup);
	if (!blocker.empty())
		throw CliRuntimeError(blocker);

	string writeError;
	if (!WriteParamTestBenchmarkSetup(setup, benchmarkSettingsPath, &writeError))
		throw CliRuntimeError("failed to write " + benchmarkSettingsPath.string() + ": " + writeError);

	for (const ModelBenchmarkSelectedModelSettings& model : setup.models)
		out << model.sourceLabel << "  " << model.versionId << "  " << model.latestTimesteps << "\n";

	out << "Wrote " << benchmarkSettingsPath.string() << "\n";

	return 0;
}

int RocketForge::Cli::RunParamTestCommand(const CliArgs& args)
{
	return RunParamTestCommand(args, GetDefaultModelBenchmarkSettingsPath(), cout);
}

vector<CliCommand> RocketForge::Cli::PresetCommands()
{
	CliCommand resetProgress;
	resetProgress.name = "reset-progress";
	resetProgress.group = "Training";
	resetProgress.summary = "Clears a preset's recorded progress so the next run starts it over";
	resetProgress.usage = RESET_PROGRESS_USAGE;
	resetProgress.options.valueOptions = { "--agent", "--preset", "--file", ARM_OPTION };
	resetProgress.options.switches = { "--yes" };
	resetProgress.run = [](const CliArgs& args) { return RunResetProgressCommand(args); };

	CliCommand paramTest;
	paramTest.name = "param-test";
	paramTest.group = "Training";
	paramTest.summary = "Writes a finished param test's arms into the Model Benchmarking setup (`benchmark-setup`)";
	paramTest.usage = PARAM_TEST_USAGE;
	paramTest.options.valueOptions = { "--agent", "--preset", "--file" };
	paramTest.options.maxPositionals = 1;
	paramTest.run = [](const CliArgs& args) { return RunParamTestCommand(args); };

	return { resetProgress, paramTest };
}
