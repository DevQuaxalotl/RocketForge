#include "Commands.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"
#include "Cli/Confirm.h"

#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"
#include "Storage/TrainingBuildLock.h"

#include <GigaLearnInfer/JsonArchive.h>

#include <filesystem>
#include <iostream>
#include <memory>

using namespace std;
using namespace RocketForge;
using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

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
			for (const string& error : loaded.errors)
				message += "\n  " + error;

			throw CliRuntimeError(message);
		}

		ForgeSettings settings = loaded.value;
		settings.agentName = agentName;
		return settings;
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
		"Usage: ForgeConsoleTrainer reset-progress [--agent <name>] [--preset <name> | --file <path>] [--yes]\n"
		"\n"
		"Clears the progress a preset has recorded in its settings file, so the next `train` starts it over.\n"
		"Every entry's recorded segment is forgotten, and each entry goes back to the start, branch and target it had before the queue ran.\n"
		"Trained segments stay in the build, and the preset's other settings are untouched.\n"
		"Confirms first, and refuses without --yes when stdin is not a terminal.\n"
		"Refused while a trainer holds the build.\n"
		"\n"
		"Options:\n"
		"  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)\n"
		"  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n"
		"  --file <path>     Settings file to use instead of the preset's (relative paths resolve from the working directory)\n"
		"  --yes             Skip the confirmation\n";

}

int RocketForge::Cli::RunResetProgressCommand(const CliArgs& args, bool interactive, istream& in, ostream& out)
{
	const string agentName = ResolveAgent(args);
	const fs::path settingsPath = ResolveSettingsPath(args, agentName);

	ForgeSettings settings = LoadExistingPreset(settingsPath, agentName);

	const string buildName = BuildNameOrDefault(settings);
	const vector<pair<string, string>> resolved = {
		{ "agent", agentName }, { "preset", ResolvedPresetLabel(args, agentName) }, { "settings", settingsPath.string() }, { "build", buildName }
	};

	// Locking creates the build folder, so a preset that records nothing is answered before it.
	if (DescribeQueueProgress(settings).recordedCount == 0) {
		PrintResolved(out, resolved);
		out << "Nothing to reset.\n";
		return 0;
	}

	const unique_ptr<TrainingBuildLock> lock = LockAgentBuild(agentName, buildName);

	// Read again under the lock: a trainer may have recorded progress before the lock was free.
	settings = LoadExistingPreset(settingsPath, agentName);

	PrintResolved(out, resolved);

	const QueueProgressDescription progress = DescribeQueueProgress(settings);

	if (progress.recordedCount == 0) {
		out << "Nothing to reset.\n";
		return 0;
	}

	const string summary = progress.text + "Trained segments stay in build " + buildName + ".";
	const ConfirmResult confirmed = ConfirmDestructive(summary, args.Has("--yes"), interactive, in, out);
	if (confirmed != ConfirmResult::Confirmed)
		return ExitCodeFor(confirmed, out);

	ResetQueueProgress(settings);

	string saveError;
	if (!GGL::JsonSaveToFile(settings, settingsPath, &saveError))
		throw CliRuntimeError("failed to save " + settingsPath.string() + ": " + saveError);

	out << "Reset " << progress.recordedCount << " entries.\n";

	return 0;
}

int RocketForge::Cli::RunResetProgressCommand(const CliArgs& args)
{
	return RunResetProgressCommand(args, StdinIsInteractive(), cin, cout);
}

vector<CliCommand> RocketForge::Cli::PresetCommands()
{
	CliCommand resetProgress;
	resetProgress.name = "reset-progress";
	resetProgress.group = "Training";
	resetProgress.summary = "Clears a preset's recorded progress so the next run starts it over";
	resetProgress.usage = RESET_PROGRESS_USAGE;
	resetProgress.options.valueOptions = { "--agent", "--preset", "--file" };
	resetProgress.options.switches = { "--yes" };
	resetProgress.run = [](const CliArgs& args) { return RunResetProgressCommand(args); };

	return { resetProgress };
}
