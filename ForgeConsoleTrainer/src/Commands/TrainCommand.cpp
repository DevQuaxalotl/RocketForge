#include "TrainCommand.h"

#include "Commands.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"
#include "Cli/Confirm.h"
#include "Cli/ConsoleControl.h"

#include "ParamTesting/ParamTestExpansion.h"
#include "Settings/ForgePresets.h"
#include "Settings/MachineSettings.h"
#include "StageQueue/StageQueueRunner.h"
#include "StageRegistry.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/VersionManagement.h"

#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <optional>
#include <tuple>

using namespace std;
using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace {

	const char* const STAGE_OPTION = "--stage";
	const char* const NEW_OPTION = "--new";
	const char* const FROM_STAGE_OPTION = "--from-stage";
	const char* const TEACHER_AGENT_OPTION = "--teacher-agent";
	const char* const TEACHER_CHECKPOINT_OPTION = "--teacher-checkpoint";
	const char* const KEEP_RUN_ID_OPTION = "--keep-run-id";
	const char* const DELETE_NEWER_OPTION = "--delete-newer";
	const char* const EXEC_OPTION = "--exec";

	string FormatMillions(uint64_t timesteps)
	{
		if (timesteps == UINT64_MAX)
			return "no limit";

		char text[32];
		snprintf(text, sizeof(text), "%.1fM", static_cast<double>(timesteps) / 1'000'000.0);
		return text;
	}

	string FormatPlanEntry(const QueuePlanEntry& entry, size_t number)
	{
		const string prefix = to_string(number) + ". " + entry.stageName + "  ";

		switch (entry.kind) {
		case ActionKind::Continue:
			return prefix + "continue " + entry.segmentId + " (" + FormatMillions(entry.currentTimesteps) + " / "
				+ FormatMillions(entry.targetTotalTimesteps) + ")";

		case ActionKind::StartNew: {
			string line = prefix + "new " + entry.segmentId;
			if (!entry.sourceStage.empty()) {
				line += " from " + entry.sourceStage;
				if (!entry.sourceSegmentId.empty())
					line += " " + entry.sourceSegmentId;
			}

			return line;
		}

		case ActionKind::Skip:
			break;
		}

		return prefix + "skip: " + entry.skipReason;
	}

	string FormatOverride(const StageParameterOverride& override)
	{
		const string group = override.kind == StageParameterOverrideKind::RewardWeight ? "Reward" : override.group;
		return group + " / " + override.name + " = " + override.value;
	}

	string FormatArmHeader(const ParamTestArm& arm)
	{
		string header = "Arm " + arm.name + "  (branch " + ParamTestBranchName(arm) + ")";
		for (size_t i = 0; i < arm.parameterOverrides.size(); ++i)
			header += (i == 0 ? "  overrides: " : ", ") + FormatOverride(arm.parameterOverrides[i]);

		if (arm.skipped)
			header += "  skipped";

		return header;
	}

	bool PlanHasWork(const vector<QueuePlanEntry>& plan)
	{
		return any_of(plan.begin(), plan.end(), [](const QueuePlanEntry& entry) { return entry.kind != ActionKind::Skip; });
	}

	StageSettings MakeAdHocStage(const CliArgs& args, const string& stageName, const AdHocSegments& segments)
	{
		StageSettings stage;
		stage.stageName = stageName;
		stage.targetTotalTimesteps = UINT64_MAX;
		stage.keepRunId = args.Has(KEEP_RUN_ID_OPTION);
		if (auto teacher = args.Get(TEACHER_AGENT_OPTION)) {
			stage.transfer.emplace();
			stage.transfer->teacherAgent = *teacher;
			stage.transfer->teacherCheckpoint = *args.Get(TEACHER_CHECKPOINT_OPTION);
		}

		const optional<string> sourceStage = args.Get(FROM_STAGE_OPTION);
		if (sourceStage) {
			if (segments.sourceSegmentId.empty())
				throw CliUsageError("stage '" + *sourceStage + "' has no saved segment. Run `ForgeConsoleTrainer list segments --stage " + *sourceStage + "`");

			// CreateNew makes the runner start a new segment from the source's checkpoint instead of continuing the source's own.
			stage.bootstrap.mode = BootstrapConfig::Mode::LoadFromOtherStage;
			stage.bootstrap.branchMode = BootstrapConfig::BranchMode::CreateNew;
			stage.bootstrap.sourceStage = *sourceStage;
			stage.bootstrap.sourceVersionId = segments.sourceSegmentId;
		} else if (args.Has(NEW_OPTION) || segments.stageSegmentId.empty()) {
			stage.bootstrap.mode = BootstrapConfig::Mode::New;
		} else {
			stage.bootstrap.mode = BootstrapConfig::Mode::ContinueExisting;
			stage.bootstrap.selectedExistingVersionId = segments.stageSegmentId;
		}

		return stage;
	}

	/** Blank input, an unrecognised answer, or EOF all accept. */
	bool PromptYesNo(const string& question)
	{
		cout << question << " [Y/n] ";

		string line;
		if (!getline(cin, line))
			return true;

		for (char character : line) {
			if (character == 'n' || character == 'N')
				return false;
			if (character == 'y' || character == 'Y')
				return true;
		}

		return true;
	}

	string NumberedErrors(const vector<string>& errors)
	{
		string text;
		for (size_t i = 0; i < errors.size(); ++i)
			text += "\n  " + to_string(i + 1) + ". " + errors[i];

		return text;
	}

	/** First queue run: creates the settings file from the example template, asking first when a person is at the terminal. */
	bool CreateMissingSettingsFile(const string& agentName, const filesystem::path& settingsPath)
	{
		if (StdinIsInteractive()) {
			cout << "No saved settings found for agent [" << agentName << "].\n";

			if (!PromptYesNo("Populate from example defaults and start training?")) {
				cout << "Aborted. Configure the training queue (e.g. via ForgeGUI) and re-run.\n";
				return false;
			}
		} else {
			cout << "No saved settings found for agent [" << agentName
				 << "] and no interactive terminal: creating defaults from the example template.\n";
		}

		const filesystem::path example = GetExampleForgeSettingsPath(agentName);
		if (filesystem::exists(example)) {
			if (settingsPath.has_parent_path())
				filesystem::create_directories(settingsPath.parent_path());

			filesystem::copy_file(example, settingsPath);
		}

		return true;
	}

	/** The overrides of an execution settings file; throws CliUsageError when it's invalid, or missing and required. */
	vector<StageParameterOverride> LoadExecutionFile(const filesystem::path& path, bool required) {
		if (required && !filesystem::exists(path))
			throw CliUsageError(string(EXEC_OPTION) + " file not found: " + path.string());

		MachineSettingsLoadResult loaded = LoadMachineSettings(path);
		if (!loaded.ok)
			throw CliUsageError("invalid execution settings in " + path.string() + ":" + NumberedErrors(loaded.errors));

		return std::move(loaded.value.executionOverrides);
	}

}

string RocketForge::Cli::NewestSegmentId(const string& agentName, const string& buildName, const string& stageName) {
	const bool includeInactive = true;
	const vector<RocketForge::SegmentVersionSummary> segments = ListBuildVersions(agentName, buildName, stageName, includeInactive);

	const auto newest = max_element(segments.begin(), segments.end(), [](const auto& left, const auto& right) {
		return tie(left.major, left.minor) < tie(right.major, right.minor);
	});

	return newest == segments.end() ? string() : newest->id;
}

ForgeSettings RocketForge::Cli::LoadSettingsOrTemplate(const string& agentName, const filesystem::path& settingsPath, bool& outFileExists) {
	outFileExists = filesystem::exists(settingsPath);

	const filesystem::path loadPath = outFileExists ? settingsPath : GetExampleForgeSettingsPath(agentName);
	if (!filesystem::exists(loadPath))
		return MakeDefaultForgeSettings(agentName, "");

	ForgeSettingsLoadResult result = LoadForgeSettings(loadPath);
	if (!result.ok)
		throw CliRuntimeError("could not load " + loadPath.string() + NumberedErrors(RocketForge::FormatJsonErrors(result.errors)));

	return result.value;
}

vector<StageParameterOverride> RocketForge::Cli::ParseExecOption(const string& text) {
	if (text.ends_with(".json") || filesystem::is_regular_file(text))
		return LoadExecutionFile(text, true);

	vector<StageParameterOverride> overrides = ParseBenchmarkOverrides(text, EXEC_OPTION, RocketForge::FindStageOrProcessSetting);

	for (const StageParameterOverride& override : overrides) {
		const string error = RocketForge::DescribeExecutionOverrideError(override);
		if (!error.empty())
			throw CliUsageError(string(EXEC_OPTION) + ": " + error);
	}

	return overrides;
}

vector<ResolvedExecutionOverride> RocketForge::Cli::ResolveExecutionOverrides(
	const CliArgs& args,
	const filesystem::path& machineSettingsPath
) {
	vector<ResolvedExecutionOverride> resolved;
	for (StageParameterOverride& override : LoadExecutionFile(machineSettingsPath, false))
		resolved.push_back({std::move(override), machineSettingsPath.filename().string()});

	if (const optional<string> execText = args.Get(EXEC_OPTION)) {
		for (StageParameterOverride& override : ParseExecOption(*execText)) {
			erase_if(resolved, [&override](const ResolvedExecutionOverride& existing) {
				return existing.override.group == override.group && existing.override.name == override.name;
			});
			resolved.push_back({std::move(override), EXEC_OPTION});
		}
	}

	return resolved;
}

TrainRequest RocketForge::Cli::BuildTrainRequest(
	const CliArgs& args,
	const ForgeSettings& loaded,
	const filesystem::path& settingsPath,
	const AdHocSegments& segments)
{
	const optional<string> stageName = args.Get(STAGE_OPTION);

	if (!stageName) {
		for (const char* bootstrapOption : { NEW_OPTION, FROM_STAGE_OPTION, KEEP_RUN_ID_OPTION, TEACHER_AGENT_OPTION, TEACHER_CHECKPOINT_OPTION }) {
			if (args.Has(bootstrapOption) || args.Get(bootstrapOption))
				throw CliUsageError(string(bootstrapOption) + " only applies to a one-off run: add --stage <name>");
		}
	}

	if (args.Get(TEACHER_AGENT_OPTION).has_value() != args.Get(TEACHER_CHECKPOINT_OPTION).has_value())
		throw CliUsageError("--teacher-agent and --teacher-checkpoint must be supplied together");

	if (args.Has(NEW_OPTION) && args.Get(FROM_STAGE_OPTION))
		throw CliUsageError("--new and --from-stage can't be combined");

	if (args.Has(KEEP_RUN_ID_OPTION) && !args.Get(FROM_STAGE_OPTION))
		throw CliUsageError("--keep-run-id only applies with --from-stage");

	TrainRequest request;
	request.settings = loaded;
	request.preview = args.Has("--preview");

	if (args.Has("--no-metrics"))
		request.settings.globals.metricsEnabled = false;

	request.settings.globals.deleteUnusedPolicies = args.Has(DELETE_NEWER_OPTION);

	if (stageName) {
		request.settings.stages = { MakeAdHocStage(args, *stageName, segments) };
		request.settings.paramTest.reset();
		return request;
	}

	request.persistence.settingsPath = settingsPath;
	request.persistence.persistedGlobals = loaded.globals;

	if (request.settings.paramTest.has_value())
		request.persistence.paramTestBenchmarkSetupPath = GetDefaultModelBenchmarkSettingsPath();

	return request;
}

string RocketForge::Cli::FormatQueuePlan(const vector<QueuePlanEntry>& plan)
{
	string text;
	for (const QueuePlanEntry& entry : plan)
		text += FormatPlanEntry(entry, entry.stageIndex + 1) + "\n";

	return text;
}

string RocketForge::Cli::FormatParamTestPlan(const ForgeSettings& settings, const vector<QueuePlanEntry>& plan)
{
	const ParamTestSettings& paramTest = *settings.paramTest;
	const ParamTestStart& start = paramTest.start;
	const string startText = start.mode == ParamTestStart::Mode::New ? "new" : start.sourceSegmentId + " (" + start.sourceStage + ")";

	string text = "Param test: " + to_string(paramTest.arms.size()) + " arms x " + to_string(paramTest.chain.size())
		+ " stages, start: " + startText + "\n";

	for (size_t armIndex = 0; armIndex < paramTest.arms.size(); ++armIndex) {
		text += FormatArmHeader(paramTest.arms[armIndex]) + "\n";

		for (const QueuePlanEntry& entry : plan) {
			const optional<ParamTestOrigin>& origin = settings.stages[entry.stageIndex].paramTestOrigin;
			if (origin.has_value() && origin->armIndex == armIndex)
				text += "  " + FormatPlanEntry(entry, origin->chainIndex + 1) + "\n";
		}
	}

	return text;
}

string RocketForge::Cli::FormatParamTestResults(const ForgeSettings& settings, const RunResult& result, const filesystem::path& benchmarkSetupPath)
{
	// The runner records progress in the expanded stages; the arms' slots are only filled when it persists.
	ForgeSettings recorded = settings;
	RecordParamTestProgress(recorded);

	const size_t chainLength = recorded.paramTest->chain.size();
	string text;
	for (const ParamTestArm& arm : recorded.paramTest->arms) {
		const bool finished = chainLength > 0 && arm.segmentIds.size() == chainLength && !arm.segmentIds.back().empty();

		string outcome = "not finished";
		if (arm.skipped)
			outcome = "skipped";
		else if (finished)
			outcome = arm.segmentIds.back();

		text += arm.name + ": " + outcome + "\n";
	}

	if (result.benchmarkSetupWritten)
		text += "Model Benchmark setup written to " + benchmarkSetupPath.string() + "\n";
	else
		text += "Model Benchmark setup not written: " + result.benchmarkSetupError + "\n";

	return text;
}

int RocketForge::Cli::RunTrainCommand(const CliArgs& args)
{
	const string agentName = ResolveAgent(args);
	const filesystem::path settingsPath = ResolveSettingsPath(args, agentName);
	const string stageName = ResolveStage(args, false);
	const bool adHoc = !stageName.empty();

	// Only the main preset's file is created from the example template on a first run.
	const bool canCreateFromTemplate = !args.Get("--file").has_value() && ResolvePresetName(args, agentName) == MAIN_PRESET_NAME;
	if (!canCreateFromTemplate && !filesystem::exists(settingsPath))
		throw CliUsageError("settings file not found: " + settingsPath.string());

	bool settingsFileExists = false;
	ForgeSettings loaded = LoadSettingsOrTemplate(agentName, settingsPath, settingsFileExists);
	const ForgeSettings loadedFile = loaded;
	loaded.agentName = agentName;

	const string buildName = loaded.buildName.empty() ? string(RocketForge::DEFAULT_BUILD_NAME) : loaded.buildName;

	AdHocSegments segments;
	if (adHoc) {
		segments.stageSegmentId = NewestSegmentId(agentName, buildName, stageName);

		if (const optional<string> sourceStage = args.Get(FROM_STAGE_OPTION)) {
			RequireKnownName("stage", *sourceStage, StageRegistry::GetAvailableStages(), "list stages");
			segments.sourceSegmentId = NewestSegmentId(agentName, buildName, *sourceStage);
		}
	}

	TrainRequest request = BuildTrainRequest(args, loaded, settingsPath, segments);
	if (settingsFileExists)
		request.persistence.loadedFile = loadedFile;

	// Set after BuildTrainRequest so they reach the run but never persistedGlobals.
	const vector<ResolvedExecutionOverride> executionOverrides = ResolveExecutionOverrides(args, GetMachineSettingsPath());

	for (const ResolvedExecutionOverride& entry : executionOverrides) {
		request.settings.globals.executionOverrides.push_back(entry.override);

		if (RocketForge::IsGamesOverride(entry.override))
			request.settings.globals.fitGamesToStages = entry.source != EXEC_OPTION;
	}

	const SegmentInspector inspect = [&](const string& inspectedAgent, const string&, const string& segmentId) {
		return InspectSegmentFromDisk(inspectedAgent, buildName, segmentId);
	};

	// Each stage is checked with what its source segment passes on (see CopyAgentLineage), as it will train.
	// A lineage that can't be resolved is checked as written; the run reports why it can't start.
	ForgeSettings validated = request.settings;

	try {
		ResolveTrainingSimulation(validated);
	} catch (const exception&) {
		validated = request.settings;
	}

	vector<string> errors = ValidateForgeSettings(validated);
	const vector<string> buildErrors = ValidateParamTestAgainstBuild(request.settings, inspect);
	const vector<string> planErrors = ValidateQueuePlan(request.settings);
	errors.insert(errors.end(), buildErrors.begin(), buildErrors.end());
	errors.insert(errors.end(), planErrors.begin(), planErrors.end());

	if (!errors.empty())
		throw CliUsageError("invalid settings in " + settingsPath.string() + ":" + NumberedErrors(errors));

	vector<pair<string, string>> resolved = { { "agent", agentName }, { "build", buildName } };
	if (adHoc) {
		resolved.push_back({ "stage", stageName + " (one-off, settings file not written)" });
	} else {
		resolved.push_back({ "preset", ResolvedPresetLabel(args, agentName) });
		resolved.push_back({ "settings", settingsPath.string() });
	}

	for (const ResolvedExecutionOverride& entry : executionOverrides) {
		const StageParameterOverride& override = entry.override;
		resolved.push_back({"execution", override.group + "/" + override.name + "=" + override.value + " (" + entry.source + ")"});
	}

	PrintResolved(cout, resolved);

	const bool paramTest = request.settings.paramTest.has_value();
	const vector<QueuePlanEntry> plan = request.preview || paramTest ? PlanQueue(request.settings) : vector<QueuePlanEntry>();
	const bool nothingToRun = paramTest && !PlanHasWork(plan);

	if (request.preview)
		cout << (paramTest ? FormatParamTestPlan(request.settings, plan) : FormatQueuePlan(plan));

	if (nothingToRun)
		cout << "Nothing to run: every arm is finished or skipped.\n";

	if (request.preview || nothingToRun)
		return 0;

	if (!adHoc && !settingsFileExists && !CreateMissingSettingsFile(agentName, settingsPath))
		return 0;

	InstallStopAndSkipHandlers();
	StartTrainingKeyListener();

	RunResult result = RunTraining(request.settings, request.persistence);
	NotifyRunFinished();

	if (result.status == RunStatus::Error)
		throw CliRuntimeError(result.errorMessage);

	if (paramTest && result.status == RunStatus::Completed)
		cout << FormatParamTestResults(request.settings, result, request.persistence.paramTestBenchmarkSetupPath);

	return 0;
}

vector<CliCommand> RocketForge::Cli::TrainingCommands()
{
	CliCommand train;
	train.name = "train";
	train.group = "Training";
	train.summary = "Runs a preset's stage queue or param test, or one stage forever";
	train.usage =
		"Usage: ForgeConsoleTrainer [train] [options]\n"
		"\n"
		"Runs the preset's saved stage queue, or its param test, which trains the arms one after another.\n"
		"The preset's settings file also names the build. Only the main preset (forge_settings.json)\n"
		"is created from the example template on first run.\n"
		"With --stage, trains that one stage forever instead.\n"
		"A queue or param-test run records its own progress (created segment ids, completion) in the preset's own file;\n"
		"one-off flags and --stage runs never write it.\n"
		"\n"
		"Options:\n"
		"  --agent <name>        Agent to train (default: the GUI-selected agent, else example-agent)\n"
		"  --file <path>         Settings file to use instead of the preset's (relative paths resolve from the working directory)\n"
		"  --preset <name>       Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)\n"
		"  --stage <name>        Train this stage alone, ignoring the queue or param test; continues the stage's newest segment in the build\n"
		"                        (a new segment if the stage has none)\n"
		"  --new                 With --stage: start a new segment from scratch instead of continuing\n"
		"  --from-stage <name>   With --stage: start a new segment of the stage from that stage's newest segment in the build\n"
		"  --teacher-agent <name> --teacher-checkpoint <folder>   With --stage: imitate this frozen teacher until stopped\n"
		"  --keep-run-id         With --from-stage: keep the source run id instead of clearing it\n"
		"  --preview             Print the resolved values and one line per queue entry (for a param test, one block per arm),\n"
		"                        then exit without touching storage\n"
		"  --no-metrics          Disable training metrics for this run\n"
		"  --delete-newer        When the run goes back to an older checkpoint, delete the skill benchmarks and saved opponents\n"
		"                        that later training left and the run won't use; without this they are kept and logged\n"
		"  --exec <items|file>   Execution settings for this run, which fit it to the machine:\n"
		"                        \"<Group>/<Name>=<value>;...\" or a settings file, layered over forge_machine_settings.json\n"
		"\n"
		"Stopping: the first Ctrl+C saves and stops the whole queue; a second one terminates immediately.\n"
		"In an interactive terminal, Q saves and stops the queue and S saves and skips the current stage;\n"
		"in a param test, S abandons the current arm instead and moves on to the next one.\n"
		"On Linux, `kill -USR1 <pid>` does the same as S.\n"
		"\n"
		"Run `ForgeConsoleTrainer list stages` for the stage names.\n";
	train.options.valueOptions =
		{"--agent", "--file", "--preset", STAGE_OPTION, FROM_STAGE_OPTION, TEACHER_AGENT_OPTION, TEACHER_CHECKPOINT_OPTION, EXEC_OPTION};
	train.options.switches = {NEW_OPTION, KEEP_RUN_ID_OPTION, "--preview", "--no-metrics", DELETE_NEWER_OPTION};
	train.run = RunTrainCommand;

	return { train };
}
