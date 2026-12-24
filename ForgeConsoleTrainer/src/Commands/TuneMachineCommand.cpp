#include "TuneMachineCommand.h"

#include "Commands.h"
#include "TrainCommand.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"
#include "Cli/Confirm.h"
#include "Cli/ConsoleControl.h"
#include "MachineTuning/TuningRules.h"
#include "MachineTuning/TuningTrial.h"

#include "ForgeTraining.h"
#include "Logging/RunLog.h"
#include "Settings/MachineSettings.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/VersionManagement.h"
#include "TrainingStage.h"
#include "Utils/MachineLoad.h"

#include <RLGymCPP/ThreadPool.h>
#include <nlohmann/json.hpp>
#include <torch/cuda.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <tuple>

using namespace std;
using namespace RocketForge::Cli;
using namespace RocketForge::MachineTuning;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const char* const TUNE_MACHINE_USAGE =
		"Usage: ForgeConsoleTrainer tune-machine [options]\n"
		"\n"
		"Benchmarks this machine with one stage's real workload, one setting at a time, and writes the fastest values\n"
		"to forge_machine_settings.json. Settings the file already has are used as they are.\n"
		"The file applies to every stage this machine trains. A stage that the Games value would leave with too few steps\n"
		"per player trains fewer games.\n"
		"\n"
		"  --agent <name>            Agent to tune with (default: the GUI-selected agent, else example-agent)\n"
		"  --preset <name>, --file   Settings file that supplies the build, stage and overrides (default: the selected preset)\n"
		"  --stage <name>            Stage to tune with (default: the preset's current stage)\n"
		"  --checkpoint-path <path>  Segment `checkpoints` folder to start from (default: the stage's newest segment)\n"
		"  --fresh-policy            Tune with an untrained policy when the stage has no checkpoint\n"
		"  --recent-opponents        Include recent opponents in every trial\n"
		"  --static-opponents <names>  Include these static opponents in every trial\n"
		"  --max-arenas <n>          Highest arena count to try (default: from the stage's rollout length and GAE)\n"
		"  --skip <settings>         Leave these settings alone, separated by ';', for example \"Environment/Games\"\n"
		"  --retune <settings|all>   Tune these settings again although the file already sets them\n"
		"  --dry-run                 Print the result without writing the file\n"
		"  --yes                     Don't ask before starting on a busy machine\n";

	const char* const AGENT_OPTION = "--agent";
	const char* const PRESET_OPTION = "--preset";
	const char* const FILE_OPTION = "--file";
	const char* const STAGE_OPTION = "--stage";
	const char* const CHECKPOINT_OPTION = "--checkpoint-path";
	const char* const FRESH_POLICY_OPTION = "--fresh-policy";
	const char* const RECENT_OPPONENTS_OPTION = "--recent-opponents";
	const char* const STATIC_OPPONENTS_OPTION = "--static-opponents";
	const char* const MAX_ARENAS_OPTION = "--max-arenas";
	const char* const SKIP_OPTION = "--skip";
	const char* const RETUNE_OPTION = "--retune";
	const char* const DRY_RUN_OPTION = "--dry-run";
	const char* const YES_OPTION = "--yes";

	/** --retune's value for every setting. */
	const char* const EVERY_SETTING = "all";

	constexpr auto LOAD_CHECK_TIME = std::chrono::seconds(3);

	/** Width of the setting and value columns in the step lines, which together line up with the baseline's label. */
	constexpr int NAME_COLUMN = 24;
	constexpr int VALUE_COLUMN = 11;

	string Trimmed(const string& text) {
		const size_t first = text.find_first_not_of(" \t");
		return first == string::npos ? string() : text.substr(first, text.find_last_not_of(" \t") - first + 1);
	}

	string SettingName(const StageParameterOverride& override) {
		return override.group + "/" + override.name;
	}

	optional<TunableSetting> TunableSettingOf(const StageParameterOverride& override) {
		TunableSetting setting;
		if (!TUNABLE_SETTING_NAMES.ValueOf(SettingName(override), setting))
			return nullopt;

		return setting;
	}

	string EveryTunableSettingName() {
		string names;
		for (const auto& [setting, name] : TUNABLE_SETTING_NAMES.entries)
			names += (names.empty() ? "" : ", ") + string(name);

		return names;
	}

	/** The settings in an option's list, such as "Environment/Games; Training/Micro Batch Size". */
	set<TunableSetting> ParseSettingList(const string& option, const string& text) {
		set<TunableSetting> settings;
		stringstream items(text);

		for (string item; getline(items, item, ';');) {
			const string name = Trimmed(item);
			if (name.empty())
				throw CliUsageError(option + ": empty setting name in '" + text + "'");

			TunableSetting setting;
			if (!TUNABLE_SETTING_NAMES.ValueOf(name, setting))
				throw CliUsageError(option + ": tune-machine doesn't tune '" + name + "'. It tunes " + EveryTunableSettingName());

			settings.insert(setting);
		}

		if (settings.empty())
			throw CliUsageError(option + " needs at least one setting");

		return settings;
	}

	string FormatThousands(double value) {
		string digits = to_string(llround(value));
		const size_t firstDigit = digits.front() == '-' ? 1 : 0;
		for (size_t position = digits.size(); position > firstDigit + 3; position -= 3)
			digits.insert(position - 3, ",");

		return digits;
	}

	string FormatGain(double gain) {
		const long percent = lround(gain * 100);
		return (percent >= 0 ? "+" : "") + to_string(percent) + "%";
	}

	string FormatEstimate(double seconds) {
		const long minutes = lround(seconds / 60);
		if (minutes < 1)
			return "a minute";

		if (minutes < 60)
			return to_string(minutes) + " min";

		return to_string(minutes / 60) + " h " + to_string(minutes % 60) + " min";
	}

	string FormatMillions(uint64_t timesteps) {
		ostringstream text;
		text << fixed << setprecision(1) << timesteps / 1e6 << "M";
		return text.str();
	}

	string Padded(const string& text, int width) {
		return text.size() >= size_t(width) ? text + " " : text + string(width - text.size(), ' ');
	}

	/** One step's line: setting, value, speed, gain and verdict, or only the verdict for a value that didn't run. */
	string FormatStep(const TuningStep& step) {
		const string name = TUNABLE_SETTING_NAMES.NameOf(step.setting);
		string line = Padded(name.substr(name.find('/') + 1), NAME_COLUMN) + Padded(step.value, VALUE_COLUMN);
		if (step.sps > 0)
			line += FormatThousands(step.sps) + " SPS   " + FormatGain(step.gain) + "   ";

		return line + step.verdict;
	}

	/** Matches the entry for the same setting as wanted, whatever its value. */
	auto IsSameSetting(const StageParameterOverride& wanted) {
		return [&wanted](const StageParameterOverride& override) {
			return tie(override.kind, override.group, override.name) == tie(wanted.kind, wanted.group, wanted.name);
		};
	}

	/** What a run's log holds: what was tuned, every trial, and how it ended. */
	struct TuningLog {
		string target;
		Overrides machineSettings;
		vector<string> tuned;
		TuningReport report;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("target", target);
			ar.Field("machineSettings", machineSettings);
			ar.Field("tuned", tuned);
			ar.Field("report", report);
		}
	};

	void WriteLog(const TuningRun& run, const TuningReport& report, ostream& out) {
		TuningLog log = {.target = run.target, .machineSettings = run.inputs.machineSettings, .report = report};
		for (const TunableSetting setting : run.inputs.tuned)
			log.tuned.push_back(TUNABLE_SETTING_NAMES.NameOf(setting));

		error_code folderError;
		fs::create_directories(run.logPath.parent_path(), folderError);

		nlohmann::json json;
		RocketForge::JsonSave(log, json);

		// A trial's output and paths are in the system's code page on Windows, so they aren't always valid UTF-8.
		const bool escapeNonAscii = false;
		const string text = json.dump(RocketForge::DEFAULT_JSON_INDENT, ' ', escapeNonAscii, nlohmann::json::error_handler_t::replace);

		string error;
		if (RocketForge::WriteFileAtomically(run.logPath, text, &error))
			out << "Trial log: " << run.logPath.string() << "\n";
		else
			out << "Couldn't save the trial log " << run.logPath.string() << ": " << error << "\n";
	}

	/**
	 * Writes the changes into the file as it is now, keeping a copy of it as <file>.bak.
	 * A setting whose entry changed while tuning ran keeps the new entry, since someone chose it.
	 * Returns the file's settings, or unset when nothing could be written.
	 */
	optional<Overrides> WriteChanges(const TuningRun& run, const Overrides& changes, ostream& out) {
		const fs::path& path = run.settingsPath;
		const MachineSettingsLoadResult current = LoadMachineSettings(path);

		if (!current.ok) {
			out << "Can't write " << path.string() << ", which no longer loads:\n";
			for (const string& error : current.errors)
				out << "  " << error << "\n";

			return nullopt;
		}

		Overrides written = current.value.executionOverrides;
		bool changed = false;

		for (const StageParameterOverride& change : changes) {
			const auto atStart = ranges::find_if(run.inputs.machineSettings, IsSameSetting(change));
			const auto now = ranges::find_if(written, IsSameSetting(change));
			const bool hadEntry = atStart != run.inputs.machineSettings.end();
			const bool hasEntry = now != written.end();
			const bool editedMeanwhile = hadEntry != hasEntry || (hadEntry && atStart->value != now->value);

			if (editedMeanwhile) {
				out << "Left " << SettingName(change) << " alone: it was changed in the file while tuning ran\n";
				continue;
			}

			if (hasEntry)
				now->value = change.value;
			else
				written.push_back(change);

			changed = true;
		}

		if (!changed)
			return written;

		const fs::path backupPath = fs::path(path).concat(".bak");
		const bool hadFile = fs::exists(path);
		error_code copyError;
		if (hadFile)
			fs::copy_file(path, backupPath, fs::copy_options::overwrite_existing, copyError);

		if (copyError) {
			out << "Can't copy " << path.string() << " to " << backupPath.string() << ": " << copyError.message() << "\n";
			return nullopt;
		}

		string saveError;

		if (!SaveMachineSettings(path, {written}, &saveError)) {
			out << "Can't write " << path.string() << ": " << saveError << "\n";
			return nullopt;
		}

		out << "Wrote " << path.string() << ".";
		if (hadFile)
			out << " The previous file is " << backupPath.string();

		out << "\n";
		return written;
	}

	int FinishTuning(const TuningRun& run, const TuningReport& report, ostream& out) {
		const string fileName = run.settingsPath.filename().string();

		switch (report.end) {
		case TuningEnd::Stopped:
			out << "Stopped. " << fileName << " wasn't changed.\n";
			return 1;

		case TuningEnd::BaselineFailed:
			out << "The baseline trial, with the current settings, failed. " << fileName << " wasn't changed.\n" << report.failure << "\n";
			return 1;

		case TuningEnd::CurrentSettingsFailed:
			out << "Settings that had already worked failed twice in a row, so tuning stopped. " << fileName << " wasn't changed.\n"
				<< report.failure << "\n";
			return 1;

		case TuningEnd::NothingFaster:
			out << "Nothing was clearly faster than the current settings, so " << fileName << " is unchanged.\n";
			return 0;

		case TuningEnd::FinalCheckFailed:
		case TuningEnd::Improved:
			break;
		}

		out << "Final check, " << FINAL_CHECK_ROUNDS << " runs each: " << FormatThousands(report.originalSps) << " -> "
			<< FormatThousands(report.tunedSps) << " SPS (" << FormatGain(report.tunedSps / report.originalSps - 1) << ")\n";

		if (report.end == TuningEnd::FinalCheckFailed) {
			out << "The tuned settings weren't clearly faster than the current ones, so " << fileName << " is unchanged.\n";
			return 0;
		}

		const Overrides tuned = LayerParameterOverrides(run.inputs.machineSettings, report.changes);
		optional<Overrides> written = tuned;
		if (run.dryRun)
			out << "Dry run: " << fileName << " wasn't changed.\n";
		else
			written = WriteChanges(run, report.changes, out);

		// A container has no machine file, so it needs every value, not only the changes.
		out << "For a container: train --exec \"" << FormatOverrideList(written.value_or(tuned)) << "\"\n";
		return written ? 0 : 1;
	}

	/** The settings file the target comes from; a missing main preset reads the agent's example, as `train` does. */
	ForgeSettings LoadPresetSettings(const CliArgs& args, const string& agentName, const fs::path& settingsPath) {
		if (args.Get(FILE_OPTION) && !fs::exists(settingsPath))
			throw CliUsageError("settings file not found: " + settingsPath.string());

		bool fileExists = false;
		ForgeSettings settings = LoadSettingsOrTemplate(agentName, settingsPath, fileExists);
		settings.agentName = agentName;
		return settings;
	}

	struct CheckpointChoice {
		fs::path path;

		/** "v1.02 (60.2M steps)", the path, or a note that the policy is untrained. */
		string description;
	};

	CheckpointChoice ChooseCheckpoint(
		const CliArgs& args,
		const TuningTarget& target,
		const vector<QueuePlanEntry>& plan,
		optional<size_t> entryIndex
	) {
		if (const optional<string> path = args.Get(CHECKPOINT_OPTION)) {
			const fs::path folder = fs::absolute(*path);
			RequireCheckpointsFolder(folder);
			return {folder, folder.string()};
		}

		if (args.Has(FRESH_POLICY_OPTION))
			return {{}, "an untrained policy"};

		vector<string> segmentIds;
		if (entryIndex && plan[*entryIndex].kind == ActionKind::Continue)
			segmentIds.push_back(plan[*entryIndex].segmentId);

		segmentIds.push_back(NewestSegmentId(target.agentName, target.buildName, target.stageName));

		const bool includeInactive = true;
		const vector<RocketForge::SegmentVersionSummary> segments =
			ListBuildVersions(target.agentName, target.buildName, target.stageName, includeInactive);

		for (const string& segmentId : segmentIds) {
			const auto segment = ranges::find(segments, segmentId, &RocketForge::SegmentVersionSummary::id);
			if (segmentId.empty() || segment == segments.end())
				continue;

			if (const optional<ResolvedCheckpoint> checkpoint = BuildStorage::LatestSegmentCheckpointIn(segment->rootPath))
				return {checkpoint->root, segmentId + " (" + FormatMillions(checkpoint->timesteps) + " steps)"};
		}

		throw CliUsageError(
			"stage '" + target.stageName + "' has no checkpoint in build " + target.buildName + ". Give one with " + CHECKPOINT_OPTION +
			", or tune with an untrained policy with " + FRESH_POLICY_OPTION + ", whose speeds can mislead"
		);
	}

	optional<int> ReadMaxArenas(const CliArgs& args) {
		const optional<uint64_t> maxArenas = args.GetUint64(MAX_ARENAS_OPTION);
		if (!maxArenas)
			return nullopt;

		if (*maxArenas == 0 || *maxArenas > INT_MAX)
			throw CliUsageError(string(MAX_ARENAS_OPTION) + " must be between 1 and " + to_string(INT_MAX));

		return int(*maxArenas);
	}

	/** Reads the search's starting point from the stage as it trains here: its own values with the machine file applied. */
	TuningInputs ReadTuningInputs(const TuningTarget& target, const Overrides& machineSettings, const optional<int>& maxArenas) {
		GlobalSettings globals;
		globals.metricsEnabled = false;
		globals.executionOverrides = machineSettings;

		StageSettings stageSettings;
		stageSettings.stageName = target.stageName;
		stageSettings.targetTotalTimesteps = UINT64_MAX;
		stageSettings.parameterOverrides = target.stageOverrides;
		if (const optional<RocketForge::TrainingSetupSnapshot> setup = LoadCheckpointTrainingSetup(target.checkpointPath))
			stageSettings.agentSetupOverride = setup->agentSetup;

		const unique_ptr<RocketForge::TrainingStage> stage =
			CreateTrainingStage(target.agentName, target.stageName, globals, stageSettings);
		if (!stage)
			throw CliRuntimeError("could not create stage '" + target.stageName + "' for agent '" + target.agentName + "'");

		const RocketForge::LearnerConfig& config = stage->learnerConfig;
		TuningInputs inputs;
		inputs.machineSettings = machineSettings;
		inputs.timestepsPerIteration = config.rollout.timestepsPerIteration;
		inputs.arenas = config.numGames;
		inputs.batchSize = config.rollout.batchSize;

		// 0 trains each batch in one pass, as the batch size does.
		const int64_t microBatchSize = config.rollout.microBatchSize;
		inputs.microBatchSize = microBatchSize <= 0 || microBatchSize > inputs.batchSize ? inputs.batchSize : microBatchSize;

		const bool usesEntropyGroups = config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && config.PPO().useEntropyController;
		inputs.lowestArenas = usesEntropyGroups ? config.PPO().useEntropyController->arenaGroups : 1;
		inputs.maxArenas = maxArenas;
		if (maxArenas && *maxArenas < inputs.lowestArenas)
			throw CliUsageError(
				string(MAX_ARENAS_OPTION) + " is below the stage's " + to_string(inputs.lowestArenas) +
				" entropy arena groups, which is the fewest arenas it trains with"
			);

		const double cars = RocketForge::AverageCarsPerArena(stage->GetWeightedTeamSizes());
		inputs.estimatedStepsPerArena = double(config.rollout.timestepsPerIteration) / (config.numGames * cars);
		inputs.gaeLookaheadSteps = RocketForge::GaeLookaheadSteps(config.advantages);
		inputs.usesCuda = config.compute.deviceType != RocketForge::LearnerDeviceType::CPU && torch::cuda::is_available();
		inputs.cpu = RLGC::ReadMachineCpuCounts();
		return inputs;
	}

	void PrintFixedSettings(ostream& out, const Overrides& machineSettings, const set<TunableSetting>& tuned) {
		string fixed, other;

		for (const StageParameterOverride& override : machineSettings) {
			const optional<TunableSetting> setting = TunableSettingOf(override);
			if (setting && tuned.contains(*setting))
				continue;

			string& list = setting ? fixed : other;
			list += (list.empty() ? "" : ", ") + override.name + " = " + override.value;
		}

		const string fileName = GetMachineSettingsPath().filename().string();
		if (!fixed.empty())
			out << "Fixed by " << fileName << " (use " << RETUNE_OPTION << " to change): " << fixed << "\n";

		if (!other.empty())
			out << "Also used in every trial: " << other << "\n";
	}

	string FormatMachine(const RLGC::MachineCpuCounts& cpu, const RocketForge::MachineLoad& load) {
		const double bytesPerGigabyte = 1024.0 * 1024 * 1024;
		string machine = to_string(cpu.allCores.physicalCores) + " cores, " + to_string(thread::hardware_concurrency()) + " threads";
		if (!load.gpuName.empty())
			machine += ", " + load.gpuName + " " + to_string(lround(load.gpuMemoryBytes / bytesPerGigabyte)) + " GB";

		return "Machine: " + machine + ". Load: " + RocketForge::FormatMachineLoad(load);
	}

	fs::path MakeLogPath() {
		const time_t now = chrono::system_clock::to_time_t(chrono::system_clock::now());
		tm local{};
#ifdef _WIN32
		localtime_s(&local, &now);
#else
		localtime_r(&now, &local);
#endif

		ostringstream name;
		name << put_time(&local, "%Y%m%d-%H%M%S") << ".json";
		return RocketForge::RunLogFolder() / "machine-tuning" / name.str();
	}

	/** The folder trials write their results to, removed when the command ends. */
	struct TrialFolder {
		fs::path path =
			fs::temp_directory_path() / ("rocketforge-tune-machine-" + to_string(chrono::steady_clock::now().time_since_epoch().count()));

		TrialFolder() { fs::create_directories(path); }

		~TrialFolder() {
			error_code ignored;
			fs::remove_all(path, ignored);
		}
	};

}

optional<size_t> RocketForge::Cli::ChooseTuningEntry(
	const ForgeSettings& settings,
	const vector<QueuePlanEntry>& plan,
	const optional<string>& stageName
) {
	const string nameTheStage = string(", so name the stage to tune with: ") + STAGE_OPTION + " <name>";
	if (!stageName && settings.paramTest)
		throw CliUsageError("the preset is a param test" + nameTheStage);

	if (!stageName && plan.empty())
		throw CliUsageError("the preset's queue is empty" + nameTheStage);

	vector<const QueuePlanEntry*> entries;

	for (const QueuePlanEntry& entry : plan) {
		if (!stageName || entry.stageName == *stageName)
			entries.push_back(&entry);
	}

	if (entries.empty())
		return nullopt;

	const auto unskipped = ranges::find_if(entries, [](const QueuePlanEntry* entry) { return entry->kind != ActionKind::Skip; });
	const QueuePlanEntry& chosen = unskipped != entries.end() ? **unskipped : stageName ? *entries.front() : *entries.back();

	if (!stageName && settings.stages[chosen.stageIndex].transfer)
		throw CliUsageError("the queue's current stage, '" + chosen.stageName + "', learns from a teacher" + nameTheStage);

	return chosen.stageIndex;
}

set<TunableSetting> RocketForge::Cli::ResolveTunedSettings(const CliArgs& args, const Overrides& machineSettings) {
	const optional<string> skipText = args.Get(SKIP_OPTION);
	const optional<string> retuneText = args.Get(RETUNE_OPTION);
	const bool retuneAll = retuneText && Trimmed(*retuneText) == EVERY_SETTING;

	const set<TunableSetting> skipped = skipText ? ParseSettingList(SKIP_OPTION, *skipText) : set<TunableSetting>();
	const set<TunableSetting> retuned = retuneText && !retuneAll ? ParseSettingList(RETUNE_OPTION, *retuneText) : set<TunableSetting>();

	for (const TunableSetting setting : skipped) {
		if (retuned.contains(setting))
			throw CliUsageError(string(TUNABLE_SETTING_NAMES.NameOf(setting)) + " is in both " + SKIP_OPTION + " and " + RETUNE_OPTION);
	}

	set<TunableSetting> tuned;
	for (const auto& [setting, name] : TUNABLE_SETTING_NAMES.entries)
		tuned.insert(setting);

	if (!retuneAll) {
		for (const StageParameterOverride& override : machineSettings) {
			const optional<TunableSetting> setting = TunableSettingOf(override);
			if (setting && !retuned.contains(*setting))
				tuned.erase(*setting);
		}
	}

	for (const TunableSetting setting : skipped)
		tuned.erase(setting);

	return tuned;
}

vector<string> RocketForge::Cli::TrialArguments(
	const TuningTarget& target,
	const CliArgs& args,
	const Trial& trial,
	const fs::path& resultPath
) {
	vector<string> arguments = {"training-benchmark", AGENT_OPTION, target.agentName, STAGE_OPTION, target.stageName, "--stage-workload"};

	if (!target.stageOverrides.empty())
		arguments.insert(arguments.end(), {"--override", FormatOverrideList(target.stageOverrides)});

	if (!trial.settings.empty())
		arguments.insert(arguments.end(), {"--exec", FormatOverrideList(trial.settings)});

	if (!target.checkpointPath.empty())
		arguments.insert(arguments.end(), {CHECKPOINT_OPTION, target.checkpointPath.string()});

	if (args.Has(RECENT_OPPONENTS_OPTION))
		arguments.push_back(RECENT_OPPONENTS_OPTION);

	if (const optional<string> staticOpponents = args.Get(STATIC_OPPONENTS_OPTION))
		arguments.insert(arguments.end(), {STATIC_OPPONENTS_OPTION, *staticOpponents});

	arguments.insert(
		arguments.end(),
		{"--warmup-iterations",
		 to_string(trial.warmupIterations),
		 "--iterations",
		 to_string(trial.measuredIterations),
		 "--json",
		 resultPath.string()}
	);
	return arguments;
}

int RocketForge::Cli::RunTuning(const TuningRun& run, const RunTrialFunction& runTrial, ostream& out) {
	const TuningEvents events = {
		.onBaseline =
			[&out](const TrialOutcome& baseline, int plannedTrials, double trialSeconds) {
				out << Padded("Baseline (current settings)", NAME_COLUMN + VALUE_COLUMN) << FormatThousands(baseline.result.overallSps)
					<< " SPS\n";
				if (plannedTrials > 0)
					out << "About " << FormatEstimate(trialSeconds * plannedTrials) << " for about " << plannedTrials << " more trials\n";
			},
		.onStep = [&out](const TuningStep& step) { out << FormatStep(step) << "\n"; },
	};

	const TuningReport report = TuneMachine(run.inputs, runTrial, events);
	const int exitCode = FinishTuning(run, report, out);
	WriteLog(run, report, out);
	return exitCode;
}

int RocketForge::Cli::RunTuneMachineCommand(const CliArgs& args) {
	if (args.Has(FRESH_POLICY_OPTION) && (args.Get(CHECKPOINT_OPTION) || args.Has(RECENT_OPPONENTS_OPTION)))
		throw CliUsageError(
			string(FRESH_POLICY_OPTION) + " can't be combined with " + CHECKPOINT_OPTION + " or " + RECENT_OPPONENTS_OPTION
		);

	const fs::path machineSettingsPath = GetMachineSettingsPath();
	const MachineSettingsLoadResult machine = LoadMachineSettings(machineSettingsPath);

	if (!machine.ok) {
		string errors;
		for (const string& error : machine.errors)
			errors += "\n  " + error;

		throw CliUsageError("invalid execution settings in " + machineSettingsPath.string() + ":" + errors);
	}

	const Overrides& machineSettings = machine.value.executionOverrides;
	const set<TunableSetting> tuned = ResolveTunedSettings(args, machineSettings);
	const optional<int> maxArenas = ReadMaxArenas(args);

	if (tuned.empty()) {
		PrintFixedSettings(cout, machineSettings, tuned);
		cout << "Every setting is fixed or skipped, so there's nothing to tune.\n";
		return 0;
	}

	TuningTarget target;
	target.agentName = ResolveAgent(args);
	const bool stageRequired = true;
	const optional<string> stageOption = args.Get(STAGE_OPTION) ? optional(ResolveStage(args, stageRequired)) : nullopt;
	const fs::path settingsPath = ResolveSettingsPath(args, target.agentName);
	const ForgeSettings settings = LoadPresetSettings(args, target.agentName, settingsPath);
	target.buildName = settings.buildName.empty() ? string(RocketForge::DEFAULT_BUILD_NAME) : settings.buildName;

	const vector<QueuePlanEntry> plan = PlanQueue(settings);
	const optional<size_t> entryIndex = ChooseTuningEntry(settings, plan, stageOption);
	target.stageName = stageOption.value_or(entryIndex ? settings.stages[*entryIndex].stageName : string());
	if (entryIndex)
		target.stageOverrides = settings.stages[*entryIndex].parameterOverrides;

	const CheckpointChoice checkpoint = ChooseCheckpoint(args, target, plan, entryIndex);
	target.checkpointPath = checkpoint.path;

	TuningRun run;
	run.inputs = ReadTuningInputs(target, machineSettings, maxArenas);
	run.inputs.tuned = tuned;
	run.target = target.agentName + " / " + target.stageName + " from " + checkpoint.description;
	run.settingsPath = machineSettingsPath;
	run.logPath = MakeLogPath();
	run.dryRun = args.Has(DRY_RUN_OPTION);

	InstallStopAndSkipHandlers();
	const RunFinishedNotice runFinishedNotice;

	PrintResolved(
		cout,
		{{"agent", target.agentName}, {"build", target.buildName}, {"preset", ResolvedPresetLabel(args, target.agentName)}}
	);
	cout << "Tuning " << run.target << "\n";

	const RocketForge::MachineLoad load = RocketForge::MeasureMachineLoad(LOAD_CHECK_TIME, StopRequested);
	cout << FormatMachine(run.inputs.cpu, load) << "\n\n";
	PrintFixedSettings(cout, machineSettings, tuned);

	const vector<string> warnings = RocketForge::DescribeHighLoad(load);
	for (const string& warning : warnings)
		cout << "Warning: " << warning << "\n";

	if (!warnings.empty()) {
		const string busyWarning = "Other programs are using the machine, so the results may be wrong.";
		const bool yesGiven = args.Has(YES_OPTION);
		const bool interactive = StdinIsInteractive();

		// Without a terminal to answer on, the warning is enough: a script that runs it has chosen to.
		if (yesGiven || !interactive)
			cout << busyWarning << "\n";
		else if (ConfirmDestructive(busyWarning, yesGiven, interactive, cin, cout) != ConfirmResult::Confirmed) {
			cout << "Nothing was changed.\n";
			return 1;
		}
	}

	if (StopRequested()) {
		cout << "Stopped. Nothing was changed.\n";
		return 1;
	}

	cout << "\n";
	const TrialFolder trialFolder;
	const fs::path resultPath = trialFolder.path / "result.json";
	const RunTrialFunction runTrial = [&](const Trial& trial) {
		return RunTrialProcess(trial, TrialArguments(target, args, trial, resultPath), resultPath);
	};

	return RunTuning(run, runTrial, cout);
}

vector<CliCommand> RocketForge::Cli::MachineTuningCommands() {
	CliCommand tuneMachine;
	tuneMachine.name = "tune-machine";
	tuneMachine.group = "Benchmarking";
	tuneMachine.summary = "Benchmarks this machine's fastest settings and writes forge_machine_settings.json";
	tuneMachine.usage = TUNE_MACHINE_USAGE;
	tuneMachine.options.valueOptions = {
		AGENT_OPTION,
		PRESET_OPTION,
		FILE_OPTION,
		STAGE_OPTION,
		CHECKPOINT_OPTION,
		STATIC_OPPONENTS_OPTION,
		MAX_ARENAS_OPTION,
		SKIP_OPTION,
		RETUNE_OPTION,
	};
	tuneMachine.options.switches = {FRESH_POLICY_OPTION, RECENT_OPPONENTS_OPTION, DRY_RUN_OPTION, YES_OPTION};
	tuneMachine.run = RunTuneMachineCommand;

	return {tuneMachine};
}
