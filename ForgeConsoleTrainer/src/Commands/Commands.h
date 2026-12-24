#pragma once

#include "Cli/CommandTable.h"

#include "Settings/ForgeDebugSettings.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingParameterOverride.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <RocketForgeLearner/Training/TrainingGraphComparison.h>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <iosfwd>
#include <iosfwd>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace RocketForge {
	class TrainingStage;
	struct WeightedTeamSize;
}

namespace RocketForgeTraining {
	struct ForgeSettings;
	struct ModelBenchmarkSettings;
}

namespace RocketForge::Cli {

/** The Bots group: `create-bot`. */
std::vector<CliCommand> BotCommands();

/** `create-bot <Name>`: copies ExampleBot into Bots/<Name>. Exit 2 for a missing or invalid name. */
int RunCreateBotCommand(const CliArgs& args);
int RunCreateBotCommand(
	const CliArgs& args,
	const std::filesystem::path& exampleBotRoot,
	const std::filesystem::path& botsRoot,
	const std::vector<std::string>& registeredAgents,
	std::ostream& out);

/** The Training group: `train`. */
std::vector<CliCommand> TrainingCommands();

/** The Training group's preset commands: `reset-progress` and `param-test`. */
std::vector<CliCommand> PresetCommands();

/** `reset-progress`: confirms, then clears a preset's recorded progress. Exit 2 when it refuses to ask, 1 when declined. */
int RunResetProgressCommand(const CliArgs& args);
int RunResetProgressCommand(const CliArgs& args, bool interactive, std::istream& in, std::ostream& out);

/** `param-test benchmark-setup`: writes a finished param test's arms into the Model Benchmarking setup. */
int RunParamTestCommand(const CliArgs& args);
int RunParamTestCommand(const CliArgs& args, const std::filesystem::path& benchmarkSettingsPath, std::ostream& out);

/** The Inspect group: `list`. */
std::vector<CliCommand> InspectCommands();

/** The Models group: `delete-segment`, `prune`, `export-rlbot`, `export-submittal` and `upgrade-saves`. */
std::vector<CliCommand> ModelCommands();

/** `delete-segment`: confirms, then removes the segment. Exit 2 when it refuses to ask, 1 when declined. */
int RunDeleteSegmentCommand(const CliArgs& args);
int RunDeleteSegmentCommand(const CliArgs& args, bool interactive, std::istream& in, std::ostream& out);

/** `prune`: confirms, then keeps only the newest checkpoint of the segment or of every segment. */
int RunPruneCommand(const CliArgs& args);
int RunPruneCommand(const CliArgs& args, bool interactive, std::istream& in, std::ostream& out);

int RunExportRlbotCommand(const CliArgs& args);
int RunExportSubmittalCommand(const CliArgs& args);

/** `upgrade-saves`: converts a Models folder or a model folder to the current save format, printing what it changed. */
int RunUpgradeSavesCommand(const CliArgs& args, std::ostream& out);

/** One `list` subject's data: the table, the same rows as JSON, and the values the subject resolved to get there. */
struct ListOutput {
	std::vector<std::string> headers;
	std::vector<std::vector<std::string>> rows;
	nlohmann::json json = nlohmann::json::array();
	std::vector<std::pair<std::string, std::string>> resolved;
};

/** Collects one `list` subject's data without printing. Throws CliUsageError for an unknown subject or unresolvable option. */
ListOutput ListSubject(const std::string& subject, const CliArgs& args);

/** `list <subject>`: the table on stdout, or with --json the JSON on stdout and the resolved values on stderr. */
int RunListCommand(const CliArgs& args);

/** The Debug & analysis group's JSON-configured render: `debug`. */
std::vector<CliCommand> DebugCommands();

/**
 * Applies `debug`'s one-run flags to the loaded forge_debug_settings.json, in that file's encoding.
 * stageTeamSizes is the rendered stage's weighted list, which --team-size labels index into.
 * Throws CliUsageError for a conflicting or unknown value.
 */
RocketForgeTraining::ForgeDebugSettings ApplyDebugOverrides(
	const CliArgs& args,
	RocketForgeTraining::ForgeDebugSettings loaded,
	const std::vector<RocketForge::WeightedTeamSize>& stageTeamSizes);

/** `debug`: renders a model in RocketSimVis until 'q' (Windows) or a stop signal. Never writes the debug settings. */
int RunDebugCommand(const CliArgs& args);

/** The rest of the Debug & analysis group: `reward-table`, `reward-analysis` and `action-trace`. */
std::vector<CliCommand> AnalysisCommands();

/** The Debug & analysis group's `check-graphs`. */
std::vector<CliCommand> GraphCheckCommands();

/**
 * `check-graphs`: trains the stage's networks with and without CUDA graphs and compares them.
 * Exit 1 when they differ or can't be compared.
 */
int RunCheckGraphsCommand(const CliArgs& args);

/** True when training with graphs, and training without them a second time, both end close enough to call the same. */
bool GraphsAgree(const TrainingGraphComparison::Difference& difference);

/** Prints how each network compares, and the metrics that differ. Returns 0 when every network agrees and 1 otherwise. */
int ReportGraphComparison(const TrainingGraphComparison& comparison, std::ostream& out);

/** The Benchmarking group: `training-benchmark` and `model-benchmark`. */
std::vector<CliCommand> BenchmarkCommands();

/** The Benchmarking group's `tune-machine`. */
std::vector<CliCommand> MachineTuningCommands();

/** The rest of the Benchmarking group: `start-library` and `evaluate-snapshots`. */
std::vector<CliCommand> EvaluationCommands();

/** `training-benchmark`: a bounded training run reporting steady-state steps per second. Never writes settings or checkpoints. */
int RunTrainingBenchmarkCommand(const CliArgs& args);

/** Uses the stage's rollout graph setting unless a single CLI switch overrides it. */
bool ResolveBenchmarkRolloutGraphs(const CliArgs& args, bool stageDefault);

/** Finds the spec an override item names, or nullptr when the option doesn't accept it. */
using OverrideLookup = const HyperparameterOverrideSpec* (*)(const std::string& group, const std::string& name);

/**
 * Parses an override list such as training-benchmark's --override value: items separated by ';',
 * each "<Group>/<Name>=<value>" for a hyperparameter or "reward:<Name>=<value>" for a reward weight.
 * Throws CliUsageError, naming optionName, for a malformed item, a hyperparameter findSetting doesn't know,
 * or a value the hyperparameter doesn't accept.
 */
std::vector<RocketForgeTraining::StageParameterOverride> ParseBenchmarkOverrides(
	const std::string& text,
	const std::string& optionName = "--override",
	OverrideLookup findSetting = FindHyperparameterOverride
);

/** Items in the form ParseBenchmarkOverrides reads back. */
std::string FormatOverrideList(const std::vector<RocketForgeTraining::StageParameterOverride>& overrides);

/**
 * Throws CliUsageError for a training-benchmark option that sets a value --stage-workload takes from the stage,
 * for --exec without --stage-workload, or for --performance-cores next to --exec, which carries that setting itself.
 */
void RequireCompatibleWorkloadOptions(const CliArgs& args);

/** The parameterOverrides of the first queue entry that trains stageName. Throws CliUsageError when none does or the preset is a param test. */
std::vector<RocketForgeTraining::StageParameterOverride> PresetStageOverrides(
	const RocketForgeTraining::ForgeSettings& settings, const std::string& stageName);

/** Throws CliUsageError for a reward-weight override naming a reward the stage doesn't have, which applying would skip silently. */
void RequireOverriddenRewardsExist(TrainingStage& stage, const std::vector<RocketForgeTraining::StageParameterOverride>& overrides);

/**
 * training-benchmark's optimizer batch: the stage's batch when an override set Training/Batch Size, else one batch per iteration.
 * The stage applies its overrides before this runs, so stageBatchSize already holds an overridden value.
 */
int64_t ResolveBenchmarkBatchSize(
	int64_t timesteps,
	int64_t stageBatchSize,
	const std::vector<RocketForgeTraining::StageParameterOverride>& overrides
);

/**
 * The overrides training-benchmark applies, each layer replacing the same setting in the one below:
 * the optional --lean setup, then --preset's or --file's, then --override's.
 */
std::vector<RocketForgeTraining::StageParameterOverride> ResolveTrainingBenchmarkOverrides(
	const CliArgs& args, const std::string& agentName, const std::string& stageName);

/**
 * The training setup saved with the segment that a --checkpoint-path value points into:
 * its `checkpoints` or `temp_checkpoints` folder, or one numbered checkpoint inside either.
 * Unset when the path is empty, isn't in a segment, or the segment saved no setup.
 * Throws CliRuntimeError when the setup can't be read or has no agent setup.
 */
std::optional<RocketForge::TrainingSetupSnapshot> LoadCheckpointTrainingSetup(const std::filesystem::path& checkpointPath);

/** Loads a Model Benchmark settings file. Throws CliUsageError when it's missing or unreadable, or names a game mode the benchmark can't play. */
RocketForgeTraining::ModelBenchmarkSettings ReadModelBenchmarkSettings(const std::filesystem::path& path);

/** `model-benchmark`: runs the persisted benchmark setup and writes the GUI-importable workbook. Exit 2 when the setup cannot resolve. */
int RunModelBenchmarkCommand(const CliArgs& args);

/** Throws CliUsageError unless --checkpoint-path's folder holds at least one checkpoint, as a segment's `checkpoints` folder does. */
void RequireCheckpointsFolder(const std::filesystem::path& folder);

/**
 * Creates the folder of a results file and checks that the file can be written, so a bad --out fails before a long run.
 * A file already there keeps its contents.
 * Throws CliUsageError when the path is an existing folder, CliRuntimeError when the folder can't be created or the file written.
 */
void PrepareOutputFile(const std::filesystem::path& outputPath);

/** The Script plumbing group: `models-path`, `settings-path`, `build-info`, `sync-manifest` and `merge-segment-ids`; stdout is machine-read. */
std::vector<CliCommand> PlumbingCommands();

}
