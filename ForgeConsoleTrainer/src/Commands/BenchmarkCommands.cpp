#include "Commands.h"
#include "TrainCommand.h"
#include "TrainingBenchmarkResult.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"
#include "Cli/ConsoleControl.h"
#include "Cli/ScopedTempFolder.h"
#include "Cli/TextTable.h"

#include "ForgeTraining.h"
#include "ModelBenchmark/ModelBenchmarkExport.h"
#include "ModelBenchmark/ModelBenchmarkRoster.h"
#include "Settings/ForgeSettings.h"
#include "StageRegistry.h"
#include "StaticOpponents/StaticOpponentSelection.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingStage.h"
#include "Utils/SteadyStateSps.h"

#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <RocketForgeInference/Networks/ModelNames.h>
#include <RLGymCPP/ThreadPool.h>
#include <RocketSim/Engine.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string_view>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <set>
#include <sstream>

using namespace std;
using namespace RocketForge;
using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const char* const TRAINING_BENCHMARK_USAGE =
		"Usage: ForgeConsoleTrainer training-benchmark --stage <name> [options]\n"
		"\n"
		"Runs a bounded training benchmark with detailed timing buckets.\n"
		"Training uses the stage's precision (FP16 by default), with CUDA graphs for eligible training updates.\n"
		"Normal runs use the stage's training features. Use --lean to time the policy and one main critic with Adam.\n"
		"Lean runs disable self-imitation, Fisher, reachability, HL-Gauss, the goal critic and entropy control.\n"
		"Metrics and checkpoint writes are always off, and skill tracking is off unless --skill-tests is given.\n"
		"Entropy groups are limited to the arena count. Fewer than five arenas disable entropy control for the benchmark.\n"
		"\n"
		"Options:\n"
		"  --stage <name>              Stage to benchmark (required; see `list stages`)\n"
		"  --agent <name>              Agent the stage belongs to (default: the GUI-selected agent, else example-agent)\n"
		"  --checkpoint-path <path>    Segment `checkpoints` folder to start from instead of a fresh policy\n"
		"  --fresh-critics             Load only the policy from --checkpoint-path;\n"
		"                              the critics, their optimizers and return stats start fresh\n"
		"  --graphs                    Enable rollout CUDA graphs (default: stage setting)\n"
		"  --no-rollout-graphs         Disable rollout CUDA graphs\n"
		"  --no-training-graphs        Run every training update eagerly\n"
		"  --lean                      Time the policy and one main critic with Adam and no training add-ons\n"
		"  --all-features              Use the stage's training features (default; accepted for compatibility)\n"
		"  --tf32                      Allow TF32 tensor-core matmuls (CUDA only; changes numerics; use it in both arms unless it is the change being measured)\n"
		"  --goal-critic-beta <n>      Enable the PPO goal critic with this blend fraction (0 fits goal values without blending advantages)\n"
		"  --fp32-train                Use FP32 for PPO or the PPG policy phase\n"
		"  --bf16-train                Use BF16 for CUDA PPO or the PPG policy phase (compute capability 8+)\n"
		"  --fp16-train                Use scaled FP16 for CUDA PPO\n"
		"  --recent-opponents          Train against the build's recent policy versions (needs --checkpoint-path)\n"
		"  --recent-cohort <n>         Selectable recent-opponent slots (stage default)\n"
		"  --recent-rotation <n>       Learner timesteps per slot rotation (stage default)\n"
		"  --recent-sampling <mode>    Uniform, Observe, or Hard (stage default)\n"
		"  --static-opponents <names>  Train against these static opponents, separated by ','. Each name is a source agent such as Nexto,\n"
		"                              a display name or a selection key, and picks that source's latest version.\n"
		"                              The Build's own static-opponent list is left unchanged.\n"
		"                              Set their share with \"Saving/Train Against Static Percent\" (stage default)\n"
		"  --skill-tests               Run a skill test after every iteration; each logs its time by phase (needs --checkpoint-path).\n"
		"                              It plays copies of the checkpoint Build's skill benchmarks and skill references,\n"
		"                              so their ratings and files are left unchanged\n"
		"  --warmup-iterations <n>     Iterations excluded from the steady-state figures (default: 3)\n"
		"  --iterations <n>            Measured iterations (default: 4)\n"
		"  --timesteps <n>             Timesteps per iteration (default: 8192)\n"
		"  --arenas <n>                Parallel games (default: 128)\n"
		"  --microbatch <n>            Maximum rows per PPO microbatch (default: 4096)\n"
		"  --seed <n>                  Random seed (default: 1234)\n"
		"  --performance-cores         Windows hybrid CPUs: collect on P-cores only\n"
		"  --phase-timers              Wait for the GPU around each timed phase, so each phase's time is its own (slows the run)\n"
		"  --stage-workload            Use the stage's own arenas, steps, batch, microbatch, graphs and TF32, with its overrides\n"
		"  --exec <items|file>         Execution settings to apply, as for `train --exec` (needs --stage-workload)\n"
		"  --json <path>               Also write the speeds, microbatch rows and steps per arena to this file\n"
		"\n"
		"Overrides (the stage's defaults, then --lean if selected, then the preset's, then --override;\n"
		"the options above win over all of them):\n"
		"  --preset <name>             Take the parameterOverrides of this preset's queue entry for the stage\n"
		"  --file <path>               Like --preset, from a settings file\n"
		"  --preset-stage <name>       Queue entry to take them from (default: the first entry for --stage)\n"
		"  --override <items>          Overrides separated by ';': <Group>/<Name>=<value> or reward:<Name>=<value>,\n"
		"                              for example \"Training/Self Imitation=false;Training/Entropy Controller=off\"\n"
		"Each iteration is one optimizer batch unless an override sets Training/Batch Size.\n";

	/** Trains the policy and one main critic with Adam, so the timings show the networks' own cost. */
	const char* const LEAN_TRAINING_OVERRIDES =
		"Training/Self Imitation=false;Training/Fisher Penalty=false;Training/Reachability=false;Training/HL-Gauss=false;"
		"Training/Goal Critic=false;Training/Critic Networks=1;Training/Entropy Controller=off;Training/Policy Optimizer=ADAM";

	const char* const MODEL_BENCHMARK_USAGE =
		"Usage: ForgeConsoleTrainer model-benchmark [options]\n"
		"\n"
		"Runs the model benchmark described by forge_model_benchmark_settings.json and writes the same workbook the GUI exports.\n"
		"Entries that give only agentName, buildName and versionId resolve to that segment's newest checkpoint.\n"
		"Imported models use sourceLabel (or buildName) \"Imported Model\" and their folder name as versionId.\n"
		"Models are named \"agent / build / versionId\", so each one can be selected once.\n"
		"The gameMode setting picks Soccar, Hoops, Dropshot, Snowday or Heatseeker (default: Soccar).\n"
		"Every model must play that mode.\n"
		"\n"
		"Options:\n"
		"  --settings <path>           Benchmark settings file (default: forge_model_benchmark_settings.json at the repo root)\n"
		"  --out <path>                Workbook to write (default: Model Benchmarks/model-benchmark-<timestamp>.xml)\n"
		"  --arenas <n>                Override the number of parallel games\n"
		"  --max-games-per-mode <n>    Override the game budget per team size\n"
		"  --seed <n>                  Override the seed (0 picks a new one)\n"
		"  --optional-stats            Collect gameplay statistics\n"
		"  --no-optional-stats         Skip gameplay statistics\n"
		"  --run-until-max             Play the full game budget\n"
		"  --stop-early                Stop once the stopping rules are met\n"
		"  --all-primary               Treat every model as primary\n";

	optional<uint64_t> GetPositive(const CliArgs& args, const string& option)
	{
		const optional<uint64_t> value = args.GetUint64(option);
		if (value.has_value() && (*value == 0 || *value > static_cast<uint64_t>(INT64_MAX)))
			throw CliUsageError(option + " must be a positive number that fits in 63 bits (got " + to_string(*value) + ")");

		return value;
	}

	/** A random version-4 UUID in the GUI's run-id format (lowercase, no braces). */
	string MakeRunId()
	{
		random_device entropy;
		mt19937_64 generator((static_cast<uint64_t>(entropy()) << 32) | entropy());

		const uint64_t high = (generator() & ~0xF000ULL) | 0x4000ULL;
		const uint64_t low = (generator() & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;

		const unsigned timeLow = static_cast<unsigned>(high >> 32);
		const unsigned timeMid = static_cast<unsigned>((high >> 16) & 0xFFFF);
		const unsigned timeHigh = static_cast<unsigned>(high & 0xFFFF);
		const unsigned clockSequence = static_cast<unsigned>(low >> 48);
		const unsigned long long node = low & 0xFFFFFFFFFFFFULL;

		char text[37];
		snprintf(text, sizeof(text), "%08x-%04x-%04x-%04x-%012llx", timeLow, timeMid, timeHigh, clockSequence, node);

		return text;
	}

	string FormatDuration(double seconds)
	{
		if (seconds < 0.0)
			return "--";

		const int64_t total = static_cast<int64_t>(seconds + 0.5);
		const int64_t hours = total / 3600;
		const int64_t minutes = (total / 60) % 60;

		if (hours > 0)
			return to_string(hours) + "h" + to_string(minutes) + "m" + to_string(total % 60) + "s";
		if (minutes > 0)
			return to_string(minutes) + "m" + to_string(total % 60) + "s";

		return to_string(total) + "s";
	}

	string FormatNumber(double value, int decimals)
	{
		char text[32];
		snprintf(text, sizeof(text), "%.*f", decimals, value);

		return text;
	}

	string FormatProgressLine(const ModelBenchmarkProgress& progress)
	{
		ostringstream line;
		line << "[benchmark] " << (progress.label.empty() ? "all" : progress.label);
		if (progress.maxGames > 0)
			line << " scored " << progress.scoredGames << "/" << progress.maxGames;
		line << "  " << FormatNumber(progress.snapshotGamesPerSecond, 1) << " games/s";
		line << "  eta " << FormatDuration(progress.estimatedRemainingSeconds);

		return line.str();
	}

	string JoinLines(const vector<string>& lines)
	{
		string joined;
		for (size_t i = 0; i < lines.size(); i++)
			joined += (i == 0 ? "" : "\n  ") + lines[i];

		return joined;
	}

	string FormatOverride(const StageParameterOverride& override)
	{
		if (override.kind == StageParameterOverrideKind::RewardWeight)
			return "reward:" + override.name + "=" + override.value;

		return override.group + "/" + override.name + "=" + override.value;
	}

	double ReportedOrZero(const RocketForge::Report& report, const string& metric) {
		return report.Has(metric) ? report[metric] : 0;
	}

	ModelBenchmarkSettings LoadSettingsWithOverrides(const CliArgs& args, const fs::path& settingsPath)
	{
		if (args.Has("--optional-stats") && args.Has("--no-optional-stats"))
			throw CliUsageError("--optional-stats and --no-optional-stats can't be combined");
		if (args.Has("--run-until-max") && args.Has("--stop-early"))
			throw CliUsageError("--run-until-max and --stop-early can't be combined");

		ModelBenchmarkSettings settings = ReadModelBenchmarkSettings(settingsPath);

		if (const optional<uint64_t> arenas = GetPositive(args, "--arenas"))
			settings.numArenas = static_cast<int>(min<uint64_t>(*arenas, INT_MAX));
		if (const optional<uint64_t> maxGames = GetPositive(args, "--max-games-per-mode"))
			settings.maxGamesPerMode = static_cast<int>(min<uint64_t>(*maxGames, INT_MAX));
		if (const optional<uint64_t> seed = args.GetUint64("--seed"))
			settings.seed = *seed;

		if (args.Has("--optional-stats"))
			settings.collectOptionalStats = true;
		if (args.Has("--no-optional-stats"))
			settings.collectOptionalStats = false;
		if (args.Has("--run-until-max"))
			settings.runUntilMaxGames = true;
		if (args.Has("--stop-early"))
			settings.runUntilMaxGames = false;

		return settings;
	}

	void PrintSummary(const ModelBenchmarkResult& result)
	{
		cout << "\nScored games: " << result.scoredGames << "  No-result games: " << result.noResultGames
			<< "  Elapsed: " << FormatDuration(result.elapsedSeconds) << "\n\n";

		const bool mmrAvailable = result.overallMmrAvailable;

		vector<vector<string>> rows;
		for (const ModelBenchmarkRankingRow& row : result.rankings) {
			rows.push_back({
				mmrAvailable ? to_string(row.rank) : "N/A",
				row.modelName,
				mmrAvailable ? FormatNumber(row.relativeMmr, 0) : "N/A",
				mmrAvailable ? "[" + FormatNumber(row.rangeLow, 0) + ", " + FormatNumber(row.rangeHigh, 0) + "]" : "N/A",
				to_string(row.totalRecord.wins) + "-" + to_string(row.totalRecord.losses) + "-" + to_string(row.totalRecord.noResults),
			});
		}

		cout << FormatTable({"Rank", "Model", "MMR", "Range", "Record (W-L-NR)"}, rows);
	}

	/** The newest numbered checkpoint's total_iterations, so the benchmark can run its iterations on top of a loaded checkpoint. */
	uint64_t ReadCheckpointTotalIterations(const fs::path& checkpointRoot)
	{
		const set<int64_t> timesteps = RocketForge::CheckpointFolders::FindCheckpointDirs(checkpointRoot);
		if (timesteps.empty())
			return 0;

		ifstream in(checkpointRoot / to_string(*timesteps.rbegin()) / RUNNING_STATS_FILE_NAME);
		if (!in.good())
			return 0;

		const nlohmann::json stats = nlohmann::json::parse(in, nullptr, false);
		if (stats.is_discarded())
			return 0;

		return stats.value("total_iterations", uint64_t{ 0 });
	}

	/**
	 * Copies a registry of opponent checkpoints, such as the skill references, to `to`.
	 * A registry reads a relative checkpoint_path against its own folder, so the copy holds those paths made absolute.
	 * Throws CliRuntimeError if `from` can't be read as a JSON object.
	 */
	void CopyCheckpointRegistry(const fs::path& from, const fs::path& to) {
		ifstream in(from);
		nlohmann::json registry = nlohmann::json::parse(in, nullptr, false);
		if (registry.is_discarded() || !registry.is_object())
			throw CliRuntimeError("Could not read " + from.string());

		for (auto& [key, entries] : registry.items()) {
			if (!entries.is_array())
				continue;

			for (nlohmann::json& entry : entries) {
				if (!entry.is_object() || !entry.contains("checkpoint_path") || !entry["checkpoint_path"].is_string())
					continue;

				const fs::path checkpointPath = entry["checkpoint_path"].get<string>();
				if (!checkpointPath.empty() && checkpointPath.is_relative())
					entry["checkpoint_path"] = (from.parent_path() / checkpointPath).lexically_normal().string();
			}
		}

		const int indent = 4;
		ofstream out(to);
		out << registry.dump(indent);
		if (!out.good())
			throw CliRuntimeError("Could not write " + to.string());
	}

	string Lowercase(string text) {
		ranges::transform(text, text.begin(), [](unsigned char c) { return static_cast<char>(tolower(c)); });
		return text;
	}

	/**
	 * The static opponents a --static-opponents list names, each the matching candidate with the most timesteps.
	 * A name matches a candidate's source agent, display name or selection key, ignoring case.
	 */
	vector<StaticOpponentSelectionEntry> ResolveBenchmarkStaticOpponents(const string& agentName, const string& names) {
		const vector<StaticOpponentCandidate> candidates = ListStaticOpponentCandidates(agentName);
		vector<StaticOpponentSelectionEntry> entries;
		stringstream items(names);
		string name;

		while (getline(items, name, ',')) {
			const size_t first = name.find_first_not_of(" \t");
			name = first == string::npos ? string{} : name.substr(first, name.find_last_not_of(" \t") - first + 1);

			if (name.empty())
				throw CliUsageError("--static-opponents: empty opponent name in '" + names + "'");

			const string wanted = Lowercase(name);
			const StaticOpponentCandidate* best = nullptr;

			for (const StaticOpponentCandidate& candidate : candidates) {
				const StaticOpponentSelectionEntry& selection = candidate.selection;
				const bool matches = Lowercase(selection.sourceAgentName) == wanted || Lowercase(selection.displayName) == wanted ||
					Lowercase(MakeStaticOpponentSelectionKey(selection)) == wanted;

				if (matches && (!best || candidate.latestTimesteps > best->latestTimesteps))
					best = &candidate;
			}

			if (!best) {
				set<string> sources;
				for (const StaticOpponentCandidate& candidate : candidates)
					sources.insert(candidate.selection.sourceAgentName);

				string available;
				for (const string& source : sources)
					available += (available.empty() ? "" : ", ") + source;

				throw CliUsageError(
					"--static-opponents: no static opponent named '" + name + "' for " + agentName +
					" (sources: " + (available.empty() ? "none" : available) + ")"
				);
			}

			entries.push_back(best->selection);
		}

		if (entries.empty())
			throw CliUsageError("--static-opponents needs at least one name");

		return entries;
	}

	bool IsCheckpointsFolder(const fs::path& folder) {
		return folder.filename() == BuildStorage::CHECKPOINTS_FOLDER_NAME ||
			folder.filename() == BuildStorage::TEMP_CHECKPOINTS_FOLDER_NAME;
	}

	/**
	 * The segment folder a --checkpoint-path points into:
	 * its `checkpoints` or `temp_checkpoints` folder, or one numbered folder inside either.
	 * Empty for any other path.
	 */
	fs::path SegmentRootOfCheckpointPath(const fs::path& checkpointPath)
	{
		if (IsCheckpointsFolder(checkpointPath))
			return checkpointPath.parent_path();

		if (IsCheckpointsFolder(checkpointPath.parent_path()))
			return checkpointPath.parent_path().parent_path();

		return {};
	}

}

int64_t RocketForge::Cli::ResolveBenchmarkBatchSize(
	int64_t timesteps,
	int64_t stageBatchSize,
	const vector<StageParameterOverride>& overrides
) {
	const bool overridden = ranges::any_of(overrides, [](const StageParameterOverride& override) {
		return override.kind == StageParameterOverrideKind::Hyperparameter && override.group == "Training" && override.name == "Batch Size";
	});

	return overridden ? stageBatchSize : timesteps;
}

bool RocketForge::Cli::ResolveBenchmarkRolloutGraphs(const CliArgs& args, bool stageDefault) {
	const bool enable = args.Has("--graphs");
	const bool disable = args.Has("--no-rollout-graphs");
	if (enable && disable)
		throw CliUsageError("--graphs and --no-rollout-graphs can't be combined");

	if (enable || disable)
		return enable;

	return stageDefault;
}

string RocketForge::Cli::FormatOverrideList(const vector<StageParameterOverride>& overrides) {
	string list;
	for (const StageParameterOverride& override : overrides)
		list += (list.empty() ? "" : ";") + FormatOverride(override);

	return list;
}

void RocketForge::Cli::RequireCompatibleWorkloadOptions(const CliArgs& args) {
	const bool hasExec = args.Get("--exec").has_value();

	if (!args.Has("--stage-workload")) {
		if (hasExec)
			throw CliUsageError("--exec needs --stage-workload");

		return;
	}

	for (const char* option :
		 {"--arenas", "--timesteps", "--microbatch", "--graphs", "--no-rollout-graphs", "--no-training-graphs", "--tf32"}) {
		if (args.Has(option) || args.Get(option))
			throw CliUsageError(string(option) + " can't be combined with --stage-workload, which takes that value from the stage");
	}

	if (hasExec && args.Has("--performance-cores"))
		throw CliUsageError(
			"--performance-cores can't be combined with --exec; add \"Environment/Performance Cores Only=true\" to --exec instead"
		);
}

optional<TrainingSetupSnapshot> RocketForge::Cli::LoadCheckpointTrainingSetup(const fs::path& checkpointPath) {
	const fs::path segmentRoot = SegmentRootOfCheckpointPath(checkpointPath);
	const fs::path setupPath = segmentRoot / TrainingSetupSnapshot::FILE_NAME;
	if (segmentRoot.empty() || !fs::exists(setupPath))
		return nullopt;

	string setupError;
	optional<TrainingSetupSnapshot> setup = LoadTrainingSetupSnapshot(setupPath, &setupError);
	if (!setup.has_value())
		throw CliRuntimeError("failed to load the checkpoint's saved training setup: " + setupError);

	if (!setup->agentSetup.has_value())
		throw CliRuntimeError("the checkpoint's saved training setup has no agent setup metadata");

	return setup;
}

void RocketForge::Cli::RequireOverriddenRewardsExist(TrainingStage& stage, const vector<StageParameterOverride>& overrides) {
	set<string> rewardNames;
	for (const auto& [name, weight] : stage.ListRewardWeights())
		rewardNames.insert(name);

	for (const StageParameterOverride& override : overrides) {
		if (override.kind == StageParameterOverrideKind::RewardWeight && !rewardNames.contains(override.name))
			throw CliUsageError("reward weight override names a reward the stage doesn't have: " + override.name);
	}
}

int RocketForge::Cli::RunTrainingBenchmarkCommand(const CliArgs& args)
{
	RequireCompatibleWorkloadOptions(args);
	const string agentName = ResolveAgent(args);
	const string stageName = ResolveStage(args, true);

	const optional<double> goalBeta = args.GetDouble("--goal-critic-beta");
	if (goalBeta && (!std::isfinite(*goalBeta) || *goalBeta < 0 || *goalBeta > std::numeric_limits<float>::max()))
		throw CliUsageError("--goal-critic-beta must be finite and nonnegative");
	const bool useStageWorkload = args.Has("--stage-workload");
	const bool fp32Training = args.Has("--fp32-train");
	const bool bf16Training = args.Has("--bf16-train") || args.Has("--half-train");
	const bool fp16Training = args.Has("--fp16-train");
	if (int(fp32Training) + int(bf16Training) + int(fp16Training) > 1)
		throw CliUsageError("select only one of --fp32-train, --bf16-train and --fp16-train");
	const bool useRecentOpponents = args.Has("--recent-opponents");
	const auto cohortSize = GetPositive(args, "--recent-cohort");
	const auto rotationSteps = GetPositive(args, "--recent-rotation");
	const auto samplingName = args.Get("--recent-sampling");
	RocketForge::RecentOpponentSampling sampling = RocketForge::RecentOpponentSampling::Uniform;
	if ((cohortSize || rotationSteps || samplingName) && !useRecentOpponents)
		throw CliUsageError("recent cohort, rotation and sampling options require --recent-opponents");
	if (cohortSize && *cohortSize >= INT_MAX)
		throw CliUsageError("--recent-cohort is too large");
	if (samplingName && !RocketForge::RECENT_OPPONENT_SAMPLING_NAMES.ValueOf(*samplingName, sampling))
		throw CliUsageError("--recent-sampling must be Uniform, Observe, or Hard");

	const optional<string> staticOpponentNames = args.Get("--static-opponents");
	const vector<StaticOpponentSelectionEntry> staticOpponents =
		staticOpponentNames ? ResolveBenchmarkStaticOpponents(agentName, *staticOpponentNames) : vector<StaticOpponentSelectionEntry>{};

	const uint64_t iterations = GetPositive(args, "--iterations").value_or(4);
	const uint64_t warmupIterations = args.GetUint64("--warmup-iterations").value_or(3);
	const int64_t timesteps = static_cast<int64_t>(GetPositive(args, "--timesteps").value_or(8192));
	const int64_t arenas = static_cast<int64_t>(GetPositive(args, "--arenas").value_or(128));
	const int64_t microBatch = static_cast<int64_t>(GetPositive(args, "--microbatch").value_or(4096));
	const int64_t seed = static_cast<int64_t>(args.GetUint64("--seed").value_or(1234));

	if (arenas > INT_MAX)
		throw CliUsageError("--arenas is too large (got " + to_string(arenas) + ")");

	const optional<string> checkpointPathValue = args.Get("--checkpoint-path");
	const fs::path checkpointLoadFolder = checkpointPathValue.has_value() ? fs::absolute(*checkpointPathValue) : fs::path();
	if (!checkpointLoadFolder.empty())
		RequireCheckpointsFolder(checkpointLoadFolder);
	if (useRecentOpponents && checkpointLoadFolder.empty())
		throw CliUsageError("--recent-opponents requires --checkpoint-path");

	const bool runSkillTests = args.Has("--skill-tests");
	if (runSkillTests && checkpointLoadFolder.empty())
		throw CliUsageError("--skill-tests requires --checkpoint-path");

	const bool freshCritics = args.Has("--fresh-critics");
	if (freshCritics && checkpointLoadFolder.empty())
		throw CliUsageError("--fresh-critics requires --checkpoint-path");

	const uint64_t initialIterations = checkpointLoadFolder.empty() ? 0 : ReadCheckpointTotalIterations(checkpointLoadFolder);

	GlobalSettings globals = {};
	globals.metricsEnabled = false;

	if (const optional<string> execText = args.Get("--exec"))
		globals.executionOverrides = ParseExecOption(*execText);

	// This path skips RunTraining, which would otherwise apply the process settings before the thread pool is first used.
	RocketForge::ProcessSettings processSettings = RocketForge::ReadProcessSettings(globals.executionOverrides);
	processSettings.performanceCoresOnly |= args.Has("--performance-cores");
	ApplyProcessSettings(processSettings);

	StageSettings stageSettings = {};
	stageSettings.stageName = stageName;
	stageSettings.targetTotalTimesteps = UINT64_MAX;
	stageSettings.parameterOverrides = ResolveTrainingBenchmarkOverrides(args, agentName, stageName);

	const fs::path benchmarkSegmentRoot = SegmentRootOfCheckpointPath(checkpointLoadFolder);
	const optional<TrainingSetupSnapshot> savedTrainingSetup = LoadCheckpointTrainingSetup(checkpointLoadFolder);
	if (savedTrainingSetup.has_value())
		stageSettings.agentSetupOverride = savedTrainingSetup->agentSetup;

	if (useRecentOpponents && !savedTrainingSetup.has_value())
		throw CliRuntimeError("--recent-opponents requires a checkpoint with saved training setup metadata");
	if (runSkillTests && !savedTrainingSetup.has_value())
		throw CliRuntimeError("--skill-tests requires a checkpoint with saved training setup metadata");

	const unique_ptr<TrainingStage> stage = CreateTrainingStage(agentName, stageName, globals, stageSettings);
	if (!stage)
		throw CliRuntimeError("could not create stage '" + stageName + "' for agent '" + agentName + "'");

	RequireOverriddenRewardsExist(*stage, stageSettings.parameterOverrides);

	if (!savedTrainingSetup.has_value())
		RG_LOG(
			"training-benchmark: no saved training setup, so using "
			<< agentName << "'s own simulator " << RocketSim::GetEngineInfo(stage->learnerConfig.engine).displayName
			<< " and ball predictor " << RocketSim::EngineDisplayName(stage->agent->GetBallPredictionEngineVersion())
		);

	RocketForge::LearnerConfig& config = stage->learnerConfig;
	RocketForge::LearnerRuntimeConfig& runtimeConfig = config.runtime;
	config.sendMetrics = false;
	config.savePolicyVersions = false;
	config.skillTracker.enabled = false;
	config.opponents.trainAgainstRecentVersions = useRecentOpponents;
	const fs::path buildRoot = benchmarkSegmentRoot.parent_path().parent_path();
	const BuildStorage buildStorage(buildRoot.parent_path(), buildRoot.filename().string());

	// Recent opponents and skill benchmarks are both limited to the checkpoint segment's lineage.
	if (useRecentOpponents || runSkillTests) {
		runtimeConfig.buildName = buildStorage.LoadBuild().buildName;
		runtimeConfig.recentPolicyVersionSourceIds =
			buildStorage.RecentPolicyVersionSourceIds(savedTrainingSetup->versionId, benchmarkSegmentRoot.filename().string());
		if (runtimeConfig.recentPolicyVersionSourceIds.empty())
			throw CliRuntimeError("cannot identify the checkpoint segment's lineage");
		runtimeConfig.segmentId = runtimeConfig.recentPolicyVersionSourceIds.front();
		runtimeConfig.versionId = runtimeConfig.segmentId;
	}

	if (useRecentOpponents) {
		runtimeConfig.recentPolicyVersionsFolder = buildStorage.RecentPolicyVersionsRoot();
		if (cohortSize)
			config.opponents.recentOpponentCohortSize = static_cast<int>(*cohortSize);
		if (rotationSteps)
			config.opponents.recentOpponentRotationTimesteps = *rotationSteps;
		if (samplingName)
			config.opponents.recentSampling = sampling;
	}

	// Outlives the temp folders, because Windows may end the process as soon as the notice goes out.
	optional<RunFinishedNotice> runFinishedNotice;

	ScopedTempFolder staticRegistry;
	config.opponents.trainAgainstStaticOpponents = !staticOpponents.empty();

	if (!staticOpponents.empty()) {
		staticRegistry.Create("training-benchmark");
		runtimeConfig.staticOpponentsRegistryPath = staticRegistry.folder / "static_opponents.json";
		SaveStaticOpponentSelectionToPath(runtimeConfig.staticOpponentsRegistryPath, agentName, runtimeConfig.buildName, staticOpponents);
		runtimeConfig.staticOpponentAgentFactory = [](const string& sourceAgentName) { return AgentRegistry::Create(sourceAgentName); };
	}

	ScopedTempFolder skillTestCopies;

	if (runSkillTests) {
		// A stop has to unwind through here, because the copies' folder is only removed on the way out.
		runFinishedNotice.emplace();
		InstallStopAndSkipHandlers();
		skillTestCopies.Create("skill-test-benchmark");

		// A skill test rates, adds and prunes benchmarks and writes reference ratings back, so it gets copies.
		runtimeConfig.skillBenchmarkFolder = skillTestCopies.folder / BuildStorage::SKILL_BENCHMARKS_FOLDER_NAME;
		if (fs::exists(buildStorage.SkillBenchmarksRoot()))
			fs::copy(buildStorage.SkillBenchmarksRoot(), runtimeConfig.skillBenchmarkFolder, fs::copy_options::recursive);

		if (fs::exists(buildStorage.SkillReferencesPath())) {
			runtimeConfig.skillReferencesRegistryPath = skillTestCopies.folder / BuildStorage::SKILL_REFERENCES_FILE_NAME;
			CopyCheckpointRegistry(buildStorage.SkillReferencesPath(), runtimeConfig.skillReferencesRegistryPath);
		}

		if (runtimeConfig.recentPolicyVersionsFolder.empty())
			runtimeConfig.recentPolicyVersionsFolder = skillTestCopies.folder / BuildStorage::RECENT_POLICY_VERSIONS_FOLDER_NAME;

		const uint64_t everyIteration = 1;
		config.skillTracker.enabled = true;
		config.skillTracker.minTimeSteps = everyIteration;
		config.skillTracker.maxTimeSteps = everyIteration;
	}

	runtimeConfig.checkpointFolder = fs::path();
	runtimeConfig.checkpointLoadFolder = checkpointLoadFolder;

	// A new segment started from another checkpoint loads the same way: the policy, with value networks it can start fresh.
	runtimeConfig.bootstrapCheckpoint = freshCritics;
	runtimeConfig.stopAtTotalTimesteps = 0;
	runtimeConfig.stopAfterIterations = initialIterations + warmupIterations + iterations;
	config.randomSeed = seed;

	// With the stage's workload, too few arenas for its entropy groups fail validation, as they would in training.
	if (!useStageWorkload)
		config.numGames = static_cast<int>(arenas);
	if (!useStageWorkload && config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && config.PPO().useEntropyController &&
		config.numGames < config.PPO().useEntropyController->arenaGroups) {
		std::optional<RocketForge::EntropyControllerConfig>& entropyControl = config.PPO().useEntropyController;

		if (config.numGames < RocketForge::EntropyControllerConfig::MIN_ARENA_GROUPS) {
			entropyControl.reset();
			RG_LOG("training-benchmark: entropy control is off for this run because fewer than five arenas were requested");
		} else {
			entropyControl->arenaGroups = config.numGames;
			RG_LOG("training-benchmark: using " << entropyControl->arenaGroups << " entropy arena groups for this run");
		}
	}
	if (goalBeta) {
		if (config.Algorithm() != RocketForge::LearnerAlgorithm::PPO)
			throw CliUsageError("--goal-critic-beta requires PPO");
		auto& goalCritic = config.PPO().useGoalCritic;
		if (!goalCritic)
			goalCritic.emplace();
		goalCritic->beta = static_cast<float>(*goalBeta);
	}

	if (!useStageWorkload) {
		config.rollout.timestepsPerIteration = timesteps;
		config.rollout.batchSize = ResolveBenchmarkBatchSize(timesteps, config.rollout.batchSize, stageSettings.parameterOverrides);
		config.rollout.microBatchSize = microBatch;
		config.rollout.useCudaGraphs = ResolveBenchmarkRolloutGraphs(args, config.rollout.useCudaGraphs);
		config.compute.useTrainingGraphs = !args.Has("--no-training-graphs");
		config.compute.useTF32Matmul = args.Has("--tf32");
	}

	if (fp32Training)
		config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP32;
	else if (bf16Training)
		config.compute.trainingPrecision = RocketForge::TrainingPrecision::BF16;
	else if (fp16Training)
		config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP16;

	// No override turns off a bot's own parts, so a lean run drops them here.
	if (args.Has("--lean")) {
		config.training.critic.customOptimizer.reset();
		config.training.sharedHead.customOptimizer.reset();
		if (config.Algorithm() == RocketForge::LearnerAlgorithm::PPO)
			config.PPO().addOns.clear();
	}

	if (const char* error = RocketForge::StageAlgorithmValidationError(config))
		throw CliUsageError(error);

	config.compute.syncPhaseTimers = args.Has("--phase-timers");

	for (RocketSim::EngineId engine : RequiredEngines(CaptureAgentSetupSnapshot(*stage->agent)))
		RocketSim::RequireEngine(engine);

	for (const StaticOpponentSelectionEntry& opponent : staticOpponents)
		if (opponent.agentSetup)
			for (RocketSim::EngineId engine : RequiredEngines(*opponent.agentSetup))
				RocketSim::RequireEngine(engine);

	InitializeTraining();

	cout << "Training benchmark: agent=" << agentName << " stage=" << stageName
		 << " graphs=" << (config.rollout.useCudaGraphs ? "on" : "off") << " tf32=" << (config.compute.useTF32Matmul ? "on" : "off")
		 << " trainingGraphs=" << (config.compute.useTrainingGraphs ? "on" : "off")
		 << " features=" << (args.Has("--lean") ? "lean" : "stage")
		 << " requestedTrainingPrecision=" << RocketForge::TRAINING_PRECISION_NAMES.NameOf(config.compute.trainingPrecision)
		 << " recentOpponents=" << (useRecentOpponents ? "on" : "off")
		 << " staticOpponents=" << (staticOpponentNames ? *staticOpponentNames : "off") << " skillTests=" << (runSkillTests ? "on" : "off")
		 << " warmupIterations=" << warmupIterations << " iterations=" << iterations
		 << " timesteps=" << config.rollout.timestepsPerIteration << " arenas=" << config.numGames
		 << " microbatch=" << config.rollout.microBatchSize << " seed=" << seed;

	if (useRecentOpponents)
		cout << " recentCohort=" << config.opponents.recentOpponentCohortSize
			 << " recentRotation=" << config.opponents.recentOpponentRotationTimesteps
			 << " recentSampling=" << RocketForge::RECENT_OPPONENT_SAMPLING_NAMES.NameOf(config.opponents.recentSampling);
	if (!runtimeConfig.checkpointLoadFolder.empty())
		cout << " checkpointPath=" << runtimeConfig.checkpointLoadFolder << " initialIterations=" << initialIterations;
	cout << " phaseTimers=" << (config.compute.syncPhaseTimers ? "on" : "off");

	if (!stageSettings.parameterOverrides.empty())
		cout << " overrides=" << FormatOverrideList(stageSettings.parameterOverrides);
	if (useStageWorkload)
		cout << " workload=stage batch=" << config.rollout.batchSize;
	if (!globals.executionOverrides.empty())
		cout << " execution=" << FormatOverrideList(globals.executionOverrides);
	cout << "\n";

	SteadyStateSps steadyStateSps = {};
	steadyStateSps.warmupIterations = static_cast<int>(warmupIterations);
	optional<int64_t> skippedSteps;
	int64_t trainingReplays = 0, trainingRecaptures = 0;
	double measuredPpoSeconds = 0;
	map<string, uint64_t> versionSamples, versionGoals;
	TrainingBenchmarkResult result;
	RocketForge::Learner* runningLearner = nullptr;
	runtimeConfig.onIterationReport = [&](const RocketForge::Report& report) {
		if (StopRequested() && runningLearner)
			runningLearner->RequestStop();

		map<string, double> phaseSeconds;
		for (const auto& [name, value] : report.data) {
			if (name.starts_with(RocketForge::PHASE_TIME_METRIC_PREFIX))
				phaseSeconds[name] = value;
		}

		steadyStateSps.AddIteration(
			static_cast<uint64_t>(report["Progress/Collected Timesteps"]),
			report["Timing/Collection Time"],
			report["Timing/Consumption Time"],
			phaseSeconds
		);
		if (!steadyStateSps.MeasuredIterations())
			return;

		// The memory fit settles during the first iterations, so the last one's size is the one that was measured.
		result.microBatchRows = static_cast<int64_t>(ReportedOrZero(report, "Progress/Micro Batch"));
		result.stepsPerArena = static_cast<int64_t>(ReportedOrZero(report, "Debug/Rollout Steps Per Column"));

		if (report.Has("Debug/Training Graph Replays"))
			trainingReplays += static_cast<int64_t>(report["Debug/Training Graph Replays"]);
		if (report.Has("Timing/Graph Recaptures"))
			trainingRecaptures += static_cast<int64_t>(report["Timing/Graph Recaptures"]);
		if (report.Has("Timing/Learn Time"))
			measuredPpoSeconds += report["Timing/Learn Time"];

		// FP16 updates report their skips under a name of their own.
		for (const char* metric : {"Optimizer/AMP Skipped Steps", "Optimizer/Skipped Steps"}) {
			if (report.Has(metric))
				skippedSteps = skippedSteps.value_or(0) + static_cast<int64_t>(report[metric]);
		}

		if (!report.Has("Debug/PFSP Eligible Goals"))
			return;

		constexpr string_view samplesPrefix = "Debug/PFSP Version Samples ", goalsPrefix = "Debug/PFSP Version Goals ";
		for (const auto& [key, value] : report.data) {
			if (key.starts_with(samplesPrefix) && value > 0)
				versionSamples[key.substr(samplesPrefix.size())] += static_cast<uint64_t>(value);
			else if (key.starts_with(goalsPrefix))
				versionGoals[key.substr(goalsPrefix.size())] += static_cast<uint64_t>(value);
		}
	};

	RocketForge::Learner learner(stage->environmentCreateFunc, config, stage->MakeStepCallback());
	if (useRecentOpponents && learner.GetRecentPolicyVersionCount() == 0)
		throw CliRuntimeError("no compatible recent opponents for this checkpoint or its parent segments in " +
			runtimeConfig.recentPolicyVersionsFolder.string());

	runningLearner = &learner;
	if (!StopRequested())
		learner.Start();

	if (StopRequested() && steadyStateSps.MeasuredIterations() < static_cast<int>(iterations)) {
		cout << "Stopped before the benchmark finished.\n";
		return 1;
	}

	if (config.compute.useTrainingGraphs) {
		cout << "Measured training graph replays: " << trainingReplays << '\n';
		cout << "Measured training graph recaptures: " << trainingRecaptures << '\n';
	}

	if (measuredPpoSeconds > 0)
		cout << "Mean PPO update seconds: " << measuredPpoSeconds / steadyStateSps.MeasuredIterations() << '\n';
	if (skippedSteps)
		cout << "Measured skipped optimizer steps: " << *skippedSteps << '\n';
	cout << steadyStateSps.Summary() << '\n';

	if (useRecentOpponents && config.opponents.recentSampling != RocketForge::RecentOpponentSampling::Uniform) {
		cout << "PFSP measured window: " << versionSamples.size() << " distinct versions faced\n";
		for (const auto& [version, samples] : versionSamples)
			cout << "  " << version << "  learner samples=" << samples << "  eligible goals=" << versionGoals[version] << '\n';
	}

	if (const optional<string> jsonPath = args.Get("--json")) {
		result.overallSps = steadyStateSps.OverallSps();
		result.collectionSps = steadyStateSps.CollectionSps();
		result.consumptionSps = steadyStateSps.ConsumptionSps();
		result.measuredIterations = steadyStateSps.MeasuredIterations();

		string saveError;
		if (!JsonSaveToFile(result, fs::path(*jsonPath), &saveError))
			throw CliRuntimeError("could not write " + *jsonPath + ": " + saveError);
	}

	return 0;
}

vector<StageParameterOverride> RocketForge::Cli::ParseBenchmarkOverrides(
	const string& text,
	const string& optionName,
	OverrideLookup findSetting
) {
	const string rewardPrefix = "reward:";
	const string form = "<Group>/<Name>=<value> or reward:<Name>=<value>";

	vector<StageParameterOverride> overrides;
	stringstream items(text);
	string item;
	while (getline(items, item, ';')) {
		if (item.empty())
			continue;

		const size_t equals = item.find('=');
		if (equals == string::npos || equals == 0)
			throw CliUsageError(optionName + " item \"" + item + "\" needs the form " + form);

		const string target = item.substr(0, equals);
		StageParameterOverride override = {};
		override.value = item.substr(equals + 1);

		if (target.starts_with(rewardPrefix)) {
			override.kind = StageParameterOverrideKind::RewardWeight;
			override.name = target.substr(rewardPrefix.size());

			float weight = 0.f;
			if (override.name.empty() || !TryParseOverrideFloat(override.value, weight))
				throw CliUsageError(optionName + " item \"" + item + "\" needs a reward name and a float weight");
		} else {
			const size_t slash = target.find('/');
			if (slash == string::npos || slash == 0 || slash + 1 == target.size())
				throw CliUsageError(optionName + " item \"" + item + "\" needs the form " + form);

			override.kind = StageParameterOverrideKind::Hyperparameter;
			override.group = target.substr(0, slash);
			override.name = target.substr(slash + 1);

			const HyperparameterOverrideSpec* spec = findSetting(override.group, override.name);
			if (!spec)
				throw CliUsageError("unknown hyperparameter override " + override.group + " / " + override.name);

			const string valueError = DescribeOverrideValueError(*spec, override.value);
			if (!valueError.empty())
				throw CliUsageError(override.group + " / " + override.name + " " + valueError);
		}

		overrides.push_back(override);
	}

	if (overrides.empty())
		throw CliUsageError(optionName + " names no overrides");

	return overrides;
}

vector<StageParameterOverride> RocketForge::Cli::PresetStageOverrides(const ForgeSettings& settings, const string& stageName)
{
	if (settings.paramTest.has_value())
		throw CliUsageError("--preset and --file take a queue preset; this one is a param test");

	for (const StageSettings& entry : settings.stages) {
		if (entry.stageName == stageName)
			return entry.parameterOverrides;
	}

	throw CliUsageError("the preset's queue has no entry for stage " + stageName);
}

vector<StageParameterOverride> RocketForge::Cli::ResolveTrainingBenchmarkOverrides(
	const CliArgs& args, const string& agentName, const string& stageName)
{
	const bool usesPreset = args.Get("--preset").has_value() || args.Get("--file").has_value();
	const optional<string> presetStage = args.Get("--preset-stage");
	if (presetStage.has_value() && !usesPreset)
		throw CliUsageError("--preset-stage needs --preset or --file");

	vector<StageParameterOverride> presetOverrides;
	if (usesPreset) {
		const fs::path settingsPath = ResolveSettingsPath(args, agentName);
		if (!fs::exists(settingsPath))
			throw CliUsageError("settings file not found: " + settingsPath.string());

		const ForgeSettingsLoadResult loaded = LoadForgeSettings(settingsPath);
		if (!loaded.ok)
			throw CliUsageError("could not load " + settingsPath.string() + "\n  " + JoinLines(FormatJsonErrors(loaded.errors)));
		if (loaded.value.agentName != agentName)
			throw CliUsageError(settingsPath.string() + " is for agent " + loaded.value.agentName + ", not " + agentName);

		presetOverrides = PresetStageOverrides(loaded.value, presetStage.value_or(stageName));
	}

	const optional<string> overrideText = args.Get("--override");
	const vector<StageParameterOverride> commandLine =
		overrideText.has_value() ? ParseBenchmarkOverrides(*overrideText) : vector<StageParameterOverride>();

	// A preset or command-line override can re-enable individual features in a lean run.
	vector<StageParameterOverride> base;

	if (args.Has("--lean")) {
		if (args.Has("--all-features"))
			throw CliUsageError("--lean and --all-features can't be combined");

		base = ParseBenchmarkOverrides(LEAN_TRAINING_OVERRIDES);
	}

	return LayerParameterOverrides(LayerParameterOverrides(std::move(base), presetOverrides), commandLine);
}

ModelBenchmarkSettings RocketForge::Cli::ReadModelBenchmarkSettings(const fs::path& path) {
	if (!fs::exists(path))
		throw CliUsageError("settings file not found: " + path.string());

	const ModelBenchmarkSettingsLoadResult loaded = LoadModelBenchmarkSettings(path);
	if (!loaded.ok)
		throw CliUsageError("could not load " + path.string() + "\n  " + JoinLines(FormatJsonErrors(loaded.errors)));

	// Other unreadable fields fall back to their defaults, but a mistyped game mode must not run Soccar instead.
	for (const JsonError& error : loaded.errors)
		if (error.path == "gameMode")
			throw CliUsageError(path.string() + ": " + error.ToString());

	return loaded.value;
}

int RocketForge::Cli::RunModelBenchmarkCommand(const CliArgs& args)
{
	const optional<string> settingsOption = args.Get("--settings");
	const fs::path settingsPath = settingsOption.has_value() ? fs::absolute(*settingsOption) : GetDefaultModelBenchmarkSettingsPath();
	const ModelBenchmarkSettings settings = LoadSettingsWithOverrides(args, settingsPath);

	const ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, args.Has("--all-primary"));
	for (const string& warning : roster.warnings)
		cerr << "model-benchmark: warning: " << warning << "\n";
	if (!roster.errors.empty())
		throw CliUsageError(JoinLines(roster.errors));

	const optional<string> outOption = args.Get("--out");
	const fs::path defaultExportPath = DefaultModelBenchmarkExportFolder() / DefaultModelBenchmarkExportName();
	const fs::path exportPath = outOption.has_value() ? fs::absolute(*outOption) : defaultExportPath;
	PrepareOutputFile(exportPath);

	PrintResolved(cout, {
		{ "settings", settingsPath.string() },
		{ "game mode", RocketForge::FormatGameModeName(roster.config.gameMode) },
		{ "models", to_string(roster.config.models.size()) },
		{ "arenas", to_string(roster.config.numArenas) },
		{ "max games per mode", to_string(roster.config.maxGamesPerMode) },
		{ "seed", to_string(roster.config.seed) },
		{ "optional stats", roster.config.collectOptionalStats ? "on" : "off" },
		{ "run until max", roster.config.runUntilMaxGames ? "on" : "off" },
	});

	vector<string> consoleLines;
	const ModelBenchmarkResult result = RunModelBenchmark(roster.config, [&consoleLines](const ModelBenchmarkProgress& progress) {
		consoleLines.push_back(FormatProgressLine(progress));
		cout << consoleLines.back() << endl;
	});

	PrintSummary(result);

	ModelBenchmarkExportInput exportInput;
	exportInput.result = &result;
	exportInput.runId = MakeRunId();
	exportInput.models = roster.exportModels;
	exportInput.consoleLines = consoleLines;

	string exportError;
	if (!WriteModelBenchmarkExport(exportPath, exportInput, &exportError)) {
		cerr << "model-benchmark: failed to write " << exportPath.string() << ": " << exportError << "\n";
		return 1;
	}

	cout << "\nSaved results: " << exportPath.string() << "\n";
	return 0;
}

void RocketForge::Cli::RequireCheckpointsFolder(const fs::path& folder) {
	if (!fs::exists(folder))
		throw CliUsageError("--checkpoint-path does not exist: " + folder.string());

	if (RocketForge::CheckpointFolders::FindCheckpointDirs(folder).empty())
		throw CliUsageError(
			"--checkpoint-path holds no checkpoints: " + folder.string() +
			". Give the segment's `checkpoints` folder, not one checkpoint inside it"
		);
}

void RocketForge::Cli::PrepareOutputFile(const fs::path& outputPath) {
	if (fs::is_directory(outputPath))
		throw CliUsageError("--out names a folder: " + outputPath.string() + ". Give the file's path");

	const fs::path folder = outputPath.parent_path();
	error_code directoryError;
	fs::create_directories(folder, directoryError);
	if (directoryError)
		throw CliRuntimeError("could not create " + folder.string() + ": " + directoryError.message());

	// A file open in another program, such as a spreadsheet, can be locked in a folder that is writable.
	if (fs::exists(outputPath) && !ofstream(outputPath, ios::app).good())
		throw CliRuntimeError("can't write " + outputPath.string() + "; close any program that has it open");

	const fs::path probePath = folder / (outputPath.filename().string() + ".write-check.tmp");
	const bool writable = ofstream(probePath).good();
	error_code removeError;
	fs::remove(probePath, removeError);
	if (!writable)
		throw CliRuntimeError("can't write to " + folder.string());
}

vector<CliCommand> RocketForge::Cli::BenchmarkCommands()
{
	CliCommand trainingBenchmark;
	trainingBenchmark.name = "training-benchmark";
	trainingBenchmark.group = "Benchmarking";
	trainingBenchmark.summary = "Runs a bounded training benchmark with detailed timing buckets";
	trainingBenchmark.usage = TRAINING_BENCHMARK_USAGE;
	trainingBenchmark.options.valueOptions = {
		"--agent",
		"--stage",
		"--checkpoint-path",
		"--goal-critic-beta",
		"--recent-cohort",
		"--recent-rotation",
		"--recent-sampling",
		"--static-opponents",
		"--warmup-iterations",
		"--iterations",
		"--timesteps",
		"--arenas",
		"--microbatch",
		"--seed",
		"--preset",
		"--file",
		"--preset-stage",
		"--override",
		"--exec",
		"--json",
	};
	trainingBenchmark.options.switches = {
		"--stage-workload",
		"--phase-timers",
		"--skill-tests",
		"--graphs",
		"--no-rollout-graphs",
		"--no-training-graphs",
		"--lean",
		"--all-features",
		"--tf32",
		"--fp32-train",
		"--bf16-train",
		"--half-train",
		"--fp16-train",
		"--recent-opponents",
		"--fresh-critics",
		"--performance-cores"
	};
	trainingBenchmark.run = RunTrainingBenchmarkCommand;

	CliCommand modelBenchmark;
	modelBenchmark.name = "model-benchmark";
	modelBenchmark.group = "Benchmarking";
	modelBenchmark.summary = "Runs the model benchmark from forge_model_benchmark_settings.json and exports the GUI workbook";
	modelBenchmark.usage = MODEL_BENCHMARK_USAGE;
	modelBenchmark.options.valueOptions = { "--settings", "--out", "--arenas", "--max-games-per-mode", "--seed" };
	modelBenchmark.options.switches = { "--optional-stats", "--no-optional-stats", "--run-until-max", "--stop-early", "--all-primary" };
	modelBenchmark.run = RunModelBenchmarkCommand;

	return { trainingBenchmark, modelBenchmark };
}
