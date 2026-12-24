#include "Commands.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"
#include "Cli/ScopedTempFolder.h"
#include "Cli/TextTable.h"

#include "ForgeTraining.h"
#include "StageRegistry.h"
#include "TrainingStage.h"

#include <RocketForgeLearner/Learner.h>

#include <torch/cuda.h>

#include <cstdio>
#include <iostream>

using namespace std;
using namespace RocketForge;
using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace {
	const char* const CHECK_GRAPHS_USAGE =
		"Usage: ForgeConsoleTrainer check-graphs --stage <name> [options]\n"
		"\n"
		"Checks that a stage trains the same with CUDA training graphs as without them.\n"
		"It collects a few rollouts with new networks, trains on them from the same start with and without graphs,\n"
		"and compares every network's weights and every metric.\n"
		"Run it after a training add-on starts returning true from SupportsCapture().\n"
		"Never writes settings or checkpoints.\n"
		"\n"
		"Exits with 0 when every network agrees, and with 1 when one doesn't or the stage can't use graphs.\n"
		"\n"
		"Options:\n"
		"  --stage <name>        Stage to check (required; see `list stages`)\n"
		"  --agent <name>        Agent the stage belongs to (default: the GUI-selected agent, else example-agent)\n"
		"  --rollouts <n>        Rollouts to train on (default: 3)\n"
		"  --preset <name>       Take the parameterOverrides of this preset's queue entry for the stage\n"
		"  --file <path>         Like --preset, from a settings file\n"
		"  --preset-stage <name> Queue entry to take them from (default: the first entry for --stage)\n"
		"  --override <items>    Overrides separated by ';', as for `training-benchmark`\n";

	constexpr uint64_t DEFAULT_ROLLOUTS = 3, MAX_ROLLOUTS = 100;

	string FormatShare(double share) {
		constexpr double PERCENT = 100;
		char text[64];
		snprintf(text, sizeof(text), "%.3f%%", share * PERCENT);

		return text;
	}

	bool IsSame(double difference) {
		// RocketForge's own losses come out identical, so this only leaves room for an add-on whose graph rounds differently.
		constexpr double TOLERANCE = 1e-3;
		return difference <= TOLERANCE;
	}
}

bool RocketForge::Cli::GraphsAgree(const TrainingGraphComparison::Difference& difference) {
	return IsSame(difference.graphDifference) && IsSame(difference.repeatDifference);
}

int RocketForge::Cli::ReportGraphComparison(const TrainingGraphComparison& comparison, ostream& out) {
	vector<vector<string>> rows;
	string different, unrepeatable;

	for (const TrainingGraphComparison::Difference& network : comparison.networks) {
		const bool agrees = GraphsAgree(network);
		rows.push_back({network.name, FormatShare(network.graphDifference), FormatShare(network.repeatDifference), agrees ? "ok" : "DIFFERENT"});

		// Training that differs from itself can't show whether graphs add to the difference.
		if (!agrees)
			(IsSame(network.repeatDifference) ? different : unrepeatable) += " " + network.name;
	}

	out << "\nHow far each network ended from training without graphs, as a share of how far that training moved it:\n\n"
		<< FormatTable({"network", "with graphs", "without graphs again", "result"}, rows) << '\n';

	// A metric near zero can differ by rounding alone, so one that differs is listed and fails nothing.
	for (const TrainingGraphComparison::Difference& metric : comparison.metrics)
		if (!GraphsAgree(metric))
			out << "Metric that differs: " << metric.name << " (" << FormatShare(metric.graphDifference) << " with graphs, "
				<< FormatShare(metric.repeatDifference) << " without graphs again)\n";

	if (!unrepeatable.empty())
		out << "Training without graphs doesn't repeat itself, so these can't be checked:" << unrepeatable << '\n'
			<< "An add-on that keeps rollouts or totals between updates has to drop them in OnCheckpointLoaded.\n";
	if (!different.empty())
		out << "Graphs change what these learn:" << different << '\n';
	if (!different.empty() || !unrepeatable.empty())
		return 1;

	out << "Every network trains the same with graphs as without them.\n";
	return 0;
}

int RocketForge::Cli::RunCheckGraphsCommand(const CliArgs& args) {
	const string agentName = ResolveAgent(args);
	const string stageName = ResolveStage(args, true);
	const uint64_t rollouts = args.GetUint64("--rollouts").value_or(DEFAULT_ROLLOUTS);
	if (rollouts == 0 || rollouts > MAX_ROLLOUTS)
		throw CliUsageError("--rollouts must be from 1 to " + to_string(MAX_ROLLOUTS) + " (got " + to_string(rollouts) + ")");

	GlobalSettings globals = {};
	globals.metricsEnabled = false;

	StageSettings stageSettings = {};
	stageSettings.stageName = stageName;
	stageSettings.parameterOverrides = ResolveTrainingBenchmarkOverrides(args, agentName, stageName);

	const unique_ptr<TrainingStage> stage = CreateTrainingStage(agentName, stageName, globals, stageSettings);
	if (!stage)
		throw CliRuntimeError("could not create stage '" + stageName + "' for agent '" + agentName + "'");

	RequireOverriddenRewardsExist(*stage, stageSettings.parameterOverrides);
	if (!torch::cuda::is_available())
		throw CliRuntimeError("training graphs need a CUDA GPU, and this machine has none that LibTorch can use");

	LearnerConfig& config = stage->learnerConfig;
	if (config.compute.deviceType == LearnerDeviceType::CPU)
		throw CliRuntimeError("stage '" + stageName + "' trains on the CPU, which has no training graphs to check");

	config.sendMetrics = false;
	config.savePolicyVersions = false;
	config.skillTracker.enabled = false;
	config.opponents.trainAgainstRecentVersions = false;
	config.opponents.trainAgainstStaticOpponents = false;
	config.runtime.checkpointFolder.clear();
	config.runtime.checkpointLoadFolder.clear();

	ScopedTempFolder scratch;
	scratch.Create("check-graphs");
	Learner learner(stage->environmentCreateFunc, config, stage->MakeStepCallback());
	const TrainingGraphComparison comparison = learner.CompareTrainingGraphs(static_cast<int>(rollouts), scratch.folder);

	if (comparison.replays == 0)
		throw CliRuntimeError("the update never used training graphs, so there is nothing to compare; the log above says why");

	return ReportGraphComparison(comparison, cout);
}

vector<CliCommand> RocketForge::Cli::GraphCheckCommands() {
	CliCommand checkGraphs;
	checkGraphs.name = "check-graphs";
	checkGraphs.group = "Debug & analysis";
	checkGraphs.summary = "Checks that a stage trains the same with CUDA training graphs as without them";
	checkGraphs.usage = CHECK_GRAPHS_USAGE;
	checkGraphs.options.valueOptions = {"--agent", "--stage", "--rollouts", "--preset", "--file", "--preset-stage", "--override"};
	checkGraphs.run = RunCheckGraphsCommand;

	return {checkGraphs};
}
