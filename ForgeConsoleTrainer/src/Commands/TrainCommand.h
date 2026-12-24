#pragma once

#include "Cli/CliArgs.h"
#include "ForgeTraining.h"
#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"

#include <filesystem>
#include <string>
#include <vector>

namespace RocketForge::Cli {

/** Everything one `train` run needs: the settings to run and how the run records progress. */
struct TrainRequest {
	RocketForgeTraining::ForgeSettings settings;
	RocketForgeTraining::RunPersistence persistence;
	bool preview = false;
};

/** Stored segments a one-off --stage run starts from; empty ids mean the stage has none. */
struct AdHocSegments {
	/** Newest segment of --stage, which the run continues. */
	std::string stageSegmentId;

	/** Newest segment of --from-stage, which the new segment bootstraps from. */
	std::string sourceSegmentId;
};

/**
 * Builds the run from loaded settings and one-off flags. Pure: no file access.
 * --stage replaces the queue or param test with that one stage.
 * A param test run writes its benchmark setup to the default path.
 * Throws CliUsageError for bootstrap flags without --stage, --new together with --from-stage,
 * --keep-run-id without --from-stage, or --from-stage with no source segment.
 */
TrainRequest BuildTrainRequest(
	const CliArgs& args,
	const RocketForgeTraining::ForgeSettings& loaded,
	const std::filesystem::path& settingsPath,
	const AdHocSegments& segments = {});

/** One execution override for a run and where it came from: the machine file's name or "--exec". */
struct ResolvedExecutionOverride {
	RocketForgeTraining::StageParameterOverride override;
	std::string source;
};

/**
 * The run's execution overrides: the machine settings file, then --exec layered over it.
 * A missing machine file adds nothing.
 * --exec takes a settings file (a value ending in .json or naming a file) or "<Group>/<Name>=<value>" items separated by ';'.
 * Throws CliUsageError, naming the file or item, for an invalid file, a missing --exec file,
 * or an item that isn't an execution setting.
 */
std::vector<ResolvedExecutionOverride> ResolveExecutionOverrides(const CliArgs& args, const std::filesystem::path& machineSettingsPath);

/** The id of the highest-versioned segment of stageName in the build, or empty when it has none. */
std::string NewestSegmentId(const std::string& agentName, const std::string& buildName, const std::string& stageName);

/**
 * Loads the agent's settings; a missing file yields the example template (or defaults) in memory and writes nothing.
 * Throws CliRuntimeError when the file doesn't load.
 */
RocketForgeTraining::ForgeSettings LoadSettingsOrTemplate(
	const std::string& agentName,
	const std::filesystem::path& settingsPath,
	bool& outFileExists
);

/** The overrides in an --exec value, which ResolveExecutionOverrides describes. Throws CliUsageError as it does. */
std::vector<RocketForgeTraining::StageParameterOverride> ParseExecOption(const std::string& text);

/** One line per queue entry, e.g. "1. ball-chase  continue v1.3 (12.0M / 50.0M)". */
std::string FormatQueuePlan(const std::vector<RocketForgeTraining::QueuePlanEntry>& plan);

/**
 * A param test's plan: a summary line, then one block per arm in file order, skipped arms included.
 * Each block is the arm's header (branch, overrides, skipped) and its entries numbered within the arm.
 * plan must come from settings' expanded stages.
 */
std::string FormatParamTestPlan(const RocketForgeTraining::ForgeSettings& settings, const std::vector<RocketForgeTraining::QueuePlanEntry>& plan);

/**
 * What a completed param-test run prints: one "<arm>: <final segment id>" line per arm ("skipped" or "not finished" when it has none),
 * then whether the Model Benchmark setup was written to benchmarkSetupPath.
 */
std::string FormatParamTestResults(
	const RocketForgeTraining::ForgeSettings& settings,
	const RocketForgeTraining::RunResult& result,
	const std::filesystem::path& benchmarkSetupPath);

int RunTrainCommand(const CliArgs& args);

}
