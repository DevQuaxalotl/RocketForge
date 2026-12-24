#pragma once

#include "Cli/CliArgs.h"
#include "MachineTuning/TuningSearch.h"
#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"

#include <filesystem>
#include <iosfwd>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace RocketForge::Cli {

	/** What every trial trains. */
	struct TuningTarget {
		std::string agentName;
		std::string buildName;
		std::string stageName;
		MachineTuning::Overrides stageOverrides;

		/** The checkpoints folder trials load from; empty for a fresh policy. */
		std::filesystem::path checkpointPath;
	};

	/**
	 * The queue entry to tune with: --stage's first unskipped entry (else its first),
	 * or without --stage the first unskipped entry (else the last).
	 * Unset when the queue doesn't train --stage.
	 * Throws CliUsageError when the queue is empty, or a param test or transfer entry needs --stage.
	 */
	std::optional<size_t> ChooseTuningEntry(
		const RocketForgeTraining::ForgeSettings& settings,
		const std::vector<RocketForgeTraining::QueuePlanEntry>& plan,
		const std::optional<std::string>& stageName
	);

	/**
	 * The settings to tune: those the machine file doesn't set, plus --retune's, without --skip's.
	 * Throws CliUsageError for a setting that tune-machine doesn't tune, or one named in both options.
	 */
	std::set<MachineTuning::TunableSetting> ResolveTunedSettings(const CliArgs& args, const MachineTuning::Overrides& machineSettings);

	/** The training-benchmark arguments for one trial. */
	std::vector<std::string> TrialArguments(
		const TuningTarget& target,
		const CliArgs& args,
		const MachineTuning::Trial& trial,
		const std::filesystem::path& resultPath
	);

	struct TuningRun {
		MachineTuning::TuningInputs inputs;

		/** Names the agent, stage and checkpoint in the log. */
		std::string target;
		std::filesystem::path settingsPath;
		std::filesystem::path logPath;
		bool dryRun = false;
	};

	/** Runs the search, prints it, then writes the log and the settings file. Returns the exit code. */
	int RunTuning(const TuningRun& run, const MachineTuning::RunTrialFunction& runTrial, std::ostream& out);

	/** `tune-machine`: finds this machine's fastest settings by benchmarking. Exit 1 when it fails, is stopped or is declined. */
	int RunTuneMachineCommand(const CliArgs& args);

}
