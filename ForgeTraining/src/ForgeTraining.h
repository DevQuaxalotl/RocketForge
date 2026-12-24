#pragma once

#include "Settings/ForgeSettings.h"
#include "StaticOpponents/StaticOpponentSelection.h"
#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"
#include "TrainingSetup/VersionManagement.h"

#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketSim/Engine.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace RocketForge {
	class TrainingStage;
}

namespace RocketForgeTraining {

	/**
	 * Initializes RocketSim for training and debug rendering.
	 * Runs once per process; later calls from any thread return immediately.
	 */
	void InitializeTraining();

	/**
	 * Whether a queue entry for stageName trains against static opponents.
	 * Returns setting when it is set; otherwise returns what the stage itself enables, and false when the agent or stage can't be created.
	 */
	bool StageTrainsAgainstStaticOpponents(const std::string& agentName, const std::string& stageName, const std::optional<bool>& setting);

	/** The warm start that stageName itself sets, or the default one when the agent or stage can't be created. */
	RocketForge::WarmStartConfig StageWarmStart(const std::string& agentName, const std::string& stageName);

	/** Creates a TrainingStage, applying both global and per-stage settings to learnerConfig. */
	std::unique_ptr<RocketForge::TrainingStage> CreateTrainingStage(const std::string& agentName, const std::string& stageName, const GlobalSettings& globals, const StageSettings& stage);

	/**
	 * Applies the settings that belong to the whole process. Call it before anything uses RLGC::g_ThreadPool, which starts once.
	 * Restricting the process to its performance cores can't be undone, and only the first call does it.
	 * Thread settings that come too late change nothing and are logged.
	 */
	void ApplyProcessSettings(const RocketForge::ProcessSettings& settings);

	/** Status of a training run. */
	enum class RunStatus {
		Completed,    // All stages reached their targets.
		Stopped,      // RequestStop signaled.
		Error,        // Exception during training.
	};

	/** Result of a training run. */
	struct RunResult {
		RunStatus status = RunStatus::Completed;

		std::string errorMessage;

		/** Set when the Error is a RocketSim::EngineUnavailableError; errorMessage is then its reason, unprefixed. */
		std::optional<RocketSim::EngineId> unavailableEngine;

		/** Set after a completed param test writes (or fails to write) its benchmark setup; a failed write never fails the run. */
		bool benchmarkSetupWritten = false;
		std::string benchmarkSetupError;
	};

	/** Optional hooks invoked by the runner during execution. */
	struct StageEvents {
		std::function<void(int index, const std::string& stageName, const std::string& versionId)> onStageStarted;
		std::function<void(int index)> onStageCompleted;
		std::function<void(int index, const std::string& message)> onStageSkipped;

		/**
		 * Called after CreateTrainingStage but before training starts.
		 * Lets the caller modify learnerConfig before the Learner is constructed.
		 */
		std::function<void(int index, RocketForge::TrainingStage* stage)> onStageCreated;
	};

	/** Where and how a run records queue progress into the settings file. */
	struct RunPersistence {
		/** Settings file the runner records progress into; empty records nothing. */
		std::filesystem::path settingsPath;

		/** Written in place of the run's globals, so per-run overrides never reach the file. Unset writes the run's own. */
		std::optional<GlobalSettings> persistedGlobals;

		/** Where a finished param test writes its Model Benchmark setup; empty writes none. */
		std::filesystem::path paramTestBenchmarkSetupPath;

		/**
		 * The settings file as the caller read it. The run holds the file only once it starts,
		 * so it refuses to replace one that changed since. Unset skips the check.
		 */
		std::optional<ForgeSettings> loadedFile;
	};

	/**
	 * Top-level training entry point. Walks settings.stages, dispatching as needed.
	 * settings is mutated to write back createdSegmentId and skip-rewritten targets,
	 * plus each arm's progress and skipped flag in a param test's paramTest,
	 * and is saved through persistence after each mutation.
	 */
	RunResult RunTraining(ForgeSettings& settings, const RunPersistence& persistence, const StageEvents& events = {});

	/** Runs the queue, recording progress into settingsPath. */
	RunResult RunTraining(ForgeSettings& settings, const std::filesystem::path& settingsPath, const StageEvents& events = {});

	/** Requests the running learner to save and stop. Halts the queue. */
	void RequestStop();

	/** Requests the running learner to save and stop, but advance the queue to the next stage. */
	void RequestSkipStage();
}
