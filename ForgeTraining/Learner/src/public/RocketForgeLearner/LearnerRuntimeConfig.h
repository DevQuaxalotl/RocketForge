#pragma once
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeLearner/Metrics/MetricSink.h>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class Agent;

namespace RocketForge {
	struct RolloutTrajectory;
}

namespace RocketForge {
	struct RolloutConsumption;

	/** The tick skip a run trained at from startTimestep until the next span starts. */
	struct TickSkipSpan {
		uint64_t startTimestep = 0;
		int tickSkip = 0;
	};

	/**
	 * Learner settings that the trainer and orchestration layer fill in for each run:
	 * storage paths, build and segment identity, callbacks and stop limits.
	 * Stages and bots don't set these; held by RocketForge::LearnerConfig::runtime.
	 */
	struct LearnerRuntimeConfig {
		/** Opened after checkpoint restore so the sink can resume the saved run. */
		std::function<std::unique_ptr<MetricSink>(const MetricRun&)> openMetricSink;

		/**
		 * Checkpoints are saved here as timestep-numbered subfolders, e.g. 20,000 steps saves to "20000".
		 * Empty disables saving.
		 */
		std::filesystem::path checkpointFolder = "checkpoints";

		/** Separate load root for checkpoint resume; empty loads from checkpointFolder. */
		std::filesystem::path checkpointLoadFolder = {};

		/** A new segment may reinitialize an incompatible histogram head from the scalar comparator. */
		bool bootstrapCheckpoint = false;

		/** Durable snapshot root that Save(true) copies the current checkpoint into. */
		std::filesystem::path checkpointSnapshotFolder = {};

		/** Also copies durable snapshots on regular autosaves, not only on Save(true). */
		bool persistCheckpointSnapshotsDuringTraining = false;

		/**
		 * Called once, after the run's starting checkpoint loaded, or found none to load, and before training starts.
		 * A checkpoint that can't be loaded throws first.
		 */
		std::function<void()> onCheckpointLoaded = {};

		/** Called after a checkpoint and its policy/benchmark registries have been saved. */
		std::function<void(uint64_t timesteps, const std::filesystem::path& checkpointFolder)> onCheckpointSaved = {};

		/**
		 * The tick skips the loaded checkpoint trained at, oldest first.
		 * Read only when the checkpoint has no saved game tick count, to work it out; empty assumes this run's tick skip throughout.
		 */
		std::vector<TickSkipSpan> tickSkipHistory = {};

		std::string versionId = {};
		std::string buildName = {};
		std::string segmentId = {};
		std::string trainingStageName = {};
		std::string versionNotes = {};
		bool resetRunIdOnLoad = false;
		std::filesystem::path recentPolicyVersionsFolder = {};
		std::vector<std::string> recentPolicyVersionSourceIds = {};
		std::filesystem::path skillBenchmarkFolder = {};
		std::filesystem::path staticOpponentsRegistryPath = {};

		/** The Build's skill reference registry; the skill test plays its references when the file lists any. */
		std::filesystem::path skillReferencesRegistryPath = {};

		/** Creates source-agent runtimes in the module that owns agent registrations. */
		std::function<std::unique_ptr<Agent>(const std::string&)> staticOpponentAgentFactory = {};

		/**
		 * Non-zero raises the stop flag, saves and exits cleanly once total timesteps reach this after an iteration.
		 * Training and transfer both honour it, as they do stopAfterIterations.
		 */
		uint64_t stopAtTotalTimesteps = 0;

		/** Non-zero exits after this many learner iterations, after printing the iteration report. */
		uint64_t stopAfterIterations = 0;

		/**
		 * Called once per iteration, training and transfer alike, with the finished report:
		 * its averages are resolved and the progress totals are in, and it hasn't been sent or printed yet.
		 */
		std::function<void(const Report& report)> onIterationReport = {};

		/**
		 * For tests: called once per iteration with the rollout's values, advantages and critic targets, before the update.
		 * Setting it also makes the collector record each row's step and player.
		 */
		std::function<void(const RolloutConsumption& consumption)> onRolloutConsumed = {};

		/**
		 * For tests: called once per iteration with the collected rollout, every car's rows included, before consumption keeps only the valid rows.
		 * Setting it also makes the collector record each row's step and player.
		 */
		std::function<void(const RocketForge::RolloutTrajectory& steps)> onRolloutCollected = {};
	};
}
