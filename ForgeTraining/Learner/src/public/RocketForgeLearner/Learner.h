#pragma once

#include <atomic>
#include <memory>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include "LearnerConfig.h"
#include <RocketForgeLearner/Training/TrainingGraphComparison.h>
#include <RocketForgeLearner/Transfer/TransferLearnConfig.h>

namespace RocketForge {
	class AdvantageStage;
	class ExperienceBuffer;
	class JsonArchive;
	class OpponentSlots;
	class PPOLearner;
	class RecentOpponentPfsp;
	class RolloutAddOns;
	struct BatchedWelfordStat;
	struct CollectedRollout;
	struct CriticTargets;
	struct CudaGraphStats;
	struct PolicyVersionManager;
	struct RolloutAdvantages;
	struct RolloutGrid;
	struct RolloutTensors;
	struct RolloutTrajectory;
	struct RolloutValues;

	using StepCallbackFn = std::function<void(class Learner*, const std::vector<RLGC::GameState>& states, Report& report)>;

	/**
	 * One training run: owns the envs, the training algorithm, the opponent pools and the checkpoints.
	 * Start runs collect, consume and update iterations until a stop request, the timestep target or the iteration limit.
	 */
	class Learner {
	public:
		/**************** Construction ****************/

		/**
		 * Builds the envs, the algorithm and the opponent pools,
		 * then resumes from the newest checkpoint when a checkpoint folder is set.
		 * Fails with the reason for invalid settings or a device that can't train.
		 */
		Learner(RLGC::EnvCreateFn envCreateFn, RocketForge::LearnerConfig config, StepCallbackFn stepCallback = {});

		/** Waits for in-flight arena steps, then frees the networks and envs. */
		~Learner();

		/** A learner owns its envs and networks, so it can't be copied. */
		RG_NO_COPY(Learner);

		/**************** Running ****************/

		/**
		 * Trains until a stop request, runtime.stopAtTotalTimesteps or runtime.stopAfterIterations.
		 * Ends any transfer state first.
		 * On a stop it saves a checkpoint and a version snapshot before returning.
		 */
		void Start();

		/**
		 * Imitates the teacher until a stop request, runtime.stopAtTotalTimesteps or runtime.stopAfterIterations, as Start trains.
		 * Resumes a saved transfer only from the same teacher.
		 */
		void StartTransferLearn(const TransferLearnConfig& transferLearnConfig);

		/**
		 * Collects rollouts, then trains on them several times from the same start, without CUDA training graphs and once with them,
		 * and returns how far apart the networks end.
		 * scratchFolder, which must exist, receives a checkpoint of the start.
		 * Leaves the learner trained, with its graph setting changed and onRolloutConsumed cleared, so use one built for the comparison.
		 */
		TrainingGraphComparison CompareTrainingGraphs(int rollouts, const std::filesystem::path& scratchFolder);

		/** Asks the running loop to save and return after its current iteration; safe from any thread. */
		void RequestStop();

		/** Invoked when the metrics run is stopped remotely (the wandb Stop button). Falls back to RequestStop() when unset. */
		std::function<void()> onRemoteStopRequested = {};

		/**************** Checkpoints ****************/

		/**
		 * Saves to checkpointFolder/<total timesteps>, then deletes the oldest numbered checkpoints beyond checkpointsToKeep.
		 * saveVersionSnapshot also copies the checkpoint to the snapshot folder, as persistCheckpointSnapshotsDuringTraining does.
		 */
		void Save(bool saveVersionSnapshot = false);

		/**
		 * Loads the newest numbered checkpoint in the load folder, or the save folder when no load folder is set,
		 * and starts or continues warm start as WarmStart describes; a folder without one leaves the new model.
		 */
		void Load();

		/** Writes the learner's counters and statistics (RUNNING_STATS.json) to path; fails when path can't be opened. */
		void SaveStats(std::filesystem::path path);

		/**
		 * Restores the learner's counters and statistics from a RUNNING_STATS.json file.
		 * Returns the checkpoint's critic head names when its value-head layout differs from this run's, else empty.
		 * Fails when the file can't be read or its counters are missing or malformed;
		 * observation statistics that don't load are reset with a logged reason.
		 */
		std::vector<std::string> LoadStats(std::filesystem::path path);

		/**************** Progress ****************/

		uint64_t TotalTimesteps() const { return _totalTimesteps; }

		uint64_t TotalIterations() const { return _totalIterations; }

		uint64_t TransferTimesteps() const { return _transferTimesteps; }

		uint64_t TransferIterations() const { return _transferIterations; }

		bool StopRequested() const { return _stopRequested.load(std::memory_order_relaxed); }
		size_t GetRecentPolicyVersionCount() const;

		/** Moves the run to a chosen point, as a loaded checkpoint would; for tests that skip ahead without simulating. */
		void SetProgress(uint64_t totalTimesteps, uint64_t transferTimesteps);

		/** Forgets a loaded transfer's teacher and progress, so the next StartTransferLearn starts a fresh transfer. */
		void ResetTransferProgress();

		/**************** Components the rollout and opponent jobs use ****************/

		const RocketForge::LearnerConfig& Config() const { return _config; }

		int ObsSize() const { return _obsSize; }

		int NumActions() const { return _numActions; }

		RLGC::EnvSet& Envs() { return *_envSet; }

		const RLGC::EnvSet& Envs() const { return *_envSet; }

		/** The training algorithm: a PPOLearner, or a PPGLearner when the run trains with PPG. */
		RocketForge::PPOLearner& TrainingAlgorithm() { return *_algorithm; }

		const RocketForge::PPOLearner& TrainingAlgorithm() const { return *_algorithm; }

		/** Recent versions and skill benchmarks; null when the run neither saves nor plays recent versions nor tracks skill. */
		RocketForge::PolicyVersionManager* Versions() const { return _versions.get(); }

		/** Null unless the run trains against static opponents. */
		RocketForge::PolicyVersionManager* StaticOpponents() const { return _staticOpponents.get(); }

		/** Null without observation standardization. */
		RocketForge::BatchedWelfordStat* ObsStats() const { return _obsStat.get(); }

		const RocketForge::AdvantageStage& Advantages() const { return *_advantageStage; }

		const StepCallbackFn& StepCallback() const { return _stepCallback; }

	private:
		/**
		 * Tag for the constructor that builds everything except the metrics sink; the public constructor delegates to it.
		 * An object counts as constructed once a delegated-to constructor returns ([except.ctor]),
		 * so a metrics login that throws afterwards still runs ~Learner and releases the native learner.
		 */
		struct RestoreNativeState {};

		Learner(RLGC::EnvCreateFn envCreateFn, RocketForge::LearnerConfig config, StepCallbackFn stepCallback, RestoreNativeState);

		/** Sends the report to the metrics run, then routes a remote stop request if one arrived. */
		void SendMetrics(const Report& report);

		/** Writes the networks, their optimizers and the learner's statistics into folder, which must exist. */
		void WriteCheckpoint(const std::filesystem::path& folder);

		/**
		 * The learner's own RUNNING_STATS.json fields, for both saving and loading:
		 * its counters, a transfer in progress and the metrics run id.
		 * Loading records an error when the timestep or iteration counter is missing,
		 * and works out a missing game tick count from runtime.tickSkipHistory.
		 */
		void SerializeProgress(RocketForge::JsonArchive& ar);

		/**************** One iteration's jobs, in the order Start runs them ****************/

		/**
		 * Gives the networks the observation statistics as an input transform for the coming rollout and update,
		 * or clears it when standardization is off.
		 */
		void FreezeObservationStats();

		/** Advances the scheduled entropy scale and learning rates to the current timestep. */
		void ApplyScheduledConfigValues();

		/**
		 * Calls onRolloutCollected with a snapshot of the rollout,
		 * and returns the snapshot onRolloutConsumed receives later, compacted to its valid rows.
		 * Empty when neither observer is set.
		 */
		RolloutTrajectory PublishCollectedRollout(const RocketForge::CollectedRollout& rollout) const;

		void UpdateAdaptiveRewardWeights(int stepsCollected, Report& report);

		/** Values the rollout, estimates its advantages and critic targets, and stages everything the update reads in experience. */
		void ConsumeRollout(
			const RocketForge::CollectedRollout& rollout,
			const RocketForge::RolloutAddOns& addOns,
			RocketForge::RolloutTrajectory& observed,
			ExperienceBuffer& experience,
			Report& report
		);

		RolloutTensors BuildRolloutTensors(
			RocketForge::RolloutTrajectory& steps,
			int stepsCollected,
			Report& report,
			const RocketForge::RolloutGrid& grid
		);

		/** Runs GAE over the valid rollout rows, and fills scaledRewards only when scaledRewards is set. */
		RolloutAdvantages ComputeAdvantages(const RolloutTensors& tensors, const RolloutValues& values, bool scaledRewards, Report& report);

		/** Points the experience at the policy observations and stores the add-ons' rows, which their Prepare reads. */
		void StageAddOnRows(
			const RolloutTensors& tensors,
			const RolloutAdvantages& advantages,
			const RocketForge::RolloutAddOns& addOns,
			ExperienceBuffer& experience
		);

		void UploadExperience(
			const RolloutTensors& tensors,
			const RolloutAdvantages& advantages,
			const CriticTargets& targets,
			ExperienceBuffer& experience
		);

		/** Calls onRolloutConsumed with the snapshot from PublishCollectedRollout and this rollout's consumption. */
		void PublishConsumedRollout(
			RocketForge::RolloutTrajectory& observed,
			const RocketForge::CollectedRollout& rollout,
			const RolloutTensors& tensors,
			const RolloutValues& values,
			const RolloutAdvantages& advantages,
			const CriticTargets& targets
		) const;

		/** Applies the learning-rate schedules and the warm-start policy multiplier, and reports the rates in use. */
		void ApplyLearningRates(Report& report);

		/** Writes the iteration's speed, device memory, PFSP, inference-graph and opponent metrics. */
		void ReportIteration(
			float collectionTime,
			float consumptionTime,
			int stepsCollected,
			const CudaGraphStats& graphStatsBefore,
			RocketForge::OpponentSlots& opponents,
			Report& report
		);

		void ReportIterationSpeed(float collectionTime, float consumptionTime, int stepsCollected, Report& report);

		/** Reports the training device's peak and reserved memory for the iteration; a CPU run reports nothing. */
		void ReportDeviceMemory(Report& report) const;

		void ReportInferenceGraphStats(const CudaGraphStats& before, Report& report);

		/**
		 * Counts the steps and the warm-start iteration, finishes and publishes the report, then saves when due or at the run's end.
		 * Returns true when the run should stop.
		 */
		bool FinishIteration(int stepsCollected, const RocketForge::OpponentSlots& opponents, Report& report);

		/**************** The iteration tail Start and StartTransferLearn share ****************/

		/**
		 * Counts the iteration, its steps and their game time, writes the totals to the report,
		 * and returns the total timesteps before it.
		 */
		uint64_t AdvanceProgress(int64_t stepsCollected, Report& report);

		/** Passes a finished report to onIterationReport, sends it to the metrics run, then prints displayedKeys to the console. */
		void PublishReport(const Report& report, const std::vector<std::string>& displayedKeys);

		/** True once the run reaches runtime.stopAtTotalTimesteps; never when that is 0. */
		bool TimestepTargetReached() const;

		/** Raises the stop flag once the timestep target is reached, then returns whether a stop is requested. */
		bool StopIfTargetReached();

		/**
		 * Ends an iteration's bookkeeping: on a stop or at the timestep target it saves the final checkpoint and returns true,
		 * otherwise it saves when due and returns true only once runtime.stopAfterIterations is reached.
		 */
		bool SaveAndCheckRunEnd(uint64_t prevTimesteps);

		/** The save before the loop returns: a checkpoint and a version snapshot, when a checkpoint folder is set. */
		void SaveFinalCheckpoint();

		/** Saves a checkpoint when the total crossed a tsPerSave boundary since prevTimesteps, or every iteration when tsPerSave is 0. */
		void SaveCheckpointIfDue(uint64_t prevTimesteps);

		/** The game ticks the first totalTimesteps steps covered, by the tick skips in runtime.tickSkipHistory. */
		uint64_t GameTicksFromHistory(uint64_t totalTimesteps) const;

		/**************** State ****************/

		/** Declared first, so it is destroyed last: it releases the CUDA cache once every network and env is freed. */
		struct CudaCacheRelease {
			/** Empties LibTorch's device and pinned-host caches on a CUDA build. */
			~CudaCacheRelease();
		};

		CudaCacheRelease _cudaCacheRelease;

		/** The run's one copy of its settings; the training algorithm reads it and resolves its own defaults in it. */
		RocketForge::LearnerConfig _config;

		StepCallbackFn _stepCallback;

		// NOTE: Members are destroyed in reverse order: the algorithm and the version managers before the metrics sink,
		// and the sink before the envs.
		std::unique_ptr<RocketForge::BatchedWelfordStat> _obsStat;
		std::unique_ptr<RLGC::EnvSet> _envSet;
		std::unique_ptr<MetricSink> _metricSink;

		/** Skill references for the skill test; null when the Build has none. */
		std::unique_ptr<RocketForge::PolicyVersionManager> _skillReferences;

		std::unique_ptr<RocketForge::PolicyVersionManager> _staticOpponents;
		std::unique_ptr<RocketForge::PolicyVersionManager> _versions;
		std::unique_ptr<RocketForge::PPOLearner> _algorithm;
		std::unique_ptr<RocketForge::AdvantageStage> _advantageStage;

		/** Recent opponents' goal shares; null unless recent-opponent sampling observes them. */
		std::unique_ptr<RecentOpponentPfsp> _recentPfsp;

		int _obsSize = 0;
		int _numActions = 0;

		uint64_t _totalTimesteps = 0;
		uint64_t _totalIterations = 0;

		/** Counted as steps are trained, because a run's tick skip can change between segments. */
		uint64_t _totalGameTicks = 0;

		std::atomic<bool> _stopRequested{false};

		/** The teacher identity of a transfer in progress, and how far it got; empty and zero outside a transfer. */
		std::string _transferTeacher;
		uint64_t _transferTimesteps = 0;
		uint64_t _transferIterations = 0;

		/**
		 * Lowers the policy learning rate for the first iterations of a run that starts from a checkpoint
		 * without continuing its optimizer state or its segment (training.warmStart), to avoid unstable first updates.
		 * A segment that resumes in the middle of it does the iterations that are left.
		 */
		class WarmStart {
		public:
			explicit WarmStart(const WarmStartConfig& config) : _config(config) {}

			/** Starts the countdown over, or clears one a checkpoint brought when warm start is off. */
			void Arm();

			/** Saves or loads the iterations that are left. */
			void Serialize(RocketForge::JsonArchive& ar);

			/** The policy learning-rate multiplier for the coming update; logs when the reduced rate starts or ends. */
			float PolicyLRMultiplier();

			/** Counts one iteration toward the end of warm start. */
			void FinishIteration();

		private:
			const WarmStartConfig& _config;
			int _iterationsLeft = 0;
			bool _active = false;
		};

		WarmStart _warmStart{_config.training.warmStart};

		std::string _runID;
		std::filesystem::path _loadedCheckpoint;
	};
}
