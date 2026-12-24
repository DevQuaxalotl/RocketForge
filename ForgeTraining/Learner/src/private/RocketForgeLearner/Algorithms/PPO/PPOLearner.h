#pragma once
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Training/FP16LossScaler.h>
#include <RocketForgeLearner/Critic/Critic.h>
#include <RocketForgeLearner/Training/Algorithm.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeLearner/Util/Timer.h>
#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Transfer/TransferLearnConfig.h>
#include <RocketForgeLearner/Training/TrainableNetworks.h>

#include <RocketForgeInference/Networks/Model.h>

#include <torch/nn/modules/loss.h>
#include <torch/nn/modules/container/sequential.h>

#include <string>
#include <vector>

namespace RocketForge {
	class GoalCritic;
}

namespace RocketForge {
	struct PolicyGraphSettings;
	struct CustomStepState;
	struct PolicyUpdateState;
	struct TransferUpdateState;
	class UpdateAddOn;
	class TrainingAddOnSet;
}

namespace RocketForge {

	class SelfImitation;
	class EntropyController;
	class FisherController;
	class Reachability;

	/**
	 * Owns the policy, critic and their optimizers, and trains them with PPO on each rollout's experience.
	 * Also runs the update add-ons (self-imitation, reachability, the goal critic), supervised transfer, and checkpoint save and load.
	 */
	class PPOLearner : public RocketForge::Algorithm {
	public:
		RocketForge::TrainableNetworks& Training() { return *_training; }

		const RocketForge::TrainableNetworks& Training() const { return *_training; }

		RocketForge::NetworkSet& Networks() { return Training().Networks(); }

		const RocketForge::NetworkSet& Networks() const { return Training().Networks(); }

		std::vector<Model*> Models() const { return Training().Models(); }

		Model* FindModel(std::string_view name) const { return Training().Find(name); }

		/** The goal critic's model, or null when the goal critic is off. */
		Model* GoalHead() const;

		RocketForge::GoalCritic* Goal() const { return _goal.get(); }

		/** The stage's registered add-ons; null when it names none. */
		RocketForge::TrainingAddOnSet* CustomAddOns() const { return _customAddOns.get(); }

		RocketForge::NetworkSet ClonePolicy() const { return Networks().ClonePolicy(); }

		/** Writes goalValues when it is non-null, which requires the goal critic to be enabled. */
		torch::Tensor InferCriticHeads(torch::Tensor obs, torch::Tensor* disagreement = nullptr, torch::Tensor* goalValues = nullptr) const;

		/**
		 * The policy's FP32 probability of every action for these rows, as the update computes them from the current weights,
		 * without gradients and in chunks of at most MicroBatchRows rows.
		 */
		torch::Tensor InferPolicyProbs(const torch::Tensor& obs, const torch::Tensor& actionMasks) const;

		std::unique_ptr<EntropyController> entropyController;
		std::unique_ptr<FisherController> fisherController;
		std::unique_ptr<Reachability> reach;

		/**
		 * The settings of whoever built this learner, shared rather than copied, so later changes to them reach the update.
		 * The learning rates the optimizers use live apart from them; see PolicyLearningRate.
		 */
		RocketForge::LearnerConfig& Config() { return _config; }
		const RocketForge::LearnerConfig& Config() const { return _config; }

		/**
		 * The most rows one pass over the rollout may take: the size fitted to device memory once the first update has measured it,
		 * and the configured microbatch until then or when the fit is off.
		 */
		int64_t MicroBatchRows() const { return _fittedMicroBatch ? _fittedMicroBatch : _config.rollout.microBatchSize; }

		torch::Device device;

		/**
		 * Resolves the settings whose defaults depend on the algorithm and the device in config itself,
		 * such as the microbatch size and the training precision.
		 * config must outlive the learner.
		 */
		PPOLearner(
			int obsSize,
			int numActions,
			RocketForge::LearnerConfig& config,
			torch::Device device,
			bool initializeModels = true,
			int numCriticOutputs = 1
		);

		/**
		 * bootstrapStates holds the obs after each truncated row, in row order, on the training device; undefined when none is truncated.
		 * stateRows maps training rows to physical observation rows; when undefined, the batch's observations are used directly.
		 */
		void PrepareSelfImitation(
			ExperienceTensors& batch,
			const torch::Tensor& targets,
			const torch::Tensor& values,
			const torch::Tensor& scaledRewards,
			const torch::Tensor& terminals,
			const torch::Tensor& bootstrapStates,
			Report& report,
			const torch::Tensor& stateRows = {}
		);

		void Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration) override;

		/**
		 * Trains the policy to imitate the teacher on one collection, a row per player decision, starting the transfer if none is running.
		 * studentPlayed marks the rows of episodes that the student controlled, whose loss and accuracy are also reported apart.
		 */
		void TransferLearn(
			const RocketForge::NetworkSet& oldModels,
			torch::Tensor newObs,
			torch::Tensor oldObs,
			torch::Tensor newActionMasks,
			torch::Tensor oldActionMasks,
			torch::Tensor actionMaps,
			Report& report,
			const TransferLearnConfig& transferLearnConfig,
			torch::Tensor studentPlayed = {}
		);

		void EndTransfer();

		/**
		 * Starts transfer learning with one Adam group over the shared head and policy, resumed from resumeFolder when it is given.
		 * Releases PPO's optimizer state until EndTransfer.
		 */
		virtual void BeginTransfer(float learningRate, const std::filesystem::path& resumeFolder = {});

		/** A transfer can restore the same adaptive policy controller from its checkpoint. */
		void InitFisherController();

		/** The controller's coefficient when adaptive, else the configured one; zero when Fisher is off. */
		double FisherCoefficient() const;
		void SaveTo(std::filesystem::path folderPath);

		/** Deletes the checkpoint files in folder that the current configuration no longer writes. */
		void RemoveObsoleteCheckpointFiles(const std::filesystem::path& folder) const;

		/** Restores a checkpoint written by SaveTo. Throws when the folder or its policy weights are missing. */
		void LoadFrom(std::filesystem::path folderPath, bool bootstrap = false);

		/**
		 * Loads like LoadFrom, for a checkpoint whose critic was saved with different value heads:
		 * the critic's trunk loads unchanged, its output rows are matched to headNames by name,
		 * and its optimizer state is not loaded, since that state belongs to the saved rows.
		 */
		void LoadFromRemappingCriticHeads(
			std::filesystem::path folderPath,
			const std::vector<std::string>& savedHeadNames,
			const std::vector<std::string>& headNames,
			bool bootstrap = false
		);

		/** Whether the last checkpoint load restored the optimizer state of the policy and of the shared head, if there is one. */
		bool RestoredPolicyOptimizer() const { return _policyOptimizerRestored; }

		RocketForge::Critic& ValueCritic() const { return *_critic; }

		RocketForge::CriticReadout Readout() const { return ValueCritic().Readout(); }

		/**
		 * Sets the policy and critic rates,
		 * and the reachability, histogram, goal-critic and training add-on head rates from their own settings.
		 */
		virtual void SetLearningRates(float policyLR, float criticLR);

		/** The rate SetLearningRates last gave the policy; it differs from Config()'s schedule while warm start lowers it. */
		float PolicyLearningRate() const { return _policyLearningRate; }

		float CriticLearningRate() const { return _criticLearningRate; }

		virtual ~PPOLearner();

	protected:
		virtual void SaveAlgorithmState(const std::filesystem::path& folder) const;

		virtual void LoadAlgorithmState(const std::filesystem::path&, bool) {}

		/** JointPPO trains the critic in the same pass as the policy; ActorOnly is PPG's policy phase. */
		enum class PolicyPhase { JointPPO, ActorOnly };

		void RunPolicyUpdate(ExperienceBuffer& experience, Report& report, bool firstIteration, int epochs, PolicyPhase phase);

		void InitializeTraining(RocketForge::NetworkSet networks);
		void FinishNetworkSetup(int obsSize, int numActions);

	private:
		RocketForge::LearnerConfig& _config;
		RocketForge::NetworkSet _guidingPolicyNetworks;
		std::unique_ptr<RocketForge::GoalCritic> _goal;
		std::unique_ptr<RocketForge::TrainableGroup> _transferGroup;

		/** Set while a transfer runs, as _transferGroup is. */
		std::unique_ptr<RocketForge::TransferUpdateState> _transferUpdate;

		std::unique_ptr<RocketForge::TrainableNetworks> _training;
		FP16LossScaler _lossScaler;
		std::unique_ptr<RocketForge::Critic> _critic;
		std::unique_ptr<SelfImitation> _selfImitation;
		std::unique_ptr<RocketForge::TrainingAddOnSet> _customAddOns;
		std::unique_ptr<RocketForge::PolicyUpdateState> _policyUpdate;

		/** The state of each kind of step that an add-on's own update takes, by the step's name. */
		std::map<std::string, std::unique_ptr<RocketForge::CustomStepState>> _customSteps;

		float _policyLearningRate;
		float _criticLearningRate;

		/** The microbatch rows that fit in device memory, measured once at the first update; zero until then. */
		int64_t _fittedMicroBatch = 0;
		int64_t FittedMicroBatch(const ExperienceTensors& data, bool useAutocast, at::ScalarType trainingType);

		/** The most rows one microbatch of an update on data takes, which is unlimited for a dense network on the CPU. */
		int64_t UpdateChunkRows(const ExperienceTensors& data, Report& report);

		/** Set once the first fitted batch has been measured, so the refit runs once per learner. */
		bool _microBatchMeasured = false;
		bool _policyOptimizerRestored = false;

		/** Starts the device's peak memory count before the first fitted batch. */
		void BeginFirstBatchMeasurement();

		/**
		 * Lowers _fittedMicroBatch, never raises it, to what the first batch's measured peak per row allows,
		 * and logs the change; the next update packs its batches at the new size.
		 */
		void RefitMicroBatchAfterFirstBatch(int64_t chunkRows);
		void LoadCheckpoint(
			const std::filesystem::path& folder,
			const std::vector<std::string>& savedNames,
			const std::vector<std::string>& names,
			bool bootstrap
		);

		using UpdateAddOnList = std::vector<std::unique_ptr<RocketForge::UpdateAddOn>>;

		struct UpdatePass;
		struct UpdateMicroBatch;
		class ReplacedUpdate;
		class TransferUpdate;

		/** Copies of the weights an update starts from; undefined for a network the learner doesn't have or doesn't measure. */
		struct UpdateStart {
			torch::Tensor policy, critic, sharedHead;
		};

		UpdateAddOnList MakeUpdateAddOns(bool jointCritic);

		/**
		 * The persistent graph state when this pass can replay captured CUDA graphs, else null.
		 * Fills groups with the trained optimizer groups, and settings with the add-ons' graph settings.
		 */
		RocketForge::PolicyUpdateState* ChooseCapturedState(
			const UpdateAddOnList& addOns,
			bool jointCritic,
			ExperienceBuffer& experience,
			RocketForge::PolicyGraphSettings& settings,
			std::vector<RocketForge::TrainableGroup*>& groups
		);

		/**
		 * Whether an update that steps these groups can replay captured CUDA graphs.
		 * blocker names an add-on that can't run in one, and is empty when they all can.
		 * The first time something in the update prevents it, the log says what.
		 */
		bool CanCapture(const std::string& blocker, const std::vector<RocketForge::TrainableGroup*>& groups) const;

		/** Fills the settings a captured graph is keyed on: what the pass trains, the objective, and the parameter buffers. */
		void FillGraphSettings(const UpdatePass& pass, RocketForge::PolicyGraphSettings& settings) const;

		/** The part of FillGraphSettings that every update shares: the precision, the policy's inference settings and the buffers. */
		void FillGraphInputs(const std::vector<RocketForge::TrainableGroup*>& groups, RocketForge::PolicyGraphSettings& settings) const;

		/** The policy's FP32 action probabilities from the features it reads; the caller sets the autocast that training runs under. */
		torch::Tensor PolicyProbs(const torch::Tensor& features, const torch::Tensor& actionMasks) const;

		/** Runs one microbatch's forward pass and losses, and backpropagates them into the accumulated gradients. */
		void RunMicroBatch(UpdatePass& pass, const UpdateMicroBatch& micro, Report& report);

		/** Clips and applies the batch's gradients; a nonfinite gradient in any group skips the batch and clears them instead. */
		void ClipAndStep(UpdatePass& pass, ExperienceTensors& batch, Report& report);

		/**
		 * Whether every gradient is finite, after undoing FP16's loss scale on the gradients of scaledParameters.
		 * That is every trained parameter in FP16, and empty when the loss wasn't scaled.
		 * Otherwise releases the groups' gradients, so the batch must not step.
		 */
		bool AcceptGradients(const std::vector<RocketForge::TrainableGroup*>& groups, at::TensorList scaledParameters);

		std::vector<torch::Tensor> TrainedParameters() const;

		/** Reports the update's rejected optimizer steps, and FP16's loss scale. */
		void ReportSkippedSteps(int skippedSteps, Report& report) const;

		/** Records or replays clip and every group's optimizer step, and ends the batch on state. */
		void StepInGraph(
			RocketForge::PolicyUpdateState& state,
			const std::vector<RocketForge::TrainableGroup*>& groups,
			const std::function<void()>& clip,
			Report& report
		);

		UpdateStart WeightsBeforeUpdate(bool measureCritic) const;

		/** Reports how far each network that before holds has moved. */
		void ReportUpdateMagnitudes(const UpdateStart& before, Report& report) const;

		/** Writes the pass's loss, entropy and update-magnitude metrics, adding their device sync time to metricSyncTime. */
		void ReportPolicyUpdate(const UpdatePass& pass, const UpdateStart& weightsBefore, double& metricSyncTime, Report& report);

		/** Runs the add-on that replaces the update, and reports what it did. */
		void RunReplacedUpdate(ExperienceBuffer& experience, Report& report, bool isFirstIteration);
		void LoadSelfImitation(const std::filesystem::path& folder);
		SelfImitation& InitSelfImitation();
	};
}
