#pragma once

#include "PPGAuxBuffer.h"
#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>

#include <optional>

namespace RLGC {
	struct EnvSet;
}

namespace RocketForge {

	/**
	 * Full dual-network Phasic Policy Gradient learner.
	 * PPG uses independent full policy and critic networks.
	 * PPG-only value models are excluded from policy versioning and runtime inference.
	 */
	class PPGLearner : public PPOLearner {
	public:
		/** maxPhaseRows caps the rows one policy phase can add to the auxiliary buffer; see MaxPhaseRows. */
		PPGLearner(
			int obsSize,
			int numActions,
			RocketForge::LearnerConfig& config,
			torch::Device device,
			int64_t maxPhaseRows = std::numeric_limits<int>::max()
		);

		/**
		 * The most rows one rollout of envs can hold: each arena with players steps its share of the iteration's timesteps,
		 * and every player records a row per step.
		 * Throws when no arena has a player.
		 */
		static int64_t MaxPhaseRows(const RLGC::EnvSet& envs, const RocketForge::LearnerConfig& config);

		void Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration) override;
		void SetLearningRates(float policyLR, float criticLR) override;

		/**
		 * Adds the policy and auxiliary phase speeds.
		 * Once an auxiliary phase has run, "Progress/Steps Per Second" reports the last full cycle's speed,
		 * since a cycle's iterations share the auxiliary phase's cost.
		 */
		void ReportSpeed(int stepsCollected, double iterationSeconds, Report& report) override;

		/** Also clears the auxiliary buffer. */
		void BeginTransfer(float learningRate, const std::filesystem::path& resumeFolder = {}) override;

		Model& AuxCritic() const { return *_auxCritic; }

	private:
		void SaveAlgorithmState(const std::filesystem::path& folder) const override;
		void LoadAlgorithmState(const std::filesystem::path& folder, bool bootstrap) override;

		void MakePPGModels(int obsSize, int numActions);

		torch::Tensor InferTrueCritic(torch::Tensor obs);
		torch::Tensor InferAuxValue(torch::Tensor obs);

		void RunPolicyPhase(ExperienceBuffer& experience, Report& report, bool isFirstIteration);

		/** Trains the critic for the configured critic epochs and returns its mean loss; nothing when its learning rate is zero. */
		std::optional<double> RunCriticEpochs(ExperienceBuffer& experience);

		void RunAuxiliaryPhase(Report& report);

		/** The auxiliary phase's optimizer batch and memory microbatch sizes, each capped by the buffered rows. */
		std::pair<int64_t, int64_t> AuxBatchSizes() const;

		torch::Tensor CacheCurrentPolicyProbs(int64_t microBatchSize);

		RocketForge::PPGAuxBuffer _auxBuffer;
		std::unique_ptr<Model> _auxCritic;
		std::unique_ptr<RocketForge::TrainableGroup> _auxGroup;

		/** The current policy-and-auxiliary cycle's seconds and timesteps so far. */
		double _cycleSeconds = 0;
		uint64_t _cycleTimesteps = 0;

		/** The last finished cycle's timesteps per second; zero until a cycle finishes. */
		double _effectiveStepsPerSecond = 0;
	};
}
