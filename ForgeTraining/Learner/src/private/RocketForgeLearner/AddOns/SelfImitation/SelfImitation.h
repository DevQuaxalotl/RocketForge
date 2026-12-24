#pragma once
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Training/TrainableGroup.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Metrics/Report.h>

namespace RocketForge {

	/** Rollout-local self-imitation with detached return and scoring predictors. */
	class SelfImitation {
	public:
		SelfImitation(const ModelConfig& critic, const RocketForge::LearnerConfig& config, torch::Device device, bool sharedFeatures);

		/**
		 * Uses frozen predictions for all admissions before fitting the expectile on this rollout.
		 * The fit takes one optimizer step per stepRows rows (at least 8,192), in passes of at most microBatchSize rows,
		 * so only stepRows changes what it learns.
		 * stateRows maps training rows to physical observation rows; when undefined, the observations are used directly.
		 */
		void Prepare(
			ExperienceTensors& batch,
			const torch::Tensor& targets,
			const torch::Tensor& values,
			Model* shared,
			int64_t stepRows,
			int64_t microBatchSize,
			Report& report,
			const torch::Tensor& stateRows = {}
		);

		/**
		 * Discounted goal rewards (rewards above 1) up to each row's episode end.
		 * A truncated row adds γ times its bootstrap: truncationBootstraps holds one per truncated row, in row order,
		 * and may be undefined only when no row is truncated.
		 */
		static torch::Tensor ScoringReturns(const torch::Tensor& scaledRewards, const torch::Tensor& terminals,
			const torch::Tensor& truncationBootstraps, float gamma);

		/** The scoring-mean head's predictions for bootstrap obs, at least 0 like the returns it learns, on the CPU. */
		torch::Tensor ScoringBootstraps(Model* shared, const torch::Tensor& bootstrapStates, int64_t microBatchSize);

		static torch::Tensor Weights(const torch::Tensor& targets, const torch::Tensor& values,
			const torch::Tensor& upperReturns, const torch::Tensor& headroom, double admissionQuantile, Report& report);

		/** Backpropagates these rows' share of the scoring loss over a batch of validCount rows that train; valid weights each row. */
		void TrainScoring(Model* shared, const torch::Tensor& states, const torch::Tensor& returns, const torch::Tensor& valid, const torch::Tensor& validCount);
		void StepScoring(float criticLR);

		std::vector<RocketForge::TrainableGroup>& ScoringGroups() { return _scoringGroups; }
		void FinishScoringUpdate() { ++_scoringUpdates; }

		void Save(const std::filesystem::path& folder);
		void Load(const std::filesystem::path& folder);

		/** Returns whether folder holds a SIL checkpoint. Throws when it holds SIL model files but no counters file. */
		static bool HasCheckpoint(const std::filesystem::path& folder);

		/** Deletes the SIL models, their optimizer states and the counters file from folder, skipping any that are absent. */
		static void RemoveCheckpoint(const std::filesystem::path& folder);

	private:
		RocketForge::SelfImitationConfig _settings;
		Model _upperReturn, _scoringMean, _scoringUpper1, _scoringUpper2;
		RocketForge::TrainableGroup _returnGroup;
		std::vector<RocketForge::TrainableGroup> _scoringGroups;
		int64_t _returnUpdates = 0, _scoringUpdates = 0;
	};
}
