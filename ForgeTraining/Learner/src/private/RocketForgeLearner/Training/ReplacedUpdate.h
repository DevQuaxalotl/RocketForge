#pragma once

#include "ExperienceBuffer.h"
#include "PolicyUpdateState.h"
#include <RocketForgeLearner/AddOns/Custom/TrainingUpdate.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>

#include <map>
#include <optional>
#include <set>

namespace RocketForge {
	struct UpdateBatch::Content {
		ExperienceTensors rows;

		/** Whether no step had trained on the rows when the batch was made. */
		bool fresh = false;

		/** False for a batch from MakeBatch, whose columns are the update's own. */
		bool fromRollout = false;

		/** The names of the update's columns, with their places in rows.addOnColumns. */
		std::vector<std::pair<std::string, size_t>> columns;

		/** The names of the steps that have trained on the batch, so only the first of each name counts as fresh. */
		mutable std::set<std::string> takenSteps;
	};

	/**
	 * One iteration's TrainingUpdate, for the add-on that replaces the update.
	 * Each step name keeps a PolicyUpdateState of its own across iterations, because steps with different losses
	 * reach different weights, and a state's recordings are bound to one set of gradients.
	 */
	class PPOLearner::ReplacedUpdate final : public TrainingUpdate {
	public:
		ReplacedUpdate(PPOLearner& learner, ExperienceBuffer& experience, Report& report, bool isFirstIteration);

		const LearnerConfig& Config() const override { return _learner.Config(); }

		NetworkSet& Networks() override { return _learner.Networks(); }

		torch::Device Device() const override { return _learner.device; }

		Report& Metrics() override { return _report; }

		bool IsFirstIteration() const override { return _isFirstIteration; }

		UpdateRows Rollout() const override;
		std::vector<UpdateBatch> Shuffle(int64_t batchRows) override;
		UpdateBatch MakeBatch(const UpdateRows& rows) override;
		bool Step(const UpdateBatch& batch, const UpdateStep& step, const LossFunction& loss) override;
		bool ApplyGradients(bool fresh) override;
		torch::Tensor PolicyProbs(const torch::Tensor& obs, const torch::Tensor& actionMasks) override;

		/** Reports what the update's steps measured. Call it once, after the last step. */
		void Finish();

	private:
		/** A step's choices together with whether the critic's own loss is in it, which also needs a critic that trains. */
		struct StepPlan {
			const UpdateStep& step;
			const UpdateBatch::Content& batch;
			const LossFunction& loss;
			bool trainCritic;

			/** FRESH_PASS or REPEATED_PASS, for the optimizers and the critic. */
			int pass;
		};

		/** Tells the optimizers whether the next step's rows are fresh, when that changes. */
		void SetPass(int pass);

		/** Step, once its arguments are checked. An exception can leave gradients on the weights. */
		bool TakeStep(const StepPlan& plan);

		void ReleaseGradients();

		/** The state of the step's name, with its metrics cleared the first time this update uses it. */
		CustomStepState& StateFor(const UpdateStep& step);

		PolicyGraphSettings GraphSettings(const StepPlan& plan) const;

		/** Forwards and backpropagates rows [start, stop) of inputs, which begin at row batchOffset of the batch. */
		void RunChunk(
			const StepPlan& plan,
			PolicyUpdateState& state,
			const ExperienceTensors& inputs,
			int64_t start,
			int64_t stop,
			int64_t batchOffset
		);

		PPOLearner& _learner;
		ExperienceBuffer& _experience;
		Report& _report;
		bool _isFirstIteration;
		std::vector<TrainableGroup*> _groups;

		/** Every trained parameter in FP16, whose gradients carry the loss scale, and empty in the other precisions. */
		std::vector<torch::Tensor> _scaledParameters;

		/** Whether steps record and replay CUDA graphs. */
		bool _capture;

		/** What SetPass last told the optimizers. */
		std::optional<int> _pass;

		/** Whether Shuffle has already returned the rollout's fresh rows. */
		bool _shuffled = false;

		/** The flags each step name was first used with in this update. */
		std::map<std::string, UpdateStep> _steps;

		int _skippedSteps = 0;
		int64_t _replays = 0, _recaptures = 0;
		bool _trainedCritic = false;
	};
}
