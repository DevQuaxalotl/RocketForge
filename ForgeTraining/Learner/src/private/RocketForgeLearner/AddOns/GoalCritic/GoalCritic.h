#pragma once
#include <RocketForgeLearner/AddOns/GoalCritic/GoalAdvantages.h>
#include <RocketForgeLearner/Advantages/GAE.h>
#include <RocketForgeLearner/Rollout/RolloutLabel.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Training/TrainableNetworks.h>
#include <RocketForgeLearner/Metrics/Report.h>

namespace RocketForge {
	/** The goal head shares value features and fits an independent raw goal target. */
	class GoalCritic {
	public:
		/** Registers the head and its optimizer group with training. */
		GoalCritic(std::unique_ptr<RocketForge::Model> head, TrainableNetworks& training, const LearnerConfig& config);

		/** Reads +1 for a goal the player's team scored, -1 for one it conceded, and 0 on a step with no goal. */
		static RolloutLabel Label();

		RocketForge::Model& Head() const { return *_head; }

		TrainableGroup& Group() { return _group; }

		torch::Tensor Values(const torch::Tensor& features) const;

		torch::Tensor Loss(
			const RocketForge::ExperienceTensors& batch,
			int64_t start,
			int64_t stop,
			const torch::Tensor& features,
			const torch::Tensor& rowCount
		) const;

		torch::Tensor Prepare(
			const std::vector<RocketForge::GoalCriticRow>& rows,
			const torch::Tensor& terminals,
			const torch::Tensor& values,
			const torch::Tensor& truncValues,
			torch::Tensor& policyAdvantages,
			RocketForge::Report& report
		) const;

	private:
		std::unique_ptr<RocketForge::Model> _head;
		TrainableGroup _group;
		const LearnerConfig& _config;
	};
}
