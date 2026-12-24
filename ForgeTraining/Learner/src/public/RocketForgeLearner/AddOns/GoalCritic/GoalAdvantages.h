#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeLearner/Metrics/Report.h>

#include <cstdint>
#include <vector>

namespace RocketForge {
	/** One rollout row, as the goal critic's advantages read it. */
	struct GoalCriticRow {
		/** A number that the rows of one arena on one step share, which is how the two teams' rows of a step are paired. */
		uint64_t arenaStep;

		/** What a goal on this step is worth to the row's team, and 0 on a step without one. */
		float reward;

		bool orange;
	};

	/**
	 * Builds the rows from three CPU tensors with one entry per row, as RocketForge::RolloutRows holds them:
	 * rewards (float), arenaSteps (int64) and orange (uint8).
	 * Throws c10::Error when their lengths differ.
	 */
	std::vector<GoalCriticRow> GoalCriticRows(const torch::Tensor& rewards, const torch::Tensor& arenaSteps, const torch::Tensor& orange);

	/**
	 * Turns a goal head's predictions for one rollout into the head's targets, and adds the goal advantage to the policy's.
	 * This is the goal critic's own rollout step, for a bot's add-on that values goals its own way.
	 * rows, terminals, values and policyAdvantages hold one entry per training row, in the rollout's row order, on the CPU.
	 * policyAdvantages has shape [rows]. Predictions may have shape [rows] or [rows, 1].
	 * truncValues holds the head's values of the observations that follow truncated rows, or is undefined when no row was truncated.
	 * The values are first made zero-sum between the two teams of each arena step;
	 * GAE over the rows' rewards, with gamma and lambda, then gives the goal advantages and the returned targets, float [rows].
	 * With beta above 0, the centered goal advantages are scaled to beta times the standard deviation of policyAdvantages and added to it.
	 * Writes the "Goal Critic/..." metrics to report.
	 * Throws c10::Error when the inputs aren't aligned or aren't on the CPU.
	 */
	torch::Tensor PrepareGoalCritic(
		const std::vector<GoalCriticRow>& rows,
		const torch::Tensor& terminals,
		const torch::Tensor& values,
		const torch::Tensor& truncValues,
		float gamma,
		float lambda,
		float beta,
		torch::Tensor& policyAdvantages,
		Report& report
	);
}
