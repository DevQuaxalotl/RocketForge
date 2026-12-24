#pragma once

#include <RocketForgeLearner/Critic/Critic.h>
#include <RocketForgeLearner/Util/WelfordStat.h>

namespace RocketForge {
	class GoalCritic;
	class TrainingAddOnSet;

	/** Return normalization is frozen before this rollout contributes samples to the running estimate. */
	struct ReturnScale {
		float stddev;

		/** Whether earlier rollouts measured stddev; false for a new model's first rollout. */
		bool ready;
	};

	class AdvantageStage {
	public:
		AdvantageStage(const LearnerConfig& config, CriticNeeds needs);

		/** The scale measured from earlier rollouts. Take it before ObserveReturns, which adds the current rollout's returns to it. */
		ReturnScale Scale() const;

		/**
		 * Returns the critic's values for the rollout's training rows as CPU tensors in reward units,
		 * and for its truncation states when it has them.
		 * Copies the states and action masks to the critic's device into tensors as a side effect.
		 * Infers at most maxChunkRows rows at once on the GPU, or with a goal critic.
		 * addOns may be null; otherwise each add-on's RolloutValues runs on the value features of the same forwards.
		 * Writes the twin-critic disagreement to report when the critic measures one.
		 */
		RocketForge::RolloutValues Predict(
			RocketForge::RolloutTensors& tensors,
			const Critic& critic,
			const GoalCritic* goal,
			TrainingAddOnSet* addOns,
			int64_t maxChunkRows,
			RocketForge::Report& report
		) const;

		/**
		 * Runs GAE over the rollout's reward streams, normalizing by the return scale from before this rollout's ObserveReturns.
		 * A new model has no scale yet, so its first rollout is normalized by its own returns.
		 * Fills scaledRewards with the rewards the critic trains on only when scaledRewards is set.
		 */
		RocketForge::RolloutAdvantages Estimate(
			const RocketForge::RolloutTensors& tensors,
			const RocketForge::RolloutValues& values,
			const RewardStreams& streams,
			bool scaledRewards,
			RocketForge::Report& report
		) const;

		/** Estimate with a given return scale, for replaying a recorded rollout against the scale it was recorded with. */
		RocketForge::RolloutAdvantages Estimate(
			const RocketForge::RolloutTensors& tensors,
			const RocketForge::RolloutValues& values,
			const RewardStreams& streams,
			ReturnScale scale,
			bool scaledRewards,
			RocketForge::Report& report
		) const;

		/**
		 * Writes the rollout's return and advantage statistics to report.
		 * Folds a random sample of its returns into the running scale.
		 */
		void ObserveReturns(const RocketForge::RolloutAdvantages& advantages, RocketForge::Report& report);

		const std::optional<RocketForge::WelfordStat>& ReturnStats() const { return _returnStat; }

		/** Writes the return statistics into stats. Writes nothing when returns aren't standardized. */
		void SaveStats(nlohmann::json& stats) const;

		/** Restores the return statistics, starting empty when stats has none. Does nothing when returns aren't standardized. */
		void LoadStats(const nlohmann::json& stats);

	private:
		AdvantageConfig _config;
		CriticNeeds _needs;
		std::optional<float> _targetLambda;
		std::optional<RocketForge::WelfordStat> _returnStat;

		// Value inference runs in the format the critics train in.
		RocketForge::TrainingPrecision _precision;
		bool _ppo;
	};
}
