#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOn.h>

namespace ForgeTests {
	/**
	 * The worked example of a goal critic that lives in a bot's folder and values a goal its own way.
	 * It does every step RocketForge's own goal critic does, through the hooks a training add-on has:
	 * a label read from each player on every step, a head on the critic's features, that head's values of each rollout,
	 * the targets and the advantage it adds before the update, and the head's loss.
	 * Here a goal is worth "goalValue" to the team that scored and its negative to the team that conceded;
	 * a bot would read what the goal is worth from the game state in GoalValue.
	 *
	 * Settings, all optional:
	 * "goalValue" (default 1),
	 * "beta" scales the goal advantage added to the policy's, relative to the policy advantages' standard deviation (default 0.25),
	 * "gammaAtEightTicks" is the discount per eight ticks (default 0.9994),
	 * "layers" lists the head's hidden widths (default one layer of 64),
	 * and "learningRate" is the head's rate (default 4.5e-5).
	 */
	class GoalValueCritic : public RocketForge::TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestGoalValueCritic";
		static constexpr const char* HEAD_NAME = "head";
		static constexpr const char* LABEL_NAME = "goal_value";
		static constexpr const char* TARGET_COLUMN = "targets";
		static constexpr const char* METRIC_PREFIX = "Add-Ons/Goal Value/";

		/** Throws std::invalid_argument for a setting it doesn't know or one outside its range. */
		explicit GoalValueCritic(const RocketForge::TrainingAddOnBuild& build);

		bool SupportsCapture() const override { return true; }

		bool ReadsValueFeatures() const override { return true; }

		/** Predicts the goal value for each observation, including truncation bootstraps. */
		torch::Tensor RolloutValues(const RocketForge::RolloutValueRows& rows) override;

		/** Stores the goal targets and blends the centered goal advantage into the policy advantage. */
		void PrepareRollout(RocketForge::RolloutRows& rows) override;

		/** Returns the microbatch's contribution to the mean squared error over valid rows. */
		torch::Tensor Loss(const RocketForge::TrainingRows& rows) override;

		/** Reports the update's mean squared error and resets its device counters. */
		void FinishUpdate(RocketForge::Report& report) override;

	private:
		float _beta, _gamma, _lambda;
		RocketForge::Model& _head;

		// The update's squared error and valid rows, kept on the device so a recorded Loss never reads them on the host.
		torch::Tensor _errorTotal, _rowTotal;
	};
}
