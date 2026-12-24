#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOn.h>

namespace ForgeTests {
	/**
	 * The worked example of a reward that comes from a network: random network distillation.
	 * One head keeps its random weights and another trains to predict that head's outputs,
	 * so the prediction error is large for observations the bot has rarely seen, and that error is the reward.
	 * The errors shrink as the predictor learns, so they are divided by their running mean, which is saved with checkpoints.
	 *
	 * Settings() lists its settings: "weight" is the average reward per step, and "learningRate" is the predictor's rate.
	 */
	class CuriosityReward : public RocketForge::TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestCuriosityReward";
		static constexpr const char* PREDICTOR_NAME = "predictor";
		static constexpr const char* TARGET_NAME = "target";

		static std::vector<RocketForge::TunableSetting> Settings();

		explicit CuriosityReward(const RocketForge::TrainingAddOnBuild& build);

		bool SupportsCapture() const override { return true; }

		bool AddsRewards() const override { return true; }

		/** The prediction error of each observation. */
		torch::Tensor RolloutValues(const RocketForge::RolloutValueRows& rows) override;

		torch::Tensor RolloutRewards(const RocketForge::RolloutRewardRows& rows) override;
		torch::Tensor Loss(const RocketForge::TrainingRows& rows) override;

	private:
		torch::Tensor Errors(const torch::Tensor& obs);

		float _weight;
		RocketForge::Model &_predictor, &_target;

		// The errors' running mean, on the CPU; zero until the first rollout.
		torch::Tensor _meanError;
	};
}
