#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOn.h>

namespace ForgeTests {
	/**
	 * The worked example of a critic that replaces RocketForge's, for a stage whose critic.networkCount is 0.
	 * It values each rollout with a head of its own, computes the advantages from those values,
	 * and trains the head on the targets with the squared error, which is what the built-in scalar critic does.
	 *
	 * Settings, both optional: "layers" lists the head's hidden widths, and "learningRate" is its rate.
	 */
	class OwnValueCritic : public RocketForge::TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestOwnValueCritic";
		static constexpr const char* HEAD_NAME = "value";
		static constexpr const char* TARGET_COLUMN = "targets";

		explicit OwnValueCritic(const RocketForge::TrainingAddOnBuild& build);

		bool SupportsCapture() const override { return true; }

		torch::Tensor RolloutValues(const RocketForge::RolloutValueRows& rows) override;
		void PrepareRollout(RocketForge::RolloutRows& rows) override;
		torch::Tensor Loss(const RocketForge::TrainingRows& rows) override;

	private:
		float _gamma, _lambda, _rewardClipRange;
		RocketForge::Model& _head;
	};
}
