#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOn.h>

namespace ForgeTests {
	/**
	 * The worked example of an add-on that replaces the policy loss: PPO's own clipped objective, written through the hook.
	 * With the clip range the stage has, it trains the policy exactly as the built-in objective does.
	 * "clipRange" (default 0.2) is its one setting.
	 */
	class ClippedPolicyLoss : public RocketForge::TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestClippedPolicyLoss";

		static std::vector<RocketForge::TunableSetting> Settings();

		explicit ClippedPolicyLoss(const RocketForge::TrainingAddOnBuild& build);

		bool SupportsCapture() const override { return true; }

		bool ReplacesPolicyLoss() const override { return true; }

		torch::Tensor PolicyLoss(const RocketForge::TrainingRows& rows) override;

	private:
		float _clipRange;
	};
}
