#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingUpdate.h>

namespace ForgeTests {
	/**
	 * The worked example of an add-on that replaces the update: PPO itself, with the stage's own critic.
	 * With the stage's epochs and clip range, it trains every network as the built-in update does with the clipped objective.
	 */
	class OwnPpoUpdate : public RocketForge::TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestOwnPpoUpdate";

		static std::vector<RocketForge::TunableSetting> Settings();

		explicit OwnPpoUpdate(const RocketForge::TrainingAddOnBuild& build);

		bool SupportsCapture() const override { return true; }

		bool ReplacesUpdate() const override { return true; }

		void Update(RocketForge::TrainingUpdate& update) override;

	private:
		int _epochs;
		float _clipRange;
	};
}
