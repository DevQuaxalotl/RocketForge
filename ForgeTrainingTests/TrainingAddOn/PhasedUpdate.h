#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingUpdate.h>

namespace ForgeTests {
	/**
	 * The worked example of an update with two kinds of steps, after Phasic Policy Gradient:
	 * a policy-gradient step on each batch of the rollout,
	 * and every "interval" iterations a second phase on all the rollouts since the last one.
	 * The second phase fits a value head on the shared head's features and holds the policy to what it was when the phase began.
	 */
	class PhasedUpdate : public RocketForge::TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestPhasedUpdate";

		static std::vector<RocketForge::TunableSetting> Settings();

		explicit PhasedUpdate(const RocketForge::TrainingAddOnBuild& build);

		bool SupportsCapture() const override { return true; }

		bool ReplacesUpdate() const override { return true; }

		void Update(RocketForge::TrainingUpdate& update) override;

		void OnCheckpointLoaded() override { _kept.clear(); }

	private:
		RocketForge::Model& _valueHead;
		size_t _interval;

		/** The rollouts since the last second phase. A checkpoint doesn't hold them, so a resumed run starts collecting them afresh. */
		std::vector<RocketForge::UpdateRows> _kept;
	};
}
