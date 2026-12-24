#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOn.h>

namespace ForgeTests {
	/**
	 * The worked example of a training add-on: an auxiliary task that predicts each row's value target from what the policy reads.
	 * Its head trains on the squared error, and the same loss trains the shared head through the features.
	 *
	 * Settings() lists its settings, which a stage may leave out:
	 * "coefficient" scales the loss, "hidden" is the head's hidden width, "learningRate" is the head's rate,
	 * and "capture" says whether the add-on joins the update's CUDA graphs.
	 */
	class ReturnProbe : public RocketForge::TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestReturnProbe";
		static constexpr const char* HEAD_NAME = "head";
		static constexpr const char* LOSS_METRIC = "Add-Ons/Return Probe Loss";

		/** Every setting it takes. */
		static std::vector<RocketForge::TunableSetting> Settings();

		/** Throws std::invalid_argument for a setting that Settings() doesn't list. */
		explicit ReturnProbe(const RocketForge::TrainingAddOnBuild& build);

		bool SupportsCapture() const override { return _capture; }

		torch::Tensor Loss(const RocketForge::TrainingRows& rows) override;
		void FinishUpdate(RocketForge::Report& report) override;

	private:
		float _coefficient;
		bool _capture;
		RocketForge::Model& _head;

		// The update's squared error and valid rows, kept on the device so a recorded Loss never reads them on the host.
		torch::Tensor _errorTotal, _rowTotal;
	};
}
