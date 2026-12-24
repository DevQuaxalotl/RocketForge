#pragma once

#include <RocketForgeLearner/Optimizers/CustomOptimizer.h>

namespace ForgeTests {
	/**
	 * The worked example of a bot's own optimizer: Adam, written so that a CUDA graph can record it.
	 * Its step count and its moments are tensors changed in place, and the learning rate is read as a tensor.
	 * It lists "epsilon", and "capture" (default true) can only be set from a stage's code.
	 */
	class PlainAdam : public RocketForge::CustomOptimizer {
	public:
		static constexpr const char* NAME = "TestPlainAdam";

		/** The steps taken so far, followed by the network's name. */
		static constexpr const char* STEPS_METRIC = "Test/Plain Adam Steps/";

		/** The passes started since the optimizer was built, followed by the network's name. */
		static constexpr const char* PASSES_METRIC = "Test/Plain Adam Passes/";

		static std::vector<RocketForge::TunableSetting> Settings();

		explicit PlainAdam(const RocketForge::CustomOptimizerBuild& build);

		bool SupportsCapture() const override { return _capture; }

		void BeginPass(int) override { ++_passes; }

		void Step() override;
		void ReportMetrics(RocketForge::Report& report) const override;

	private:
		struct Slot {
			torch::Tensor weights, first, second;
		};

		std::string _network;
		double _epsilon;
		bool _capture;
		int _passes = 0;
		torch::Tensor _rate, _steps;
		std::vector<Slot> _slots;
	};
}
