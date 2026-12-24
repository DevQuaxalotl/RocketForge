#pragma once
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeLearner/Util/Timer.h>

#include <RocketForgeInference/Core/FrameworkTorch.h>

#include <torch/cuda.h>

#include <exception>
#include <string>

namespace RocketForge {

	/**
	 * Adds the seconds spent in its scope to report[metricName], summing repeated scopes within one report.
	 * GPU work runs asynchronously, so without syncDevice a phase's time is the CPU's launch work plus any waits the phase makes itself.
	 * With syncDevice it waits for the device at both ends, which gives each phase its own GPU time but slows the step.
	 */
	class PhaseTimer {
	public:
		PhaseTimer(Report& report, std::string metricName, bool syncDevice, torch::Device device)
			: _report(report), _metricName(std::move(metricName)), _sync(syncDevice && device.is_cuda()) {
			if (_sync)
				torch::cuda::synchronize();
			_timer.Reset();
		}

		~PhaseTimer() {
			if (_sync) {
				try {
					torch::cuda::synchronize();
				} catch (const std::exception&) {
					// After a CUDA error this fails too, and throwing here would end the program before the first error is logged.
				}
			}

			_report.Add(_metricName, _timer.Elapsed());
		}

		PhaseTimer(const PhaseTimer&) = delete;
		PhaseTimer& operator=(const PhaseTimer&) = delete;

	private:
		Report& _report;
		std::string _metricName;
		bool _sync;
		Timer _timer;
	};
}
