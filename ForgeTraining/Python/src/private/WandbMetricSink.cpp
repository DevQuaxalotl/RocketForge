#include <ForgePython/WandbMetricSink.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include "PythonRuntime.h"

#include <pybind11/embed.h>

namespace py = pybind11;
using namespace RocketForge;

namespace {
	std::atomic_flag wandbActive{};

	class WandbMetricSink final : public MetricSink {
	public:
		explicit WandbMetricSink(const MetricRun& run) :
				_session(wandbActive, "A W&B run is already open in this process"),
				_receiver(py::module_::import("python_scripts.metric_receiver")),
				_debugMetrics(run.debugMetrics) {
			_id = _receiver.attr("init")(FORGE_PYTHON_EXECUTABLE, run.project, run.group, run.name, run.id, run.maxRepeatedTimesteps)
					  .cast<std::string>();
			RG_LOG((run.id.empty() ? "Starting" : "Continuing") << " W&B run " << _id);
		}

		const std::string& RunId() const override { return _id; }

		bool Send(const Report& report) override {
			if (_stoppedSending)
				return false;

			py::gil_scoped_acquire gil;
			py::dict metrics;

			for (const auto& [key, value] : report.data) {
				if (!IsLocalOnlyMetric(key) && (_debugMetrics || !IsDebugMetric(key)))
					metrics[key.c_str()] = value;
			}

			try {
				return _receiver.attr("add_metrics")(metrics).cast<bool>();
			} catch (const py::error_already_set& error) {
				// The SDK retries network failures itself, so an error here won't pass, such as its helper process being gone.
				_stoppedSending = true;
				RG_LOG("Warning: W&B stopped accepting metrics, so training continues without sending them: " << error.what());
				RG_LOG("\tRestarting training continues W&B run " << _id << ".");
				return false;
			}
		}

		~WandbMetricSink() override {
			py::gil_scoped_acquire gil;

			try {
				_receiver.attr("finish")();
			} catch (const py::error_already_set& error) {
				RG_LOG("Failed to finish the W&B run: " << error.what());
			}
			// Release the member's reference before leaving the GIL scope.
			_receiver = py::module_();
		}

	private:
		RocketForge::PythonSession _session;
		py::module_ _receiver;
		bool _debugMetrics;
		bool _stoppedSending = false;
		std::string _id;
	};
}

bool RocketForge::WandbMetricsAvailable() {
	return true;
}

std::unique_ptr<MetricSink> RocketForge::OpenWandbMetricSink(const MetricRun& run) {
	EnsurePythonRuntime();
	py::gil_scoped_acquire gil;

	try {
		return std::make_unique<WandbMetricSink>(run);
	} catch (const py::error_already_set& error) {
		RG_ERR_CLOSE("Failed to open W&B metrics: " << error.what());
	}
}
 