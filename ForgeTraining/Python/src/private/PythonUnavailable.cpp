#include <ForgePython/PythonOutputLog.h>
#include <ForgePython/RenderSender.h>
#include <ForgePython/WandbMetricSink.h>
#include <stdexcept>

std::unique_ptr<RocketForge::MetricSink> RocketForge::OpenWandbMetricSink(const RocketForge::MetricRun&) {
	throw std::runtime_error("W&B metrics require a build with ROCKETFORGE_WITH_PYTHON=ON");
}

void RocketForge::SetPythonOutputLog(std::function<void(std::string_view)>) {
}

bool RocketForge::WandbMetricsAvailable() {
	return false;
}

std::unique_ptr<RocketForge::RenderSender> RocketForge::OpenRenderSender(std::atomic<float>&) {
	throw std::runtime_error("The viewer requires a build with ROCKETFORGE_WITH_PYTHON=ON");
}
