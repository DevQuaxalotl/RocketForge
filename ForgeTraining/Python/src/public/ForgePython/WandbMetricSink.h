#pragma once

#include <RocketForgeLearner/Metrics/MetricSink.h>

namespace RocketForge {
	/**
	 * Starts a W&B run, or continues run.id when it's set; the sink's Send throws if W&B rejects the metrics.
	 * Throws if a W&B run is already open in this process, if Python fails to start the run,
	 * or if the build has no Python support.
	 */
	std::unique_ptr<RocketForge::MetricSink> OpenWandbMetricSink(const RocketForge::MetricRun& run);

	/** False in a build configured with ROCKETFORGE_WITH_PYTHON=OFF, where OpenWandbMetricSink always throws. */
	bool WandbMetricsAvailable();
}
