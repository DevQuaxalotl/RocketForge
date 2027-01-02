#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace RocketForge {
	struct Report;

	struct MetricRun {
		std::string project, group, name;

		/** Empty for a new run, otherwise the ID restored from the checkpoint. */
		std::string id;

		/** Whether the run receives the "Debug/" metrics. */
		bool debugMetrics = false;

		/**
		 * A resumed run isn't sent timesteps it already has, unless training starts more than this many before its last one.
		 * That covers the steps that training repeats after a crash, but not going back to an older checkpoint on purpose.
		 */
		uint64_t maxRepeatedTimesteps = 0;
	};

	class MetricSink {
	public:
		virtual ~MetricSink() = default;

		/** Whether the metric is only printed locally and left out of remote reports. */
		static bool IsLocalOnlyMetric(const std::string& key) { return key == "Skill/Next Run Timestep" || key == "Progress/Game Hours"; }

		/** A subsystem's internals, which a remote run receives only when it asked for debug metrics. */
		static bool IsDebugMetric(const std::string& key) { return key.starts_with("Debug/"); }

		/** Identifies the remote run; saved in the checkpoint metadata. */
		virtual const std::string& RunId() const = 0;

		/**
		 * Returns true when the remote run requests a cooperative stop.
		 * An error ends training, so a sink that can lose its connection logs that and returns false instead.
		 */
		virtual bool Send(const Report& report) = 0;
	};
}
