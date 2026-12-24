#pragma once

#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Metrics/Report.h>

namespace RocketForge {
	/** An algorithm schedules its own policy, value and auxiliary phases over one prepared rollout. */
	class Algorithm {
	public:
		virtual ~Algorithm() = default;

		/** Runs one iteration's updates on the collected experience; firstIteration is set while the model has trained no timesteps. */
		virtual void Learn(RocketForge::ExperienceBuffer& experience, RocketForge::Report& report, bool firstIteration) = 0;

		/**
		 * Adds the algorithm's own speed metrics for an iteration that collected stepsCollected steps in iterationSeconds.
		 * An algorithm whose update cycle spans several iterations may replace "Progress/Steps Per Second" with the cycle's rate.
		 */
		virtual void ReportSpeed(int stepsCollected, double iterationSeconds, RocketForge::Report& report) {}
	};
}
