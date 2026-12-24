#pragma once

#include <string>

namespace RocketForge {
	class PPOLearner;

	/**
	 * Names the policy whose controller calibrations a checkpoint carries: a JSON array with one entry per policy model,
	 * the shared head first when there is one, each headed by its model name.
	 * A calibration carries over to any segment or stage that continues the same policy,
	 * and only a different policy architecture starts a fresh one.
	 * The save converter's controller step relies on this layout to trim older identities.
	 */
	std::string PolicyCheckpointIdentity(const PPOLearner& ppo);
}
