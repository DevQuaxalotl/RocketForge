#pragma once

#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RocketForgeLearner/Training/PolicyUpdateState.h>

namespace RocketForge {
	/** What a transfer keeps between its updates, so that they replay the same recordings. */
	struct TransferUpdateState {
		TransferUpdateState(int seed, torch::Device device) : experience(seed, device) {}

		PolicyUpdateState update;

		/** Holds rows only during an update. Its chunk layout lasts, because a new layout needs new recordings. */
		ExperienceBuffer experience;
	};
}
