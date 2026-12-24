#pragma once

#include <RLGymCPP/Framework.h>

#include <cstdint>
#include <exception>

namespace RocketForge {
	/**
	 * Runs one iteration of a training loop and returns what it returns.
	 * iteration takes a const char*& and sets it to what it is about to do.
	 * An error is logged with that phase before it leaves the loop's scope:
	 * after a GPU error, freeing the loop's buffers can end the program before an outer handler prints anything.
	 */
	template <typename Iteration>
	bool RunLoggedIteration(uint64_t totalTimesteps, Iteration&& iteration) {
		const char* phase = "starting the iteration";

		try {
			return iteration(phase);
		} catch (const std::exception& error) {
			RG_LOG("Training failed while " << phase << ", after " << totalTimesteps << " timesteps: " << error.what());
			throw;
		}
	}
}
