#pragma once

#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace RocketForge {

	/**
	 * One CUDA graph that infers every runtime's rows of a policy-match step:
	 * one upload, the networks side by side on a few streams, and one readback of the chosen actions.
	 * Launching each network by itself makes the CPU wait once per network,
	 * which takes most of a step when many networks play a few cars each.
	 */
	class PolicyMatchGraph {
	public:
		/** Runs each of runtimes, which it borrows, on device. Requires Supports. */
		PolicyMatchGraph(const torch::Device& device, const std::vector<PolicyMatchRuntime>& runtimes);

		/** Waits for the last run, then frees the graph and its memory. */
		~PolicyMatchGraph();

		PolicyMatchGraph(const PolicyMatchGraph&) = delete;
		PolicyMatchGraph& operator=(const PolicyMatchGraph&) = delete;

		/** Whether every runtime allows CUDA graphs and samples in the fused kernel, with the device's own random draws. */
		static bool Supports(const torch::Device& device, const std::vector<PolicyMatchRuntime>& runtimes);

		/**
		 * Makes room for rows[i] rows of runtime i, where 0 leaves the runtime out of this step.
		 * Records the graph again when a runtime's rows don't fit, or when a new recording would be much smaller.
		 * rowsMayGrow leaves headroom in a new recording, so games that start later don't outgrow it at once.
		 * Invalidates the row pointers. Throws when the graph can't be recorded, after which only destruction is valid.
		 */
		void Prepare(const std::vector<int64_t>& rows, bool rowsMayGrow);

		/** Row-major observations of a runtime Prepare made room for, written before each Run. */
		float* Obs(size_t runtimeIdx);

		/** Row-major action masks. Every action starts allowed, so a runtime without masks leaves these alone. */
		uint8_t* ActionMasks(size_t runtimeIdx);

		/** Infers every prepared row and waits for the actions. */
		void Run();

		/** One action per row, from the last Run. */
		const int32_t* Actions(size_t runtimeIdx) const;

	private:
		struct State;
		std::unique_ptr<State> _state;
	};
}
