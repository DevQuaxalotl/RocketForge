#pragma once

#include <RocketForgeInference/Inference/CudaCapture.h>

namespace RocketForge::PolicyMatchRunnerInternal {

	/** State shared by every inference batch in one policy-match runner invocation. */
	struct CudaOomRecoveryState {
		bool used = false;
		bool graphsDisabled = false;
	};

	/**
	 * Runs one inference attempt; after a CUDA out-of-memory error, runs cleanup and retries once in eager mode.
	 * Returns true when the retry ran.
	 * One recovery is allowed per state: a later OOM, or any other error, is rethrown, and graphs stay disabled after a recovery.
	 */
	template <typename Attempt, typename Cleanup>
	bool RunWithOneCudaOomRetry(
		bool isCudaDevice,
		bool requestCudaGraph,
		CudaOomRecoveryState& state,
		Attempt&& attempt,
		Cleanup&& cleanup
	) {
#ifdef RG_CUDA_SUPPORT
		try {
			attempt(requestCudaGraph && !state.graphsDisabled);
			return false;
		} catch (const std::exception& error) {
			if (!isCudaDevice || state.used || !IsCudaOutOfMemory(error))
				throw;

			state.used = true;
			state.graphsDisabled = true;
			cleanup();
			attempt(false);
			return true;
		}
#else
		attempt(requestCudaGraph && !state.graphsDisabled);
		return false;
#endif
	}
}
