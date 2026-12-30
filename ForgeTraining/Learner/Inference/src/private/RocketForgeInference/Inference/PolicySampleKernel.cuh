#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>
#include <cstdint>

namespace RocketForge {
	/** The most actions one row can have for the fused sampler's usual variant; wider action spaces use LibTorch. */
	constexpr int POLICY_SAMPLE_MAX_ACTIONS = 256;

	/** The most actions the wide variant takes, which holds more actions per lane at the cost of registers. */
	constexpr int POLICY_SAMPLE_MAX_WIDE_ACTIONS = 2048;

	/** LibTorch's Philox state for one launch, which reads its seed and offset on the device when a CUDA graph replays it. */
	struct PolicySampleRng {
		uint64_t seed = 0;
		uint64_t offset = 0;
		const int64_t* seedOnDevice = nullptr;
		const int64_t* offsetOnDevice = nullptr;
		uint64_t offsetInGraph = 0;
		bool captured = false;
	};

	/** The rows of one launch; strides count elements. */
	struct PolicySampleBatch {
		const void* logits;
		cudaDataType logitType;
		int64_t logitStride;
		const uint8_t* masks;
		int64_t maskStride;
		int rows;
		int actions;
	};

	/** Queries whether the driver can load the sampling kernel on the active device. */
	cudaError_t PolicySampleKernelStatus();

	/**
	 * Builds each row's action distribution as PolicyProbsFromLogits does and picks one action per row,
	 * the most likely one when greedy, else a draw from rng.
	 * A draw never picks an action with 2^-24 or less of its row's probability, which float sums can't tell from zero.
	 * Writes the action to actions or compactActions, whichever is non-null,
	 * and its log probability to logProbs when non-null, as RocketForge::PolicyLogProbs measures it.
	 * When entropies is non-null, also writes each row's entropy in nats, as RocketForge::PolicyEntropy measures it.
	 * Rows wider than POLICY_SAMPLE_MAX_ACTIONS use the wide variant, up to POLICY_SAMPLE_MAX_WIDE_ACTIONS.
	 */
	void LaunchPolicySample(
		const PolicySampleBatch& batch,
		float temperature,
		float actionFloor,
		bool greedy,
		const PolicySampleRng& rng,
		int64_t* actions,
		int32_t* compactActions,
		float* logProbs,
		float* entropies,
		cudaStream_t stream
	);
}
