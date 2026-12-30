#include "PolicySampleKernel.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

using RocketForge::PolicySampleBatch;
using RocketForge::PolicySampleRng;

namespace {
	constexpr int WARP = 32, WARPS_PER_BLOCK = 4;
	constexpr int ACTIONS_PER_LANE = RocketForge::POLICY_SAMPLE_MAX_ACTIONS / WARP;
	constexpr int WIDE_ACTIONS_PER_LANE = RocketForge::POLICY_SAMPLE_MAX_WIDE_ACTIONS / WARP;
	constexpr unsigned ALL_LANES = 0xffffffffu;

	// The constants of PolicyProbsFromLogits, which training uses to score the same actions.
	constexpr float ACTION_ZERO_PROB = 1e-11f, ACTION_DISABLED_LOGIT = -1e10f, LOGIT_LIMIT = 50.f;

	// RocketForge::ENTROPY_PROBABILITY_EPSILON, which keeps the log finite for zero-probability actions.
	constexpr float ENTROPY_PROBABILITY_EPSILON = 1e-11f;

	// Shares of a row's mass up to this size are within the rounding of its running sum.
	constexpr float UNDRAWABLE_SHARE = 0x1p-24f;

	// RocketForge::PolicyLogProbs for one action.
	__device__ float LogProb(float prob) {
		return logf(prob + ENTROPY_PROBABILITY_EPSILON);
	}

	__device__ float WarpSum(float value) {
		for (int offset = WARP / 2; offset > 0; offset /= 2)
			value += __shfl_xor_sync(ALL_LANES, value, offset);
		return value;
	}

	__device__ float WarpMax(float value) {
		for (int offset = WARP / 2; offset > 0; offset /= 2)
			value = fmaxf(value, __shfl_xor_sync(ALL_LANES, value, offset));
		return value;
	}

	// One warp per row; each lane holds a contiguous run of actions, so a scan of the lanes' sums orders the whole row.
	// A lane holds at most PerLane actions in registers.
	template <typename T, int PerLane>
	__global__ void SamplePolicy(
		PolicySampleBatch batch,
		float temperature,
		float actionFloor,
		bool greedy,
		PolicySampleRng rng,
		int64_t* actions,
		int32_t* compactActions,
		float* logProbs,
		float* entropies
	) {
		const int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP;
		if (row >= batch.rows)
			return;

		const int lane = threadIdx.x % WARP;
		const int perLane = (batch.actions + WARP - 1) / WARP;
		const int first = lane * perLane;
		const T* logits = static_cast<const T*>(batch.logits) + row * batch.logitStride;
		const uint8_t* mask = batch.masks + row * batch.maskStride;

		float probs[PerLane];
		bool valid[PerLane], present[PerLane];
		float rowMax = -INFINITY;

#pragma unroll
		for (int k = 0; k < PerLane; ++k) {
			const int action = first + k;
			present[k] = k < perLane && action < batch.actions;
			valid[k] = present[k] && mask[action] != 0;
			probs[k] = -INFINITY;

			if (present[k]) {
				float logit = float(logits[action]) / temperature;
				logit = isnan(logit) ? 0.f : isinf(logit) ? copysignf(LOGIT_LIMIT, logit) : logit;
				probs[k] = valid[k] ? logit : logit + ACTION_DISABLED_LOGIT;
				rowMax = fmaxf(rowMax, probs[k]);
			}
		}

		rowMax = WarpMax(rowMax);

		float expSum = 0;
#pragma unroll
		for (int k = 0; k < PerLane; ++k) {
			probs[k] = present[k] ? expf(probs[k] - rowMax) : 0.f;
			expSum += probs[k];
		}

		expSum = WarpSum(expSum);

		float validMass = 0, validCount = 0;
#pragma unroll
		for (int k = 0; k < PerLane; ++k) {
			probs[k] = valid[k] ? probs[k] / expSum : 0.f;
			validMass += probs[k];
			validCount += valid[k];
		}

		const float denominator = WarpSum(validMass) + ACTION_ZERO_PROB;
		const float learnedMass = 1.f - actionFloor * WarpSum(validCount);

		float laneMass = 0, laneBest = -1;
		int laneBestAction = -1;
#pragma unroll
		for (int k = 0; k < PerLane; ++k) {
			probs[k] = probs[k] / denominator;
			if (actionFloor > 0)
				probs[k] = probs[k] * learnedMass + (valid[k] ? actionFloor : 0.f);

			laneMass += probs[k];
			if (present[k] && probs[k] > laneBest) {
				laneBest = probs[k];
				laneBestAction = first + k;
			}
		}

		// Every lane takes part in the sum, so this comes before the lanes that don't own the action leave.
		if (entropies) {
			float laneEntropy = 0;
#pragma unroll
			for (int k = 0; k < PerLane; ++k)
				laneEntropy -= probs[k] * LogProb(probs[k]);

			const float rowEntropy = WarpSum(laneEntropy);
			if (lane == 0)
				entropies[row] = rowEntropy;
		}

		int owner;
		int chosen = -1;

		if (greedy) {
			// The lowest action wins a tie, as in LibTorch's argmax.
			float best = laneBest;
			int bestAction = laneBestAction;
			for (int offset = WARP / 2; offset > 0; offset /= 2) {
				const float otherBest = __shfl_xor_sync(ALL_LANES, best, offset);
				const int otherAction = __shfl_xor_sync(ALL_LANES, bestAction, offset);
				if (otherBest > best || (otherBest == best && otherAction >= 0 && (bestAction < 0 || otherAction < bestAction))) {
					best = otherBest;
					bestAction = otherAction;
				}
			}

			owner = bestAction < 0 ? 0 : (bestAction / perLane);
			chosen = bestAction < 0 ? 0 : bestAction;
		} else {
			float inclusive = laneMass;
			for (int offset = 1; offset < WARP; offset *= 2) {
				const float before = __shfl_up_sync(ALL_LANES, inclusive, offset);
				if (lane >= offset)
					inclusive += before;
			}

			// Every lane takes part in a full-mask shuffle, so lane 0 discards its value instead of skipping the call.
			const float previous = __shfl_up_sync(ALL_LANES, inclusive, 1);
			const float exclusive = lane == 0 ? 0.f : previous;
			const float total = __shfl_sync(ALL_LANES, inclusive, WARP - 1);

			float uniform = 0;
			if (lane == 0) {
				const uint64_t seed = rng.captured ? static_cast<uint64_t>(*rng.seedOnDevice) : rng.seed;
				const uint64_t offset = rng.captured ? static_cast<uint64_t>(*rng.offsetOnDevice) + rng.offsetInGraph : rng.offset;
				curandStatePhilox4_32_10_t state;
				curand_init(seed, row, offset, &state);
				uniform = curand_uniform(&state);
			}

			// curand_uniform excludes zero, so a draw never lands on a leading zero-probability action.
			const float target = __shfl_sync(ALL_LANES, uniform, 0) * total;

			// The scan and the loop below add the same values in different orders, so their sums round differently.
			// Without this cutoff, a draw between the two sums would pick an action however small its probability is.
			const float cutoff = total * UNDRAWABLE_SHARE;
			const unsigned hits = __ballot_sync(ALL_LANES, laneBest > cutoff && inclusive >= target);
			const unsigned drawable = __ballot_sync(ALL_LANES, laneBest > cutoff);
			owner = hits ? __ffs(hits) - 1 : drawable ? 31 - __clz(drawable) : 0;

			if (lane == owner) {
				float running = exclusive;
				int lastDrawable = -1;
#pragma unroll
				for (int k = 0; k < PerLane; ++k) {
					if (!present[k] || probs[k] <= cutoff)
						continue;
					running += probs[k];
					lastDrawable = first + k;
					if (chosen < 0 && running >= target)
						chosen = first + k;
				}

				// Summing one action at a time can round below the lane's scanned total.
				if (chosen < 0)
					chosen = lastDrawable < 0 ? 0 : lastDrawable;
			}
		}

		if (lane != owner)
			return;

		float chosenProb = 0;
#pragma unroll
		for (int k = 0; k < PerLane; ++k)
			if (first + k == chosen)
				chosenProb = probs[k];

		if (actions)
			actions[row] = chosen;
		if (compactActions)
			compactActions[row] = chosen;
		if (logProbs)
			logProbs[row] = LogProb(chosenProb);
	}

	template <typename T>
	void Launch(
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
	) {
		const int blocks = (batch.rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
		const int threads = WARP * WARPS_PER_BLOCK;

		if (batch.actions <= RocketForge::POLICY_SAMPLE_MAX_ACTIONS)
			SamplePolicy<T, ACTIONS_PER_LANE><<<blocks, threads, 0, stream>>>(
				batch,
				temperature,
				actionFloor,
				greedy,
				rng,
				actions,
				compactActions,
				logProbs,
				entropies
			);
		else
			SamplePolicy<T, WIDE_ACTIONS_PER_LANE><<<blocks, threads, 0, stream>>>(
				batch,
				temperature,
				actionFloor,
				greedy,
				rng,
				actions,
				compactActions,
				logProbs,
				entropies
			);
	}
}

cudaError_t RocketForge::PolicySampleKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, SamplePolicy<float, WIDE_ACTIONS_PER_LANE>);
}

void RocketForge::LaunchPolicySample(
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
) {
	if (batch.logitType == CUDA_R_16F)
		Launch<__half>(batch, temperature, actionFloor, greedy, rng, actions, compactActions, logProbs, entropies, stream);
	else if (batch.logitType == CUDA_R_16BF)
		Launch<__nv_bfloat16>(batch, temperature, actionFloor, greedy, rng, actions, compactActions, logProbs, entropies, stream);
	else
		Launch<float>(batch, temperature, actionFloor, greedy, rng, actions, compactActions, logProbs, entropies, stream);
}
