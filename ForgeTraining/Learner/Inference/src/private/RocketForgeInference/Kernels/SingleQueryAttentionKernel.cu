#include "SingleQueryAttentionKernel.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>

namespace {
	constexpr int WARP = 32;
	constexpr int WARPS_PER_BLOCK = 4;

	// Up to this many keys, each lane keeps every score in registers and reads each key and value once.
	constexpr int REGISTER_TOKENS = 8;

	// Long backward reads cache this many keys' weights in shared memory, 16 KiB per head.
	constexpr int CACHED_TOKENS = 2048;

	__device__ float WarpSum(float value) {
#pragma unroll
		for (int offset = WARP / 2; offset; offset /= 2)
			value += __shfl_xor_sync(0xffffffffu, value, offset);
		return value;
	}

	/**
	 * A projected value, with its layer's bias added when the projection left it out.
	 * The sum is rounded to T before use, as the separate bias add stored it, so the read matches LibTorch's projection exactly.
	 */
	template <typename T>
	__device__ float Projected(const T* source, int64_t index, const T* bias, int64_t channel) {
		const float value = float(source[index]);
		return bias ? float(T(value + float(bias[channel]))) : value;
	}

	/** One warp owns one query head: its row, its channels split into 32-lane stripes, and its offsets into the packed projection. */
	template <int Stripes, bool FullWarp>
	struct HeadView {
		int64_t row;
		int lane;
		int64_t queryIndex, firstKey, tokenStride, valueOffset;
		int width;

		// The lane's first channel within one token's keys, which is also its query channel.
		int64_t channel;

		__device__ HeadView(int64_t headIndex, int heads, int headWidth, int tokens) :
				row(headIndex / heads),
				lane(threadIdx.x % WARP),
				width(headWidth) {
			const int64_t head = headIndex % heads;
			valueOffset = int64_t(heads) * headWidth;
			tokenStride = 2 * valueOffset;
			queryIndex = headIndex * headWidth + lane;
			firstKey = row * tokens * tokenStride + head * headWidth + lane;
			channel = head * headWidth + lane;
		}

		__device__ bool Active(int stripe) const { return FullWarp || lane + stripe * WARP < width; }

		/** Dots `vector` with the head's channels at `index`, first adding a non-null `bias` that only key reads pass. */
		template <typename T>
		__device__ float Dot(const float (&vector)[Stripes], const T* source, int64_t index, const T* bias = nullptr) const {
			float dot = 0.f;
#pragma unroll
			for (int stripe = 0; stripe < Stripes; ++stripe)
				if (Active(stripe))
					dot += vector[stripe] * Projected(source, index + stripe * WARP, bias, channel + stripe * WARP);
			return WarpSum(dot);
		}

		/** Loads the head's channels at `index`, adding `bias` when it isn't null. */
		template <typename T>
		__device__ void Load(float (&vector)[Stripes], const T* source, int64_t index, const T* bias = nullptr) const {
#pragma unroll
			for (int stripe = 0; stripe < Stripes; ++stripe)
				vector[stripe] = Active(stripe) ? Projected(source, index + stripe * WARP, bias, channel + stripe * WARP) : 0.f;
		}

		template <typename T>
		__device__ void Store(const float (&vector)[Stripes], T* destination, int64_t index, float scale = 1.f) const {
#pragma unroll
			for (int stripe = 0; stripe < Stripes; ++stripe)
				if (Active(stripe))
					destination[index + stripe * WARP] = T(scale * vector[stripe]);
		}
	};

	// Short reads keep every key's score and weight gradient in registers.
	template <typename T, int MaxTokens, int Stripes, bool FullWarp, bool Backward>
	__global__ void ShortRead(
		const T* query,
		const T* keyValue,
		const T* queryBias,
		const T* keyValueBias,
		const bool* present,
		const T* outputGrad,
		T* result,
		T* keyValueGrad,
		int64_t batch,
		int heads,
		int width,
		int64_t maskStride,
		int tokens,
		float scale
	) {
		const int64_t headIndex = int64_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
		if (headIndex >= batch * heads)
			return;

		const HeadView<Stripes, FullWarp> view(headIndex, heads, width, tokens);
		float q[Stripes], grad[Stripes], accumulator[Stripes] = {};
		view.Load(q, query, view.queryIndex, queryBias);
		if constexpr (Backward)
			view.Load(grad, outputGrad, view.queryIndex);

		float weights[MaxTokens], weightGrad[MaxTokens], maximum = -CUDART_INF_F;
#pragma unroll
		for (int token = 0; token < MaxTokens; ++token) {
			const bool valid = token < tokens && present[view.row * maskStride + token];
			weights[token] = valid ? view.Dot(q, keyValue, view.firstKey + token * view.tokenStride, keyValueBias) * scale : -CUDART_INF_F;
			maximum = fmaxf(maximum, weights[token]);
		}

		float total = 0.f;
#pragma unroll
		for (int token = 0; token < MaxTokens; ++token) {
			weights[token] = maximum == -CUDART_INF_F ? 0.f : expf(weights[token] - maximum);
			total += weights[token];
		}

		const float inverse = total > 0.f ? 1.f / total : 0.f;
		float weightedGrad = 0.f;
#pragma unroll
		for (int token = 0; token < MaxTokens; ++token) {
			weights[token] *= inverse;
			if (token >= tokens)
				continue;

			const int64_t valueIndex = view.firstKey + token * view.tokenStride + view.valueOffset;

			if constexpr (Backward) {
				weightGrad[token] = view.Dot(grad, keyValue, valueIndex);
				weightedGrad += weights[token] * weightGrad[token];
			} else {
#pragma unroll
				for (int stripe = 0; stripe < Stripes; ++stripe) {
					if (view.Active(stripe)) {
						const int64_t index = valueIndex + stripe * WARP;
						const int64_t channel = view.valueOffset + view.channel + stripe * WARP;
						accumulator[stripe] += weights[token] * Projected(keyValue, index, keyValueBias, channel);
					}
				}
			}
		}

		if constexpr (Backward) {
#pragma unroll
			for (int token = 0; token < MaxTokens; ++token) {
				if (token >= tokens)
					continue;

				// Softmax couples the score gradient to every visible token in this head.
				const float scoreGrad = scale * weights[token] * (weightGrad[token] - weightedGrad);
				const int64_t keyIndex = view.firstKey + token * view.tokenStride;
#pragma unroll
				for (int stripe = 0; stripe < Stripes; ++stripe)
					if (view.Active(stripe))
						accumulator[stripe] += scoreGrad * float(keyValue[keyIndex + stripe * WARP]);
				view.Store(q, keyValueGrad, keyIndex, scoreGrad);
				view.Store(grad, keyValueGrad, keyIndex + view.valueOffset, weights[token]);
			}
		}

		view.Store(accumulator, result, view.queryIndex);
	}

	// Long reads stream the keys with an online softmax and keep no per-key state, so any number of keys fits.
	// Each head gets a whole block: its warps take interleaved keys, then merge their partial softmaxes,
	// which keeps the small rollout batches from leaving most of the GPU idle while one warp walks every key.
	template <typename T, int Stripes, bool FullWarp>
	__global__ void LongReadForward(
		const T* query,
		const T* keyValue,
		const T* queryBias,
		const T* keyValueBias,
		const bool* present,
		T* result,
		float* logSumExp,
		int64_t batch,
		int heads,
		int width,
		int64_t maskStride,
		int tokens,
		float scale
	) {
		const int64_t headIndex = blockIdx.x;
		const int warp = threadIdx.x / WARP;
		const HeadView<Stripes, FullWarp> view(headIndex, heads, width, tokens);
		float q[Stripes], accumulator[Stripes] = {};
		view.Load(q, query, view.queryIndex, queryBias);
		float maximum = -CUDART_INF_F, total = 0.f;

		for (int token = warp; token < tokens; token += WARPS_PER_BLOCK) {
			if (!present[view.row * maskStride + token])
				continue;

			const int64_t keyIndex = view.firstKey + token * view.tokenStride;
			const float score = view.Dot(q, keyValue, keyIndex, keyValueBias) * scale;

			if (score > maximum) {
				const float correction = expf(maximum - score);
				total *= correction;
#pragma unroll
				for (int stripe = 0; stripe < Stripes; ++stripe)
					accumulator[stripe] *= correction;
				maximum = score;
			}

			const float weight = expf(score - maximum);
			total += weight;
#pragma unroll
			for (int stripe = 0; stripe < Stripes; ++stripe) {
				if (view.Active(stripe)) {
					const int64_t index = keyIndex + view.valueOffset + stripe * WARP;
					const int64_t channel = view.valueOffset + view.channel + stripe * WARP;
					accumulator[stripe] += weight * Projected(keyValue, index, keyValueBias, channel);
				}
			}
		}

		__shared__ float warpMaximum[WARPS_PER_BLOCK], warpTotal[WARPS_PER_BLOCK];
		__shared__ float warpAccumulator[WARPS_PER_BLOCK][Stripes * WARP];
#pragma unroll
		for (int stripe = 0; stripe < Stripes; ++stripe)
			warpAccumulator[warp][stripe * WARP + view.lane] = accumulator[stripe];

		if (view.lane == 0) {
			warpMaximum[warp] = maximum;
			warpTotal[warp] = total;
		}

		__syncthreads();
		if (warp != 0)
			return;

		float merged = -CUDART_INF_F;
#pragma unroll
		for (int other = 0; other < WARPS_PER_BLOCK; ++other)
			merged = fmaxf(merged, warpMaximum[other]);
		float mergedTotal = 0.f, mergedAccumulator[Stripes] = {};
#pragma unroll
		for (int other = 0; other < WARPS_PER_BLOCK; ++other) {
			const float rescale = warpMaximum[other] == -CUDART_INF_F ? 0.f : expf(warpMaximum[other] - merged);
			mergedTotal += warpTotal[other] * rescale;
#pragma unroll
			for (int stripe = 0; stripe < Stripes; ++stripe)
				mergedAccumulator[stripe] += warpAccumulator[other][stripe * WARP + view.lane] * rescale;
		}

		view.Store(mergedAccumulator, result, view.queryIndex, mergedTotal > 0.f ? 1.f / mergedTotal : 0.f);
		if (logSumExp && view.lane == 0)
			logSumExp[headIndex] = mergedTotal > 0.f ? merged + logf(mergedTotal) : -CUDART_INF_F;
	}

	// Recomputes each weight from the saved normalizer while the head's warps take interleaved keys.
	// The first pass caches each weight and its gradient in shared memory, so the second reads only the keys.
	// Keys past the cache recompute both dot products instead, so any number of keys fits.
	template <typename T, int Stripes, bool FullWarp>
	__global__ void LongReadBackward(
		const T* query,
		const T* keyValue,
		const bool* present,
		const T* outputGrad,
		const float* logSumExp,
		T* queryGrad,
		T* keyValueGrad,
		int64_t batch,
		int heads,
		int width,
		int64_t maskStride,
		int tokens,
		int cachedTokens,
		float scale
	) {
		extern __shared__ float cache[];
		float* cachedWeights = cache;
		float* cachedWeightGrads = cache + cachedTokens;
		__shared__ float warpWeightedGrad[WARPS_PER_BLOCK];
		__shared__ float warpAccumulator[WARPS_PER_BLOCK][Stripes * WARP];

		const int64_t headIndex = blockIdx.x;
		const int warp = threadIdx.x / WARP;
		const HeadView<Stripes, FullWarp> view(headIndex, heads, width, tokens);
		float q[Stripes], grad[Stripes], accumulator[Stripes] = {};
		view.Load(q, query, view.queryIndex);
		view.Load(grad, outputGrad, view.queryIndex);
		const float normalizer = logSumExp[headIndex];

		float weightedGrad = 0.f;

		for (int token = warp; token < tokens; token += WARPS_PER_BLOCK) {
			const int64_t keyIndex = view.firstKey + token * view.tokenStride;
			float weight = 0.f, weightGrad = 0.f;

			if (present[view.row * maskStride + token]) {
				weight = expf(view.Dot(q, keyValue, keyIndex) * scale - normalizer);
				weightGrad = view.Dot(grad, keyValue, keyIndex + view.valueOffset);
				weightedGrad += weight * weightGrad;
			}

			if (token < cachedTokens && view.lane == 0) {
				cachedWeights[token] = weight;
				cachedWeightGrads[token] = weightGrad;
			}

			view.Store(grad, keyValueGrad, keyIndex + view.valueOffset, weight);
		}

		if (view.lane == 0)
			warpWeightedGrad[warp] = weightedGrad;
		__syncthreads();

		weightedGrad = 0.f;
#pragma unroll
		for (int other = 0; other < WARPS_PER_BLOCK; ++other)
			weightedGrad += warpWeightedGrad[other];

		for (int token = warp; token < tokens; token += WARPS_PER_BLOCK) {
			const int64_t keyIndex = view.firstKey + token * view.tokenStride;
			float scoreGrad = 0.f;

			if (present[view.row * maskStride + token]) {
				const bool cached = token < cachedTokens;
				const float weight = cached ? cachedWeights[token] : expf(view.Dot(q, keyValue, keyIndex) * scale - normalizer);
				const float weightGrad = cached ? cachedWeightGrads[token] : view.Dot(grad, keyValue, keyIndex + view.valueOffset);
				scoreGrad = scale * weight * (weightGrad - weightedGrad);
#pragma unroll
				for (int stripe = 0; stripe < Stripes; ++stripe)
					if (view.Active(stripe))
						accumulator[stripe] += scoreGrad * float(keyValue[keyIndex + stripe * WARP]);
			}

			view.Store(q, keyValueGrad, keyIndex, scoreGrad);
		}

#pragma unroll
		for (int stripe = 0; stripe < Stripes; ++stripe)
			warpAccumulator[warp][stripe * WARP + view.lane] = accumulator[stripe];
		__syncthreads();
		if (warp != 0)
			return;

		float merged[Stripes] = {};
#pragma unroll
		for (int other = 0; other < WARPS_PER_BLOCK; ++other)
#pragma unroll
			for (int stripe = 0; stripe < Stripes; ++stripe)
				merged[stripe] += warpAccumulator[other][stripe * WARP + view.lane];

		view.Store(merged, queryGrad, view.queryIndex);
	}

	struct Read {
		const void* query;
		const void* keyValue;
		const void* queryBias;
		const void* keyValueBias;
		const bool* present;
		const void* outputGrad;
		float* logSumExp;
		void* result;
		void* keyValueGrad;
		int64_t batch;
		int heads, width;
		int64_t maskStride;
		int tokens;
		float scale;
		cudaStream_t stream;

		int Blocks() const { return int((batch * heads + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK); }

		template <typename T, int Stripes, bool FullWarp>
		void Launch() const {
			const auto* q = static_cast<const T*>(query);
			const auto* kv = static_cast<const T*>(keyValue);
			const auto* g = static_cast<const T*>(outputGrad);
			auto* out = static_cast<T*>(result);
			auto* kvGrad = static_cast<T*>(keyValueGrad);
			constexpr int THREADS = WARP * WARPS_PER_BLOCK;

			if (tokens > REGISTER_TOKENS) {
				const int cachedTokens = tokens < CACHED_TOKENS ? tokens : CACHED_TOKENS;
				if (outputGrad)
					LongReadBackward<T, Stripes, FullWarp><<<int(batch * heads), THREADS, 2 * cachedTokens * sizeof(float), stream>>>(
						q,
						kv,
						present,
						g,
						logSumExp,
						out,
						kvGrad,
						batch,
						heads,
						width,
						maskStride,
						tokens,
						cachedTokens,
						scale
					);
				else
					LongReadForward<T, Stripes, FullWarp><<<int(batch * heads), THREADS, 0, stream>>>(
						q,
						kv,
						static_cast<const T*>(queryBias),
						static_cast<const T*>(keyValueBias),
						present,
						out,
						logSumExp,
						batch,
						heads,
						width,
						maskStride,
						tokens,
						scale
					);
				return;
			}

			// Exact register counts for the common two- and three-key reads avoid unrolling empty slots.
			if (tokens <= 2)
				LaunchShort<T, 2, Stripes, FullWarp>();
			else if (tokens == 3)
				LaunchShort<T, 3, Stripes, FullWarp>();
			else
				LaunchShort<T, REGISTER_TOKENS, Stripes, FullWarp>();
		}

		template <typename T, int MaxTokens, int Stripes, bool FullWarp>
		void LaunchShort() const {
			constexpr int THREADS = WARP * WARPS_PER_BLOCK;
			const auto* q = static_cast<const T*>(query);
			const auto* kv = static_cast<const T*>(keyValue);
			if (outputGrad)
				ShortRead<T, MaxTokens, Stripes, FullWarp, true><<<Blocks(), THREADS, 0, stream>>>(
					q,
					kv,
					nullptr,
					nullptr,
					present,
					static_cast<const T*>(outputGrad),
					static_cast<T*>(result),
					static_cast<T*>(keyValueGrad),
					batch,
					heads,
					width,
					maskStride,
					tokens,
					scale
				);
			else
				ShortRead<T, MaxTokens, Stripes, FullWarp, false><<<Blocks(), THREADS, 0, stream>>>(
					q,
					kv,
					static_cast<const T*>(queryBias),
					static_cast<const T*>(keyValueBias),
					present,
					nullptr,
					static_cast<T*>(result),
					nullptr,
					batch,
					heads,
					width,
					maskStride,
					tokens,
					scale
				);
		}

		template <typename T>
		void DispatchWidth() const {
			if (width <= WARP)
				width == WARP ? Launch<T, 1, true>() : Launch<T, 1, false>();
			else if (width <= 2 * WARP)
				width == 2 * WARP ? Launch<T, 2, true>() : Launch<T, 2, false>();
			else if (width <= 4 * WARP)
				width == 4 * WARP ? Launch<T, 4, true>() : Launch<T, 4, false>();
			else
				width == 8 * WARP ? Launch<T, 8, true>() : Launch<T, 8, false>();
		}
	};
}

cudaError_t RocketForge::SingleQueryAttentionKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, LongReadForward<float, 1, true>);
}

void RocketForge::LaunchSingleQueryAttention(
	const void* query,
	const void* keyValue,
	const void* queryBias,
	const void* keyValueBias,
	const bool* present,
	const void* outputGrad,
	float* logSumExp,
	void* result,
	void* keyValueGrad,
	int64_t batch,
	int heads,
	int headWidth,
	int64_t maskStride,
	int tokens,
	cudaDataType type,
	cudaStream_t stream
) {
	const Read read{
		query,
		keyValue,
		queryBias,
		keyValueBias,
		present,
		outputGrad,
		logSumExp,
		result,
		keyValueGrad,
		batch,
		heads,
		headWidth,
		maskStride,
		tokens,
		float(1. / std::sqrt(double(headWidth))),
		stream
	};
	if (type == CUDA_R_16F)
		read.DispatchWidth<__half>();
	else if (type == CUDA_R_16BF)
		read.DispatchWidth<__nv_bfloat16>();
	else
		read.DispatchWidth<float>();
}
