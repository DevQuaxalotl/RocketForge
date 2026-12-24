#include "ReadLayerKernel.cuh"
#include <RocketForgeInference/Kernels/RowProducts.cuh>
#include <math_constants.h>

namespace {
	using RocketForge::ReadLayer;
	static_assert(CHUNK == RocketForge::READ_LAYER_CHANNEL_MULTIPLE);

	/**
	 * The weights of a pass, as stages of CHUNK inner channels by [width] columns:
	 * first the projection into the heads, then for each head its products into and out of memory space,
	 * then the projection out of the heads.
	 */
	struct Stages {
		int chunks, headChunks;

		__host__ __device__ int Count() const { return 4 * chunks; }
	};

	/** The weights that a pass multiplies by. The backward pass mirrors the forward pass with the keys and the values swapped. */
	template <typename P, bool BACKWARD>
	struct PassWeights {
		const P *query, *keyValue, *output;
		int width;

		__device__ float IntoHeads(int inner, int column) const {
			return float(BACKWARD ? output[inner * width + column] : query[column * width + inner]);
		}

		__device__ float IntoMemory(int headChannel, int memoryChannel) const {
			return float(keyValue[(BACKWARD ? width + headChannel : headChannel) * width + memoryChannel]);
		}

		__device__ float OutOfMemory(int memoryChannel, int headChannel) const {
			return float(keyValue[(BACKWARD ? headChannel : width + headChannel) * width + memoryChannel]);
		}

		__device__ float OutOfHeads(int inner, int column) const {
			return float(BACKWARD ? query[inner * width + column] : output[column * width + inner]);
		}
	};

	template <typename T, typename P, bool BACKWARD>
	__global__ void ArrangeWeights(PassWeights<P, BACKWARD> weights, Stages stages, T* target) {
		const int width = weights.width, chunks = stages.chunks, headChunks = stages.headChunks, size = stages.Count() * width * CHUNK;

		for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < size; index += gridDim.x * blockDim.x) {
			const int channel = index % CHUNK, column = index / CHUNK % width, stage = index / (CHUNK * width);
			float value;

			if (stage < chunks) {
				value = weights.IntoHeads(stage * CHUNK + channel, ChannelOfSlot(column));
			} else if (stage >= 3 * chunks) {
				value = weights.OutOfHeads((stage - 3 * chunks) * CHUNK + channel, ChannelOfSlot(column));
			} else {
				const int step = stage - chunks, head = step / (2 * headChunks), part = step % (2 * headChunks);
				const int headChannel = (head * headChunks + part % headChunks) * CHUNK;

				// Out of memory space, every CHUNK columns are the same head channels over the next memory channels.
				value = part < headChunks
					? weights.IntoMemory(headChannel + channel, ChannelOfSlot(column))
					: weights.OutOfMemory(column / CHUNK * CHUNK + channel, headChannel + ChannelOfSlot(column % CHUNK));
			}

			target[index] = T(value);
		}
	}

	constexpr int THREADS = ROW_WARPS * WARP;

	template <int CHUNKS_>
	struct ReadMemory {
		static constexpr int CHUNKS = CHUNKS_, WIDTH = CHUNKS * CHUNK, ROW_PACKS = CHUNKS * CHUNK_PACKS, SLICES = THREADS / ROW_PACKS;

		// The widest layers leave no room for a third buffer.
		static constexpr int BUFFERS = CHUNKS > 6 ? 2 : 3;

		// The left operand of the current product.
		uint4 rows[CHUNKS][BLOCK_ROWS][CHUNK_PACKS];
		uint4 weights[BUFFERS][WIDTH][CHUNK_PACKS];
		float sums[SLICES][WIDTH];
	};

	/**
	 * Sums each channel of the block's rows in shared memory into `target`.
	 * The rows must be written, and may be overwritten afterwards.
	 */
	template <typename T, int CHUNKS>
	__device__ void SumRows(ReadMemory<CHUNKS>& memory, float* target) {
		using Memory = ReadMemory<CHUNKS>;
		const int thread = threadIdx.x, pack = thread % Memory::ROW_PACKS, slice = thread / Memory::ROW_PACKS;

		if (slice < Memory::SLICES) {
			float sums[Pack<T>::SIZE] = {};

			for (int row = slice; row < BLOCK_ROWS; row += Memory::SLICES) {
				Pack<T> values;
				values.words = memory.rows[pack / CHUNK_PACKS][row][pack % CHUNK_PACKS];
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i)
					sums[i] += float(values.channels[i]);
			}
#pragma unroll
			for (int i = 0; i < Pack<T>::SIZE; ++i)
				memory.sums[slice][pack * Pack<T>::SIZE + i] = sums[i];
		}

		__syncthreads();

		for (int channel = thread; channel < Memory::WIDTH; channel += THREADS) {
			float total = 0.f;
#pragma unroll
			for (int other = 0; other < Memory::SLICES; ++other)
				total += memory.sums[other][channel];
			target[channel] = total;
		}

		__syncthreads();
	}

	/**
	 * A copy that the compiler can't see through.
	 * Otherwise it converts every token to FP32 once, before the loop over the heads, and runs out of registers for the results.
	 */
	template <typename T>
	__device__ Pack<T> Opaque(Pack<T> pack) {
#if defined(__CUDA_ARCH__)
		asm volatile("" : "+r"(pack.words.x), "+r"(pack.words.y), "+r"(pack.words.z), "+r"(pack.words.w));
#endif
		return pack;
	}

	/**
	 * Each warp computes sixteen rows from start to end.
	 * The forward pass projects the normalized target into queries, scores the tokens with them,
	 * pools the tokens into values, and projects those.
	 * The backward pass does the same from the result's gradient through the values' and the queries' gradients.
	 */
	template <typename T, int CHUNKS, int TOKENS, bool BACKWARD>
	__global__ __launch_bounds__(ROW_WARPS* WARP, 1) void Read(ReadLayer layer, T* result) {
		using Memory = ReadMemory<CHUNKS>;
		using Rows = Share<T, CHUNKS>;

		enum Partial { QUERY_BIAS, VALUE_BIAS, OUTPUT_BIAS, SCALE, SHIFT };

		Memory& memory = SharedAs<Memory>();
		const Fragment fragment;
		const int warpRow = threadIdx.x / WARP * Fragment::ROWS, headWidth = layer.width / layer.heads, headChunks = headWidth / CHUNK;
		const int64_t firstRow = int64_t(blockIdx.x) * BLOCK_ROWS + warpRow, rows = layer.rows;
		float* partials = layer.partials + int64_t(blockIdx.x) * RocketForge::READ_LAYER_PARTIALS * Memory::WIDTH;

		WeightStream<Memory, Memory::WIDTH, THREADS> stream(memory, layer.weights, 4 * CHUNKS);
		Rows operand;

		if constexpr (BACKWARD) {
			operand.Load(layer.outputGrad, Memory::WIDTH, firstRow, rows, fragment);
		} else {
			operand.Load(layer.target, layer.targetStride, firstRow, rows, fragment);
			const Statistics statistics(operand, layer.epsilon);
#pragma unroll
			for (int chunk = 0; chunk < CHUNKS; ++chunk)
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i) {
					const int channel = Rows::Channel(chunk, fragment) + i;
					const float scale = layer.scale ? layer.scale[channel] : 1.f, shift = layer.scale ? layer.shift[channel] : 0.f;
#pragma unroll
					for (int half = 0; half < 2; ++half) {
						T& value = operand.packs[half][chunk].channels[i];
						value = T(statistics.Normalize(float(value), half) * scale + shift);
					}
				}

			if (layer.normalized)
				operand.Store(layer.normalized, firstRow, rows, fragment);
		}

		operand.ToShared(memory.rows, warpRow, fragment);

		bool visible[2][TOKENS], readable[2] = {false, false};
#pragma unroll
		for (int half = 0; half < 2; ++half) {
			const int64_t row = firstRow + fragment.row + 8 * half;
#pragma unroll
			for (int token = 0; token < TOKENS; ++token) {
				visible[half][token] = row < rows && layer.present[row * layer.maskStride + token];
				readable[half] |= visible[half][token];
			}
		}

		// Into the heads: queries going forward, and the gradients of the values going backward.
		{
			float products[CHUNKS * CHUNK_FRAGMENTS][4] = {};
#pragma unroll 1
			for (int chunk = 0; chunk < CHUNKS; ++chunk) {
				const auto weights = stream.Next();
				if (BACKWARD && chunk == 0)
					SumRows<T>(memory, partials + OUTPUT_BIAS * Memory::WIDTH);
				Project<T>(products, LoadLeft(memory.rows[chunk] + warpRow, fragment), weights, fragment);
			}
#pragma unroll
			for (int chunk = 0; chunk < CHUNKS; ++chunk)
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i) {
					const float bias = BACKWARD ? 0.f : layer.queryBias[Rows::Channel(chunk, fragment) + i];
#pragma unroll
					for (int half = 0; half < 2; ++half) {
						// Nothing that a row with no readable token computes depends on its values.
						const float value = ProductOutput<T>(products + chunk * CHUNK_FRAGMENTS, half, i) + bias;
						operand.packs[half][chunk].channels[i] = T(BACKWARD && !readable[half] ? 0.f : value);
					}
				}
		}

		void* heads = BACKWARD ? layer.valueGrad : layer.query;
		if (heads)
			operand.Store(heads, firstRow, rows, fragment);
		operand.ToShared(memory.rows, warpRow, fragment);

		if constexpr (BACKWARD) {
			__syncthreads();
			SumRows<T>(memory, partials + VALUE_BIAS * Memory::WIDTH);
		}

		// Tokens that a row can't read may hold anything, so they become zeros.
		Pack<T> tokens[2][TOKENS][CHUNKS];
#pragma unroll
		for (int half = 0; half < 2; ++half) {
			const int64_t row = firstRow + fragment.row + 8 * half;
#pragma unroll
			for (int token = 0; token < TOKENS; ++token) {
				const T* source = static_cast<const T*>(layer.memory) + (row * TOKENS + token) * Memory::WIDTH;
#pragma unroll
				for (int chunk = 0; chunk < CHUNKS; ++chunk)
					tokens[half][token][chunk] = visible[half][token] ? Pack<T>(source + Rows::Channel(chunk, fragment)) : Pack<T>::Zero();
			}
		}

		const float scoreScale = 1.f / sqrtf(float(headWidth));

		for (int head = 0; head < layer.heads; ++head) {
			float attention[2][TOKENS], coefficients[2][TOKENS], dots[2][TOKENS] = {};
			const int64_t scores = (head * rows + firstRow + fragment.row) * TOKENS;

			if constexpr (BACKWARD) {
#pragma unroll
				for (int half = 0; half < 2; ++half)
#pragma unroll
					for (int token = 0; token < TOKENS; ++token)
						attention[half][token] = visible[half][token] ? layer.attention[scores + 8 * half * TOKENS + token] : 0.f;
			}

			for (int part = 0; part < headChunks; ++part) {
				const auto weights = stream.Next();
				const LeftPacks left = LoadLeft(memory.rows[head * headChunks + part] + warpRow, fragment);
#pragma unroll
				for (int chunk = 0; chunk < CHUNKS; ++chunk) {
					float products[CHUNK_FRAGMENTS][4] = {};
					Project<T>(products, left, weights + chunk * CHUNK, fragment);
#pragma unroll
					for (int half = 0; half < 2; ++half)
#pragma unroll
						for (int token = 0; token < TOKENS; ++token) {
							const Pack<T> values = Opaque(tokens[half][token][chunk]);
#pragma unroll
							for (int i = 0; i < Pack<T>::SIZE; ++i)
								dots[half][token] += ProductOutput<T>(products, half, i) * float(values.channels[i]);
						}
				}
			}

#pragma unroll
			for (int half = 0; half < 2; ++half) {
				float maximum = -CUDART_INF_F, total = 0.f;
#pragma unroll
				for (int token = 0; token < TOKENS; ++token) {
					dots[half][token] = RowSum(dots[half][token]);

					// The backward pass scores tokens with the gradient their values would have received, and takes off its mean.
					if constexpr (BACKWARD) {
						total += attention[half][token] * dots[half][token];
					} else {
						dots[half][token] = visible[half][token] ? dots[half][token] * scoreScale : -CUDART_INF_F;
						maximum = fmaxf(maximum, dots[half][token]);
					}
				}

				if constexpr (!BACKWARD) {
#pragma unroll
					for (int token = 0; token < TOKENS; ++token) {
						dots[half][token] = visible[half][token] ? expf(dots[half][token] - maximum) : 0.f;
						total += dots[half][token];
					}
				}
#pragma unroll
				for (int token = 0; token < TOKENS; ++token) {
					if constexpr (BACKWARD)
						coefficients[half][token] = scoreScale * attention[half][token] * (dots[half][token] - total);
					else
						coefficients[half][token] = readable[half] ? dots[half][token] / total : 0.f;
				}

				float* saved = BACKWARD ? layer.scoreGrad : layer.attention;
				if (saved && fragment.word == 0 && firstRow + fragment.row + 8 * half < rows)
#pragma unroll
					for (int token = 0; token < TOKENS; ++token)
						saved[scores + 8 * half * TOKENS + token] = coefficients[half][token];
			}

			for (int part = 0; part < headChunks; ++part) {
				const auto weights = stream.Next();
				const int headChunk = head * headChunks + part;
				float products[CHUNK_FRAGMENTS][4] = {};
#pragma unroll
				for (int chunk = 0; chunk < CHUNKS; ++chunk) {
					Pack<T> pools[2];
#pragma unroll
					for (int half = 0; half < 2; ++half) {
						float pool[Pack<T>::SIZE] = {};
#pragma unroll
						for (int token = 0; token < TOKENS; ++token) {
							const Pack<T> values = Opaque(tokens[half][token][chunk]);
#pragma unroll
							for (int i = 0; i < Pack<T>::SIZE; ++i)
								pool[i] += coefficients[half][token] * float(values.channels[i]);
						}
#pragma unroll
						for (int i = 0; i < Pack<T>::SIZE; ++i)
							pools[half].channels[i] = T(pool[i]);
					}

					Project<T>(products, {pools[0].words, pools[1].words}, weights + chunk * CHUNK, fragment);
				}

#pragma unroll
				for (int half = 0; half < 2; ++half) {
					Pack<T> values;
#pragma unroll
					for (int i = 0; i < Pack<T>::SIZE; ++i) {
						const float bias = BACKWARD ? 0.f : layer.valueBias[Rows::Channel(headChunk, fragment) + i];
						values.channels[i] = T(readable[half] ? ProductOutput<T>(products, half, i) + bias : 0.f);
					}

					const int64_t row = firstRow + fragment.row + 8 * half;
					memory.rows[headChunk][warpRow + fragment.row + 8 * half][fragment.word] = values.words;
					T* target = static_cast<T*>(BACKWARD ? layer.queryGrad : layer.value);
					if (target && row < rows)
						values.Store(target + row * Memory::WIDTH + Rows::Channel(headChunk, fragment));
				}
			}
		}

		// Out of the heads: the attention's output going forward, and the gradient of the normalized target going backward.
		float products[CHUNKS * CHUNK_FRAGMENTS][4] = {};
#pragma unroll 1
		for (int chunk = 0; chunk < CHUNKS; ++chunk) {
			const auto weights = stream.Next();
			if (BACKWARD && chunk == 0)
				SumRows<T>(memory, partials + QUERY_BIAS * Memory::WIDTH);
			Project<T>(products, LoadLeft(memory.rows[chunk] + warpRow, fragment), weights, fragment);
		}

		operand.Load(layer.target, layer.targetStride, firstRow, rows, fragment);

		if constexpr (!BACKWARD) {
#pragma unroll
			for (int chunk = 0; chunk < CHUNKS; ++chunk)
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i) {
					const float bias = layer.outputBias[Rows::Channel(chunk, fragment) + i];
#pragma unroll
					for (int half = 0; half < 2; ++half) {
						T& value = operand.packs[half][chunk].channels[i];
						value = T(float(value) + (ProductOutput<T>(products + chunk * CHUNK_FRAGMENTS, half, i) + bias));
					}
				}

			operand.Store(result, firstRow, rows, fragment);
		} else {
			const Statistics statistics(operand, layer.epsilon);
			Rows grads, residual;
			residual.Load(layer.outputGrad, Memory::WIDTH, firstRow, rows, fragment);

			float gradSums[2] = {}, projections[2] = {};
#pragma unroll
			for (int chunk = 0; chunk < CHUNKS; ++chunk)
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i) {
					const float scale = layer.scale ? layer.scale[Rows::Channel(chunk, fragment) + i] : 1.f;
#pragma unroll
					for (int half = 0; half < 2; ++half) {
						const float upstream = ProductOutput<T>(products + chunk * CHUNK_FRAGMENTS, half, i), grad = upstream * scale;
						gradSums[half] += grad;
						projections[half] += grad * statistics.Normalize(float(operand.packs[half][chunk].channels[i]), half);
						grads.packs[half][chunk].channels[i] = T(upstream);
					}
				}

#pragma unroll
			for (int half = 0; half < 2; ++half) {
				gradSums[half] = RowSum(gradSums[half]) / Memory::WIDTH;
				projections[half] = RowSum(projections[half]) / Memory::WIDTH;
			}

#pragma unroll
			for (int chunk = 0; chunk < CHUNKS; ++chunk)
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i) {
					const float scale = layer.scale ? layer.scale[Rows::Channel(chunk, fragment) + i] : 1.f;
#pragma unroll
					for (int half = 0; half < 2; ++half) {
						const float upstream = ProductOutput<T>(products + chunk * CHUNK_FRAGMENTS, half, i);
						const float normalized = statistics.Normalize(float(operand.packs[half][chunk].channels[i]), half);
						const float grad = (upstream * scale - gradSums[half] - normalized * projections[half]) * statistics.inverse[half];
						T& total = residual.packs[half][chunk].channels[i];
						total = T(float(total) + grad);
						operand.packs[half][chunk].channels[i] = T(upstream * normalized);
					}
				}

			residual.Store(result, firstRow, rows, fragment);

			if (layer.scale) {
				__syncthreads();
				grads.ToShared(memory.rows, warpRow, fragment);
				__syncthreads();
				SumRows<T>(memory, partials + SHIFT * Memory::WIDTH);
				operand.ToShared(memory.rows, warpRow, fragment);
				__syncthreads();
				SumRows<T>(memory, partials + SCALE * Memory::WIDTH);
			}
		}
	}

	/** Calls `run` with the element type and the number of chunks as compile-time values. */
	template <typename Run>
	void Dispatch(cudaDataType type, int width, Run run) {
		ForChunks(width, [&](auto chunks) {
			if (type == CUDA_R_16F)
				run(__half(), chunks);
			else
				run(__nv_bfloat16(), chunks);
		});
	}

	template <typename T, int CHUNKS, int TOKENS, bool BACKWARD>
	void Launch(const ReadLayer& layer, void* result, cudaStream_t stream) {
		using Memory = ReadMemory<CHUNKS>;
		AllowShared<Memory>(Read<T, CHUNKS, TOKENS, BACKWARD>);
		Read<T, CHUNKS, TOKENS, BACKWARD>
			<<<int((layer.rows + BLOCK_ROWS - 1) / BLOCK_ROWS), THREADS, sizeof(Memory), stream>>>(layer, static_cast<T*>(result));
	}

	template <typename T, int CHUNKS, int TOKENS>
	void LaunchPass(const ReadLayer& layer, void* result, cudaStream_t stream) {
		// Larger combinations are never launched, and compiling them would only take time.
		if constexpr (TOKENS * CHUNKS <= RocketForge::READ_LAYER_MAX_TOKEN_CHUNKS) {
			if (layer.outputGrad)
				Launch<T, CHUNKS, TOKENS, true>(layer, result, stream);
			else
				Launch<T, CHUNKS, TOKENS, false>(layer, result, stream);
		}
	}

	template <typename T, int CHUNKS>
	void LaunchForTokens(const ReadLayer& layer, void* result, cudaStream_t stream) {
		static_assert(RocketForge::READ_LAYER_MAX_TOKENS == 4);
		if (layer.tokens == 1)
			LaunchPass<T, CHUNKS, 1>(layer, result, stream);
		else if (layer.tokens == 2)
			LaunchPass<T, CHUNKS, 2>(layer, result, stream);
		else if (layer.tokens == 3)
			LaunchPass<T, CHUNKS, 3>(layer, result, stream);
		else
			LaunchPass<T, CHUNKS, 4>(layer, result, stream);
	}
}

cudaError_t RocketForge::ReadLayerKernelStatus() {
	constexpr int CHUNKS = 5, TOKENS = 3;
	constexpr bool BACKWARD = true;
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Read<__half, CHUNKS, TOKENS, BACKWARD>);
}

size_t RocketForge::ReadLayerWeightChannels(int width) {
	return size_t(4) * (width / CHUNK) * width * CHUNK;
}

void RocketForge::LaunchReadLayerWeights(
	const void* query,
	const void* keyValue,
	const void* output,
	bool fullPrecision,
	bool backward,
	int width,
	int heads,
	void* result,
	cudaDataType type,
	cudaStream_t stream
) {
	constexpr int ARRANGE_THREADS = 256;
	const Stages stages{width / CHUNK, width / heads / CHUNK};
	const int blocks = int((ReadLayerWeightChannels(width) + ARRANGE_THREADS - 1) / ARRANGE_THREADS);

	auto launch = [&](auto parameter, auto element) {
		using P = decltype(parameter);
		using T = decltype(element);
		const P *queries = static_cast<const P*>(query), *keyValues = static_cast<const P*>(keyValue),
				*outputs = static_cast<const P*>(output);
		T* target = static_cast<T*>(result);
		if (backward)
			ArrangeWeights<T, P, true><<<blocks, ARRANGE_THREADS, 0, stream>>>({queries, keyValues, outputs, width}, stages, target);
		else
			ArrangeWeights<T, P, false><<<blocks, ARRANGE_THREADS, 0, stream>>>({queries, keyValues, outputs, width}, stages, target);
	};

	auto launchFor = [&](auto element) {
		if (fullPrecision)
			launch(0.f, element);
		else
			launch(element, element);
	};

	if (type == CUDA_R_16F)
		launchFor(__half());
	else
		launchFor(__nv_bfloat16());
}

int RocketForge::ReadLayerGroups(int64_t rows) {
	return int((rows + BLOCK_ROWS - 1) / BLOCK_ROWS);
}

void RocketForge::LaunchReadLayer(const ReadLayer& layer, void* result, cudaDataType type, cudaStream_t stream) {
	Dispatch(type, layer.width, [&](auto element, auto chunks) {
		LaunchForTokens<decltype(element), decltype(chunks)::value>(layer, result, stream);
	});
}
