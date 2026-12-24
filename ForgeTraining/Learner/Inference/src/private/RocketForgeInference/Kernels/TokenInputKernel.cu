#include "TokenInputKernel.cuh"
#include <RocketForgeInference/Kernels/RowProducts.cuh>

namespace {
	using RocketForge::TokenInput;
	using RocketForge::TokenInputGroup;
	static_assert(CHUNK == RocketForge::TOKEN_INPUT_WIDTH_MULTIPLE);

	constexpr int MAX_FEATURES = RocketForge::TOKEN_INPUT_MAX_FEATURES, MAX_FEATURE_CHUNKS = MAX_FEATURES / CHUNK;

	__device__ bool IsPresent(const TokenInput& input, const TokenInputGroup& group, int64_t row, int token) {
		return row < input.batch &&
			(group.presenceColumn < 0 || input.observations[row * input.rowStride + group.presenceColumn + token] > 0.5f);
	}

	/** A feature of a token in a row that exists, or zero past its last feature. */
	__device__ float Feature(const TokenInput& input, const TokenInputGroup& group, int64_t row, int token, int feature) {
		const int observed = group.features - group.constantFeatures;
		if (feature < observed)
			return input.observations[row * input.rowStride + group.firstColumn + token * observed + feature];
		return feature < group.features ? group.constants[token * group.constantFeatures + feature - observed] : 0.f;
	}

	template <int CHUNKS>
	struct EmbedMemory {
		// One token group's weights.
		uint4 weights[MAX_FEATURE_CHUNKS][CHUNKS * CHUNK][CHUNK_PACKS];
	};

	template <typename T, typename P, int CHUNKS>
	__device__ void LoadWeights(const TokenInputGroup& group, EmbedMemory<CHUNKS>& shared) {
		constexpr int WIDTH = CHUNKS * CHUNK;
		const int featureChunks = (group.features + CHUNK - 1) / CHUNK;

		for (int item = threadIdx.x; item < featureChunks * WIDTH * CHUNK_PACKS; item += blockDim.x) {
			const int pack = item % CHUNK_PACKS, slot = item / CHUNK_PACKS % WIDTH, chunk = item / (CHUNK_PACKS * WIDTH);
			const P* channel = static_cast<const P*>(group.weight) + ChannelOfSlot(slot) * group.features;
			Pack<T> values;
#pragma unroll
			for (int i = 0; i < Pack<T>::SIZE; ++i) {
				const int feature = chunk * CHUNK + pack * Pack<T>::SIZE + i;
				values.channels[i] = T(feature < group.features ? float(channel[feature]) : 0.f);
			}

			shared.weights[chunk][slot][pack] = values.words;
		}
	}

	/** A block embeds one group of tokens, and each of its warps takes sixteen rows. */
	template <typename T, typename P, int CHUNKS>
	__global__ void Embed(const __grid_constant__ TokenInput input) {
		constexpr int WIDTH = CHUNKS * CHUNK;
		EmbedMemory<CHUNKS>& shared = SharedAs<EmbedMemory<CHUNKS>>();
		const Fragment fragment;
		const int blockRows = blockDim.x / WARP * Fragment::ROWS;
		const int64_t firstRow = int64_t(blockIdx.x / input.count) * blockRows + threadIdx.x / WARP * Fragment::ROWS;
		const int index = blockIdx.x % input.count;
		const TokenInputGroup& group = input.groups[index];
		const int featureChunks = (group.features + CHUNK - 1) / CHUNK;

		int memoryToken = 0;
		for (int i = 0; i < index; ++i)
			memoryToken += input.groups[i].tokens;

		LoadWeights<T, P>(group, shared);
		__syncthreads();

		for (int token = 0; token < group.tokens; ++token, ++memoryToken) {
			bool present[2];
#pragma unroll
			for (int half = 0; half < 2; ++half)
				present[half] = IsPresent(input, group, firstRow + fragment.row + 8 * half, token);

			float products[CHUNKS * CHUNK_FRAGMENTS][4] = {};

			for (int chunk = 0; chunk < featureChunks; ++chunk) {
				Pack<T> features[2];
#pragma unroll
				for (int half = 0; half < 2; ++half)
#pragma unroll
					for (int i = 0; i < Pack<T>::SIZE; ++i) {
						const int feature = chunk * CHUNK + fragment.word * Pack<T>::SIZE + i;
						const float value = present[half] ? Feature(input, group, firstRow + fragment.row + 8 * half, token, feature) : 0.f;
						features[half].channels[i] = T(value);
					}

				Project<T>(products, {features[0].words, features[1].words}, shared.weights[chunk], fragment);
			}

			Share<T, CHUNKS> embedded;
#pragma unroll
			for (int chunk = 0; chunk < CHUNKS; ++chunk)
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i) {
					const float bias = group.bias[embedded.Channel(chunk, fragment) + i];
#pragma unroll
					for (int half = 0; half < 2; ++half)
						embedded.packs[half][chunk].channels[i] =
							T(present[half] ? ProductOutput<T>(products + chunk * CHUNK_FRAGMENTS, half, i) + bias : 0.f);
				}

			if (memoryToken == 0)
				embedded.Store(input.first, firstRow, input.batch, fragment);

			const Statistics statistics(embedded, input.epsilon);
#pragma unroll
			for (int half = 0; half < 2; ++half) {
				const int64_t row = firstRow + fragment.row + 8 * half, place = row * input.tokens + memoryToken;
				if (row >= input.batch)
					break;

				if (fragment.word == 0) {
					input.present[place] = present[half];
					if (input.inverse)
						input.inverse[place] = statistics.inverse[half];
				}

#pragma unroll
				for (int chunk = 0; chunk < CHUNKS; ++chunk) {
					Pack<T>& pack = embedded.packs[half][chunk];
#pragma unroll
					for (int i = 0; i < Pack<T>::SIZE; ++i)
						pack.channels[i] = T(statistics.Normalize(float(pack.channels[i]), half));
					pack.Store(static_cast<T*>(input.memory) + place * WIDTH + embedded.Channel(chunk, fragment));
				}
			}
		}
	}

	// The backward pass multiplies features by gradients over TILE rows at a time.
	constexpr int TILE = CHUNK, GRAD_WARPS = 8, GRAD_THREADS = GRAD_WARPS * WARP, LANES = GRAD_THREADS / TILE;

	/** Sums over the LANES threads that share a row. */
	__device__ float LaneSum(float value) {
#pragma unroll
		for (int distance = 1; distance < LANES; distance *= 2)
			value += __shfl_xor_sync(0xffffffffu, value, distance);
		return value;
	}

	template <typename T, int CHUNKS>
	struct GradMemory {
		// One token's features and the gradient of its embedding, with a tile's rows contiguous.
		// Threads write single channels and read whole packs, which only a union shows the compiler.
		Pack<T> features[MAX_FEATURES][CHUNK_PACKS], grads[CHUNKS * CHUNK][CHUNK_PACKS];
	};

	/** Undoes the layer norm for a tile of one token's gradient, and transposes it and the token's features into shared memory. */
	template <typename T, int CHUNKS>
	__device__ void LoadTile(
		const TokenInput& input,
		const TokenInputGroup& group,
		int64_t firstRow,
		int token,
		int memoryToken,
		GradMemory<T, CHUNKS>& shared
	) {
		constexpr int WIDTH = CHUNKS * CHUNK, PACKS = (WIDTH / Pack<T>::SIZE + LANES - 1) / LANES;
		const int tileRow = threadIdx.x / LANES, lane = threadIdx.x % LANES;
		const int64_t row = firstRow + tileRow, place = row * input.tokens + memoryToken;
		const bool present = IsPresent(input, group, row, token), fromMemory = present && input.memoryGrad;
		const bool fromFirst = present && memoryToken == 0 && input.firstGrad;

		Pack<T> outputs[PACKS], grads[PACKS];
		float gradSum = 0.f, projection = 0.f;
#pragma unroll
		for (int i = 0; i < PACKS; ++i) {
			const int channel = (i * LANES + lane) * Pack<T>::SIZE;
			outputs[i] = grads[i] = Pack<T>::Zero();

			if (channel < WIDTH && fromMemory) {
				outputs[i] = Pack<T>(static_cast<const T*>(input.memory) + place * WIDTH + channel);
				grads[i] = Pack<T>(static_cast<const T*>(input.memoryGrad) + place * WIDTH + channel);
			}

#pragma unroll
			for (int c = 0; c < Pack<T>::SIZE; ++c) {
				gradSum += float(grads[i].channels[c]);
				projection += float(grads[i].channels[c]) * float(outputs[i].channels[c]);
			}
		}

		gradSum = LaneSum(gradSum) / WIDTH;
		projection = LaneSum(projection) / WIDTH;
		const float inverse = fromMemory ? input.inverse[place] : 0.f;

#pragma unroll
		for (int i = 0; i < PACKS; ++i) {
			const int channel = (i * LANES + lane) * Pack<T>::SIZE;
			if (channel >= WIDTH)
				break;

			Pack<T> first = Pack<T>::Zero();
			if (fromFirst)
				first = Pack<T>(static_cast<const T*>(input.firstGrad) + row * WIDTH + channel);

#pragma unroll
			for (int c = 0; c < Pack<T>::SIZE; ++c) {
				const float grad = (float(grads[i].channels[c]) - gradSum - float(outputs[i].channels[c]) * projection) * inverse;
				shared.grads[channel + c][tileRow / Pack<T>::SIZE].channels[tileRow % Pack<T>::SIZE] = T(float(first.channels[c]) + grad);
			}
		}

		const int features = (group.features + Fragment::ROWS - 1) / Fragment::ROWS * Fragment::ROWS;
		for (int feature = lane; feature < features; feature += LANES)
			shared.features[feature][tileRow / Pack<T>::SIZE].channels[tileRow % Pack<T>::SIZE] =
				T(present ? Feature(input, group, row, token, feature) : 0.f);
	}

	/** A block sums the gradients of one token group's parameters over `rowsPerGroup` rows. */
	template <typename T, int CHUNKS>
	__global__ __launch_bounds__(GRAD_THREADS
	) void EmbedGrad(const __grid_constant__ TokenInput input, int64_t rowsPerGroup, int64_t partialsPerGroup, float* partials) {
		constexpr int WIDTH = CHUNKS * CHUNK, COLUMNS = WIDTH / Fragment::COLUMNS;
		constexpr int MAX_FRAGMENTS = MAX_FEATURES / Fragment::ROWS * COLUMNS / GRAD_WARPS, TOGETHER = 4;
		GradMemory<T, CHUNKS>& shared = SharedAs<GradMemory<T, CHUNKS>>();
		const Fragment fragment;
		const int index = blockIdx.x % input.count, warp = threadIdx.x / WARP, thread = threadIdx.x;
		const int64_t begin = int64_t(blockIdx.x / input.count) * rowsPerGroup, limit = begin + rowsPerGroup;
		const int64_t end = limit < input.batch ? limit : input.batch;
		const TokenInputGroup& group = input.groups[index];
		float* target = partials + blockIdx.x / input.count * partialsPerGroup;
		int firstToken = 0;

		for (int other = 0; other < index; ++other) {
			firstToken += input.groups[other].tokens;
			target += int64_t(WIDTH) * (input.groups[other].features + 1);
		}

		// The warps take turns with the group's fragments, each sixteen features by eight channels.
		const int fragments = (group.features + Fragment::ROWS - 1) / Fragment::ROWS * COLUMNS;
		float sums[MAX_FRAGMENTS][4] = {}, biasSum = 0.f;

		for (int64_t row = begin; row < end; row += TILE) {
			for (int token = 0; token < group.tokens; ++token) {
				__syncthreads();
				LoadTile<T>(input, group, row, token, firstToken + token, shared);
				__syncthreads();

#pragma unroll
				for (int first = 0; first < MAX_FRAGMENTS; first += TOGETHER) {
					if (first * GRAD_WARPS + warp >= fragments)
						break;

					// Fragments past the last one repeat it, and their sums are never stored.
					auto place = [&](int f) { return min((first + f) * GRAD_WARPS + warp, fragments - 1); };
					MultiplyFragments<T, TOGETHER>(
						[&](int f) -> Totals { return sums[first + f]; },
						[&](int f) -> LeftPacks {
							const auto* rows = shared.features + place(f) / COLUMNS * Fragment::ROWS + fragment.row;
							return {rows[0][fragment.word].words, rows[8][fragment.word].words};
						},
						[&](int f) { return shared.grads[place(f) % COLUMNS * Fragment::COLUMNS + fragment.row][fragment.word].words; }
					);
				}

				if (thread < WIDTH) {
#pragma unroll
					for (int pack = 0; pack < CHUNK_PACKS; ++pack) {
						Pack<T> grads;
						grads.words = shared.grads[thread][pack].words;
#pragma unroll
						for (int i = 0; i < Pack<T>::SIZE; ++i)
							biasSum += float(grads.channels[i]);
					}
				}
			}
		}

#pragma unroll
		for (int f = 0; f < MAX_FRAGMENTS; ++f) {
			const int place = f * GRAD_WARPS + warp;
			if (place >= fragments)
				break;

#pragma unroll
			for (int i = 0; i < 4; ++i) {
				const int feature = place / COLUMNS * Fragment::ROWS + fragment.row + i / 2 * 8;
				const int channel = place % COLUMNS * Fragment::COLUMNS + fragment.Column() + i % 2;
				if (feature < group.features)
					target[int64_t(channel) * group.features + feature] = sums[f][i];
			}
		}

		if (thread < WIDTH)
			target[int64_t(WIDTH) * group.features + thread] = biasSum;
	}

	template <typename T, typename P, int CHUNKS>
	void LaunchEmbed(const TokenInput& input, cudaStream_t stream) {
		// Small batches are spread over more blocks, which finish sooner. Large ones share each copy of the weights between more rows.
		constexpr int LARGE_BATCH = 16384, LARGE_WARPS = 8, SMALL_WARPS = 2;
		using Memory = EmbedMemory<CHUNKS>;
		const int warps = input.batch >= LARGE_BATCH ? LARGE_WARPS : SMALL_WARPS, blockRows = warps * Fragment::ROWS;
		AllowShared<Memory>(Embed<T, P, CHUNKS>);
		Embed<T, P, CHUNKS><<<int((input.batch + blockRows - 1) / blockRows) * input.count, warps * WARP, sizeof(Memory), stream>>>(input);
	}

	template <typename T, int CHUNKS>
	void LaunchEmbedGrad(const TokenInput& input, float* partials, cudaStream_t stream) {
		using Memory = GradMemory<T, CHUNKS>;
		const int rowGroups = RocketForge::TokenInputRowGroups(input.batch);
		const int64_t tiles = (input.batch + TILE - 1) / TILE, rowsPerGroup = (tiles + rowGroups - 1) / rowGroups * TILE;
		EmbedGrad<T, CHUNKS><<<rowGroups * input.count, GRAD_THREADS, sizeof(Memory), stream>>>(
			input,
			rowsPerGroup,
			RocketForge::TokenInputPartials(input),
			partials
		);
	}

	/** Calls `run` with the element type and the number of width chunks as compile-time values. */
	template <typename Run>
	void Dispatch(cudaDataType type, int width, Run run) {
		ForChunks(width, [&](auto chunks) {
			if (type == CUDA_R_16F)
				run(__half(), chunks);
			else
				run(__nv_bfloat16(), chunks);
		});
	}
}

cudaError_t RocketForge::TokenInputKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Embed<__half, float, 5>);
}

void RocketForge::LaunchTokenInput(const TokenInput& input, bool fullPrecision, cudaDataType type, cudaStream_t stream) {
	Dispatch(type, input.width, [&](auto element, auto chunks) {
		using T = decltype(element);
		if (fullPrecision)
			LaunchEmbed<T, float, decltype(chunks)::value>(input, stream);
		else
			LaunchEmbed<T, T, decltype(chunks)::value>(input, stream);
	});
}

int RocketForge::TokenInputRowGroups(int64_t batch) {
	constexpr int64_t MAX_GROUPS = 128;
	const int64_t tiles = (batch + TILE - 1) / TILE;
	return int(tiles < MAX_GROUPS ? tiles : MAX_GROUPS);
}

int64_t RocketForge::TokenInputPartials(const TokenInput& input) {
	int64_t result = 0;
	for (int i = 0; i < input.count; ++i)
		result += int64_t(input.width) * (input.groups[i].features + 1);
	return result;
}

void RocketForge::LaunchTokenInputGrad(const TokenInput& input, float* partials, cudaDataType type, cudaStream_t stream) {
	Dispatch(type, input.width, [&](auto element, auto chunks) {
		LaunchEmbedGrad<decltype(element), decltype(chunks)::value>(input, partials, stream);
	});
}
