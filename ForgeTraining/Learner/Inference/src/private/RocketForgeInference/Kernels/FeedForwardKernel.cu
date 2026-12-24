#include "FeedForwardKernel.cuh"
#include <RocketForgeInference/Kernels/RowProducts.cuh>

namespace {
	using RocketForge::FeedForward;

	// Blocks work through the hidden layer HIDDEN channels at a time.
	constexpr int HIDDEN = 64, GATES = HIDDEN / Fragment::COLUMNS;

	/** Copies ROWS rows of a [rows, width] matrix a chunk at a time, with zeros past its edges. */
	template <typename T, int CHUNKS, int ROWS>
	__device__ void CopyRowsToShared(
		uint4 (&target)[CHUNKS][ROWS][CHUNK_PACKS],
		const void* matrix,
		int64_t firstRow,
		const FeedForward& layer
	) {
		for (int index = threadIdx.x; index < CHUNKS * ROWS * CHUNK_PACKS; index += blockDim.x) {
			const int pack = index % CHUNK_PACKS, row = index / CHUNK_PACKS % ROWS, chunk = index / (CHUNK_PACKS * ROWS);
			const int channel = (chunk * CHUNK_PACKS + pack) * 8;

			if (firstRow + row < layer.rows && channel < layer.width)
				CopyToShared(
					&target[chunk][row][pack],
					reinterpret_cast<const uint4*>(static_cast<const T*>(matrix) + (firstRow + row) * layer.width + channel)
				);
			else
				target[chunk][row][pack] = make_uint4(0, 0, 0, 0);
		}
	}

	/** Exact to within a few FP32 roundings, which is far below the kernels' 16-bit outputs. */
	__device__ float Sigmoid(float value) {
#if defined(__CUDA_ARCH__)
		return __fdividef(1.f, 1.f + __expf(-value));
#else
		return value;
#endif
	}

	struct Gate {
		float gate, value, sigmoid;

		__device__ Gate(float gate, float value) : gate(gate), value(value), sigmoid(Sigmoid(gate)) {}

		__device__ float Output() const { return gate * sigmoid * value; }

		__device__ float GateGrad(float upstream) const { return upstream * value * sigmoid * (1.f + gate * (1.f - sigmoid)); }

		__device__ float ValueGrad(float upstream) const { return upstream * gate * sigmoid; }
	};

	/**
	 * The up biases of a thread's output columns in CHUNKS * 4 fragments, loaded together so that the thread waits for memory once.
	 * Channels past the end of the hidden layer repeat the last ones; their weights are zeros, so they don't reach any output.
	 */
	template <int CHUNKS>
	struct UpBias {
		float gate[CHUNKS][8], value[CHUNKS][8];

		__device__ static void Load(float* target, const float* source) {
			const float4 loaded = *reinterpret_cast<const float4*>(source);
			target[0] = loaded.x;
			target[1] = loaded.y;
			target[2] = loaded.z;
			target[3] = loaded.w;
		}

		__device__ UpBias(const FeedForward& layer, int firstHidden, const Fragment& fragment) {
#pragma unroll
			for (int chunk = 0; chunk < CHUNKS; ++chunk) {
				const int channel = min(firstHidden + chunk * CHUNK + fragment.word * 8, layer.hidden - 8);
#pragma unroll
				for (int first = 0; first < 8; first += 4) {
					Load(gate[chunk] + first, layer.upBias + channel + first);
					Load(value[chunk] + first, layer.upBias + layer.hidden + channel + first);
				}
			}
		}

		__device__ Gate Apply(float gates, float values, int f, int side) const {
			const int chunk = f / CHUNK_FRAGMENTS, channel = f % CHUNK_FRAGMENTS * 2 + side;
			return Gate(gates + gate[chunk][channel], values + value[chunk][channel]);
		}
	};

	/** Sizes for a layer of up to CHUNKS_ * 32 channels. */
	template <int CHUNKS_>
	struct Shape {
		static constexpr int CHUNKS = CHUNKS_, FRAGMENTS = CHUNKS * CHUNK_FRAGMENTS, CHANNELS = CHUNKS * CHUNK;

		// A forward slice is CHUNKS stages of up weights and then HIDDEN / CHUNK stages of down weights.
		static constexpr int UP_COLUMNS = 2 * HIDDEN, DOWN_STAGES = HIDDEN / CHUNK, FORWARD_STAGES = CHUNKS + DOWN_STAGES;
		static constexpr int FORWARD_COLUMNS = CHANNELS > UP_COLUMNS ? CHANNELS : UP_COLUMNS;

		// A backward slice is CHUNKS stages of transposed down weights and up weights,
		// and then 2 * HIDDEN / CHUNK stages of transposed up weights.
		static constexpr int BOTH_COLUMNS = 3 * HIDDEN, BACK_STAGES = 2 * HIDDEN / CHUNK, BACKWARD_STAGES = CHUNKS + BACK_STAGES;
		static constexpr int BACKWARD_COLUMNS = CHANNELS > BOTH_COLUMNS ? CHANNELS : BOTH_COLUMNS;
	};

	int Slices(int hidden) {
		return (hidden + HIDDEN - 1) / HIDDEN;
	}

	/** Fills one of the weight copies, with zeros for columns and channels that the layer doesn't have. */
	template <typename T, typename P, typename S, bool BACKWARD>
	__global__ void ArrangeWeights(const P* up, const P* down, int width, int hidden, T* target, int64_t size) {
		constexpr int COLUMNS = BACKWARD ? S::BACKWARD_COLUMNS : S::FORWARD_COLUMNS,
					  STAGES = BACKWARD ? S::BACKWARD_STAGES : S::FORWARD_STAGES;

		for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < size; index += int64_t(gridDim.x) * blockDim.x) {
			const int channel = index % CHUNK, column = index / CHUNK % COLUMNS, stage = index / (CHUNK * COLUMNS) % STAGES;
			const int firstHidden = int(index / (int64_t(CHUNK) * COLUMNS * STAGES)) * HIDDEN;
			float value = 0.f;

			auto loadUp = [&](int hiddenChannel, int half, int input) {
				if (hiddenChannel < hidden && input < width)
					value = float(up[int64_t(half * hidden + hiddenChannel) * width + input]);
			};
			auto loadDown = [&](int hiddenChannel, int output) {
				if (hiddenChannel < hidden && output < width)
					value = float(down[int64_t(output) * hidden + hiddenChannel]);
			};

			if (stage < S::CHUNKS) {
				const int upColumn = BACKWARD ? column - HIDDEN : column, inner = stage * CHUNK + channel;
				if (upColumn < 0)
					loadDown(firstHidden + ChannelOfSlot(column), inner);
				else if (upColumn < S::UP_COLUMNS)
					loadUp(firstHidden + ChannelOfSlot(upColumn % HIDDEN), upColumn / HIDDEN, inner);
			} else {
				const int part = stage - S::CHUNKS, inner = firstHidden + part % (HIDDEN / CHUNK) * CHUNK + channel;
				if (BACKWARD)
					loadUp(inner, part / (HIDDEN / CHUNK), ChannelOfSlot(column));
				else
					loadDown(inner, ChannelOfSlot(column));
			}

			target[index] = T(value);
		}
	}

	template <typename S>
	struct ForwardMemory {
		// One buffer is being multiplied, one arrives, and one is being requested.
		static constexpr int BUFFERS = 3;
		uint4 inputs[S::CHUNKS][BLOCK_ROWS][CHUNK_PACKS];
		uint4 weights[BUFFERS][S::FORWARD_COLUMNS][CHUNK_PACKS];
	};

	template <typename S>
	struct InputGradMemory {
		static constexpr int BUFFERS = 2;
		uint4 inputs[S::CHUNKS][BLOCK_ROWS][CHUNK_PACKS];
		uint4 upstreams[S::CHUNKS][BLOCK_ROWS][CHUNK_PACKS];
		uint4 weights[BUFFERS][S::BACKWARD_COLUMNS][CHUNK_PACKS];
	};

	/** Writes a thread's outputs, after adding the residual and bias when RESIDUAL is set. */
	template <typename T, bool RESIDUAL, int FRAGMENTS>
	__device__ void StoreOutputs(
		const float (&outputs)[FRAGMENTS][4],
		const FeedForward& layer,
		int64_t firstRow,
		const Fragment& fragment,
		T* result
	) {
#pragma unroll
		for (int half = 0; half < 2; ++half) {
			const int64_t row = firstRow + fragment.row + 8 * half;
			if (row >= layer.rows)
				break;
			const int64_t residualRow = RESIDUAL ? row / layer.tokens * layer.batchStride + row % layer.tokens * layer.tokenStride : 0;

#pragma unroll
			for (int chunk = 0; chunk < FRAGMENTS / CHUNK_FRAGMENTS; ++chunk) {
				const int channel = chunk * CHUNK + fragment.word * 8;
				if (channel >= layer.width)
					break;
				Pack<T> pack;

				if constexpr (RESIDUAL) {
					pack = Pack<T>(static_cast<const T*>(layer.residual) + residualRow + channel);
				}

#pragma unroll
				for (int i = 0; i < 8; ++i) {
					const float output = outputs[chunk * CHUNK_FRAGMENTS + i / 2][2 * half + i % 2];
					pack.channels[i] = T(RESIDUAL ? float(pack.channels[i]) + (output + layer.downBias[channel + i]) : output);
				}

				pack.Store(result + row * layer.width + channel);
			}
		}
	}

	template <typename T, typename S>
	__global__ __launch_bounds__(ROW_WARPS* WARP, 1) void Forward(FeedForward layer, T* result, int slices) {
		auto& memory = SharedAs<ForwardMemory<S>>();
		const Fragment fragment;
		const int warpRow = threadIdx.x / WARP * Fragment::ROWS;
		const int64_t firstRow = int64_t(blockIdx.x) * BLOCK_ROWS;

		CopyRowsToShared<T>(memory.inputs, layer.input, firstRow, layer);
		WeightStream<ForwardMemory<S>, S::FORWARD_COLUMNS, ROW_WARPS * WARP> stream(
			memory,
			layer.forwardWeights,
			slices * S::FORWARD_STAGES
		);
		float outputs[S::FRAGMENTS][4] = {};

		for (int slice = 0; slice < slices; ++slice) {
			float projected[2 * GATES][4] = {};

			for (int chunk = 0; chunk < S::CHUNKS; ++chunk) {
				const auto weights = stream.Next();
				Project<T>(projected, LoadLeft(memory.inputs[chunk] + warpRow, fragment), weights, fragment);
			}

			const UpBias<HIDDEN / CHUNK> bias(layer, slice * HIDDEN, fragment);
			uint32_t gated[GATES][2];
#pragma unroll
			for (int f = 0; f < GATES; ++f) {
#pragma unroll
				for (int row = 0; row < 2; ++row) {
					const float *gates = projected[f] + 2 * row, *values = projected[GATES + f] + 2 * row;
					gated[f][row] = Join<T>(bias.Apply(gates[0], values[0], f, 0).Output(), bias.Apply(gates[1], values[1], f, 1).Output());
				}
			}

#pragma unroll
			for (int chunk = 0; chunk < S::DOWN_STAGES; ++chunk) {
				const auto weights = stream.Next();
				Project<T>(outputs, LeftFromOutputs(gated + chunk * CHUNK_FRAGMENTS), weights, fragment);
			}
		}

		StoreOutputs<T, true>(outputs, layer, firstRow + warpRow, fragment, result);
	}

	template <typename T, typename S>
	__global__ __launch_bounds__(ROW_WARPS* WARP, 1) void InputGrad(FeedForward layer, T* result, int slices) {
		auto& memory = SharedAs<InputGradMemory<S>>();
		const Fragment fragment;
		const int warpRow = threadIdx.x / WARP * Fragment::ROWS;
		const int64_t firstRow = int64_t(blockIdx.x) * BLOCK_ROWS;

		CopyRowsToShared<T>(memory.inputs, layer.input, firstRow, layer);
		CopyRowsToShared<T>(memory.upstreams, layer.outputGrad, firstRow, layer);
		WeightStream<InputGradMemory<S>, S::BACKWARD_COLUMNS, ROW_WARPS * WARP> stream(
			memory,
			layer.backwardWeights,
			slices * S::BACKWARD_STAGES
		);
		float outputs[S::FRAGMENTS][4] = {};

		for (int slice = 0; slice < slices; ++slice) {
			float upstream[GATES][4] = {}, projected[2 * GATES][4] = {};

			for (int chunk = 0; chunk < S::CHUNKS; ++chunk) {
				const auto weights = stream.Next();
				Project<T>(upstream, LoadLeft(memory.upstreams[chunk] + warpRow, fragment), weights, fragment);
				Project<T>(projected, LoadLeft(memory.inputs[chunk] + warpRow, fragment), weights + HIDDEN, fragment);
			}

			const UpBias<HIDDEN / CHUNK> bias(layer, slice * HIDDEN, fragment);
			uint32_t grads[2 * GATES][2];
#pragma unroll
			for (int f = 0; f < GATES; ++f) {
#pragma unroll
				for (int row = 0; row < 2; ++row) {
					const float *gates = projected[f] + 2 * row, *values = projected[GATES + f] + 2 * row,
								*upstreams = upstream[f] + 2 * row;
					const Gate first = bias.Apply(gates[0], values[0], f, 0), second = bias.Apply(gates[1], values[1], f, 1);
					grads[f][row] = Join<T>(first.GateGrad(upstreams[0]), second.GateGrad(upstreams[1]));
					grads[GATES + f][row] = Join<T>(first.ValueGrad(upstreams[0]), second.ValueGrad(upstreams[1]));
				}
			}

#pragma unroll
			for (int chunk = 0; chunk < S::BACK_STAGES; ++chunk) {
				const auto weights = stream.Next();
				Project<T>(outputs, LeftFromOutputs(grads + chunk * CHUNK_FRAGMENTS), weights, fragment);
			}
		}

		StoreOutputs<T, false>(outputs, layer, firstRow + warpRow, fragment, result);
	}

	// A weight-gradient block owns one slice of the hidden layer and walks its rows a tile at a time.
	// Within a tile, a warp projects sixteen rows onto a quarter of the slice.
	constexpr int TILE = CHUNK, TILE_HALVES = TILE / Fragment::ROWS;
	constexpr int QUARTERS = 4, QUARTER = HIDDEN / QUARTERS, QUARTER_FRAGMENTS = QUARTER / Fragment::COLUMNS;
	constexpr int WEIGHT_WARPS = TILE_HALVES * QUARTERS, WEIGHT_THREADS = WEIGHT_WARPS * WARP;
	static_assert(WEIGHT_WARPS * Fragment::ROWS == 2 * HIDDEN && WEIGHT_WARPS * Fragment::COLUMNS == HIDDEN);

	/**
	 * One channel of a tile's rows. Products over the rows read it as an operand.
	 * A word holds rows `r` and `r + 8`, which are the two rows a thread works on.
	 */
	using ChannelRow = uint4[CHUNK_PACKS];

	/** Where a tile stores an input channel. The words a warp gathers into a left operand are then in different shared memory banks. */
	__device__ int TileSlot(int channel) {
		return channel / CHUNK * CHUNK + channel % 8 / 2 * 8 + channel % 2 * 4 + channel % CHUNK / 8;
	}

	__device__ int ChannelOfTileSlot(int slot) {
		return slot / CHUNK * CHUNK + slot % 4 * 8 + slot % CHUNK / 8 * 2 + slot % 8 / 4;
	}

	/** The word of `slot` that holds a pair of rows. Every other pair of slots swaps its halves, also to spread the banks. */
	__device__ uint32_t& TileWord(ChannelRow* tile, int slot, int pair) {
		return reinterpret_cast<uint32_t*>(tile[slot])[pair ^ (slot / 2 % 2 * 8)];
	}

	/** The pack of a slot's rows that a thread multiplies, with any swapped halves put back in order. */
	__device__ uint4 TilePack(const ChannelRow* tile, int slot, int word) {
		return tile[slot][word ^ (slot / 2 % 2 * 2)];
	}

	template <typename S>
	struct WeightGradMemory {
		uint4 weights[S::CHUNKS][S::BOTH_COLUMNS][CHUNK_PACKS];
		ChannelRow inputs[S::CHANNELS], upstreams[S::CHANNELS];
		ChannelRow projectedGrads[2 * HIDDEN], activations[HIDDEN];
	};

	/** The next tile of inputs and output gradients. Each load is eight channels of two rows that share words. */
	template <typename T, typename S>
	struct TileLoader {
		static constexpr int PACKS = S::CHANNELS / 8, LOADS = (2 * PACKS * TILE / 2 + WEIGHT_THREADS - 1) / WEIGHT_THREADS;
		const T* sources[LOADS];
		int channels[LOADS], pairs[LOADS];
		Pack<T> packs[LOADS][2];
		bool upstream;

		__device__ static int FirstRow(int pair) { return pair / 8 * Fragment::ROWS + pair % 8; }

		__device__ TileLoader(const FeedForward& layer, int64_t firstRow) : upstream(threadIdx.x % 2) {
#pragma unroll
			for (int load = 0; load < LOADS; ++load) {
				const int index = (load * WEIGHT_THREADS + threadIdx.x) / 2, channel = index % PACKS * 8;
				pairs[load] = index / PACKS;
				channels[load] = channel;
				const bool exists = pairs[load] < TILE / 2 && channel < layer.width;
				const T* matrix = static_cast<const T*>(upstream ? layer.outputGrad : layer.input);
				sources[load] = exists ? matrix + (firstRow + FirstRow(pairs[load])) * layer.width + channel : nullptr;
			}
		}

		/** Must be called for each tile in turn. */
		__device__ void Fetch(const FeedForward& layer, int64_t firstRow, int64_t end) {
#pragma unroll
			for (int load = 0; load < LOADS; ++load) {
#pragma unroll
				for (int i = 0; i < 2; ++i) {
					const bool exists = sources[load] && firstRow + FirstRow(pairs[load]) + 8 * i < end;
					packs[load][i] = exists ? Pack<T>(sources[load] + 8 * i * layer.width) : Pack<T>::Zero();
				}

				if (sources[load])
					sources[load] += TILE * layer.width;
			}
		}

		__device__ void Publish(WeightGradMemory<S>& memory) const {
			ChannelRow* tile = upstream ? memory.upstreams : memory.inputs;
#pragma unroll
			for (int load = 0; load < LOADS; ++load) {
				if (pairs[load] < TILE / 2) {
#pragma unroll
					for (int i = 0; i < 8; ++i)
						TileWord(tile, TileSlot(channels[load] + i), pairs[load]) =
							Pair<T>(packs[load][0].channels[i], packs[load][1].channels[i]).word;
				}
			}
		}
	};

	/** Gathers a left operand whose inner channels are the tile's channels, from words that each hold one channel of both rows. */
	__device__ LeftPacks LoadLeftByChannel(ChannelRow* tile, int chunk, int pair, const Fragment& fragment) {
		uint32_t upper[4], lower[4];
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const int slot = chunk * CHUNK + i * 8 + fragment.word;
			const uint32_t first = TileWord(tile, slot, pair), second = TileWord(tile, slot + 4, pair);
			upper[i] = (first & 0xffffu) | (second << 16);
			lower[i] = (first >> 16) | (second & 0xffff0000u);
		}

		return {make_uint4(upper[0], upper[1], upper[2], upper[3]), make_uint4(lower[0], lower[1], lower[2], lower[3])};
	}

	template <typename T, typename S>
	__global__ __launch_bounds__(
		WEIGHT_THREADS,
		1
	) void WeightGrad(FeedForward layer, float* upPartials, float* downPartials, float* biasPartials, int64_t groupRows, int slices) {
		auto& memory = SharedAs<WeightGradMemory<S>>();
		const Fragment fragment;
		const int thread = threadIdx.x, warp = thread / WARP, width = layer.width, hidden = layer.hidden;
		const int half = warp / QUARTERS, pair = half * 8 + fragment.row, firstSlot = warp % QUARTERS * QUARTER;
		const int group = blockIdx.x / slices, slice = blockIdx.x % slices, firstHidden = slice * HIDDEN;
		const int64_t begin = group * groupRows, end = begin + groupRows < layer.rows ? begin + groupRows : layer.rows;

		// The first stages of the slice's backward weights are the two projections that the tiles need.
		const uint4* weights =
			static_cast<const uint4*>(layer.backwardWeights) + int64_t(slice) * S::BACKWARD_STAGES * S::BACKWARD_COLUMNS * CHUNK_PACKS;
#pragma unroll
		for (int chunk = 0; chunk < S::CHUNKS; ++chunk)
			CopyBlockToShared<S::BOTH_COLUMNS * CHUNK_PACKS, WEIGHT_THREADS>(
				&memory.weights[chunk][0][0],
				weights + chunk * S::BACKWARD_COLUMNS * CHUNK_PACKS
			);
		CommitCopies();

		float gateBias[QUARTER_FRAGMENTS][2], valueBias[QUARTER_FRAGMENTS][2];
#pragma unroll
		for (int f = 0; f < QUARTER_FRAGMENTS; ++f) {
#pragma unroll
			for (int i = 0; i < 2; ++i) {
				const int channel = min(firstHidden + ChannelOfSlot(firstSlot + f * 8 + fragment.Column() + i), hidden - 1);
				gateBias[f][i] = layer.upBias[channel];
				valueBias[f][i] = layer.upBias[hidden + channel];
			}
		}

		TileLoader<T, S> loader(layer, begin);
		loader.Fetch(layer, begin, end);
		WaitForCopies<0>();

		constexpr int DOWN_FRAGMENTS = S::CHANNELS / Fragment::ROWS;
		float upSums[S::FRAGMENTS][4] = {}, downSums[DOWN_FRAGMENTS][4] = {}, biasSums[2][QUARTER_FRAGMENTS][2] = {};

		for (int64_t firstRow = begin; firstRow < end; firstRow += TILE) {
			loader.Publish(memory);
			__syncthreads();
			if (firstRow + TILE < end)
				loader.Fetch(layer, firstRow + TILE, end);

			float gates[QUARTER_FRAGMENTS][4] = {}, values[QUARTER_FRAGMENTS][4] = {}, upstream[QUARTER_FRAGMENTS][4] = {};
#pragma unroll
			for (int chunk = 0; chunk < S::CHUNKS; ++chunk) {
				const auto columns = memory.weights[chunk] + firstSlot;
				const LeftPacks input = LoadLeftByChannel(memory.inputs, chunk, pair, fragment);
				const LeftPacks outputGrad = LoadLeftByChannel(memory.upstreams, chunk, pair, fragment);
				constexpr int Q = QUARTER_FRAGMENTS;
				MultiplyFragments<T, 3 * Q>(
					[&](int f) -> Totals { return f < Q	   ? upstream[f % Q]
											   : f < 2 * Q ? gates[f % Q]
														   : values[f % Q]; },
					[&](int f) { return f < Q ? outputGrad : input; },
					[&](int f) { return columns[f / Q * HIDDEN + f % Q * 8 + fragment.row][fragment.word]; }
				);
			}

#pragma unroll
			for (int f = 0; f < QUARTER_FRAGMENTS; ++f) {
#pragma unroll
				for (int i = 0; i < 2; ++i) {
					float gateGrads[2], valueGrads[2], outputs[2];
#pragma unroll
					for (int row = 0; row < 2; ++row) {
						const int cell = 2 * row + i;
						const Gate gate(gates[f][cell] + gateBias[f][i], values[f][cell] + valueBias[f][i]);
						gateGrads[row] = gate.GateGrad(upstream[f][cell]);
						valueGrads[row] = gate.ValueGrad(upstream[f][cell]);
						outputs[row] = gate.Output();
					}

					const int slot = firstSlot + f * 8 + fragment.Column() + i;
					TileWord(memory.projectedGrads, slot, pair) = Join<T>(gateGrads[0], gateGrads[1]);
					TileWord(memory.projectedGrads, HIDDEN + slot, pair) = Join<T>(valueGrads[0], valueGrads[1]);
					TileWord(memory.activations, slot, pair) = Join<T>(outputs[0], outputs[1]);
					biasSums[0][f][i] += gateGrads[0] + gateGrads[1];
					biasSums[1][f][i] += valueGrads[0] + valueGrads[1];
				}
			}

			__syncthreads();

			auto loadRows = [&](const ChannelRow* tile, int slot) {
				return LeftPacks{
					TilePack(tile, slot + fragment.row, fragment.word),
					TilePack(tile, slot + fragment.row + 8, fragment.word)
				};
			};

			const LeftPacks grads = loadRows(memory.projectedGrads, warp * Fragment::ROWS);
			MultiplyFragments<T, S::FRAGMENTS>(
				[&](int f) -> Totals { return upSums[f]; },
				[&](int) { return grads; },
				[&](int f) { return TilePack(memory.inputs, f * 8 + fragment.row, fragment.word); }
			);

			const uint4 activations = TilePack(memory.activations, warp * 8 + fragment.row, fragment.word);
			MultiplyFragments<T, DOWN_FRAGMENTS, 4>(
				[&](int f) -> Totals { return downSums[f]; },
				[&](int f) { return loadRows(memory.upstreams, f * Fragment::ROWS); },
				[&](int) { return activations; }
			);
			__syncthreads();
		}

#pragma unroll
		for (int cell = 0; cell < 4; ++cell) {
			const int row = cell / 2 * 8 + fragment.row, column = fragment.Column() + cell % 2;

			const int upSlot = warp * Fragment::ROWS + row, upChannel = firstHidden + ChannelOfSlot(upSlot % HIDDEN);

			if (upChannel < hidden) {
				float* target = upPartials + (int64_t(group) * 2 * hidden + upSlot / HIDDEN * hidden + upChannel) * width;
#pragma unroll
				for (int f = 0; f < S::FRAGMENTS; ++f) {
					const int channel = ChannelOfTileSlot(f * 8 + column);
					if (channel < width)
						target[channel] = upSums[f][cell];
				}
			}

			const int downChannel = firstHidden + ChannelOfSlot(warp * 8 + column);

			if (downChannel < hidden) {
				float* target = downPartials + (int64_t(group) * hidden + downChannel) * width;
#pragma unroll
				for (int f = 0; f < DOWN_FRAGMENTS; ++f) {
					const int channel = ChannelOfTileSlot(f * Fragment::ROWS + row);
					if (channel < width)
						target[channel] = downSums[f][cell];
				}
			}
		}

		// Eight threads of this warp and of each other half's summed the same channels over other rows.
		auto sums = reinterpret_cast<float(*)[2 * HIDDEN]>(memory.projectedGrads);
#pragma unroll
		for (int part = 0; part < 2; ++part) {
#pragma unroll
			for (int f = 0; f < QUARTER_FRAGMENTS; ++f) {
#pragma unroll
				for (int i = 0; i < 2; ++i) {
					float total = biasSums[part][f][i];
#pragma unroll
					for (int offset = 4; offset < WARP; offset *= 2)
						total += __shfl_xor_sync(0xffffffffu, total, offset);
					if (fragment.row == 0)
						sums[half][part * HIDDEN + firstSlot + f * 8 + fragment.Column() + i] = total;
				}
			}
		}

		__syncthreads();

		const int channel = firstHidden + ChannelOfSlot(thread % HIDDEN);

		if (thread < 2 * HIDDEN && channel < hidden) {
			float total = 0.f;
#pragma unroll
			for (int other = 0; other < TILE_HALVES; ++other)
				total += sums[other][thread];
			biasPartials[(int64_t(group) * 2 + thread / HIDDEN) * hidden + channel] = total;
		}
	}

	static_assert(RocketForge::FEED_FORWARD_MAX_WIDTH == 5 * CHUNK);

	/** Calls `run` with the narrowest compiled Shape that fits. */
	template <typename Run>
	void ForShape(int width, Run run) {
		if (width <= 2 * CHUNK)
			run(Shape<2>());
		else if (width <= 4 * CHUNK)
			run(Shape<4>());
		else
			run(Shape<5>());
	}

	template <typename Run>
	void Dispatch(cudaDataType type, int width, Run run) {
		ForShape(width, [&](auto shape) {
			if (type == CUDA_R_16F)
				run(__half(), shape);
			else
				run(__nv_bfloat16(), shape);
		});
	}

	template <bool BACKWARD, typename T, typename S, typename P>
	void Arrange(const P* up, const P* down, int width, int hidden, void* target, cudaStream_t stream) {
		constexpr int THREADS = 256, MAX_BLOCKS = 4096;
		const int64_t size = RocketForge::FeedForwardWeightChannels(width, hidden, BACKWARD), blocks = (size + THREADS - 1) / THREADS;
		ArrangeWeights<T, P, S, BACKWARD><<<int(blocks < MAX_BLOCKS ? blocks : MAX_BLOCKS), THREADS, 0, stream>>>(
			up,
			down,
			width,
			hidden,
			static_cast<T*>(target),
			size
		);
	}

	int64_t Tiles(const FeedForward& layer) {
		return (layer.rows + TILE - 1) / TILE;
	}
}

cudaError_t RocketForge::FeedForwardKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Forward<__half, Shape<5>>);
}

size_t RocketForge::FeedForwardWeightChannels(int width, int hidden, bool backward) {
	size_t size = 0;
	ForShape(width, [&](auto shape) {
		using S = decltype(shape);
		size =
			size_t(Slices(hidden)) * CHUNK * (backward ? S::BACKWARD_STAGES * S::BACKWARD_COLUMNS : S::FORWARD_STAGES * S::FORWARD_COLUMNS);
	});
	return size;
}

void RocketForge::LaunchFeedForwardWeights(
	const void* up,
	const void* down,
	bool fullPrecision,
	int width,
	int hidden,
	void* forwardWeights,
	void* backwardWeights,
	cudaDataType type,
	cudaStream_t stream
) {
	Dispatch(type, width, [&](auto element, auto shape) {
		using T = decltype(element);
		using S = decltype(shape);

		auto arrange = [&](auto parameter) {
			using P = decltype(parameter);
			const P *ups = static_cast<const P*>(up), *downs = static_cast<const P*>(down);
			if (forwardWeights)
				Arrange<false, T, S>(ups, downs, width, hidden, forwardWeights, stream);
			if (backwardWeights)
				Arrange<true, T, S>(ups, downs, width, hidden, backwardWeights, stream);
		};

		if (fullPrecision)
			arrange(0.f);
		else
			arrange(element);
	});
}

void RocketForge::LaunchFeedForward(const FeedForward& layer, void* result, cudaDataType type, cudaStream_t stream) {
	Dispatch(type, layer.width, [&](auto element, auto shape) {
		using T = decltype(element);
		using S = decltype(shape);
		using Memory = ForwardMemory<S>;
		AllowShared<Memory>(Forward<T, S>);
		Forward<T, S><<<int((layer.rows + BLOCK_ROWS - 1) / BLOCK_ROWS), ROW_WARPS * WARP, sizeof(Memory), stream>>>(
			layer,
			static_cast<T*>(result),
			Slices(layer.hidden)
		);
	});
}

void RocketForge::LaunchFeedForwardInputGrad(const FeedForward& layer, void* result, cudaDataType type, cudaStream_t stream) {
	Dispatch(type, layer.width, [&](auto element, auto shape) {
		using T = decltype(element);
		using S = decltype(shape);
		using Memory = InputGradMemory<S>;
		AllowShared<Memory>(InputGrad<T, S>);
		InputGrad<T, S><<<int((layer.rows + BLOCK_ROWS - 1) / BLOCK_ROWS), ROW_WARPS * WARP, sizeof(Memory), stream>>>(
			layer,
			static_cast<T*>(result),
			Slices(layer.hidden)
		);
	});
}

int RocketForge::FeedForwardGroups(const FeedForward& layer) {
	constexpr int BLOCKS = 256;
	const int slices = Slices(layer.hidden);
	const int64_t wanted = (BLOCKS + slices - 1) / slices, tiles = Tiles(layer);
	return int(tiles < wanted ? tiles : wanted);
}

void RocketForge::LaunchFeedForwardWeightGrad(
	const FeedForward& layer,
	float* upPartials,
	float* downPartials,
	float* biasPartials,
	cudaDataType type,
	cudaStream_t stream
) {
	Dispatch(type, layer.width, [&](auto element, auto shape) {
		using T = decltype(element);
		using S = decltype(shape);
		using Memory = WeightGradMemory<S>;
		const int groups = FeedForwardGroups(layer), slices = Slices(layer.hidden);
		const int64_t groupRows = (Tiles(layer) + groups - 1) / groups * TILE;
		AllowShared<Memory>(WeightGrad<T, S>);
		WeightGrad<T, S>
			<<<groups * slices, WEIGHT_THREADS, sizeof(Memory), stream>>>(layer, upPartials, downPartials, biasPartials, groupRows, slices);
	});
}
