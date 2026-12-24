#include "PooledReadKernel.cuh"
#include <RocketForgeInference/Kernels/ProjectedValue.cuh>
#include <RocketForgeInference/Kernels/TensorCore.cuh>
#include <math_constants.h>
#include <algorithm>
#include <cmath>

using RocketForge::PooledRead;

namespace {
	constexpr int WARP = 32, WARPS = 4, THREADS = WARP * WARPS;
	constexpr int MAX_HEAD_WIDTH = RocketForge::POOLED_READ_MAX_HEAD_WIDTH;

	// A lane owns one pack of a memory of up to this many channels, and two packs of a wider one.
	constexpr int LANE_CHANNELS = WARP * RocketForge::POOLED_READ_CHANNEL_MULTIPLE;
	static_assert(RocketForge::POOLED_READ_MAX_MEMORY_WIDTH == 2 * LANE_CHANNELS);

	// Weights pass through shared memory this many memory channels at a time.
	constexpr int CHUNK = 64, CHUNK_WORDS = BankedWords(CHUNK), CHUNK_PARTS = CHUNK / Fragment::COLUMNS;
	static_assert(CHUNK >= MAX_HEAD_WIDTH);

	constexpr int MAX_HEAD_STEPS = MAX_HEAD_WIDTH / Fragment::DEPTH, MAX_HEAD_PARTS = MAX_HEAD_WIDTH / Fragment::COLUMNS;

	// Reads of up to this many tokens keep a lane's share of every token in registers. Longer ones load a few tokens at a time.
	constexpr int MAX_WINDOW = 8, LONG_WINDOW = 3;

	// A kernel whose window has at most this many tokens only runs on reads of exactly that many, unless it loads long reads.
	constexpr int MAX_EXACT_WINDOW = 4;

	__host__ __device__ constexpr int RoundUp(int value, int multiple) {
		return (value + multiple - 1) / multiple * multiple;
	}

	template <typename T>
	struct View {
		const PooledRead& read;
		int width;

		__device__ explicit View(const PooledRead& read) : read(read), width(read.heads * read.headWidth) {}

		__device__ ProjectionBias<T> QueryBias() const { return {read.queryBias, read.fullPrecisionBias}; }

		__device__ ProjectionBias<T> ValueBias() const { return {read.valueBias, read.fullPrecisionBias}; }

		__device__ const T* Memory(int64_t row, int token) const {
			return static_cast<const T*>(read.memory) + (row * read.tokenStride + token) * read.memoryWidth;
		}

		__device__ int64_t ScoreIndex(int64_t row, int head, int token) const { return (head * read.rows + row) * read.tokens + token; }

		__device__ bool Visible(int64_t row, int token) const { return token < read.tokens && read.present[row * read.maskStride + token]; }

		/** One head's channels of a [rows, width] matrix. */
		__device__ T* Head(void* matrix, int64_t row, int head) const {
			return static_cast<T*>(matrix) + row * width + head * read.headWidth;
		}

		__device__ const T* Head(const void* matrix, int64_t row, int head) const {
			return static_cast<const T*>(matrix) + row * width + head * read.headWidth;
		}
	};

	/**
	 * A lane's share of CHANNELS channels of a warp's 16 rows, as whole packs.
	 * A fragment's own share is scattered over eight rows, which global memory serves several times slower,
	 * so rows pass through shared memory on their way between the two.
	 */
	template <typename T, int CHANNELS>
	struct WarpRows {
		static constexpr int WORDS = BankedWords(CHANNELS), ROW_PACKS = CHANNELS / Pack<T>::SIZE, COUNT = Fragment::ROWS * ROW_PACKS / WARP;
		Pack<T> packs[COUNT];

		__device__ static int Row(int index) { return (index * WARP + threadIdx.x % WARP) / ROW_PACKS; }

		__device__ static int Channel(int index) { return (index * WARP + threadIdx.x % WARP) % ROW_PACKS * Pack<T>::SIZE; }

		/** Loads `rows` rows of `channels` channels that are `stride` apart, and zeros past them. */
		__device__ void Load(const T* source, int64_t stride, int64_t rows, int channels) {
#pragma unroll
			for (int i = 0; i < COUNT; ++i)
				packs[i] = Row(i) < rows && Channel(i) < channels ? Pack<T>(source + Row(i) * stride + Channel(i)) : Pack<T>::Zero();
		}

		__device__ void Store(T* target, int64_t stride, int64_t rows, int channels) const {
#pragma unroll
			for (int i = 0; i < COUNT; ++i)
				if (Row(i) < rows && Channel(i) < channels)
					packs[i].Store(target + Row(i) * stride + Channel(i));
		}

		__device__ void AddBias(const ProjectionBias<T>& bias, int firstChannel, int channels) {
#pragma unroll
			for (int i = 0; i < COUNT; ++i)
				if (Channel(i) < channels)
#pragma unroll
					for (int c = 0; c < Pack<T>::SIZE; ++c)
						packs[i].channels[c] = T(bias.AddTo(packs[i].channels[c], firstChannel + Channel(i) + c));
		}

		/** Moves the packs to or from the warp's rows of shared memory, which are WORDS words apart. */
		__device__ void ToShared(uint32_t* shared) const {
#pragma unroll
			for (int i = 0; i < COUNT; ++i)
				*reinterpret_cast<uint4*>(shared + Row(i) * WORDS + Channel(i) / 2) = packs[i].words;
		}

		__device__ void FromShared(const uint32_t* shared) {
#pragma unroll
			for (int i = 0; i < COUNT; ++i)
				packs[i].words = *reinterpret_cast<const uint4*>(shared + Row(i) * WORDS + Channel(i) / 2);
		}

		/** A fragment's share of the rows in shared memory, as a left operand. */
		__device__ static void ReadFragment(uint32_t (&left)[4], const uint32_t* shared, int step, const Fragment& fragment) {
			const uint32_t* row = shared + fragment.row * WORDS + fragment.Near(step);
			left[0] = row[0];
			left[1] = row[8 * WORDS];
			left[2] = row[4];
			left[3] = row[8 * WORDS + 4];
		}

		/** Writes a fragment's two channels at `column` of its row in the given half of the warp's rows. */
		__device__ static void WriteFragment(uint32_t* shared, int half, int column, Pair<T> pair, const Fragment& fragment) {
			shared[(fragment.row + half * 8) * WORDS + column / 2] = pair.word;
		}
	};

	/**
	 * Copies `count` rows of up to CHUNK channels into shared memory, with zeros past `channels`.
	 * `row(i)` points at a row's first channel.
	 */
	template <typename T, int Threads, typename RowPointer>
	__device__ void LoadChunk(uint32_t (&target)[CHUNK][CHUNK_WORDS], RowPointer row, int count, int channels) {
		constexpr int PACKS = CHUNK / Pack<T>::SIZE, LOADS = CHUNK * PACKS / Threads;
		Pack<T> packs[LOADS];
#pragma unroll
		for (int load = 0; load < LOADS; ++load) {
			const int index = load * Threads + threadIdx.x, channel = index % PACKS * Pack<T>::SIZE;
			packs[load] = index / PACKS < count && channel < channels ? Pack<T>(row(index / PACKS) + channel) : Pack<T>::Zero();
		}
#pragma unroll
		for (int load = 0; load < LOADS; ++load) {
			const int index = load * Threads + threadIdx.x;
			*reinterpret_cast<uint4*>(&target[index / PACKS][index % PACKS * 4]) = packs[load].words;
		}
	}

	/** A lane's share of some of a row's tokens. */
	template <int Window, int Packs>
	struct TokenWindow {
		float values[Window][Packs][8];
		float attention[Window];
		bool visible[Window];
	};

	/** Walks over the rows of a read, loading a lane's share of their tokens. */
	template <typename T, int Window, int Packs, bool Long, bool Backward>
	struct TokenLoader {
		static constexpr bool EXACT = Window <= MAX_EXACT_WINDOW && !Long;
		const T* memory;
		const bool* present;
		const float* attention;
		int tokens, stride, depth;

		struct Loads {
			Pack<T> packs[Window][Packs];
			float attention[Window];
			bool visible[Window];
		};

		__device__ TokenLoader(const View<T>& view, int64_t row, int head) :
				memory(view.Memory(row, 0)),
				present(view.read.present + row * view.read.maskStride),
				attention(view.read.attention + view.ScoreIndex(row, head, 0)),
				tokens(view.read.tokens),
				stride(view.read.tokenStride),
				depth(view.read.memoryWidth) {}

		__device__ static int Channel(int pack) { return (threadIdx.x % WARP + pack * WARP) * Pack<T>::SIZE; }

		__device__ void NextRow(const PooledRead& read) {
			memory += int64_t(stride) * depth;
			present += read.maskStride;
			attention += tokens;
		}

		/** Issues every load at once. A lane past the end of a token reads its first channels instead, which costs no branch. */
		__device__ void Load(Loads& loads, int first) const {
#pragma unroll
			for (int slot = 0; slot < Window; ++slot) {
				const int token = EXACT ? first + slot : min(first + slot, tokens - 1);
				loads.visible[slot] = present[token] && (EXACT || first + slot < tokens);

				if constexpr (Backward) {
					loads.attention[slot] = attention[token];
				}
#pragma unroll
				for (int pack = 0; pack < Packs; ++pack)
					loads.packs[slot][pack] = Pack<T>(memory + token * depth + (Channel(pack) < depth ? Channel(pack) : 0));
			}
		}

		/** Tokens that the row can't read may hold anything, so they become zeros. */
		__device__ static void Convert(const Loads& loads, TokenWindow<Window, Packs>& window) {
#pragma unroll
			for (int slot = 0; slot < Window; ++slot) {
				window.visible[slot] = loads.visible[slot];
				window.attention[slot] = Backward && loads.visible[slot] ? loads.attention[slot] : 0.f;
#pragma unroll
				for (int pack = 0; pack < Packs; ++pack) {
					const Pack<T> source = loads.visible[slot] ? loads.packs[slot][pack] : Pack<T>::Zero();
#pragma unroll
					for (int i = 0; i < Pack<T>::SIZE; ++i)
						window.values[slot][pack][i] = float(source.channels[i]);
				}
			}
		}
	};

	/**
	 * One block reads one head for ROWS rows. The forward pass goes from the query to the output, and the backward pass mirrors it:
	 * project the head's channels into memory space, score the tokens with them, pool the tokens by the scores, and project the pool back.
	 * `Long` reads have more than `Window` tokens.
	 * `Packs` is how many packs of a token each lane owns. Wider tokens take more shared memory, so their tiles have fewer rows.
	 */
	template <typename T, int Window, int Packs, bool Long, bool Backward>
	__global__ void Read(PooledRead read) {
		constexpr int BLOCK_WARPS = WARPS / Packs, ROWS = BLOCK_WARPS * Fragment::ROWS;
		__shared__ alignas(16) uint32_t weights[CHUNK][CHUNK_WORDS];
		__shared__ bool readable[ROWS];
		extern __shared__ uint4 dynamicMemory[];
		const View<T> view(read);
		const Fragment fragment;
		const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP, warpRow = warp * Fragment::ROWS;
		const int head = blockIdx.x % read.heads, headWidth = read.headWidth, width = view.width, depth = read.memoryWidth;
		const int64_t tile = blockIdx.x / read.heads, firstRow = tile * ROWS;

		// Each row holds the projected channels, then the pool.
		uint32_t* rows = reinterpret_cast<uint32_t*>(dynamicMemory);
		const int rowWords = BankedWords(depth);

		// Long reads keep each warp's current scores here instead of in registers.
		float* longScores = reinterpret_cast<float*>(rows + ROWS * rowWords) + warp * RoundUp(read.tokens, Window);

		// The projection into memory space uses the key weights going forward and the value weights going backward.
		const int entryChannel = (Backward ? width : 0) + head * headWidth, exitRow = (Backward ? 0 : width) + head * headWidth;
		const T* entryWeights = static_cast<const T*>(read.transposedWeight) + entryChannel;
		const T* exitWeights = static_cast<const T*>(read.weight) + int64_t(exitRow) * depth;

		// The head's channels pass through the weights' memory before and after the weights need it.
		using HeadRows = WarpRows<T, MAX_HEAD_WIDTH>;
		static_assert(HeadRows::WORDS == CHUNK_WORDS && ROWS <= CHUNK);
		uint32_t* headRows = weights[warpRow];
		HeadRows packs;
		packs.Load(
			view.Head(Backward ? read.outputGrad : read.query, firstRow + warpRow, head),
			width,
			read.rows - firstRow - warpRow,
			headWidth
		);

		if constexpr (!Backward) {
			packs.AddBias(view.QueryBias(), head * headWidth, headWidth);
			if (read.biasedQuery)
				packs.Store(view.Head(read.biasedQuery, firstRow + warpRow, head), width, read.rows - firstRow - warpRow, headWidth);
		}

		packs.ToShared(headRows);
		__syncwarp();

		uint32_t left[MAX_HEAD_STEPS][4];
#pragma unroll
		for (int step = 0; step < MAX_HEAD_STEPS; ++step)
			HeadRows::ReadFragment(left[step], headRows, step, fragment);
		__syncthreads();

		for (int first = 0; first < depth; first += CHUNK) {
			LoadChunk<T, BLOCK_WARPS * WARP>(
				weights,
				[&](int column) { return entryWeights + int64_t(first + column) * 2 * width; },
				depth - first < CHUNK ? depth - first : CHUNK,
				headWidth
			);
			__syncthreads();

			float sums[CHUNK_PARTS][4] = {};
#pragma unroll
			for (int step = 0; step < MAX_HEAD_STEPS; ++step) {
				if (step * Fragment::DEPTH >= headWidth)
					break;
#pragma unroll
				for (int part = 0; part < CHUNK_PARTS; ++part) {
					const uint32_t* source = weights[part * Fragment::COLUMNS + fragment.row];
					const uint32_t right[2] = {source[fragment.Near(step)], source[fragment.Far(step)]};
					Fragment::MultiplyAdd<T>(sums[part], left[step], right);
				}
			}

#pragma unroll
			for (int part = 0; part < CHUNK_PARTS; ++part) {
				const int column = first + part * Fragment::COLUMNS + fragment.Column();
				if (column >= depth)
					continue;
				uint32_t* target = rows + (warpRow + fragment.row) * rowWords + column / 2;
				target[0] = Pair<T>(T(sums[part][0]), T(sums[part][1])).word;
				target[8 * rowWords] = Pair<T>(T(sums[part][2]), T(sums[part][3])).word;
			}

			__syncthreads();
		}

		const float scale = 1.f / sqrtf(float(headWidth));
		using Loader = TokenLoader<T, Window, Packs, Long, Backward>;
		const int lastRow = int(min(int64_t(warpRow + Fragment::ROWS), read.rows - firstRow)) - 1;
		Loader loader(view, firstRow + warpRow, head);
		float* saved = Backward ? read.scoreGrad : read.attention;
		if (saved)
			saved += view.ScoreIndex(firstRow + warpRow, head, 0);

		// Fetching a row's tokens while the row before it is computed hides their latency.
		typename Loader::Loads buffers[2];
		if (warpRow <= lastRow)
			loader.Load(buffers[0], 0);

		auto readRow = [&](int index, const typename Loader::Loads& current, typename Loader::Loads& upcoming) {
			const Loader rowLoader = loader;
			loader.NextRow(read);
			if (index < lastRow)
				loader.Load(upcoming, 0);

			TokenWindow<Window, Packs> tokens;
			Loader::Convert(current, tokens);

			Pack<T> projected[Packs];
			float registerScores[Window];
			uint4* shared = reinterpret_cast<uint4*>(rows + index * rowWords) + lane;
#pragma unroll
			for (int pack = 0; pack < Packs; ++pack)
				projected[pack].words = Loader::Channel(pack) < depth ? shared[pack * WARP] : make_uint4(0, 0, 0, 0);

			// The backward pass scores tokens with the gradient their values would have received.
			float maximum = -CUDART_INF_F, mean = 0.f;

			for (int window = 0; window < (Long ? read.tokens : 1); window += Window) {
				if (Long && window > 0) {
					typename Loader::Loads loads;
					rowLoader.Load(loads, window);
					Loader::Convert(loads, tokens);
				}

				float dots[Window] = {};
#pragma unroll
				for (int pack = 0; pack < Packs; ++pack)
#pragma unroll
					for (int i = 0; i < Pack<T>::SIZE; ++i) {
						const float channel = float(projected[pack].channels[i]);
#pragma unroll
						for (int slot = 0; slot < Window; ++slot)
							dots[slot] += channel * tokens.values[slot][pack][i];
					}
#pragma unroll
				for (int offset = WARP / 2; offset; offset /= 2)
#pragma unroll
					for (int slot = 0; slot < Window; ++slot)
						dots[slot] += __shfl_xor_sync(0xffffffffu, dots[slot], offset);
#pragma unroll
				for (int slot = 0; slot < Window; ++slot) {
					float value = dots[slot];

					if constexpr (Backward) {
						mean += tokens.attention[slot] * value;
					} else {
						value = tokens.visible[slot] ? value * scale : -CUDART_INF_F;
						maximum = fmaxf(maximum, value);
					}

					if constexpr (!Long)
						registerScores[slot] = value;
					else if (lane == 0)
						longScores[window + slot] = value;
				}
			}

			if constexpr (Long)
				__syncwarp();
			float total = 0.f;

			if constexpr (!Backward) {
				for (int window = 0; window < (Long ? read.tokens : 1); window += Window) {
#pragma unroll
					for (int slot = 0; slot < Window; ++slot) {
						float& score = Long ? longScores[window + slot] : registerScores[slot];
						const float weight = expf(score - maximum);
						total += weight;
						if constexpr (!Long)
							score = weight;
					}
				}
			}

			// Every score is minus infinity in a row that can't read anything, which makes the total NaN.
			const float inverse = total > 0.f ? 1.f / total : 0.f;
			float pool[Packs][Pack<T>::SIZE] = {};
			bool any = false;

			for (int window = 0; window < (Long ? read.tokens : 1); window += Window) {
				if constexpr (Long) {
					typename Loader::Loads loads;
					rowLoader.Load(loads, window);
					Loader::Convert(loads, tokens);
				}
#pragma unroll
				for (int slot = 0; slot < Window; ++slot) {
					const float score = Long ? longScores[window + slot] : registerScores[slot];
					float coefficient;
					any |= tokens.visible[slot];

					// Softmax couples the score gradient to every visible token in this head.
					if constexpr (Backward)
						coefficient = scale * tokens.attention[slot] * (score - mean);
					else
						coefficient = tokens.visible[slot] ? (Long ? expf(score - maximum) : score) * inverse : 0.f;
#pragma unroll
					for (int pack = 0; pack < Packs; ++pack)
#pragma unroll
						for (int i = 0; i < Pack<T>::SIZE; ++i)
							pool[pack][i] += coefficient * tokens.values[slot][pack][i];

					if (lane == 0 && saved && (Loader::EXACT || window + slot < read.tokens))
						saved[(index - warpRow) * read.tokens + window + slot] = coefficient;
				}
			}

#pragma unroll
			for (int pack = 0; pack < Packs; ++pack) {
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i)
					projected[pack].channels[i] = T(pool[pack][i]);
				if (Loader::Channel(pack) < depth)
					shared[pack * WARP] = projected[pack].words;
			}

			if (lane == 0)
				readable[index] = any;
		};

		for (int index = warpRow; index <= lastRow; index += 2) {
			readRow(index, buffers[0], buffers[1]);
			if (index < lastRow)
				readRow(index + 1, buffers[1], buffers[0]);
		}

		float sums[MAX_HEAD_PARTS][4] = {};

		for (int first = 0; first < depth; first += CHUNK) {
			__syncthreads();
			LoadChunk<T, BLOCK_WARPS * WARP>(
				weights,
				[&](int channel) { return exitWeights + int64_t(channel) * depth + first; },
				headWidth,
				depth - first
			);
			__syncthreads();
#pragma unroll
			for (int step = 0; step < CHUNK / Fragment::DEPTH; ++step) {
				if (first + step * Fragment::DEPTH >= depth)
					break;
				const uint32_t *near = rows + (warpRow + fragment.row) * rowWords + first / 2 + fragment.Near(step), *far = near + 4;

				// The memory width is a multiple of eight channels, so only the far half of a step can lie past it.
				const bool inside = first + 2 * fragment.Far(step) < depth;
				const uint32_t pool[4] = {near[0], near[8 * rowWords], inside ? far[0] : 0, inside ? far[8 * rowWords] : 0};
#pragma unroll
				for (int part = 0; part < MAX_HEAD_PARTS; ++part) {
					if (part * Fragment::COLUMNS >= headWidth)
						break;
					const uint32_t* source = weights[part * Fragment::COLUMNS + fragment.row];
					const uint32_t right[2] = {source[fragment.Near(step)], source[fragment.Far(step)]};
					Fragment::MultiplyAdd<T>(sums[part], pool, right);
				}
			}
		}

		// A row that can't read anything gets zeros, without the value bias.
		__syncthreads();
		float biasSums[MAX_HEAD_PARTS][2][2] = {};
#pragma unroll
		for (int part = 0; part < MAX_HEAD_PARTS; ++part) {
			const int column = part * Fragment::COLUMNS + fragment.Column();
			if (column >= headWidth)
				break;
#pragma unroll
			for (int half = 0; half < 2; ++half) {
				const int index = warpRow + fragment.row + half * 8, channel = head * headWidth + column;
				if (firstRow + index >= read.rows)
					continue;
				const bool any = readable[index];
				T outputs[2];
#pragma unroll
				for (int i = 0; i < 2; ++i) {
					const float sum = sums[part][half * 2 + i];

					if constexpr (Backward) {
						outputs[i] = T(sum);
						Pair<T> grads;
						grads.word = left[part / 2][part % 2 * 2 + half];
						biasSums[part][0][i] += float(outputs[i]);
						biasSums[part][1][i] += any ? float(grads.channels[i]) : 0.f;
					} else {
						outputs[i] = any ? T(view.ValueBias().AddTo(T(sum), channel + i)) : T(0.f);
					}
				}

				HeadRows::WriteFragment(headRows, half, column, Pair<T>(outputs[0], outputs[1]), fragment);
			}
		}

		__syncwarp();
		packs.FromShared(headRows);
		packs.Store(view.Head(read.result, firstRow + warpRow, head), width, read.rows - firstRow - warpRow, headWidth);

		if constexpr (Backward) {
			// The weights are no longer needed, so their memory holds each warp's bias gradients.
			using WarpSums = float[2][MAX_HEAD_WIDTH];
			static_assert(BLOCK_WARPS * sizeof(WarpSums) <= sizeof(weights));
			WarpSums* warpSums = reinterpret_cast<WarpSums*>(weights);
			__syncthreads();
#pragma unroll
			for (int part = 0; part < MAX_HEAD_PARTS; ++part) {
				const int column = part * Fragment::COLUMNS + fragment.Column();
				if (column >= headWidth)
					break;
#pragma unroll
				for (int bias = 0; bias < 2; ++bias) {
#pragma unroll
					for (int i = 0; i < 2; ++i) {
						float sum = biasSums[part][bias][i];
#pragma unroll
						for (int offset = WARP / 2; offset >= 4; offset /= 2)
							sum += __shfl_xor_sync(0xffffffffu, sum, offset);
						if (fragment.row == 0)
							warpSums[warp][bias][column + i] = sum;
					}
				}
			}

			__syncthreads();

			for (int index = threadIdx.x; index < 2 * headWidth; index += BLOCK_WARPS * WARP) {
				const int bias = index / headWidth, channel = index % headWidth;
				float total = 0.f;
#pragma unroll
				for (int other = 0; other < BLOCK_WARPS; ++other)
					total += warpSums[other][bias][channel];
				read.biasGradPartials[(tile * 2 + bias) * width + head * headWidth + channel] = total;
			}
		}
	}

	// The weight gradient kernel feeds this many rows to the tensor cores at a time, as their inner dimension.
	constexpr int GRAD_ROWS = 16, GRAD_ROW_WORDS = BankedWords(GRAD_ROWS), GRAD_PACKS = CHUNK / RocketForge::POOLED_READ_CHANNEL_MULTIPLE;

	/** A thread's share of GRAD_ROWS rows of one head: some tokens' memory channels, their scores, and the head's own channels. */
	template <typename T, int Window, bool Long, int Units>
	struct GradientRows {
		static constexpr int TOKEN_LOADS = GRAD_ROWS * GRAD_PACKS / THREADS,
							 MAX_CHANNEL_PACKS = WARPS * Units / 2 * Fragment::ROWS / Pack<T>::SIZE;
		static constexpr int CHANNEL_LOADS = 2 * GRAD_ROWS * MAX_CHANNEL_PACKS / THREADS;
		Pack<T> tokens[TOKEN_LOADS][Window], channels[CHANNEL_LOADS];
		float scores[TOKEN_LOADS][Window][2];
		bool visible[TOKEN_LOADS][Window];

		__device__ static int Slot(int load) { return (load * THREADS + threadIdx.x) / GRAD_PACKS; }

		__device__ static int Column(int load) { return (load * THREADS + threadIdx.x) % GRAD_PACKS * Pack<T>::SIZE; }

		/** Loads the window of tokens that starts at `first`, with zeros for rows, channels and tokens that don't exist. */
		__device__ void LoadTokens(const View<T>& view, int64_t start, int64_t lastRow, int head, int firstColumn, int first) {
#pragma unroll
			for (int load = 0; load < TOKEN_LOADS; ++load) {
				const int64_t row = start + Slot(load);
				const bool inside = row < lastRow && firstColumn + Column(load) < view.read.memoryWidth;
				const int64_t score = view.ScoreIndex(row, head, first);
				const T* memory = view.Memory(row, first) + firstColumn + Column(load);
				const bool* present = view.read.present + row * view.read.maskStride + first;
#pragma unroll
				for (int slot = 0; slot < Window; ++slot) {
					const bool exists = inside && (!Long || first + slot < view.read.tokens);
					visible[load][slot] = exists && present[slot];
					tokens[load][slot] = exists ? Pack<T>(memory + slot * view.read.memoryWidth) : Pack<T>::Zero();
					scores[load][slot][0] = exists ? view.read.scoreGrad[score + slot] : 0.f;
					scores[load][slot][1] = exists ? view.read.attention[score + slot] : 0.f;
				}
			}
		}

		/** Where each of the thread's channel packs belongs: its matrix (queries, then output gradients), row and first channel. */
		struct Places {
			int matrix[CHANNEL_LOADS], slot[CHANNEL_LOADS], channel[CHANNEL_LOADS];
			bool exists[CHANNEL_LOADS];

			__device__ explicit Places(int headWidth) {
				const int packs = headWidth / Pack<T>::SIZE;
#pragma unroll
				for (int load = 0; load < CHANNEL_LOADS; ++load) {
					const int index = load * THREADS + threadIdx.x;
					channel[load] = index % packs * Pack<T>::SIZE;
					slot[load] = index / packs % GRAD_ROWS;
					matrix[load] = index / (packs * GRAD_ROWS);
					exists[load] = matrix[load] < 2;
				}
			}
		};

		__device__ void LoadChannels(const View<T>& view, const Places& places, int64_t start, int64_t lastRow, int head) {
#pragma unroll
			for (int load = 0; load < CHANNEL_LOADS; ++load) {
				const int64_t row = start + places.slot[load];
				const bool inside = places.exists[load] && row < lastRow;
				channels[load] = inside
					? Pack<T>(view.Head(places.matrix[load] ? view.read.outputGrad : view.read.query, row, head) + places.channel[load])
					: Pack<T>::Zero();
			}
		}

		/** Adds the window's tokens, scaled by their score gradients and by their attention weights. */
		__device__ void Pool(float (&pool)[TOKEN_LOADS][2][Pack<T>::SIZE]) const {
#pragma unroll
			for (int load = 0; load < TOKEN_LOADS; ++load)
#pragma unroll
				for (int slot = 0; slot < Window; ++slot) {
					// A token that a row can't read may hold anything, so it must not be multiplied by its zero score.
					const Pack<T> token = visible[load][slot] ? tokens[load][slot] : Pack<T>::Zero();
#pragma unroll
					for (int channel = 0; channel < Pack<T>::SIZE; ++channel) {
						const float value = float(token.channels[channel]);
						pool[load][0][channel] += scores[load][slot][0] * value;
						pool[load][1][channel] += scores[load][slot][1] * value;
					}
				}
		}
	};

	/**
	 * One block owns one head's weights for CHUNK memory channels, and sums their gradient over a group of rows in registers.
	 * The key weights' gradient multiplies the query with the tokens pooled by score gradient,
	 * and the value weights' gradient multiplies the output gradient with the tokens pooled by attention weight.
	 * Each warp owns `Units` pairs of a matrix and 16 of its head channels.
	 */
	template <typename T, int Window, bool Long, int Units>
	__global__ void WeightGrad(PooledRead read, float* partials, int64_t rowsPerGroup) {
		// Threads write one 16-bit row at a time and read two. Only the union lets the compiler see that both touch the same memory.
		__shared__ Pair<T> pools[2][CHUNK][GRAD_ROW_WORDS], channels[2][MAX_HEAD_WIDTH][GRAD_ROW_WORDS];
		const View<T> view(read);
		const Fragment fragment;
		const int chunks = (read.memoryWidth + CHUNK - 1) / CHUNK, headWidth = read.headWidth;
		const int firstColumn = blockIdx.x % chunks * CHUNK, head = blockIdx.x / chunks % read.heads;
		const int64_t group = blockIdx.x / (chunks * read.heads), firstRow = group * rowsPerGroup;
		const int64_t lastRow = firstRow + rowsPerGroup < read.rows ? firstRow + rowsPerGroup : read.rows;
		const int slices = (headWidth + Fragment::ROWS - 1) / Fragment::ROWS, warp = threadIdx.x / WARP;
		float sums[Units][CHUNK_PARTS][4] = {};

		using Rows = GradientRows<T, Window, Long, Units>;
		const typename Rows::Places places(headWidth);

		// Fetching the next rows while the ones before them are computed hides their latency.
		Rows buffers[2];
		buffers[0].LoadTokens(view, firstRow, lastRow, head, firstColumn, 0);
		buffers[0].LoadChannels(view, places, firstRow, lastRow, head);

		auto addRows = [&](int64_t start, Rows& current, Rows& upcoming) {
			if (start + GRAD_ROWS < lastRow) {
				upcoming.LoadTokens(view, start + GRAD_ROWS, lastRow, head, firstColumn, 0);
				upcoming.LoadChannels(view, places, start + GRAD_ROWS, lastRow, head);
			}

			float pool[Rows::TOKEN_LOADS][2][Pack<T>::SIZE] = {};
			current.Pool(pool);

			// Without these braces nvcc 12.6 drops the loop after a discarded statement along with it.
			if constexpr (Long) {
				for (int first = Window; first < read.tokens; first += Window) {
					current.LoadTokens(view, start, lastRow, head, firstColumn, first);
					current.Pool(pool);
				}
			}

#pragma unroll
			for (int load = 0; load < Rows::TOKEN_LOADS; ++load)
#pragma unroll
				for (int matrix = 0; matrix < 2; ++matrix)
#pragma unroll
					for (int i = 0; i < Pack<T>::SIZE; ++i)
						pools[matrix][Rows::Column(load) + i][Rows::Slot(load) / 2].channels[Rows::Slot(load) % 2] =
							T(pool[load][matrix][i]);
#pragma unroll
			for (int load = 0; load < Rows::CHANNEL_LOADS; ++load) {
				if (!places.exists[load])
					continue;
				const int matrix = places.matrix[load], first = places.channel[load];
#pragma unroll
				for (int i = 0; i < Pack<T>::SIZE; ++i)
					channels[matrix][first + i][places.slot[load] / 2].channels[places.slot[load] % 2] = current.channels[load].channels[i];
			}

			__syncthreads();

#pragma unroll
			for (int unit = 0; unit < Units; ++unit) {
				const int index = unit * WARPS + warp, matrix = index / slices, slice = index % slices;
				if (matrix >= 2)
					break;
				const int channel = slice * Fragment::ROWS + fragment.row;

				// The head width is a multiple of eight channels, so only the second half of a slice can lie past it.
				const bool inside = channel + 8 < headWidth;
#pragma unroll
				for (int step = 0; step < GRAD_ROWS / Fragment::DEPTH; ++step) {
					const int near = fragment.Near(step), far = fragment.Far(step);
					const uint32_t left[4] = {
						channels[matrix][channel][near].word,
						inside ? channels[matrix][channel + 8][near].word : 0,
						channels[matrix][channel][far].word,
						inside ? channels[matrix][channel + 8][far].word : 0
					};
#pragma unroll
					for (int part = 0; part < CHUNK_PARTS; ++part) {
						const Pair<T>* source = pools[matrix][part * Fragment::COLUMNS + fragment.row];
						const uint32_t right[2] = {source[near].word, source[far].word};
						Fragment::MultiplyAdd<T>(sums[unit][part], left, right);
					}
				}
			}

			__syncthreads();
		};

		for (int64_t start = firstRow; start < lastRow; start += 2 * GRAD_ROWS) {
			addRows(start, buffers[0], buffers[1]);
			if (start + GRAD_ROWS < lastRow)
				addRows(start + GRAD_ROWS, buffers[1], buffers[0]);
		}

		float* target = partials + group * 2 * view.width * read.memoryWidth;
#pragma unroll
		for (int unit = 0; unit < Units; ++unit) {
			const int index = unit * WARPS + warp, matrix = index / slices, slice = index % slices;
			if (matrix >= 2)
				break;
#pragma unroll
			for (int part = 0; part < CHUNK_PARTS; ++part) {
				const int column = firstColumn + part * Fragment::COLUMNS + fragment.Column();
				if (column >= read.memoryWidth)
					continue;
#pragma unroll
				for (int half = 0; half < 2; ++half) {
					const int channel = slice * Fragment::ROWS + fragment.row + half * 8;
					if (channel >= headWidth)
						continue;
					float* row = target + int64_t(matrix * view.width + head * headWidth + channel) * read.memoryWidth + column;
					row[0] = sums[unit][part][half * 2];
					row[1] = sums[unit][part][half * 2 + 1];
				}
			}
		}
	}

	struct PooledReads {
		PooledRead items[RocketForge::POOLED_READ_MAX_READS];
	};

	// The memory gradient kernel computes this many memory channels per block, for up to this many tokens at a time.
	constexpr int MEMORY_COLUMNS = 32, MEMORY_PARTS = MEMORY_COLUMNS / Fragment::COLUMNS, MAX_MEMORY_WINDOW = 4;
	constexpr int MEMORY_ROWS = WARPS * Fragment::ROWS;

	/** One head's queries or output gradients for a warp's rows, and what each token scales their projection by. */
	template <typename T, int Window, int Steps>
	struct HeadGradient {
		WarpRows<T, Steps * Fragment::DEPTH> channels;
		float coefficients[2][Window];

		__device__ void Load(const View<T>& view, bool values, int64_t firstRow, int head, int firstToken, const Fragment& fragment) {
			channels.Load(
				view.Head(values ? view.read.outputGrad : view.read.query, firstRow, head),
				view.width,
				view.read.rows - firstRow,
				view.read.headWidth
			);
			const float* scales = values ? view.read.attention : view.read.scoreGrad;
#pragma unroll
			for (int half = 0; half < 2; ++half) {
				const int64_t row = firstRow + fragment.row + half * 8;
#pragma unroll
				for (int slot = 0; slot < Window; ++slot) {
					const bool inside = row < view.read.rows && firstToken + slot < view.read.tokens;
					coefficients[half][slot] = inside ? scales[view.ScoreIndex(row, head, firstToken + slot)] : 0.f;
				}
			}
		}
	};

	/** One block sums every read's gradient for MEMORY_ROWS rows of MEMORY_COLUMNS memory channels. */
	template <typename T, int Window, int Steps>
	__global__ void MemoryGrad(PooledReads reads, int count, T* result) {
		using Rows = WarpRows<T, Steps * Fragment::DEPTH>;
		static_assert(Steps * Fragment::DEPTH >= MEMORY_COLUMNS);
		__shared__ alignas(16) uint32_t stagedRows[MEMORY_ROWS][Rows::WORDS];
		extern __shared__ uint4 dynamicMemory[];
		uint32_t *weights = reinterpret_cast<uint32_t*>(dynamicMemory), *staged = stagedRows[threadIdx.x / WARP * Fragment::ROWS];
		const Fragment fragment;

		// The memory's tokens past every read's are left as they are.
		int tokens = 0;
		for (int i = 0; i < count; ++i)
			tokens = max(tokens, reads.items[i].tokens);

		const int stride = reads.items[0].tokenStride, depth = reads.items[0].memoryWidth;
		const int spans = (depth + MEMORY_COLUMNS - 1) / MEMORY_COLUMNS, firstColumn = blockIdx.x % spans * MEMORY_COLUMNS;
		const int64_t rowCount = reads.items[0].rows;
		const int64_t firstRow = int64_t(blockIdx.x / spans) * MEMORY_ROWS + threadIdx.x / WARP * Fragment::ROWS;

		for (int window = 0; window < tokens; window += Window) {
			float sums[Window][MEMORY_PARTS][4] = {};

			// Even parts use the key weights and the queries, and odd ones the value weights and the output gradients.
			for (int part = 0; part < 2 * count; ++part) {
				// Every thread skips the same reads, so the block stays in step.
				if (window >= reads.items[part / 2].tokens)
					continue;

				const View<T> view(reads.items[part / 2]);
				const PooledRead& read = view.read;
				const bool values = part % 2;
				const int packs = view.width / Pack<T>::SIZE, rowWords = BankedWords(view.width);
				const T* source =
					static_cast<const T*>(read.transposedWeight) + int64_t(firstColumn) * 2 * view.width + (values ? view.width : 0);
				HeadGradient<T, Window, Steps> operand, upcoming;
				upcoming.Load(view, values, firstRow, 0, window, fragment);

				__syncthreads();

				for (int item = threadIdx.x; item < MEMORY_COLUMNS * packs; item += THREADS) {
					const int column = item / packs, pack = item % packs;
					const T* row = source + int64_t(column) * 2 * view.width;
					const Pack<T> value = firstColumn + column < depth ? Pack<T>(row + pack * Pack<T>::SIZE) : Pack<T>::Zero();
					*reinterpret_cast<uint4*>(weights + column * rowWords + pack * 4) = value.words;
				}

				__syncthreads();

				for (int head = 0; head < read.heads; ++head) {
					// Fetching a head while the one before it is computed hides its latency.
					operand = upcoming;
					if (head + 1 < read.heads)
						upcoming.Load(view, values, firstRow, head + 1, window, fragment);
					__syncwarp();
					operand.channels.ToShared(staged);
					__syncwarp();

#pragma unroll
					for (int column = 0; column < MEMORY_PARTS; ++column) {
						const uint32_t* row = weights + (column * Fragment::COLUMNS + fragment.row) * rowWords + head * read.headWidth / 2;
						float projected[4] = {};
#pragma unroll
						for (int step = 0; step < Steps; ++step) {
							if (step * Fragment::DEPTH >= read.headWidth)
								break;

							// Past the head's width the left operand is zero, so any finite weight will do for the right one.
							const int near = fragment.Near(step), far = 2 * fragment.Far(step) < read.headWidth ? near + 4 : near;
							const uint32_t right[2] = {row[near], row[far]};
							uint32_t left[4];
							Rows::ReadFragment(left, staged, step, fragment);
							Fragment::MultiplyAdd<T>(projected, left, right);
						}
#pragma unroll
						for (int slot = 0; slot < Window; ++slot)
#pragma unroll
							for (int i = 0; i < 4; ++i)
								sums[slot][column][i] += operand.coefficients[i / 2][slot] * projected[i];
					}
				}
			}

#pragma unroll
			for (int slot = 0; slot < Window; ++slot) {
				if (window + slot >= tokens)
					break;
				__syncwarp();
#pragma unroll
				for (int part = 0; part < MEMORY_PARTS; ++part)
#pragma unroll
					for (int half = 0; half < 2; ++half) {
						const float* sum = sums[slot][part] + half * 2;
						const int column = part * Fragment::COLUMNS + fragment.Column();
						Rows::WriteFragment(staged, half, column, Pair<T>(T(sum[0]), T(sum[1])), fragment);
					}

				__syncwarp();
				Rows rows;
				rows.FromShared(staged);
				T* target = result + (firstRow * stride + window + slot) * depth + firstColumn;
				rows.Store(target, int64_t(stride) * depth, rowCount - firstRow, min(MEMORY_COLUMNS, depth - firstColumn));
			}
		}
	}

	template <typename T, int Window, int Packs, bool Long, bool Backward>
	void LaunchRead(const PooledRead& read, cudaStream_t stream) {
		constexpr int BLOCK_WARPS = WARPS / Packs, ROWS = BLOCK_WARPS * Fragment::ROWS;
		const size_t scoreBytes = Long ? BLOCK_WARPS * RoundUp(read.tokens, Window) * sizeof(float) : 0;
		const size_t sharedBytes = ROWS * BankedWords(read.memoryWidth) * sizeof(uint32_t) + scoreBytes;
		const int blocks = int((read.rows + ROWS - 1) / ROWS * read.heads);
		Read<T, Window, Packs, Long, Backward><<<blocks, BLOCK_WARPS * WARP, sharedBytes, stream>>>(read);
	}

	template <typename T, int Window, bool Long>
	void LaunchRead(const PooledRead& read, cudaStream_t stream) {
		if (read.memoryWidth <= LANE_CHANNELS)
			read.outputGrad ? LaunchRead<T, Window, 1, Long, true>(read, stream) : LaunchRead<T, Window, 1, Long, false>(read, stream);
		else
			read.outputGrad ? LaunchRead<T, Window, 2, Long, true>(read, stream) : LaunchRead<T, Window, 2, Long, false>(read, stream);
	}

	template <typename T>
	void DispatchRead(const PooledRead& read, cudaStream_t stream) {
		constexpr bool LONG = true;
		static_assert(MAX_EXACT_WINDOW == 4);

		if (read.tokens == 1)
			LaunchRead<T, 1, !LONG>(read, stream);
		else if (read.tokens == 2)
			LaunchRead<T, 2, !LONG>(read, stream);
		else if (read.tokens == 3)
			LaunchRead<T, 3, !LONG>(read, stream);
		else if (read.tokens == 4)
			LaunchRead<T, 4, !LONG>(read, stream);
		else if (read.tokens <= MAX_WINDOW)
			LaunchRead<T, MAX_WINDOW, !LONG>(read, stream);
		else
			LaunchRead<T, LONG_WINDOW, LONG>(read, stream);
	}

	template <typename T, int Window, bool Long>
	void LaunchWeightGrad(const PooledRead& read, float* partials, cudaStream_t stream) {
		const int64_t groups = RocketForge::PooledReadWeightGroups(read), rowsPerGroup = (read.rows + groups - 1) / groups;
		const int blocks = int(groups * read.heads * ((read.memoryWidth + CHUNK - 1) / CHUNK));
		const int units = 2 * ((read.headWidth + Fragment::ROWS - 1) / Fragment::ROWS);
		if (units <= WARPS)
			WeightGrad<T, Window, Long, 1><<<blocks, THREADS, 0, stream>>>(read, partials, rowsPerGroup);
		else
			WeightGrad<T, Window, Long, 2><<<blocks, THREADS, 0, stream>>>(read, partials, rowsPerGroup);
	}

	template <typename T>
	void DispatchWeightGrad(const PooledRead& read, float* partials, cudaStream_t stream) {
		constexpr bool LONG = true;

		if (read.tokens == 1)
			LaunchWeightGrad<T, 1, !LONG>(read, partials, stream);
		else if (read.tokens == 2)
			LaunchWeightGrad<T, 2, !LONG>(read, partials, stream);
		else if (read.tokens == 3)
			LaunchWeightGrad<T, 3, !LONG>(read, partials, stream);
		else if (read.tokens == 4)
			LaunchWeightGrad<T, 4, !LONG>(read, partials, stream);
		else
			LaunchWeightGrad<T, LONG_WINDOW, LONG>(read, partials, stream);
	}

	template <typename T, int Window>
	void LaunchMemoryGrad(const PooledReads& reads, int count, void* result, cudaStream_t stream) {
		int width = 0, headWidth = 0;

		for (int i = 0; i < count; ++i) {
			headWidth = std::max(headWidth, reads.items[i].headWidth);
			width = std::max(width, reads.items[i].heads * reads.items[i].headWidth);
		}

		const PooledRead& read = reads.items[0];
		const size_t sharedBytes = MEMORY_COLUMNS * BankedWords(width) * sizeof(uint32_t);
		const int64_t blocks = (read.rows + MEMORY_ROWS - 1) / MEMORY_ROWS * ((read.memoryWidth + MEMORY_COLUMNS - 1) / MEMORY_COLUMNS);
		if (headWidth <= MAX_HEAD_WIDTH / 2)
			MemoryGrad<T, Window, MAX_HEAD_STEPS / 2><<<int(blocks), THREADS, sharedBytes, stream>>>(reads, count, static_cast<T*>(result));
		else
			MemoryGrad<T, Window, MAX_HEAD_STEPS><<<int(blocks), THREADS, sharedBytes, stream>>>(reads, count, static_cast<T*>(result));
	}

	template <typename T>
	void DispatchMemoryGrad(const PooledReads& reads, int count, void* result, cudaStream_t stream) {
		int tokens = 0;
		for (int i = 0; i < count; ++i)
			tokens = std::max(tokens, reads.items[i].tokens);

		if (tokens <= 2)
			LaunchMemoryGrad<T, 2>(reads, count, result, stream);
		else if (tokens == 3)
			LaunchMemoryGrad<T, 3>(reads, count, result, stream);
		else
			LaunchMemoryGrad<T, MAX_MEMORY_WINDOW>(reads, count, result, stream);
	}
}

cudaError_t RocketForge::PooledReadKernelStatus() {
	constexpr int WINDOW = 2, PACKS = 1;
	constexpr bool LONG = true, BACKWARD = true;
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Read<__half, WINDOW, PACKS, !LONG, !BACKWARD>);
}

int64_t RocketForge::PooledReadBiasGroups(const PooledRead& read) {
	const int rows = (read.memoryWidth <= LANE_CHANNELS ? WARPS : WARPS / 2) * Fragment::ROWS;
	return (read.rows + rows - 1) / rows;
}

int RocketForge::PooledReadWeightGroups(const PooledRead& read) {
	// Enough blocks to fill a large GPU, with enough rows in each that their partial sums stay small.
	constexpr int TARGET_BLOCKS = 1024, MIN_ROWS_PER_GROUP = 128;
	const int blocksPerGroup = read.heads * ((read.memoryWidth + CHUNK - 1) / CHUNK);
	const int64_t wanted = (TARGET_BLOCKS + blocksPerGroup - 1) / blocksPerGroup;
	const int64_t most = (read.rows + MIN_ROWS_PER_GROUP - 1) / MIN_ROWS_PER_GROUP;
	return int(wanted < most ? wanted : most);
}

void RocketForge::LaunchPooledRead(const PooledRead& read, cudaDataType type, cudaStream_t stream) {
	if (type == CUDA_R_16F)
		DispatchRead<__half>(read, stream);
	else
		DispatchRead<__nv_bfloat16>(read, stream);
}

void RocketForge::LaunchPooledReadWeightGrad(const PooledRead& read, float* partials, cudaDataType type, cudaStream_t stream) {
	if (type == CUDA_R_16F)
		DispatchWeightGrad<__half>(read, partials, stream);
	else
		DispatchWeightGrad<__nv_bfloat16>(read, partials, stream);
}

void RocketForge::LaunchPooledReadMemoryGrad(const PooledRead* reads, int count, void* result, cudaDataType type, cudaStream_t stream) {
	PooledReads items;
	for (int i = 0; i < count; ++i)
		items.items[i] = reads[i];
	if (type == CUDA_R_16F)
		DispatchMemoryGrad<__half>(items, count, result, stream);
	else
		DispatchMemoryGrad<__nv_bfloat16>(items, count, result, stream);
}
