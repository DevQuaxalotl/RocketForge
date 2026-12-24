#include "GatedProductKernel.cuh"
#include <RocketForgeInference/Kernels/ProjectedValue.cuh>
#include <RocketForgeInference/Kernels/SwiGLUGate.cuh>
#include <RocketForgeInference/Kernels/TensorCore.cuh>
#include <cstdint>

namespace {
	// One block computes a ROWS x COLUMNS tile of the product, and each warp owns WARP_ROWS of its rows.
	constexpr int ROWS = RocketForge::GATED_PRODUCT_TILE_ROWS, COLUMNS = 128;
	constexpr int WARP = 32, WARPS = 8, THREADS = WARP * WARPS, WARP_ROWS = ROWS / WARPS;

	// Caps the registers so that two blocks share a processor, and one computes while the other waits for memory.
	constexpr int RESIDENT_BLOCKS = 2;

	constexpr int FRAGMENTS = COLUMNS / Fragment::COLUMNS;
	static_assert(WARP_ROWS == Fragment::ROWS);

	// The operands pass through shared memory DEPTH inner channels at a time.
	constexpr int DEPTH = 32, ROW_WORDS = BankedWords(DEPTH);

	// Global memory is read and written eight channels at a time.
	constexpr int PACK = RocketForge::GATED_PRODUCT_CHANNEL_MULTIPLE;
	static_assert(PACK == Pack<__half>::SIZE);

	template <typename T>
	struct Tile {
		union {
			// One stage's operands are multiplied while the next stage's arrive. The left rows come first.
			uint32_t operands[2][ROWS + COLUMNS][ROW_WORDS];
			T product[ROWS][COLUMNS];
			float sums[THREADS][2 * PACK];
			uint4 alignment;
		};
	};

	/** Loads channels `channel` onwards of a row, or zeros past its end. A null row is all zeros. */
	template <typename T>
	__device__ uint4 LoadChannels(const T* row, int channel, int width) {
		return row && channel < width ? *reinterpret_cast<const uint4*>(row + channel) : make_uint4(0, 0, 0, 0);
	}

	/**
	 * Leaves the product of the tile's left rows and right rows in `tile.product`, rounded to T.
	 * `leftRow` and `rightRow` return a row's channels, or null for a row outside the matrices.
	 */
	template <typename T, typename Left, typename Right>
	__device__ void Multiply(Tile<T>& tile, Left leftRow, Right rightRow, int depth) {
		constexpr int PACKS = DEPTH / PACK, LOADS = (ROWS + COLUMNS) * PACKS / THREADS;
		const Fragment fragment;
		const int thread = threadIdx.x, firstRow = thread / WARP * WARP_ROWS + fragment.row;
		float sums[FRAGMENTS][4] = {};
		uint4 arriving[LOADS];

		auto fetch = [&](int first) {
#pragma unroll
			for (int load = 0; load < LOADS; ++load) {
				const int index = load * THREADS + thread, row = index / PACKS;
				arriving[load] = LoadChannels(row < ROWS ? leftRow(row) : rightRow(row - ROWS), first + index % PACKS * PACK, depth);
			}
		};

		auto publish = [&](int buffer) {
#pragma unroll
			for (int load = 0; load < LOADS; ++load) {
				const int index = load * THREADS + thread;
				*reinterpret_cast<uint4*>(&tile.operands[buffer][index / PACKS][index % PACKS * 4]) = arriving[load];
			}

			__syncthreads();
		};

		fetch(0);
		publish(0);

		for (int first = 0, buffer = 0; first < depth; first += DEPTH, buffer ^= 1) {
			const bool more = first + DEPTH < depth;
			if (more)
				fetch(first + DEPTH);

			const auto& operands = tile.operands[buffer];
#pragma unroll
			for (int step = 0; step < DEPTH / Fragment::DEPTH; ++step) {
				const int near = fragment.Near(step), far = fragment.Far(step);
				const uint32_t left[4] =
					{operands[firstRow][near], operands[firstRow + 8][near], operands[firstRow][far], operands[firstRow + 8][far]};
#pragma unroll
				for (int i = 0; i < FRAGMENTS; ++i) {
					const uint32_t* source = operands[ROWS + i * Fragment::COLUMNS + fragment.row];
					const uint32_t right[2] = {source[near], source[far]};
					Fragment::MultiplyAdd<T>(sums[i], left, right);
				}
			}

			if (more)
				publish(buffer ^ 1);
		}

		__syncthreads();
#pragma unroll
		for (int i = 0; i < FRAGMENTS; ++i) {
			const int column = i * Fragment::COLUMNS + fragment.Column();
			tile.product[firstRow][column] = T(sums[i][0]);
			tile.product[firstRow][column + 1] = T(sums[i][1]);
			tile.product[firstRow + 8][column] = T(sums[i][2]);
			tile.product[firstRow + 8][column + 1] = T(sums[i][3]);
		}

		__syncthreads();
	}

	/** A tile's columns are half gate channels and half their value channels. */
	template <typename T>
	__global__ __launch_bounds__(
		THREADS,
		RESIDENT_BLOCKS
	) void Forward(const T* input, const T* weight, ProjectionBias<T> bias, T* projected, T* result, int64_t rows, int width, int depth) {
		__shared__ Tile<T> tile;
		constexpr int HIDDEN = COLUMNS / 2, PACKS = HIDDEN / PACK;
		const int spans = (width + HIDDEN - 1) / HIDDEN;
		const int64_t firstRow = int64_t(blockIdx.x / spans) * ROWS;
		const int firstChannel = int(blockIdx.x % spans) * HIDDEN;

		Multiply<T>(
			tile,
			[&](int row) { return firstRow + row < rows ? input + (firstRow + row) * depth : nullptr; },
			[&](int column) {
				const int channel = firstChannel + column % HIDDEN;
				return channel < width ? weight + int64_t(column < HIDDEN ? channel : channel + width) * depth : nullptr;
			},
			depth
		);

		const int column = int(threadIdx.x % PACKS) * PACK, channel = firstChannel + column;
		if (channel >= width)
			return;

		for (int row = threadIdx.x / PACKS; row < ROWS && firstRow + row < rows; row += THREADS / PACKS) {
			const Pack<T> gates(&tile.product[row][column]), values(&tile.product[row][column + HIDDEN]);
			Pack<T> gated;
#pragma unroll
			for (int i = 0; i < PACK; ++i)
				gated.channels[i] =
					SwiGLUGate<T>(bias.AddTo(gates.channels[i], channel + i), bias.AddTo(values.channels[i], width + channel + i)).Output();

			const int64_t index = (firstRow + row) * width + channel;
			gated.Store(result + index);

			if (projected) {
				T* target = projected + (firstRow + row) * 2 * width + channel;
				gates.Store(target);
				values.Store(target + width);
			}
		}
	}

	template <typename T>
	__global__ __launch_bounds__(THREADS, RESIDENT_BLOCKS) void Backward(
		const T* outputGrad,
		const T* weight,
		const T* projected,
		ProjectionBias<T> bias,
		T* result,
		float* partials,
		int64_t rows,
		int width,
		int depth
	) {
		__shared__ Tile<T> tile;
		constexpr int PACKS = COLUMNS / PACK;
		const int spans = (width + COLUMNS - 1) / COLUMNS;
		const int64_t group = blockIdx.x / spans, firstRow = group * ROWS;
		const int firstChannel = int(blockIdx.x % spans) * COLUMNS;

		Multiply<T>(
			tile,
			[&](int row) { return firstRow + row < rows ? outputGrad + (firstRow + row) * depth : nullptr; },
			[&](int column) { return firstChannel + column < width ? weight + int64_t(firstChannel + column) * depth : nullptr; },
			depth
		);

		const int pack = threadIdx.x % PACKS, column = pack * PACK, channel = firstChannel + column;
		float sums[2 * PACK] = {};

		if (channel < width) {
			for (int row = threadIdx.x / PACKS; row < ROWS && firstRow + row < rows; row += THREADS / PACKS) {
				const int64_t index = (firstRow + row) * 2 * width + channel;
				const Pack<T> upstream(&tile.product[row][column]);
				Pack<T> gates(projected + index), values(projected + index + width);
#pragma unroll
				for (int i = 0; i < PACK; ++i) {
					const SwiGLUGate<T> gate(
						bias.AddTo(gates.channels[i], channel + i),
						bias.AddTo(values.channels[i], width + channel + i)
					);
					gate.Backward(float(upstream.channels[i]), gates.channels[i], values.channels[i]);
					sums[i] += float(gates.channels[i]);
					sums[PACK + i] += float(values.channels[i]);
				}

				gates.Store(result + index);
				values.Store(result + index + width);
			}
		}

		__syncthreads();
#pragma unroll
		for (int i = 0; i < 2 * PACK; ++i)
			tile.sums[threadIdx.x][i] = sums[i];
		__syncthreads();

		// Every PACKS-th thread summed the same channels over other rows.
		if (channel >= width || int(threadIdx.x) >= 2 * PACK * PACKS)
			return;
		const int sum = threadIdx.x / PACKS;
		float total = 0.f;
		for (int thread = pack; thread < THREADS; thread += PACKS)
			total += tile.sums[thread][sum];
		partials[group * 2 * width + (sum < PACK ? 0 : width) + channel + sum % PACK] = total;
	}

	template <typename T>
	void Launch(const RocketForge::GatedProduct& product, cudaStream_t stream) {
		const ProjectionBias<T> bias{product.bias, product.fullPrecisionBias};
		const int64_t tileRows = RocketForge::GatedProductGroups(product.rows);

		if (product.biasGradPartials)
			Backward<T><<<int(tileRows * ((product.width + COLUMNS - 1) / COLUMNS)), THREADS, 0, stream>>>(
				static_cast<const T*>(product.input),
				static_cast<const T*>(product.weight),
				static_cast<const T*>(product.projected),
				bias,
				static_cast<T*>(product.result),
				product.biasGradPartials,
				product.rows,
				product.width,
				product.depth
			);
		else
			Forward<T><<<int(tileRows * ((2 * product.width + COLUMNS - 1) / COLUMNS)), THREADS, 0, stream>>>(
				static_cast<const T*>(product.input),
				static_cast<const T*>(product.weight),
				bias,
				static_cast<T*>(product.projected),
				static_cast<T*>(product.result),
				product.rows,
				product.width,
				product.depth
			);
	}
}

cudaError_t RocketForge::GatedProductKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Forward<__half>);
}

void RocketForge::LaunchGatedProduct(const GatedProduct& product, cudaDataType type, cudaStream_t stream) {
	if (type == CUDA_R_16F)
		Launch<__half>(product, stream);
	else
		Launch<__nv_bfloat16>(product, stream);
}
