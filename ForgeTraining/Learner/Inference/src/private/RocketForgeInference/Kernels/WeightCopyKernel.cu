#include "WeightCopyKernel.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

using RocketForge::WeightCopy;

namespace {
	// A block copies a square tile of a matrix to transpose, and as many consecutive values of any other.
	constexpr int VALUES = RocketForge::WEIGHT_COPY_VALUES, THREADS = 256, TILE = 64;
	constexpr int BLOCK_VALUES = TILE * TILE, LOADS = BLOCK_VALUES / (THREADS * VALUES);

	struct Copies {
		WeightCopy items[RocketForge::WEIGHT_COPY_MAX_COUNT];

		// Copy `i` takes the blocks from firstBlock[i] up to firstBlock[i + 1].
		int firstBlock[RocketForge::WEIGHT_COPY_MAX_COUNT + 1];
	};

	__host__ __device__ int Tiles(int size) {
		return (size + TILE - 1) / TILE;
	}

	int Blocks(const WeightCopy& copy) {
		return copy.transpose ? Tiles(copy.rows) * Tiles(copy.columns) : (copy.rows * copy.columns + BLOCK_VALUES - 1) / BLOCK_VALUES;
	}

	/** Consecutive values that move with one memory access. */
	template <typename T>
	struct alignas(VALUES * sizeof(T)) Vector {
		T values[VALUES];
	};

	/** Converts up to VALUES values. `source` must be aligned for a whole vector when there are that many. */
	template <typename T>
	__device__ Vector<T> Convert(const float* source, int count) {
		Vector<T> result;

		if (count >= VALUES) {
			const float4 values = *reinterpret_cast<const float4*>(source);
			result = {T(values.x), T(values.y), T(values.z), T(values.w)};
		} else {
#pragma unroll
			for (int i = 0; i < VALUES; ++i)
				result.values[i] = T(i < count ? source[i] : 0.f);
		}

		return result;
	}

	template <typename T>
	__device__ void Store(T* target, const Vector<T>& vector, int count) {
		if (count >= VALUES) {
			*reinterpret_cast<Vector<T>*>(target) = vector;
		} else {
			for (int i = 0; i < count; ++i)
				target[i] = vector.values[i];
		}
	}

	template <typename T>
	__global__ void Copy(const __grid_constant__ Copies copies) {
		__shared__ alignas(16) T tile[TILE][TILE];
		int index = 0;
		while (int(blockIdx.x) >= copies.firstBlock[index + 1])
			++index;

		const WeightCopy& copy = copies.items[index];
		T* target = static_cast<T*>(copy.target);
		const int block = int(blockIdx.x) - copies.firstBlock[index];

		if (!copy.transpose) {
#pragma unroll
			for (int load = 0; load < LOADS; ++load) {
				const int first = block * BLOCK_VALUES + (load * THREADS + threadIdx.x) * VALUES, count = copy.rows * copy.columns - first;
				if (count > 0)
					Store(target + first, Convert<T>(copy.source + first, count), count);
			}

			return;
		}

		const int tileRow = block / Tiles(copy.columns) * TILE, tileColumn = block % Tiles(copy.columns) * TILE;
#pragma unroll
		for (int load = 0; load < LOADS; ++load) {
			const int offset = (load * THREADS + threadIdx.x) * VALUES, row = offset / TILE, column = offset % TILE;
			const int count = copy.columns - tileColumn - column;
			if (tileRow + row >= copy.rows || count <= 0)
				continue;

			const Vector<T> vector = Convert<T>(copy.source + (tileRow + row) * copy.columns + tileColumn + column, count);
#pragma unroll
			for (int i = 0; i < VALUES; ++i)
				tile[column + i][row] = vector.values[i];
		}

		__syncthreads();
#pragma unroll
		for (int load = 0; load < LOADS; ++load) {
			const int offset = (load * THREADS + threadIdx.x) * VALUES, column = offset / TILE, row = offset % TILE;
			const int count = copy.rows - tileRow - row;
			if (tileColumn + column < copy.columns && count > 0)
				Store(
					target + (tileColumn + column) * copy.rows + tileRow + row,
					*reinterpret_cast<const Vector<T>*>(&tile[column][row]),
					count
				);
		}
	}
}

cudaError_t RocketForge::WeightCopyKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Copy<__half>);
}

void RocketForge::LaunchWeightCopies(const WeightCopy* copies, int count, cudaDataType type, cudaStream_t stream) {
	Copies parameters;
	int blocks = 0;

	for (int i = 0; i < count; ++i) {
		parameters.items[i] = copies[i];
		parameters.firstBlock[i] = blocks;
		blocks += Blocks(copies[i]);
	}

	parameters.firstBlock[count] = blocks;
	if (type == CUDA_R_16F)
		Copy<__half><<<blocks, THREADS, 0, stream>>>(parameters);
	else
		Copy<__nv_bfloat16><<<blocks, THREADS, 0, stream>>>(parameters);
}
