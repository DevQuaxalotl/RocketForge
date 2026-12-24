#include "BiasAddKernel.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
	constexpr int THREADS = 256, MAX_BLOCKS = 4096, VECTOR_BYTES = 16;

	template <typename T>
	struct alignas(VECTOR_BYTES) Vector {
		T values[VECTOR_BYTES / sizeof(T)];
	};

	template <typename T, typename B>
	__global__ void BiasAdd(T* values, const B* bias, int64_t rows, int width, bool vectorized) {
		const int64_t stride = int64_t(gridDim.x) * blockDim.x;
		const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;

		if (vectorized) {
			constexpr int LANES = VECTOR_BYTES / sizeof(T);
			auto* vectors = reinterpret_cast<Vector<T>*>(values);
			const int64_t count = rows * width / LANES;

			for (int64_t index = first; index < count; index += stride) {
				Vector<T> vector = vectors[index];
				const int column = int(index * LANES % width);

#pragma unroll
				for (int lane = 0; lane < LANES; ++lane)
					vector.values[lane] = T(float(vector.values[lane]) + float(bias[column + lane]));

				vectors[index] = vector;
			}

			return;
		}

		const int64_t count = rows * width;
		for (int64_t index = first; index < count; index += stride)
			values[index] = T(float(values[index]) + float(bias[index % width]));
	}

	/** Threads sum neighbouring columns, so each row's loads share cache lines. */
	template <typename T>
	__global__ void BiasGrad(const T* gradient, int64_t rows, int width, int64_t rowsPerGroup, float* partials) {
		const int64_t first = int64_t(blockIdx.x) * rowsPerGroup, last = first + rowsPerGroup < rows ? first + rowsPerGroup : rows;

		for (int column = threadIdx.x; column < width; column += blockDim.x) {
			float sum = 0.f;
#pragma unroll 4
			for (int64_t row = first; row < last; ++row)
				sum += float(gradient[row * width + column]);
			partials[int64_t(blockIdx.x) * width + column] = sum;
		}
	}

	template <typename T>
	void LaunchGrad(const void* gradient, int64_t rows, int width, float* partials, cudaStream_t stream) {
		const int groups = RocketForge::BiasGradGroups(rows);
		const int threads = width < THREADS ? width : THREADS;
		BiasGrad<T><<<groups, threads, 0, stream>>>(static_cast<const T*>(gradient), rows, width, (rows + groups - 1) / groups, partials);
	}

	template <typename T, typename B>
	void Launch(void* values, const void* bias, int64_t rows, int width, cudaStream_t stream) {
		constexpr int LANES = VECTOR_BYTES / sizeof(T);

		// A vector never crosses a row when the width is a whole number of vectors.
		const bool vectorized = width % LANES == 0 && reinterpret_cast<uintptr_t>(values) % VECTOR_BYTES == 0;
		const int64_t items = vectorized ? rows * width / LANES : rows * width;
		const int64_t needed = (items + THREADS - 1) / THREADS;
		const int blocks = int(needed < MAX_BLOCKS ? needed : MAX_BLOCKS);
		BiasAdd<T, B><<<blocks, THREADS, 0, stream>>>(static_cast<T*>(values), static_cast<const B*>(bias), rows, width, vectorized);
	}

	template <typename T>
	void LaunchFor(void* values, const void* bias, int64_t rows, int width, cudaDataType biasType, cudaStream_t stream) {
		if (biasType == CUDA_R_32F)
			Launch<T, float>(values, bias, rows, width, stream);
		else
			Launch<T, T>(values, bias, rows, width, stream);
	}
}

cudaError_t RocketForge::BiasAddKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, BiasAdd<__half, float>);
}

void RocketForge::LaunchBiasAdd(
	void* values,
	const void* bias,
	int64_t rows,
	int width,
	cudaDataType valueType,
	cudaDataType biasType,
	cudaStream_t stream
) {
	if (valueType == CUDA_R_16F)
		LaunchFor<__half>(values, bias, rows, width, biasType, stream);
	else if (valueType == CUDA_R_16BF)
		LaunchFor<__nv_bfloat16>(values, bias, rows, width, biasType, stream);
	else
		Launch<float, float>(values, bias, rows, width, stream);
}

int RocketForge::BiasGradGroups(int64_t rows) {
	constexpr int64_t MAX_GROUPS = 2048, MIN_ROWS_PER_GROUP = 16;
	const int64_t needed = (rows + MIN_ROWS_PER_GROUP - 1) / MIN_ROWS_PER_GROUP;
	return int(needed < MAX_GROUPS ? needed : MAX_GROUPS);
}

void RocketForge::LaunchBiasGrad(const void* gradient, int64_t rows, int width, float* partials, cudaDataType type, cudaStream_t stream) {
	if (type == CUDA_R_16F)
		LaunchGrad<__half>(gradient, rows, width, partials, stream);
	else if (type == CUDA_R_16BF)
		LaunchGrad<__nv_bfloat16>(gradient, rows, width, partials, stream);
	else
		LaunchGrad<float>(gradient, rows, width, partials, stream);
}
