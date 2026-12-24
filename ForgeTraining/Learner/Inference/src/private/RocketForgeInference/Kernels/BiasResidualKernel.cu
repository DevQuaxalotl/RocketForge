#include "BiasResidualKernel.cuh"
#include <RocketForgeInference/Kernels/ProjectedValue.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
	constexpr int THREADS = 256, MAX_BLOCKS = 1024;

	template <typename T>
	__global__ void BiasResidual(
		const T* projected,
		ProjectionBias<T> bias,
		const T* residual,
		T* result,
		int64_t rows,
		int width,
		int64_t tokens,
		int64_t batchStride,
		int64_t tokenStride
	) {
		const int64_t count = rows * width;

		for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count; index += int64_t(gridDim.x) * blockDim.x) {
			const int64_t row = index / width;
			const int column = int(index % width);
			const int64_t residualIndex = (row / tokens) * batchStride + (row % tokens) * tokenStride + column;

			result[index] = T(float(residual[residualIndex]) + bias.AddTo(projected[index], column));
		}
	}

	template <typename T>
	void Launch(
		const void* projected,
		const void* bias,
		bool fullPrecisionBias,
		const void* residual,
		void* result,
		int64_t rows,
		int width,
		int64_t tokens,
		int64_t batchStride,
		int64_t tokenStride,
		cudaStream_t stream
	) {
		const int64_t needed = (rows * width + THREADS - 1) / THREADS;
		const int blocks = int(needed < MAX_BLOCKS ? needed : MAX_BLOCKS);
		BiasResidual<T><<<blocks, THREADS, 0, stream>>>(
			static_cast<const T*>(projected),
			ProjectionBias<T>{bias, fullPrecisionBias},
			static_cast<const T*>(residual),
			static_cast<T*>(result),
			rows,
			width,
			tokens,
			batchStride,
			tokenStride
		);
	}
}

cudaError_t RocketForge::BiasResidualKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, BiasResidual<float>);
}

void RocketForge::LaunchBiasResidual(
	const void* projected,
	const void* bias,
	bool fullPrecisionBias,
	const void* residual,
	void* result,
	int64_t rows,
	int width,
	int64_t tokens,
	int64_t batchStride,
	int64_t tokenStride,
	cudaDataType type,
	cudaStream_t stream
) {
	if (type == CUDA_R_16F)
		Launch<__half>(projected, bias, fullPrecisionBias, residual, result, rows, width, tokens, batchStride, tokenStride, stream);
	else if (type == CUDA_R_16BF)
		Launch<__nv_bfloat16>(projected, bias, fullPrecisionBias, residual, result, rows, width, tokens, batchStride, tokenStride, stream);
	else
		Launch<float>(projected, bias, fullPrecisionBias, residual, result, rows, width, tokens, batchStride, tokenStride, stream);
}
