#include "RowGateKernel.cuh"
#include <RocketForgeInference/Kernels/SwiGLUGate.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {
	constexpr int THREADS = 256, MAX_BLOCKS = 4096;

	template <typename T>
	__global__ void RowGate(const T* projected, T* gated, int64_t rows, int width) {
		const int64_t stride = int64_t(gridDim.x) * blockDim.x, count = rows * width;

		for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count; index += stride) {
			const T* row = projected + index / width * 2 * width;
			const int channel = int(index % width);
			gated[index] = SwiGLUGate<T>(float(row[channel]), float(row[width + channel])).Output();
		}
	}

	template <typename T>
	__global__ void RowGateBackward(const T* projected, const T* gatedGrad, T* projectedGrad, int64_t rows, int width) {
		const int64_t stride = int64_t(gridDim.x) * blockDim.x, count = rows * width;

		for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count; index += stride) {
			const int64_t gate = index / width * 2 * width + index % width, value = gate + width;
			const SwiGLUGate<T> swiglu{float(projected[gate]), float(projected[value])};
			swiglu.Backward(float(gatedGrad[index]), projectedGrad[gate], projectedGrad[value]);
		}
	}

	int Blocks(int64_t rows, int width) {
		const int64_t needed = (rows * width + THREADS - 1) / THREADS;
		return int(needed < MAX_BLOCKS ? needed : MAX_BLOCKS);
	}

	template <typename T>
	void Forward(const void* projected, void* gated, int64_t rows, int width, cudaStream_t stream) {
		RowGate<T><<<Blocks(rows, width), THREADS, 0, stream>>>(static_cast<const T*>(projected), static_cast<T*>(gated), rows, width);
	}

	template <typename T>
	void Backward(const void* projected, const void* gatedGrad, void* projectedGrad, int64_t rows, int width, cudaStream_t stream) {
		RowGateBackward<T><<<Blocks(rows, width), THREADS, 0, stream>>>(
			static_cast<const T*>(projected),
			static_cast<const T*>(gatedGrad),
			static_cast<T*>(projectedGrad),
			rows,
			width
		);
	}
}

cudaError_t ForgeTests::RowGateKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, RowGate<float>);
}

void ForgeTests::LaunchRowGate(const void* projected, void* gated, int64_t rows, int width, cudaDataType type, cudaStream_t stream) {
	if (type == CUDA_R_32F)
		Forward<float>(projected, gated, rows, width, stream);
	else if (type == CUDA_R_16F)
		Forward<__half>(projected, gated, rows, width, stream);
	else
		Forward<__nv_bfloat16>(projected, gated, rows, width, stream);
}

void ForgeTests::LaunchRowGateBackward(
	const void* projected,
	const void* gatedGrad,
	void* projectedGrad,
	int64_t rows,
	int width,
	cudaDataType type,
	cudaStream_t stream
) {
	if (type == CUDA_R_32F)
		Backward<float>(projected, gatedGrad, projectedGrad, rows, width, stream);
	else if (type == CUDA_R_16F)
		Backward<__half>(projected, gatedGrad, projectedGrad, rows, width, stream);
	else
		Backward<__nv_bfloat16>(projected, gatedGrad, projectedGrad, rows, width, stream);
}
