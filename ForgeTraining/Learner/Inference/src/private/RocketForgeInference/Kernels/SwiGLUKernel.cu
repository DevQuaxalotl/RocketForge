#include "SwiGLUKernel.cuh"
#include <RocketForgeInference/Kernels/ProjectedValue.cuh>
#include <RocketForgeInference/Kernels/SwiGLUGate.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
	constexpr int WARP = 32, WARPS_PER_BLOCK = 4, THREADS = WARP * WARPS_PER_BLOCK, CHANNELS_PER_WARP = 128;

	// Enough blocks to fill a large GPU, with enough rows in each that their partial bias gradients stay small.
	constexpr int MAX_GROUPS = 2048, MIN_ROWS_PER_GROUP = 16;

	template <typename T>
	__global__ void GateForward(const T* input, ProjectionBias<T> bias, T* result, int rows, int width) {
		const int tile = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP;
		const int tilesPerRow = (width + CHANNELS_PER_WARP - 1) / CHANNELS_PER_WARP;
		const int row = tile / tilesPerRow;
		if (row >= rows)
			return;
		const int first = (tile % tilesPerRow) * CHANNELS_PER_WARP + threadIdx.x % WARP;
#pragma unroll
		for (int offset = 0; offset < CHANNELS_PER_WARP; offset += WARP) {
			const int column = first + offset;
			if (column >= width)
				continue;
			const int64_t gateIndex = int64_t(row) * 2 * width + column;
			const float gate = bias.AddTo(input[gateIndex], column);
			const float value = bias.AddTo(input[gateIndex + width], column + width);
			result[int64_t(row) * width + column] = SwiGLUGate<T>(gate, value).Output();
		}
	}

	/** One block owns a span of channels over a group of rows, so each lane can sum its channels' bias gradients in registers. */
	template <typename T>
	__global__ void GateBackward(
		const T* input,
		ProjectionBias<T> bias,
		const T* gradient,
		T* result,
		float* partials,
		int rows,
		int width,
		int rowsPerGroup
	) {
		const int spans = (width + THREADS - 1) / THREADS;
		const int group = blockIdx.x / spans;
		const int column = (blockIdx.x % spans) * THREADS + threadIdx.x;
		if (column >= width)
			return;

		const int64_t firstRow = int64_t(group) * rowsPerGroup;
		const int64_t lastRow = firstRow + rowsPerGroup < rows ? firstRow + rowsPerGroup : rows;
		float gateSum = 0.f, valueSum = 0.f;

		for (int64_t row = firstRow; row < lastRow; ++row) {
			const int64_t gateIndex = row * 2 * width + column;
			const float gate = bias.AddTo(input[gateIndex], column);
			const float value = bias.AddTo(input[gateIndex + width], column + width);
			T gateGrad, valueGrad;
			SwiGLUGate<T>(gate, value).Backward(float(gradient[row * width + column]), gateGrad, valueGrad);
			result[gateIndex] = gateGrad;
			result[gateIndex + width] = valueGrad;
			gateSum += float(gateGrad);
			valueSum += float(valueGrad);
		}

		if (partials) {
			partials[int64_t(group) * 2 * width + column] = gateSum;
			partials[int64_t(group) * 2 * width + width + column] = valueSum;
		}
	}

	template <typename T>
	void Launch(
		const void* input,
		const void* bias,
		bool fullPrecisionBias,
		const void* gradient,
		void* result,
		float* partials,
		int rows,
		int width,
		cudaStream_t stream
	) {
		const ProjectionBias<T> projectionBias{bias, fullPrecisionBias};

		if (gradient) {
			const int groups = RocketForge::SwiGLUGroups(rows);
			const int spans = (width + THREADS - 1) / THREADS;
			GateBackward<T><<<groups * spans, THREADS, 0, stream>>>(
				static_cast<const T*>(input),
				projectionBias,
				static_cast<const T*>(gradient),
				static_cast<T*>(result),
				partials,
				rows,
				width,
				(rows + groups - 1) / groups
			);
		} else {
			const int tiles = rows * ((width + CHANNELS_PER_WARP - 1) / CHANNELS_PER_WARP);
			const int blocks = (tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
			GateForward<T><<<blocks, WARP * WARPS_PER_BLOCK, 0, stream>>>(
				static_cast<const T*>(input),
				projectionBias,
				static_cast<T*>(result),
				rows,
				width
			);
		}
	}
}

cudaError_t RocketForge::SwiGLUKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, GateForward<float>);
}

int RocketForge::SwiGLUGroups(int rows) {
	const int needed = (rows + MIN_ROWS_PER_GROUP - 1) / MIN_ROWS_PER_GROUP;
	return needed < MAX_GROUPS ? needed : MAX_GROUPS;
}

void RocketForge::LaunchSwiGLU(
	const void* input,
	const void* bias,
	bool fullPrecisionBias,
	const void* gradient,
	void* result,
	float* biasGradPartials,
	int rows,
	int width,
	cudaDataType type,
	cudaStream_t stream
) {
	if (type == CUDA_R_16F)
		Launch<__half>(input, bias, fullPrecisionBias, gradient, result, biasGradPartials, rows, width, stream);
	else if (type == CUDA_R_16BF)
		Launch<__nv_bfloat16>(input, bias, fullPrecisionBias, gradient, result, biasGradPartials, rows, width, stream);
	else
		Launch<float>(input, bias, fullPrecisionBias, gradient, result, biasGradPartials, rows, width, stream);
}
