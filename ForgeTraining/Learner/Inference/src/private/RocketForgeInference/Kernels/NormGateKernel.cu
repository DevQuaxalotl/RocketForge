#include "NormGateKernel.cuh"
#include <RocketForgeInference/Kernels/ProjectedValue.cuh>
#include <RocketForgeInference/Kernels/SwiGLUGate.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
	constexpr int WARP = 32, WARPS_PER_BLOCK = 4, THREADS = WARP * WARPS_PER_BLOCK;

	// Enough blocks to fill a large GPU, with enough rows in each that their partial sums stay small.
	constexpr int MAX_GROUPS = 2048, MIN_ROWS_PER_GROUP = 16;

	__device__ float WarpSum(float value) {
#pragma unroll
		for (int offset = WARP / 2; offset; offset /= 2)
			value += __shfl_xor_sync(0xffffffffu, value, offset);
		return value;
	}

	/** Sums over every thread of the block. A slot may be reused once the block has synchronized again. */
	__device__ float BlockSum(float value, float (&slot)[WARPS_PER_BLOCK]) {
		value = WarpSum(value);
		if (threadIdx.x % WARP == 0)
			slot[threadIdx.x / WARP] = value;
		__syncthreads();

		float total = 0.f;
#pragma unroll
		for (int warp = 0; warp < WARPS_PER_BLOCK; ++warp)
			total += slot[warp];
		return total;
	}

	/** One block owns one row at a time, and a thread owns the same `Stripes` columns of its gates and of its values. */
	template <typename T, int Stripes>
	struct Row {
		const RocketForge::NormGate& layer;
		const T* projected;
		float mean, inverseDeviation;

		__device__ Row(
			const RocketForge::NormGate& layer,
			int64_t index,
			float (&sumSlot)[WARPS_PER_BLOCK],
			float (&squareSlot)[WARPS_PER_BLOCK]
		) :
				layer(layer),
				projected(static_cast<const T*>(layer.projected) + index * 2 * layer.width) {
			const int width = layer.width;
			float sum = 0.f, squares = 0.f;
			ForEachColumn([&](int, int column) { sum += Value(column) + Value(column + width); });
			mean = BlockSum(sum, sumSlot) / (2 * width);

			// Deviations are measured from the mean, so a large shared offset doesn't cost precision.
			ForEachColumn([&](int, int column) {
				const float gate = Value(column) - mean, value = Value(column + width) - mean;
				squares += gate * gate + value * value;
			});
			inverseDeviation = 1.f / sqrtf(BlockSum(squares, squareSlot) / (2 * width) + layer.epsilon);
		}

		template <typename Function>
		__device__ void ForEachColumn(Function function) const {
#pragma unroll
			for (int stripe = 0; stripe < Stripes; ++stripe) {
				const int column = threadIdx.x + stripe * THREADS;
				if (column < layer.width)
					function(stripe, column);
			}
		}

		__device__ float Value(int channel) const {
			return ProjectionBias<T>{layer.bias, layer.fullPrecisionBias}.AddTo(projected[channel], channel);
		}

		__device__ float Normalized(int channel) const { return (Value(channel) - mean) * inverseDeviation; }

		/** The norm's output, rounded as a separate layer norm would store it. */
		__device__ float Output(float normalized, int channel) const {
			return float(T(layer.scale ? normalized * layer.scale[channel] + layer.shift[channel] : normalized));
		}

		__device__ SwiGLUGate<T> Gate(float gate, float value, int column) const {
			return {Output(gate, column), Output(value, column + layer.width)};
		}

		/** The gradient of a normalized channel, given the gradient of the norm's output. */
		__device__ float Scaled(T gradient, int channel) const {
			return layer.scale ? float(gradient) * layer.scale[channel] : float(gradient);
		}
	};

	template <typename T, int Stripes>
	__global__ void Forward(RocketForge::NormGate layer) {
		__shared__ float sumSlot[WARPS_PER_BLOCK], squareSlot[WARPS_PER_BLOCK];
		T* result = static_cast<T*>(layer.result);

		for (int64_t index = blockIdx.x; index < layer.rows; index += gridDim.x) {
			const Row<T, Stripes> row(layer, index, sumSlot, squareSlot);
			row.ForEachColumn([&](int, int column) {
				const float gate = row.Normalized(column), value = row.Normalized(column + layer.width);
				result[index * layer.width + column] = row.Gate(gate, value, column).Output();
			});
		}
	}

	/** Each thread sums its channels' parameter gradients over the block's group of rows. */
	template <typename T, int Stripes>
	__global__ void Backward(RocketForge::NormGate layer, int64_t rowsPerGroup) {
		__shared__ float sumSlot[WARPS_PER_BLOCK], squareSlot[WARPS_PER_BLOCK], gradSlot[WARPS_PER_BLOCK], projectionSlot[WARPS_PER_BLOCK];
		const int width = layer.width, channels = 2 * width;
		const int64_t first = int64_t(blockIdx.x) * rowsPerGroup;
		const int64_t last = first + rowsPerGroup < layer.rows ? first + rowsPerGroup : layer.rows;

		// The gate channel of each column comes first, then its value channel.
		float scaleSums[Stripes][2] = {}, shiftSums[Stripes][2] = {}, biasSums[Stripes][2] = {};

		for (int64_t index = first; index < last; ++index) {
			const Row<T, Stripes> row(layer, index, sumSlot, squareSlot);
			const T* outputGrad = static_cast<const T*>(layer.outputGrad) + index * width;
			T* result = static_cast<T*>(layer.result) + index * channels;
			T gradients[Stripes][2];
			float gradSum = 0.f, projection = 0.f;

			row.ForEachColumn([&](int stripe, int column) {
				const float normalized[2] = {row.Normalized(column), row.Normalized(column + width)};
				row.Gate(normalized[0], normalized[1], column)
					.Backward(float(outputGrad[column]), gradients[stripe][0], gradients[stripe][1]);
#pragma unroll
				for (int half = 0; half < 2; ++half) {
					const T gradient = gradients[stripe][half];
					const float scaled = row.Scaled(gradient, column + half * width);
					gradSum += scaled;
					projection += scaled * normalized[half];
					scaleSums[stripe][half] += float(gradient) * normalized[half];
					shiftSums[stripe][half] += float(gradient);
				}
			});

			const float meanGrad = BlockSum(gradSum, gradSlot) / channels, meanProjection = BlockSum(projection, projectionSlot) / channels;

			row.ForEachColumn([&](int stripe, int column) {
#pragma unroll
				for (int half = 0; half < 2; ++half) {
					const int channel = column + half * width;
					const float scaled = row.Scaled(gradients[stripe][half], channel);
					const T gradient = T((scaled - meanGrad - row.Normalized(channel) * meanProjection) * row.inverseDeviation);
					result[channel] = gradient;
					biasSums[stripe][half] += float(gradient);
				}
			});
		}

		float* partials = layer.partials + int64_t(blockIdx.x) * 3 * channels;
#pragma unroll
		for (int stripe = 0; stripe < Stripes; ++stripe) {
			const int column = threadIdx.x + stripe * THREADS;
			if (column >= width)
				continue;
#pragma unroll
			for (int half = 0; half < 2; ++half) {
				const int channel = column + half * width;
				partials[channel] = scaleSums[stripe][half];
				partials[channels + channel] = shiftSums[stripe][half];
				partials[2 * channels + channel] = biasSums[stripe][half];
			}
		}
	}

	template <typename T, int Stripes>
	void Launch(const RocketForge::NormGate& layer, cudaStream_t stream) {
		if (layer.outputGrad) {
			const int groups = RocketForge::NormGateGroups(layer.rows);
			Backward<T, Stripes><<<groups, THREADS, 0, stream>>>(layer, (layer.rows + groups - 1) / groups);
		} else {
			constexpr int64_t MAX_BLOCKS = 1 << 16;
			Forward<T, Stripes><<<int(layer.rows < MAX_BLOCKS ? layer.rows : MAX_BLOCKS), THREADS, 0, stream>>>(layer);
		}
	}

	template <typename T>
	void DispatchWidth(const RocketForge::NormGate& layer, cudaStream_t stream) {
		static_assert(RocketForge::NORM_GATE_MAX_WIDTH == 2 * 16 * THREADS);
		if (layer.width <= THREADS)
			Launch<T, 1>(layer, stream);
		else if (layer.width <= 2 * THREADS)
			Launch<T, 2>(layer, stream);
		else if (layer.width <= 4 * THREADS)
			Launch<T, 4>(layer, stream);
		else if (layer.width <= 8 * THREADS)
			Launch<T, 8>(layer, stream);
		else
			Launch<T, 16>(layer, stream);
	}
}

cudaError_t RocketForge::NormGateKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Forward<float, 1>);
}

int RocketForge::NormGateGroups(int64_t rows) {
	const int64_t needed = (rows + MIN_ROWS_PER_GROUP - 1) / MIN_ROWS_PER_GROUP;
	return int(needed < MAX_GROUPS ? needed : MAX_GROUPS);
}

void RocketForge::LaunchNormGate(const NormGate& layer, cudaDataType type, cudaStream_t stream) {
	if (type == CUDA_R_16F)
		DispatchWidth<__half>(layer, stream);
	else if (type == CUDA_R_16BF)
		DispatchWidth<__nv_bfloat16>(layer, stream);
	else
		DispatchWidth<float>(layer, stream);
}
