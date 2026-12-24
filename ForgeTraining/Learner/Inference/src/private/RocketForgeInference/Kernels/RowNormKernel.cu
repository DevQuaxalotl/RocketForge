#include "RowNormKernel.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
	constexpr int WARP = 32, WARPS_PER_BLOCK = 4;

	// The backward pass sums the gradients of the scale, the shift and the residual.
	constexpr int PARTIALS = 3;

	// Enough blocks to fill a large GPU, with enough rows in each that their partial sums stay small.
	constexpr int MAX_GROUPS = 4096, MIN_ROWS_PER_GROUP = 16;

	__device__ float WarpSum(float value) {
#pragma unroll
		for (int offset = WARP / 2; offset; offset /= 2)
			value += __shfl_xor_sync(0xffffffffu, value, offset);
		return value;
	}

	/** Where the rows of one tensor are, and where the backward pass writes their contiguous gradient. */
	template <typename T>
	struct StridedRows {
		const T *input, *residualGrad;
		T* grad;
		int64_t count, tokens, batchStride, tokenStride;
		int width;

		struct Row {
			const T *input, *residualGrad;
			T* grad;
		};

		__device__ Row At(int64_t row) const {
			return {
				input + (row / tokens) * batchStride + (row % tokens) * tokenStride,
				residualGrad ? residualGrad + row * width : nullptr,
				grad + row * width
			};
		}
	};

	/** The same for tokens that are spread over several tensors. */
	template <typename T>
	struct GroupedRows {
		using Row = typename StridedRows<T>::Row;
		RocketForge::TokenGroups groups;
		int64_t count, tokens;
		int width;

		__host__ explicit GroupedRows(const RocketForge::TokenGroups& groups) : groups(groups), tokens(0), width(groups.width) {
			for (int i = 0; i < groups.count; ++i)
				tokens += groups.groups[i].tokens;
			count = groups.batch * tokens;
		}

		__device__ Row At(int64_t row) const {
			int token = int(row % tokens), index = 0;
			while (token >= groups.groups[index].tokens)
				token -= groups.groups[index++].tokens;

			const RocketForge::TokenGroups::Group& group = groups.groups[index];
			const int64_t start = (row / tokens * group.tokens + token) * width;
			const T* residual = static_cast<const T*>(groups.firstResidualGrad);
			return {
				static_cast<const T*>(group.data) + start,
				index == 0 && residual ? residual + start : nullptr,
				static_cast<T*>(group.grad) + start
			};
		}
	};

	/** One warp owns one row. Deviations are measured from the mean, so a large shared offset doesn't cost precision. */
	struct Statistics {
		float mean, inverseDeviation;
	};

	template <typename T>
	__device__ Statistics Measure(const T* row, int lane, int width, float epsilon) {
		float sum = 0.f, squares = 0.f;
		for (int column = lane; column < width; column += WARP)
			sum += float(row[column]);
		const float mean = WarpSum(sum) / width;

		for (int column = lane; column < width; column += WARP) {
			const float deviation = float(row[column]) - mean;
			squares += deviation * deviation;
		}

		return {mean, 1.f / sqrtf(WarpSum(squares) / width + epsilon)};
	}

	template <typename T, typename Rows>
	__global__ void Forward(Rows rows, const float* scale, const float* shift, float epsilon, T* result) {
		const int lane = threadIdx.x % WARP;
		const int64_t stride = int64_t(gridDim.x) * WARPS_PER_BLOCK;

		for (int64_t row = int64_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP; row < rows.count; row += stride) {
			const T* source = rows.At(row).input;
			T* target = result + row * rows.width;
			const Statistics statistics = Measure(source, lane, rows.width, epsilon);

			for (int column = lane; column < rows.width; column += WARP) {
				const float normalized = (float(source[column]) - statistics.mean) * statistics.inverseDeviation;
				target[column] = T(scale ? normalized * scale[column] + shift[column] : normalized);
			}
		}
	}

	template <typename T, typename Rows>
	__global__ void Backward(Rows rows, const T* outputGrad, const float* scale, float epsilon, float* partials, int64_t rowsPerGroup) {
		// Each warp sums its own rows, and the block merges the sums at the end.
		extern __shared__ float sums[];
		const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP, width = rows.width;
		float* warpSums = sums + warp * PARTIALS * width;

		if (partials)
			for (int column = lane; column < width; column += WARP)
				warpSums[column] = warpSums[width + column] = warpSums[2 * width + column] = 0.f;

		const int64_t first = int64_t(blockIdx.x) * rowsPerGroup;
		const int64_t last = first + rowsPerGroup < rows.count ? first + rowsPerGroup : rows.count;

		for (int64_t row = first + warp; row < last; row += WARPS_PER_BLOCK) {
			const typename Rows::Row place = rows.At(row);
			const T *source = place.input, *gradient = outputGrad + row * width;
			const Statistics statistics = Measure(source, lane, width, epsilon);
			float gradSum = 0.f, projection = 0.f;

			for (int column = lane; column < width; column += WARP) {
				const float normalized = (float(source[column]) - statistics.mean) * statistics.inverseDeviation;
				const float upstream = float(gradient[column]);
				const float grad = scale ? upstream * scale[column] : upstream;
				gradSum += grad;
				projection += grad * normalized;

				if (partials) {
					warpSums[column] += upstream * normalized;
					warpSums[width + column] += upstream;
				}
			}

			const float meanGrad = WarpSum(gradSum) / width, meanProjection = WarpSum(projection) / width;

			for (int column = lane; column < width; column += WARP) {
				const float normalized = (float(source[column]) - statistics.mean) * statistics.inverseDeviation;
				const float upstream = float(gradient[column]);
				const float grad = scale ? upstream * scale[column] : upstream;
				const T inputGrad = T((grad - meanGrad - normalized * meanProjection) * statistics.inverseDeviation);

				if (!place.residualGrad) {
					place.grad[column] = inputGrad;
					continue;
				}

				const float residual = float(place.residualGrad[column]);
				place.grad[column] = T(residual + float(inputGrad));
				if (partials)
					warpSums[2 * width + column] += residual;
			}
		}

		if (!partials)
			return;
		__syncthreads();

		for (int column = threadIdx.x; column < PARTIALS * width; column += blockDim.x) {
			float total = 0.f;
#pragma unroll
			for (int other = 0; other < WARPS_PER_BLOCK; ++other)
				total += sums[other * PARTIALS * width + column];
			partials[int64_t(blockIdx.x) * PARTIALS * width + column] = total;
		}
	}

	template <typename T>
	StridedRows<T> Layout(const RocketForge::NormRows& input) {
		return {
			static_cast<const T*>(input.data),
			nullptr,
			nullptr,
			input.rows,
			input.tokens,
			input.batchStride,
			input.tokenStride,
			input.width
		};
	}

	template <typename T, typename Rows>
	void LaunchForward(const Rows& rows, const float* scale, const float* shift, float epsilon, void* result, cudaStream_t stream) {
		constexpr int64_t MAX_BLOCKS = 1 << 16;
		const int64_t needed = (rows.count + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
		const int blocks = int(needed < MAX_BLOCKS ? needed : MAX_BLOCKS);
		Forward<T><<<blocks, WARP * WARPS_PER_BLOCK, 0, stream>>>(rows, scale, shift, epsilon, static_cast<T*>(result));
	}

	template <typename T, typename Rows>
	void LaunchBackward(const Rows& rows, const void* outputGrad, const float* scale, float epsilon, float* partials, cudaStream_t stream) {
		const int groups = RocketForge::RowNormGroups(rows.count);
		const size_t sharedBytes = partials ? WARPS_PER_BLOCK * PARTIALS * rows.width * sizeof(float) : 0;
		Backward<T><<<groups, WARP * WARPS_PER_BLOCK, sharedBytes, stream>>>(
			rows,
			static_cast<const T*>(outputGrad),
			scale,
			epsilon,
			partials,
			(rows.count + groups - 1) / groups
		);
	}

	/** Calls `run` with a value of the element type. */
	template <typename Run>
	void Dispatch(cudaDataType type, Run run) {
		if (type == CUDA_R_16F)
			run(__half());
		else if (type == CUDA_R_16BF)
			run(__nv_bfloat16());
		else
			run(0.f);
	}
}

cudaError_t RocketForge::RowNormKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Forward<float, StridedRows<float>>);
}

int RocketForge::RowNormGroups(int64_t rows) {
	const int64_t needed = (rows + MIN_ROWS_PER_GROUP - 1) / MIN_ROWS_PER_GROUP;
	return int(needed < MAX_GROUPS ? needed : MAX_GROUPS);
}

void RocketForge::LaunchRowNorm(
	const NormRows& input,
	const float* scale,
	const float* shift,
	float epsilon,
	void* result,
	cudaDataType type,
	cudaStream_t stream
) {
	Dispatch(type, [&](auto element) {
		LaunchForward<decltype(element)>(Layout<decltype(element)>(input), scale, shift, epsilon, result, stream);
	});
}

void RocketForge::LaunchRowNormBackward(
	const NormRows& input,
	const void* outputGrad,
	const void* residualGrad,
	const float* scale,
	float epsilon,
	void* result,
	float* partials,
	cudaDataType type,
	cudaStream_t stream
) {
	Dispatch(type, [&](auto element) {
		using T = decltype(element);
		StridedRows<T> rows = Layout<T>(input);
		rows.residualGrad = static_cast<const T*>(residualGrad);
		rows.grad = static_cast<T*>(result);
		LaunchBackward<T>(rows, outputGrad, scale, epsilon, partials, stream);
	});
}

void RocketForge::LaunchTokenNorm(const TokenGroups& groups, float epsilon, void* result, cudaDataType type, cudaStream_t stream) {
	Dispatch(type, [&](auto element) {
		LaunchForward<decltype(element)>(GroupedRows<decltype(element)>(groups), nullptr, nullptr, epsilon, result, stream);
	});
}

void RocketForge::LaunchTokenNormBackward(
	const TokenGroups& groups,
	const void* outputGrad,
	float epsilon,
	cudaDataType type,
	cudaStream_t stream
) {
	Dispatch(type, [&](auto element) {
		LaunchBackward<decltype(element)>(GroupedRows<decltype(element)>(groups), outputGrad, nullptr, epsilon, nullptr, stream);
	});
}
