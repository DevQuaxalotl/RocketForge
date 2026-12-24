#include "WienerAdamStep.cuh"
#include <cuda_runtime.h>
#include <algorithm>

using namespace RocketForge;

namespace {
	constexpr int BLOCK_SIZE = 256;
	constexpr int64_t MAX_BLOCKS_PER_TENSOR = 64;

	// Every operation is rounded on its own, as LibTorch's separate kernels round them.
	// Contracting any pair into an FMA would change results.
	__global__ void Directions(
		WienerDirectionBatch batch,
		const double* firstCorrections,
		const double* secondCorrections,
		const double* rate,
		float epsilon,
		float floor,
		float filteredShare
	) {
		const WienerDirectionTensor& tensor = batch.tensors[blockIdx.y];
		const float firstCorrection = __double2float_rn(firstCorrections[tensor.slot]);
		const float secondCorrection = __double2float_rn(secondCorrections[tensor.slot]);
		const float step = __double2float_rn(*rate);

		const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

		for (int64_t i = start; i < tensor.count; i += stride) {
			const float denom = __fadd_rn(__fsqrt_rn(__fdiv_rn(tensor.secondMoment[i], secondCorrection)), epsilon);
			float direction = __fdiv_rn(tensor.firstMoment[i], firstCorrection);

			switch (tensor.kind) {
			case WienerStepKind::VECTOR_WITH_GAIN:
				direction = __fmul_rn(direction, __fadd_rn(__fmul_rn(tensor.gain[i], filteredShare), floor));
				[[fallthrough]];
			case WienerStepKind::VECTOR:
			case WienerStepKind::MATRIX:
				tensor.parameter[i] = __fsub_rn(tensor.parameter[i], __fmul_rn(__fdiv_rn(direction, denom), step));
				break;
			case WienerStepKind::MATRIX_TO_FILTER:
				tensor.direction[i] = __fdiv_rn(direction, denom);
				break;
			}
		}
	}

	__global__ void Blend(WienerBlendBatch batch, const double* rate, float floor, float filteredShare) {
		const WienerBlendTensor& tensor = batch.tensors[blockIdx.y];
		const float step = __double2float_rn(*rate);
		const bool blend = tensor.ready == nullptr || *tensor.ready;

		const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

		for (int64_t i = start; i < tensor.count; i += stride) {
			float update = tensor.direction[i];

			if (blend) {
				const float filtered = __fmul_rn(__fadd_rn(tensor.filteredA[i], tensor.filteredB[i]), 0.5f);
				update = __fadd_rn(__fmul_rn(update, floor), __fmul_rn(filtered, filteredShare));
			}

			tensor.parameter[i] = __fsub_rn(tensor.parameter[i], __fmul_rn(update, step));
		}
	}

	dim3 Grid(int64_t largest, int32_t tensors) {
		const int64_t blocks = std::min<int64_t>((largest + BLOCK_SIZE - 1) / BLOCK_SIZE, MAX_BLOCKS_PER_TENSOR);
		return dim3(static_cast<unsigned int>(std::max<int64_t>(blocks, 1)), static_cast<unsigned int>(tensors));
	}
}

cudaError_t RocketForge::WienerStepKernelStatus() {
	cudaFuncAttributes attributes;
	const cudaError_t directions = cudaFuncGetAttributes(&attributes, Directions);
	return directions != cudaSuccess ? directions : cudaFuncGetAttributes(&attributes, Blend);
}

void RocketForge::LaunchWienerDirections(
	const WienerDirectionBatch& batch,
	const double* firstCorrections,
	const double* secondCorrections,
	const double* rate,
	float epsilon,
	float floor,
	float filteredShare,
	cudaStream_t stream
) {
	if (batch.size > 0)
		Directions<<<Grid(batch.largest, batch.size), BLOCK_SIZE, 0, stream>>>(
			batch,
			firstCorrections,
			secondCorrections,
			rate,
			epsilon,
			floor,
			filteredShare
		);
}

void RocketForge::LaunchWienerBlend(
	const WienerBlendBatch& batch,
	const double* rate,
	float floor,
	float filteredShare,
	cudaStream_t stream
) {
	if (batch.size > 0)
		Blend<<<Grid(batch.largest, batch.size), BLOCK_SIZE, 0, stream>>>(batch, rate, floor, filteredShare);
}
