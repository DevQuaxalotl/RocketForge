#include "DeviceAdamUpdate.cuh"
#include <cuda_runtime.h>
#include <algorithm>

namespace {
	constexpr int BLOCK_SIZE = 256;

	__global__ void Update(
		float* parameter,
		const float* first,
		const float* second,
		int64_t count,
		const float* stepSize,
		const float* inverseRoot,
		float epsilon
	) {
		const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

		for (int64_t i = start; i < count; i += stride) {
			// LibTorch rounds each denominator operation separately and fuses the final add.
			const float denom = __fadd_rn(__fmul_rn(__fsqrt_rn(second[i]), *inverseRoot), epsilon);
			parameter[i] = __fmaf_rn(-*stepSize, __fdiv_rn(first[i], denom), parameter[i]);
		}
	}

	// Counts a step for every slot. Each correction matches LibTorch's double pow, subtraction, division and square root,
	// followed by its FP32 rounding and reciprocal.
	__global__ void BiasCorrections(
		int64_t* counts,
		int64_t slots,
		const double* rate,
		double beta1,
		double beta2,
		float* stepSizes,
		float* inverseRoots
	) {
		const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

		for (int64_t i = start; i < slots; i += stride) {
			const double count = static_cast<double>(++counts[i]);
			const double stepSize = __ddiv_rn(*rate, 1.0 - pow(beta1, count));
			const double root = __dsqrt_rn(1.0 - pow(beta2, count));
			stepSizes[i] = __double2float_rn(stepSize);
			inverseRoots[i] = __fdiv_rn(1.f, __double2float_rn(root));
		}
	}
}

cudaError_t RocketForge::DeviceAdamBiasCorrectionStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, BiasCorrections);
}

void RocketForge::LaunchDeviceAdamBiasCorrections(
	int64_t* counts,
	int64_t slots,
	const double* rate,
	double beta1,
	double beta2,
	float* stepSizes,
	float* inverseRoots,
	cudaStream_t stream
) {
	if (slots > 0) {
		const auto blocks = static_cast<unsigned int>(std::min<int64_t>((slots - 1) / BLOCK_SIZE + 1, 65535));
		BiasCorrections<<<blocks, BLOCK_SIZE, 0, stream>>>(counts, slots, rate, beta1, beta2, stepSizes, inverseRoots);
	}
}

cudaError_t RocketForge::DeviceAdamKernelStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, Update);
}

void RocketForge::LaunchDeviceAdamUpdate(
	float* parameter,
	const float* first,
	const float* second,
	int64_t count,
	const float* stepSize,
	const float* inverseRoot,
	float epsilon,
	cudaStream_t stream
) {
	if (count > 0) {
		const auto blocks = static_cast<unsigned int>(std::min<int64_t>((count - 1) / BLOCK_SIZE + 1, 65535));
		Update<<<blocks, BLOCK_SIZE, 0, stream>>>(parameter, first, second, count, stepSize, inverseRoot, epsilon);
	}
}
