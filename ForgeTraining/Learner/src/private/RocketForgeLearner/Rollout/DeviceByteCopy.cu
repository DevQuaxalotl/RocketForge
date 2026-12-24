#include "DeviceByteCopy.cuh"

#include <algorithm>
#include <cstdint>

namespace {
	constexpr int THREADS = 256;

	// Enough blocks to keep many PCIe reads in flight; more only adds scheduling.
	constexpr size_t MAX_BLOCKS = 128;

	template <typename Word>
	__global__ void CopyWords(Word* __restrict__ destination, const Word* __restrict__ source, size_t words) {
		const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
		for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += stride)
			destination[i] = source[i];
	}

	template <typename Word>
	void LaunchWords(void* destination, const void* source, size_t bytes, cudaStream_t stream) {
		const size_t words = bytes / sizeof(Word);
		const auto blocks = static_cast<unsigned int>(std::min((words + THREADS - 1) / THREADS, MAX_BLOCKS));
		CopyWords<Word><<<blocks, THREADS, 0, stream>>>(static_cast<Word*>(destination), static_cast<const Word*>(source), words);
	}
}

cudaError_t RocketForge::DeviceByteCopyStatus() {
	cudaFuncAttributes attributes;
	return cudaFuncGetAttributes(&attributes, CopyWords<uint4>);
}

void RocketForge::LaunchDeviceByteCopy(void* destination, const void* source, size_t bytes, cudaStream_t stream) {
	if (!bytes)
		return;

	// The widest word that divides both addresses and the length.
	const auto alignment = reinterpret_cast<uintptr_t>(destination) | reinterpret_cast<uintptr_t>(source) | bytes;

	if (alignment % sizeof(uint4) == 0)
		LaunchWords<uint4>(destination, source, bytes, stream);
	else if (alignment % sizeof(uint2) == 0)
		LaunchWords<uint2>(destination, source, bytes, stream);
	else if (alignment % sizeof(uint32_t) == 0)
		LaunchWords<uint32_t>(destination, source, bytes, stream);
	else
		LaunchWords<uint8_t>(destination, source, bytes, stream);
}
