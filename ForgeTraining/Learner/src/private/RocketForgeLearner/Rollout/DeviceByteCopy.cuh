#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace RocketForge {
	/** Queries whether the driver can load the copy kernel on the active device. */
	cudaError_t DeviceByteCopyStatus();

	/**
	 * Copies bytes with a kernel on stream.
	 * Between device memory and mapped pinned host memory, this keeps the copy on the compute engine,
	 * so a graph that also runs kernels doesn't wait for a hand-off to a copy engine and back.
	 */
	void LaunchDeviceByteCopy(void* destination, const void* source, size_t bytes, cudaStream_t stream);
}
