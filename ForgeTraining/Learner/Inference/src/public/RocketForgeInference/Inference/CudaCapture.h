#pragma once

#ifdef RG_CUDA_SUPPORT
#include <exception>

namespace at::cuda {
	struct CUDAGraph;
}

namespace RocketForge {
	/**
	 * Ends the capture that graph.capture_begin() started, with the stream it began on still current.
	 * False when CUDA had invalidated the capture, which leaves graph with nothing worth replaying.
	 * CUDAGraph::capture_end() alone would throw then and leave LibTorch allocating as if the capture still ran.
	 */
	bool EndCudaCapture(at::cuda::CUDAGraph& graph);

	/** Whether error says that the device had too little memory left. */
	bool IsCudaOutOfMemory(const std::exception& error);

	/**
	 * Whether error, thrown while a graph was captured or replayed, says that the device itself failed.
	 * Running the same work without a graph can't recover from that, and hiding it would blame whatever uses the device next.
	 * False for work that only a capture refuses, such as reading a result back to the host, and for running out of memory.
	 */
	bool IsCudaDeviceError(const std::exception& error);
}
#endif
