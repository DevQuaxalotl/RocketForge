#pragma once

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDAStream.h>

namespace RocketForge {
	/**
	 * A CUDA stream that no other component uses while this object holds it, for one owner's graph captures.
	 * A captured graph keeps using the cuBLAS workspace of the stream it was captured on,
	 * and LibTorch releases that workspace whenever any graph captured on the stream is destroyed.
	 * LibTorch's shared pool hands its few streams out in turn,
	 * so on a pool stream another component's short-lived graph can release the workspace of a long-lived graph,
	 * which then writes into freed memory.
	 * Released streams go back to a private pool instead of being destroyed,
	 * because LibTorch's allocators can still record events on a stream after the tensors that used it are freed.
	 */
	class ExclusiveCudaStream {
	public:
		/** Takes a released stream of the same device and priority, or creates a non-blocking one. */
		ExclusiveCudaStream(c10::DeviceIndex device, bool highPriority);

		/** Returns the stream for another owner to take; destroy every graph captured on it first. */
		~ExclusiveCudaStream();

		ExclusiveCudaStream(const ExclusiveCudaStream&) = delete;
		ExclusiveCudaStream& operator=(const ExclusiveCudaStream&) = delete;

		c10::cuda::CUDAStream Stream() const { return _stream; }

	private:
		c10::cuda::CUDAStream _stream;
		bool _highPriority;
	};
}
#endif
