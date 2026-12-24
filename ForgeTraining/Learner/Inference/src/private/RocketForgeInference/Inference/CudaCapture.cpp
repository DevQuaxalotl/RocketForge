#include <RocketForgeInference/Inference/CudaCapture.h>

#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <cuda_runtime_api.h>

bool RocketForge::EndCudaCapture(at::cuda::CUDAGraph& graph) {
	const auto stream = c10::cuda::getCurrentCUDAStream();
	cudaStreamCaptureStatus status;
	C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));

	if (status == cudaStreamCaptureStatusInvalidated) {
		// LibTorch closes its allocator and RNG scopes when a recording ends successfully on the original stream.
		// An empty replacement recording lets it close both scopes after CUDA invalidates the original.
		cudaGraph_t discarded = nullptr;
		const auto error = cudaStreamEndCapture(stream, &discarded);
		if (error == cudaErrorStreamCaptureInvalidated)
			C10_CUDA_CLEAR_ERROR();
		else
			C10_CUDA_CHECK(error);

		if (discarded)
			C10_CUDA_CHECK(cudaGraphDestroy(discarded));

		C10_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
	}

	graph.capture_end();
	return status != cudaStreamCaptureStatusInvalidated;
}

bool RocketForge::IsCudaOutOfMemory(const std::exception& error) {
	if (dynamic_cast<const c10::OutOfMemoryError*>(&error))
		return true;

	const auto* accelerator = dynamic_cast<const c10::AcceleratorError*>(&error);
	return accelerator && accelerator->get_error_code() == cudaErrorMemoryAllocation;
}

bool RocketForge::IsCudaDeviceError(const std::exception& error) {
	const auto* accelerator = dynamic_cast<const c10::AcceleratorError*>(&error);
	if (!accelerator)
		return false;

	switch (accelerator->get_error_code()) {
	case cudaErrorMemoryAllocation:
	case cudaErrorStreamCaptureUnsupported:
	case cudaErrorStreamCaptureInvalidated:
	case cudaErrorStreamCaptureMerge:
	case cudaErrorStreamCaptureUnmatched:
	case cudaErrorStreamCaptureUnjoined:
	case cudaErrorStreamCaptureIsolation:
	case cudaErrorStreamCaptureImplicit:
	case cudaErrorCapturedEvent:
	case cudaErrorStreamCaptureWrongThread:
	// A call can also refuse its arguments only because it's being captured, and the device still works after either of these.
	case cudaErrorInvalidValue:
	case cudaErrorNotSupported:
		return false;
	default:
		return true;
	}
}
#endif
