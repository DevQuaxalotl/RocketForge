#include <RocketForgeInference/Inference/ExclusiveCudaStream.h>

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <map>
#include <mutex>
#include <utility>
#include <vector>

using namespace RocketForge;

namespace {
	struct ReleasedStreams {
		std::mutex mutex;
		std::map<std::pair<c10::DeviceIndex, bool>, std::vector<cudaStream_t>> byDeviceAndPriority;
	};

	// NOTE: Intentionally leaked, like the streams it holds, so owners destroyed during static teardown can still return theirs.
	ReleasedStreams& GetReleasedStreams() {
		static ReleasedStreams* released = new ReleasedStreams();
		return *released;
	}

	cudaStream_t TakeStream(c10::DeviceIndex device, bool highPriority) {
		ReleasedStreams& released = GetReleasedStreams();

		{
			std::lock_guard lock(released.mutex);
			std::vector<cudaStream_t>& streams = released.byDeviceAndPriority[{device, highPriority}];

			if (!streams.empty()) {
				const cudaStream_t stream = streams.back();
				streams.pop_back();
				return stream;
			}
		}

		const c10::cuda::CUDAGuard guard(device);
		int lowestPriority = 0, highestPriority = 0;
		C10_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lowestPriority, &highestPriority));

		cudaStream_t stream = nullptr;
		C10_CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, highPriority ? highestPriority : lowestPriority));
		return stream;
	}
}

ExclusiveCudaStream::ExclusiveCudaStream(c10::DeviceIndex device, bool highPriority) :
		_stream(c10::cuda::getStreamFromExternal(TakeStream(device, highPriority), device)),
		_highPriority(highPriority) {
}

ExclusiveCudaStream::~ExclusiveCudaStream() {
	ReleasedStreams& released = GetReleasedStreams();
	std::lock_guard lock(released.mutex);
	released.byDeviceAndPriority[{_stream.device_index(), _highPriority}].push_back(_stream.stream());
}
#endif
