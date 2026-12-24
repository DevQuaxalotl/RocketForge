#include <gtest/gtest.h>

#include "TestSupport.h"

#ifdef RG_CUDA_SUPPORT
#include <RocketForgeInference/Inference/ExclusiveCudaStream.h>

#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>

#include <memory>
#include <shared_mutex>

namespace {
	constexpr int POOL_DRAWS = 128;
	constexpr int64_t MATRIX_SIZE = 256;

	/** How many cuBLAS and cuBLASLt workspaces LibTorch holds for the stream. */
	size_t WorkspaceCount(cudaStream_t stream) {
		size_t count = 0;

		for (auto* workspaces : {&at::cuda::cublas_handle_stream_to_workspace(), &at::cuda::cublaslt_handle_stream_to_workspace()}) {
			std::shared_lock lock(workspaces->mutex);

			for (const auto& entry : workspaces->map)
				if (std::get<1>(entry.first) == static_cast<void*>(stream))
					++count;
		}

		return count;
	}

	/** Captures a matrix product on the stream, after an eager one that gives the stream its cuBLAS workspace. */
	std::unique_ptr<at::cuda::CUDAGraph> CaptureProduct(
		const RocketForge::ExclusiveCudaStream& exclusive,
		const torch::Tensor& input,
		torch::Tensor& output
	) {
		const c10::cuda::CUDAStreamGuard guard(exclusive.Stream());
		output = torch::matmul(input, input);

		auto graph = std::make_unique<at::cuda::CUDAGraph>();
		graph->capture_begin();
		output = torch::matmul(input, input);
		graph->capture_end();

		return graph;
	}
}
#endif

TEST(ExclusiveCudaStream, NeverSharesAStream) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	const c10::DeviceIndex device = 0;
	const bool lowPriority = false;
	const bool highPriority = true;
	const RocketForge::ExclusiveCudaStream first(device, lowPriority);
	const RocketForge::ExclusiveCudaStream second(device, lowPriority);
	ASSERT_NE(first.Stream().stream(), second.Stream().stream());

	// The pool hands its streams out in turn, so enough draws cover every stream of both priorities.
	for (int i = 0; i < POOL_DRAWS; ++i) {
		ASSERT_NE(c10::cuda::getStreamFromPool(lowPriority, device).stream(), first.Stream().stream());
		ASSERT_NE(c10::cuda::getStreamFromPool(highPriority, device).stream(), first.Stream().stream());
	}
#endif
}

TEST(ExclusiveCudaStream, ReusesReleasedStreams) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	const c10::DeviceIndex device = 0;
	const bool lowPriority = false;
	cudaStream_t released = nullptr;

	{
		const RocketForge::ExclusiveCudaStream first(device, lowPriority);
		released = first.Stream().stream();
	}

	const RocketForge::ExclusiveCudaStream second(device, lowPriority);
	ASSERT_EQ(second.Stream().stream(), released);
#endif
}

TEST(ExclusiveCudaStream, ReleasingAnotherStreamsGraphKeepsThisStreamsWorkspace) {
#ifndef RG_CUDA_SUPPORT
	GTEST_SKIP() << "Built without CUDA support";
#else
	ROCKETFORGE_REQUIRE_CUDA();

	const c10::DeviceIndex device = 0;
	const bool lowPriority = false;
	const c10::cuda::CUDAGuard deviceGuard(device);
	const torch::Tensor input = torch::randn({MATRIX_SIZE, MATRIX_SIZE}, torch::Device(torch::kCUDA, device));

	auto other = std::make_unique<RocketForge::ExclusiveCudaStream>(device, lowPriority);
	const RocketForge::ExclusiveCudaStream kept(device, lowPriority);
	torch::Tensor keptOutput, otherOutput;
	const std::unique_ptr<at::cuda::CUDAGraph> keptGraph = CaptureProduct(kept, input, keptOutput);
	std::unique_ptr<at::cuda::CUDAGraph> otherGraph = CaptureProduct(*other, input, otherOutput);

	const cudaStream_t keptStream = kept.Stream().stream();
	ASSERT_GT(WorkspaceCount(keptStream), 0u);

	// Releasing the other graph releases its own stream's workspaces and leaves this one's in place.
	otherGraph.reset();
	other.reset();
	ASSERT_GT(WorkspaceCount(keptStream), 0u);

	{
		const c10::cuda::CUDAStreamGuard guard(kept.Stream());
		keptOutput.zero_();
		keptGraph->replay();
	}

	kept.Stream().synchronize();
	ASSERT_TRUE(torch::allclose(keptOutput, torch::matmul(input, input)));
#endif
}
