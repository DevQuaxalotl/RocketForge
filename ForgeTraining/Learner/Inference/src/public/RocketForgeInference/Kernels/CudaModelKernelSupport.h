#pragma once

#include <RocketForgeInference/Core/Framework.h>

#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace RocketForge {
	/** Logs once per kernel and device whether the fused kernel runs, so a fallback's lower throughput has a visible cause. */
	inline void ReportCudaModelKernel(const char* kernel, int device, const std::string& outcome) {
		static std::mutex mutex;
		static std::set<std::pair<std::string, int>> reported;
		const std::lock_guard lock(mutex);
		if (reported.emplace(kernel, device).second)
			RG_LOG("Fused CUDA " << kernel << " on device " << device << ": " << outcome);
	}
}

#if defined(RG_CUDA_SUPPORT) && defined(RG_CUDA_MODEL_KERNELS)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace RocketForge {
	/** Checks the kernel image once per device on each calling thread. */
	template <cudaError_t (*Status)()>
	bool CudaModelKernelAvailable(c10::Device device, const char* kernel) {
		// A driver can reject PTX even when the device meets its compute capability.
		thread_local c10::DeviceIndex lastDevice = -1;
		thread_local bool available = false;

		if (lastDevice != device.index()) {
			c10::cuda::CUDAGuard guard(device);
			const auto* props = at::cuda::getDeviceProperties(device.index());
			std::string outcome = "active";
			available = false;

			if (10 * props->major + props->minor < 75) {
				outcome = "needs compute capability 7.5 or newer; using LibTorch";
			} else {
				const auto status = Status();

				switch (status) {
				case cudaSuccess:
					available = true;
					break;
				case cudaErrorNoKernelImageForDevice:
				case cudaErrorInvalidDeviceFunction:
				case cudaErrorInvalidPtx:
				case cudaErrorUnsupportedPtxVersion:
				case cudaErrorJitCompilerNotFound:
#if CUDART_VERSION >= 12000
				case cudaErrorJitCompilationDisabled:
#endif
					outcome = std::string("the driver cannot load the kernel (") + cudaGetErrorName(status) + "); using LibTorch";
					cudaGetLastError();
					break;
				default:
					C10_CUDA_CHECK(status);
				}
			}

			ReportCudaModelKernel(kernel, device.index(), outcome + " (" + props->name + ")");
			lastDevice = device.index();
		}

		return available;
	}
}
#endif
