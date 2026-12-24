#pragma once
#include <RocketForgeInference/Core/Framework.h>
#include <RLGymCPP/BasicTypes/Lists.h>

// Include torch
#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>
#include <torch/utils.h>

#define RG_NO_GRAD torch::NoGradGuard _noGradGuard

#define RG_AUTOCAST_OFF() { \
at::autocast::clear_cache(); \
at::autocast::set_autocast_enabled(at::kCUDA, false); \
}

namespace RocketForge {
	/** Scopes CUDA autocast to the requested dtype and restores the calling thread on exit. */
	class AutocastGuard {
	public:
		explicit AutocastGuard(bool enable, at::ScalarType dtype = at::kBFloat16) : _enabled(enable) {
			if (_enabled) {
				_previousType = at::autocast::get_autocast_dtype(at::kCUDA);
				_previousEnabled = at::autocast::is_autocast_enabled(at::kCUDA);

				// A temporarily disabled outer scope can still own cached weights of its original dtype.
				if (dtype != _previousType)
					at::autocast::clear_cache();
				at::autocast::set_autocast_dtype(at::kCUDA, dtype);
				at::autocast::set_autocast_enabled(at::kCUDA, true);
			}
		}

		~AutocastGuard() {
			if (_enabled) {
				at::autocast::clear_cache();
				at::autocast::set_autocast_dtype(at::kCUDA, _previousType);
				at::autocast::set_autocast_enabled(at::kCUDA, _previousEnabled);
			}
		}

		AutocastGuard(const AutocastGuard&) = delete;
		AutocastGuard& operator=(const AutocastGuard&) = delete;

	private:
		bool _enabled;
		bool _previousEnabled = false;
		at::ScalarType _previousType = at::kBFloat16;
	};
}

namespace RocketForge {
	template <typename T>
	inline torch::Tensor DIMLIST2_TO_TENSOR(const RLGC::DimList2<T>& list) {
		return torch::tensor(list.data).reshape({ (int64_t)list.size[0], (int64_t)list.size[1] });
	}

	template <typename T>
	inline std::vector<T> TENSOR_TO_VEC(torch::Tensor tensor) {
		assert(tensor.dim() == 1);
		tensor = tensor.contiguous().cpu().detach().to(torch::CppTypeToScalarType<T>());
		T* data = tensor.data_ptr<T>();
		return std::vector<T>(data, data + tensor.size(0));
	}
}
