#pragma once
#include <GigaLearnInfer/Framework.h>
#include <RLGymCPP/BasicTypes/Lists.h>

// Include torch
#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>
#include <torch/utils.h>

#define RG_NO_GRAD torch::NoGradGuard _noGradGuard

#define RG_AUTOCAST_ON() { \
at::autocast::set_autocast_dtype(at::kCUDA, torch::kBFloat16); \
at::autocast::set_autocast_enabled(at::kCUDA, true); \
}

#define RG_AUTOCAST_OFF() { \
at::autocast::clear_cache(); \
at::autocast::set_autocast_enabled(at::kCUDA, false); \
}

#define RG_HALFPERC_TYPE torch::ScalarType::BFloat16

namespace GGL {
	/** Enables bf16 autocast for its lifetime when constructed with true; does nothing otherwise. */
	class AutocastGuard {
	public:
		explicit AutocastGuard(bool enable) : _enabled(enable) {
			if (_enabled)
				RG_AUTOCAST_ON();
		}

		~AutocastGuard() {
			if (_enabled)
				RG_AUTOCAST_OFF();
		}

		AutocastGuard(const AutocastGuard&) = delete;
		AutocastGuard& operator=(const AutocastGuard&) = delete;

	private:
		bool _enabled;
	};
}

namespace GGL {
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