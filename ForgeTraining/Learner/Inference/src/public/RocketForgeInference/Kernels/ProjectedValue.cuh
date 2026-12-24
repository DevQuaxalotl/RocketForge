#pragma once

#include <cstdint>

namespace {
	/** The bias a projection left out, for the kernel that reads the projection to add. */
	template <typename T>
	struct ProjectionBias {
		const void* values;

		// Training reads the FP32 parameter itself. A reduced-precision inference model stores its biases in the projection's type.
		bool fullPrecision;

		/** Returns `projected` with the channel's bias added, rounded to T as a separate bias add would store it. */
		__device__ float AddTo(T projected, int64_t channel) const {
			const float value = float(projected);
			if (!values)
				return value;
			const float bias = fullPrecision ? static_cast<const float*>(values)[channel] : float(static_cast<const T*>(values)[channel]);
			return float(T(value + bias));
		}
	};
}
