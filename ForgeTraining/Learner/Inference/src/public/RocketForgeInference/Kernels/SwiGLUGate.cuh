#pragma once

#include <cuda_runtime.h>

namespace {
	/** SwiGLU's gate, rounded to T at every step where LibTorch's SiLU and multiply would store a tensor. */
	template <typename T>
	struct SwiGLUGate {
		float gate, value, denominator;
		T activation;

		__device__ SwiGLUGate(float gate, float value) :
				gate(gate),
				value(value),
				denominator(1.f + expf(-gate)),
				activation(T(gate / denominator)) {}

		__device__ T Output() const { return T(float(activation) * value); }

		__device__ void Backward(float outputGrad, T& gateGrad, T& valueGrad) const {
			const float sigmoid = 1.f / denominator;
			const T upstream = T(outputGrad * value);
			gateGrad = T((float(upstream) * sigmoid) * (1.f + gate * (1.f - sigmoid)));
			valueGrad = T(outputGrad * float(activation));
		}
	};
}
