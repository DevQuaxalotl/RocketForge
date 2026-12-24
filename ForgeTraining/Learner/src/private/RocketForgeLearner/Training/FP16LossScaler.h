#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>

namespace RocketForge {
	/** One scale is shared by all gradients contributing to an FP16 PPO optimizer batch. */
	class FP16LossScaler {
	public:
		float Scale() const { return _scale; }

		/**
		 * The scale as a device tensor that keeps its storage while the scale changes,
		 * so a recorded CUDA graph multiplies by the current scale on every replay.
		 */
		const torch::Tensor& ScaleTensor(const torch::Device& device);

		/** A nonfinite gradient discards the entire accumulation before any optimizer can step. */
		bool UnscaleGradients(at::TensorList parameters);

	private:
		void PlaceOn(const torch::Device& device);

		float _scale = 4096.f;
		int _finiteSteps = 0;
		torch::Tensor _overflow, _scaleTensor, _inverseScale;
	};
}
