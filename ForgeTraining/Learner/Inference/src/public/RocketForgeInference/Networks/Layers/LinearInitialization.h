#pragma once

#include <cmath>
#include <optional>
#include <torch/nn/modules/linear.h>

namespace RocketForge {
	/** Initializes a native Linear layer from an isolated CPU generator when one is supplied. */
	inline torch::nn::Linear MakeLinear(int64_t inputs, int64_t outputs, const std::optional<at::Generator>& generator) {
		if (!generator)
			return torch::nn::Linear(inputs, outputs);

		// LibTorch's Linear constructor always uses the global generator.
		// An empty output registers both parameters without drawing random numbers.
		torch::nn::Linear layer(inputs, 0);
		layer->options.out_features(outputs);
		torch::NoGradGuard noGrad;
		const double bound = 1.0 / std::sqrt(static_cast<double>(inputs));
		layer->weight.set_data(torch::empty({outputs, inputs}, layer->weight.options()).uniform_(-bound, bound, generator));
		layer->bias.set_data(torch::empty({outputs}, layer->bias.options()).uniform_(-bound, bound, generator));
		return layer;
	}
}
