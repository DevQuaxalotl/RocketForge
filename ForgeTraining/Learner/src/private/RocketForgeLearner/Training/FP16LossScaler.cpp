#include "FP16LossScaler.h"
#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>
#include <algorithm>

using namespace RocketForge;
using torch::Tensor;

void FP16LossScaler::PlaceOn(const torch::Device& device) {
	// The learner's device has no index, while a tensor's device always has one.
	// Comparing them directly would replace the scale on every call, and a recorded graph would keep reading the freed one.
	const bool sameDevice = _scaleTensor.defined() && _scaleTensor.device().type() == device.type() &&
		(!device.has_index() || _scaleTensor.device().index() == device.index());
	if (sameDevice)
		return;

	const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
	_overflow = torch::empty({}, options);
	_scaleTensor = torch::full({}, _scale, options);
	_inverseScale = torch::full({}, 1.f / _scale, options);
}

const Tensor& FP16LossScaler::ScaleTensor(const torch::Device& device) {
	PlaceOn(device);
	return _scaleTensor;
}

bool FP16LossScaler::UnscaleGradients(at::TensorList parameters) {
	std::vector<Tensor> gradients;
	gradients.reserve(parameters.size());
	for (const Tensor& parameter : parameters)
		if (parameter.grad().defined())
			gradients.push_back(parameter.grad());
	if (gradients.empty())
		return true;

	PlaceOn(gradients.front().device());
	_overflow.zero_();
	at::_amp_foreach_non_finite_check_and_unscale_(gradients, _overflow, _inverseScale);
	const bool finite = _overflow.item<float>() == 0;
	const float previousScale = _scale;

	if (!finite) {
		for (const Tensor& parameter : parameters)
			parameter.mutable_grad().reset();
		_scale = std::max(1.f, _scale * 0.5f);
		_finiteSteps = 0;
	} else if (++_finiteSteps == 32) {
		_scale = std::min(65536.f, _scale * 2.f);
		_finiteSteps = 0;
	}

	if (_scale != previousScale) {
		_scaleTensor.fill_(_scale);
		_inverseScale.fill_(1.f / _scale);
	}
	return finite;
}
