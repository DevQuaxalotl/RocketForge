#pragma once

#include <RocketForgeInference/Core/FrameworkTorch.h>

#include <torch/optim/sgd.h>

namespace RocketForge {
	using MagSGDOptions = torch::optim::SGDOptions;

	/** SGD with gradients normalized to a predetermined update magnitude. */
	class MagSGD : public torch::optim::SGD {
	public:
		explicit MagSGD(std::vector<torch::Tensor> params, MagSGDOptions defaults, torch::Tensor rate = {}) :
				SGD(params, defaults),
				_rate(std::move(rate)) {}

		torch::Tensor step(LossClosure closure = nullptr) override {
			RG_NO_GRAD;

			torch::Tensor loss = {};
			if (closure != nullptr) {
				at::AutoGradMode enableGrad(true);
				loss = closure();
			}

			torch::Tensor squaredNorm;

			for (const auto& group : param_groups()) {
				for (const auto& parameter : group.params()) {
					if (!parameter.grad().defined())
						continue;
					auto sum = parameter.grad().square().sum(torch::kFloat);
					if (squaredNorm.defined())
						squaredNorm.add_(sum);
					else
						squaredNorm = std::move(sum);
				}
			}

			if (!squaredNorm.defined())
				return loss;

			const auto norm = squaredNorm.sqrt_();
			const auto divisor = torch::where(norm == 0, 1, norm);
			for (auto& group : param_groups()) {
				for (auto& parameter : group.params()) {
					if (!parameter.grad().defined())
						continue;
					if (_rate.defined())
						parameter.sub_((parameter.grad() / divisor) * _rate);
					else
						parameter.mutable_grad().div_(divisor);
				}
			}

			if (!_rate.defined())
				SGD::step();
			return loss;
		}

	private:
		torch::Tensor _rate;
	};
}
