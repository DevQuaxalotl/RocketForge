#pragma once

#include "DeviceAdamUpdate.h"

#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_addcmul.h>
#include <ATen/ops/_foreach_div.h>
#include <ATen/ops/_foreach_mul.h>
#include <ATen/ops/_foreach_sqrt.h>
#include <ATen/ops/_fused_sgd.h>
#include <algorithm>
#include <type_traits>
#include <torch/optim/adam.h>
#include <torch/optim/adamw.h>

namespace RocketForge {
	/**
	 * Keeps bias-correction counters and the scheduled rate on the parameter device.
	 * The libtorch optimizer supplies its existing checkpoint format, including positional parameter remapping.
	 * Weight decay follows the base: Adam adds it to the gradient (L2), AdamW shrinks the weights.
	 * Throws for amsgrad, which it doesn't implement.
	 */
	template <typename Base, typename Options, typename ParamState>
	class DeviceAdam final : public Base {
	public:
		DeviceAdam(const std::vector<torch::Tensor>& parameters, Options options, torch::Tensor rate) :
				Base(parameters, options),
				_rate(std::move(rate)),
				_options(options) {
			TORCH_CHECK(!options.amsgrad(), "The device Adam optimizers don't support amsgrad");
			_counts = torch::zeros({static_cast<int64_t>(parameters.size())}, _rate.options().dtype(torch::kLong));
			for (const auto& parameter : parameters)
				_slots.push_back({parameter, torch::zeros_like(parameter), torch::zeros_like(parameter), _counts[_slots.size()]});
		}

		torch::Tensor step(torch::optim::Optimizer::LossClosure closure = nullptr) override {
			torch::NoGradGuard guard;
			TORCH_CHECK(!closure, "Training groups supply accumulated gradients");
			const auto active =
				std::count_if(_slots.begin(), _slots.end(), [](const Slot& slot) { return slot.parameter.grad().defined(); });
			if (!active)
				return {};

			const bool everySlot = static_cast<size_t>(active) == _slots.size();
			const auto [beta1, beta2] = _options.betas();
			const double weightDecay = _options.weight_decay();

			if (everySlot && !weightDecay && CanStepTogether()) {
				// One kernel replaces about ten single-value kernels for the count and bias corrections.
				torch::Tensor stepSizes, inverseRoots;

				if (!TryDeviceAdamBiasCorrections(_counts, _rate, beta1, beta2, stepSizes, inverseRoots)) {
					_counts.add_(1);
					const auto counts = _counts.to(torch::kDouble);
					stepSizes = (_rate / (1 - torch::pow(beta1, counts))).to(torch::kFloat);
					inverseRoots = (1 - torch::pow(beta2, counts)).sqrt().to(torch::kFloat).reciprocal();
				}

				StepTogether(beta1, beta2, stepSizes, inverseRoots);
				return {};
			}

			if (everySlot) {
				_counts.add_(1);
			} else {
				for (auto& slot : _slots)
					if (slot.parameter.grad().defined())
						slot.count.add_(1);
			}

			const auto counts = _counts.to(torch::kDouble);
			const auto rates = _rate / (1 - torch::pow(beta1, counts));
			const auto roots = (1 - torch::pow(beta2, counts)).sqrt();

			const auto decay = weightDecay && !COUPLED_DECAY ? 1 - _rate * weightDecay : torch::Tensor();
			torch::Tensor stepSizes, inverseRoots;

			for (size_t i = 0; i < _slots.size(); ++i) {
				auto& slot = _slots[i];
				auto gradient = slot.parameter.grad();
				if (!gradient.defined())
					continue;

				if (weightDecay && COUPLED_DECAY)
					gradient = gradient.add(slot.parameter, weightDecay);

				// Libtorch rounds the root to the parameter dtype before taking its reciprocal.
				const auto dtype = slot.parameter.scalar_type();

				if (!stepSizes.defined() || stepSizes.scalar_type() != dtype) {
					stepSizes = rates.to(dtype);
					inverseRoots = roots.to(dtype).reciprocal();
				}

				slot.first.mul_(beta1).add_(gradient, 1 - beta1);
				slot.second.mul_(beta2).addcmul_(gradient, gradient, 1 - beta2);
				const auto denom = slot.second.sqrt().mul_(inverseRoots[i]).add_(_options.eps());
				if (decay.defined())
					slot.parameter.mul_(decay);

				// Fused SGD with momentum and decay disabled preserves addcdiv's final scaled add at a device rate.
				const auto stepSize = stepSizes[i];
				const auto quotient = slot.first / denom;

				if (dtype == torch::kFloat && slot.parameter.is_contiguous()) {
					at::_fused_sgd_({slot.parameter}, {quotient.contiguous()}, {}, 0, 0, stepSize, 0, false, false, false);
				} else {
					// The fused kernel requires dense matching strides and a float rate.
					slot.parameter.copy_(
						torch::addcmul(slot.parameter.to(torch::kDouble), quotient.to(torch::kDouble), -stepSize.to(torch::kDouble))
					);
				}
			}

			return {};
		}

		void save(torch::serialize::OutputArchive& archive) const override {
			Base disk(this->param_groups(), _options);
			const auto counts = _counts.cpu();

			for (size_t i = 0; i < _slots.size(); ++i) {
				const auto& slot = _slots[i];
				const int64_t steps = counts.data_ptr<int64_t>()[i];
				if (!steps)
					continue;
				auto state = std::make_unique<ParamState>();
				state->step(steps);
				state->exp_avg(slot.first);
				state->exp_avg_sq(slot.second);
				disk.state()[slot.parameter.unsafeGetTensorImpl()] = std::move(state);
			}

			disk.save(archive);
		}

		void load(torch::serialize::InputArchive& archive) override {
			Base disk(this->param_groups(), _options);
			disk.load(archive);

			for (auto& slot : _slots) {
				const auto it = disk.state().find(slot.parameter.unsafeGetTensorImpl());

				if (it == disk.state().end()) {
					slot.count.zero_();
					slot.first.zero_();
					slot.second.zero_();
					continue;
				}

				const auto& state = static_cast<const ParamState&>(*it->second);
				TORCH_CHECK(
					state.step() >= 0 && state.exp_avg().sizes() == slot.parameter.sizes() &&
						state.exp_avg_sq().sizes() == slot.parameter.sizes(),
					"Invalid Adam moments"
				);
				slot.count.fill_(state.step());
				slot.first.copy_(state.exp_avg());
				slot.second.copy_(state.exp_avg_sq());
			}
		}

	private:
		static constexpr bool COUPLED_DECAY = std::is_same_v<Base, torch::optim::Adam>;

		/** True when every parameter is a contiguous float tensor on the rate's device, so StepTogether can batch them. */
		bool CanStepTogether() const {
			return std::all_of(_slots.begin(), _slots.end(), [&](const Slot& slot) {
				return slot.parameter.scalar_type() == torch::kFloat && slot.parameter.is_contiguous() &&
					slot.parameter.device() == _rate.device();
			});
		}

		/** Batches the moment updates and reads each slot's FP32 bias corrections on the device, which keeps graph replay right. */
		void StepTogether(double beta1, double beta2, const torch::Tensor& stepSizes, const torch::Tensor& inverseRoots) {
			std::vector<torch::Tensor> parameters, gradients, firsts, seconds;

			for (const Slot& slot : _slots) {
				parameters.push_back(slot.parameter);
				gradients.push_back(slot.parameter.grad());
				firsts.push_back(slot.first);
				seconds.push_back(slot.second);
			}

			at::_foreach_mul_(firsts, beta1);
			at::_foreach_add_(firsts, gradients, 1 - beta1);
			at::_foreach_mul_(seconds, beta2);
			at::_foreach_addcmul_(seconds, gradients, gradients, 1 - beta2);

			if (TryDeviceAdamUpdate(parameters, firsts, seconds, stepSizes, inverseRoots, _options.eps()))
				return;

			std::vector<torch::Tensor> denoms = at::_foreach_sqrt(seconds);
			at::_foreach_mul_(denoms, inverseRoots.unbind());
			at::_foreach_add_(denoms, _options.eps());
			const std::vector<torch::Tensor> quotients = at::_foreach_div(firsts, denoms);

			// As in step(), fused SGD with momentum and decay disabled is addcdiv's final scaled add at a device rate.
			for (size_t i = 0; i < parameters.size(); ++i)
				at::_fused_sgd_({parameters[i]}, {quotients[i]}, {}, 0, 0, stepSizes[i], 0, false, false, false);
		}

		struct Slot {
			torch::Tensor parameter, first, second, count;
		};

		std::vector<Slot> _slots;
		torch::Tensor _rate, _counts;
		Options _options;
	};

	using DeviceAdamOptimizer = DeviceAdam<torch::optim::Adam, torch::optim::AdamOptions, torch::optim::AdamParamState>;
	using DeviceAdamWOptimizer = DeviceAdam<torch::optim::AdamW, torch::optim::AdamWOptions, torch::optim::AdamWParamState>;
}
