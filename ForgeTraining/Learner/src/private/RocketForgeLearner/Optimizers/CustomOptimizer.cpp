#include <RocketForgeLearner/Optimizers/CustomOptimizer.h>
#include "ModelOptimizer.h"

#include <torch/serialize.h>

using namespace RocketForge;
using torch::Tensor;

namespace {
	class CustomModelOptimizer final : public IModelOptimizer {
		static constexpr const char* NAME_KEY = "custom_optimizer";
		static constexpr const char* STATE_KEY = "state";

		std::string _name;
		Tensor _rate;
		std::map<std::string, Tensor> _states;
		std::unique_ptr<CustomOptimizer> _optimizer;

	public:
		CustomModelOptimizer(
			const std::string& network,
			const std::vector<ModelParameter>& parameters,
			const CustomOptimizerConfig& config
		) :
				_name(config.name) {
			const torch::Device device = parameters.empty() ? torch::Device(torch::kCPU) : parameters.front().tensor.device();
			_rate = torch::zeros({}, torch::TensorOptions(device).dtype(torch::kFloat64));

			const auto addState = [&](const std::string& name, Tensor state) {
				const std::string label = "State \"" + name + "\" of optimizer \"" + _name + "\"";

				if (name.empty() || !state.defined() || state.device() != device)
					throw std::invalid_argument(label + " needs a name and a tensor on the weights' device");
				if (!_states.emplace(name, std::move(state)).second)
					throw std::invalid_argument(label + " is declared twice");
			};

			const nlohmann::json settings = CustomOptimizerRegistry::ResolveSettings(_name, config.settings);
			_optimizer = CustomOptimizerRegistry::Build(
				_name,
				{.settings = settings, .network = network, .parameters = parameters, .learningRate = _rate, .addState = addState}
			);
		}

		bool IsCaptureSafe() const override { return _rate.is_cuda() && _optimizer->SupportsCapture(); }

		void SetLearningRate(float learningRate) override { _rate.fill_(learningRate); }

		void BeginPass(int pass) override { _optimizer->BeginPass(pass); }

		void Step() override {
			torch::NoGradGuard noGrad;
			_optimizer->Step();
		}

		void ReportMetrics(Report& report) const override { _optimizer->ReportMetrics(report); }

		void Save(const std::filesystem::path& path) override {
			c10::Dict<std::string, Tensor> states;
			for (const auto& [name, state] : _states)
				states.insert(name, state.cpu());

			torch::serialize::OutputArchive archive;
			archive.write(NAME_KEY, c10::IValue(_name));
			archive.write(STATE_KEY, c10::IValue(states));
			archive.save_to(path.string());
		}

		bool Load(const std::filesystem::path& path, const torch::Device& device) override {
			torch::serialize::InputArchive archive;
			archive.load_from(path.string(), device);

			c10::IValue name, savedStates;
			if (!archive.try_read(NAME_KEY, name) || !name.isString() || name.toStringRef() != _name)
				return false;
			if (!archive.try_read(STATE_KEY, savedStates))
				return false;

			const auto saved = savedStates.to<c10::Dict<std::string, Tensor>>();
			if (saved.size() != _states.size())
				return false;

			torch::NoGradGuard noGrad;

			for (auto& [stateName, state] : _states) {
				const auto found = saved.find(stateName);
				if (found == saved.end())
					return false;

				const Tensor value = found->value();
				if (value.sizes() != state.sizes() || value.scalar_type() != state.scalar_type())
					return false;

				state.copy_(value);
			}

			return true;
		}
	};
}

std::unique_ptr<IModelOptimizer> RocketForge::MakeCustomModelOptimizer(
	const std::string& network,
	const std::vector<ModelParameter>& parameters,
	const CustomOptimizerConfig& config
) {
	return std::make_unique<CustomModelOptimizer>(network, parameters, config);
}
