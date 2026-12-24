#include "ModelOptimizer.h"

#include "IModelOptimizer.h"
#include "DeviceAdam.h"
#include "MagSGD.h"
#include "Muon.h"
#include "WienerAdam.h"

#include <torch/csrc/api/include/torch/serialize.h>
#include <torch/optim/adagrad.h>
#include <torch/optim/adam.h>
#include <torch/optim/adamw.h>
#include <torch/optim/rmsprop.h>

#include <algorithm>
#include <unordered_set>

using RocketForge::ModelParameter;

namespace {
	torch::Tensor DeviceRate(const std::vector<torch::Tensor>& parameters) {
		if (parameters.empty() || !parameters.front().is_cuda())
			return {};
		return torch::zeros({}, parameters.front().options().dtype(torch::kDouble));
	}

	std::unique_ptr<torch::optim::AdamW> MakeAdamW(
		const std::vector<torch::Tensor>& parameters,
		torch::optim::AdamWOptions options,
		const torch::Tensor& rate
	) {
		if (rate.defined())
			return std::make_unique<RocketForge::DeviceAdamWOptimizer>(parameters, options, rate);
		return std::make_unique<torch::optim::AdamW>(parameters, options);
	}

	std::unique_ptr<torch::optim::Optimizer> MakeTorchOptimizer(
		RocketForge::ModelOptimType type,
		const std::vector<torch::Tensor>& parameters,
		const RocketForge::ModelOptimizerSettings& settings,
		const torch::Tensor& rate
	) {
		switch (type) {
		case RocketForge::ModelOptimType::ADAM:
			if (rate.defined())
				return std::make_unique<RocketForge::DeviceAdamOptimizer>(
					parameters,
					torch::optim::AdamOptions(0).eps(settings.adamEpsilon),
					rate
				);
			return std::make_unique<torch::optim::Adam>(parameters, torch::optim::AdamOptions(0).eps(settings.adamEpsilon));
		case RocketForge::ModelOptimType::ADAMW:
			return MakeAdamW(parameters, torch::optim::AdamWOptions(0).eps(settings.adamEpsilon), rate);
		case RocketForge::ModelOptimType::ADAGRAD:
			return std::make_unique<torch::optim::Adagrad>(parameters, 0);
		case RocketForge::ModelOptimType::RMSPROP:
			return std::make_unique<torch::optim::RMSprop>(parameters, 0);
		case RocketForge::ModelOptimType::MAGSGD:
			return std::make_unique<RocketForge::MagSGD>(parameters, 0, rate);
		case RocketForge::ModelOptimType::MUON:
		case RocketForge::ModelOptimType::WIENER_ADAM:
			break;
		}

		RG_ERR_CLOSE("Unknown torch optimizer type: " << static_cast<int>(type));
		return {};
	}

	void SetOptimizerLearningRate(torch::optim::Optimizer& optimizer, float learningRate) {
		for (torch::optim::OptimizerParamGroup& group : optimizer.param_groups())
			group.options().set_lr(learningRate);
	}

	// load() restores the saved per-group options, which would override the configured ones (such as epsilon).
	void RestoreConfiguredOptions(torch::optim::Optimizer& optimizer) {
		for (torch::optim::OptimizerParamGroup& group : optimizer.param_groups())
			group.set_options(optimizer.defaults().clone());
	}

	using RocketForge::IModelOptimizer;

	class TorchModelOptimizer : public IModelOptimizer {
	public:
		TorchModelOptimizer(
			RocketForge::ModelOptimType type,
			const std::vector<torch::Tensor>& parameters,
			const RocketForge::ModelOptimizerSettings& settings
		) :
				_rate(
					type == RocketForge::ModelOptimType::ADAGRAD || type == RocketForge::ModelOptimType::RMSPROP ? torch::Tensor()
																												 : DeviceRate(parameters)
				),
				_optimizer(MakeTorchOptimizer(type, parameters, settings, _rate)) {}

		bool IsCaptureSafe() const override { return _rate.defined(); }

		void SetLearningRate(float learningRate) override {
			if (_rate.defined())
				_rate.fill_(learningRate);
			SetOptimizerLearningRate(*_optimizer, learningRate);
		}

		void Step() override { _optimizer->step(); }

		void Save(const std::filesystem::path& path) override {
			torch::serialize::OutputArchive archive;
			_optimizer->save(archive);
			archive.save_to(path.string());
		}

		bool Load(const std::filesystem::path& path, const torch::Device& device) override {
			torch::serialize::InputArchive archive;
			archive.load_from(path.string(), device);
			c10::IValue wienerVersion;
			if (archive.try_read("wiener_version", wienerVersion))
				return false;
			_optimizer->load(archive);
			RestoreConfiguredOptions(*_optimizer);
			return true;
		}

	private:
		torch::Tensor _rate;
		std::unique_ptr<torch::optim::Optimizer> _optimizer;
	};

	// Muon over the model's hidden weight matrices and AdamW over its remaining parameters, saved together in one file.
	class MuonModelOptimizer : public IModelOptimizer {
	public:
		MuonModelOptimizer(const std::vector<ModelParameter>& parameters, const RocketForge::ModelOptimizerSettings& settings) :
				MuonModelOptimizer(parameters, RocketForge::SelectMuonMatrices(parameters), settings) {}

		void SetLearningRate(float learningRate) override {
			if (_rate.defined())
				_rate.fill_(learningRate);
			_muon.SetLearningRate(learningRate);
			SetOptimizerLearningRate(*_adam, learningRate);
		}

		bool IsCaptureSafe() const override { return _rate.defined(); }

		void Step() override {
			_muon.Step();
			_adam->step();
		}

		void Save(const std::filesystem::path& path) override {
			torch::serialize::OutputArchive muonArchive;
			_muon.Save(muonArchive);

			torch::serialize::OutputArchive adamArchive;
			_adam->save(adamArchive);

			torch::serialize::OutputArchive archive;
			archive.write(MUON_KEY, muonArchive);
			archive.write(ADAM_KEY, adamArchive);
			archive.save_to(path.string());
		}

		bool Load(const std::filesystem::path& path, const torch::Device& device) override {
			torch::serialize::InputArchive archive;
			archive.load_from(path.string(), device);

			torch::serialize::InputArchive muonArchive, adamArchive;
			if (!archive.try_read(MUON_KEY, muonArchive) || !archive.try_read(ADAM_KEY, adamArchive))
				return false;

			if (!_muon.Load(muonArchive))
				return false;
			_adam->load(adamArchive);
			RestoreConfiguredOptions(*_adam);
			return true;
		}

	private:
		static constexpr const char* MUON_KEY = "muon";
		static constexpr const char* ADAM_KEY = "adamw";

		MuonModelOptimizer(
			const std::vector<ModelParameter>& parameters,
			const std::vector<torch::Tensor>& muonMatrices,
			const RocketForge::ModelOptimizerSettings& settings
		) :
				_muon(muonMatrices, settings.muon) {
			torch::optim::AdamWOptions adamOptions(0);
			adamOptions.eps(settings.adamEpsilon).weight_decay(settings.muon.weightDecay);
			if (!parameters.empty() && parameters.front().tensor.is_cuda())
				_rate = torch::zeros({}, parameters.front().tensor.options().dtype(torch::kDouble));
			_adam = MakeAdamW(ParametersExcept(parameters, muonMatrices), adamOptions, _rate);
		}

		// Compares by identity, so each parameter lands in exactly one half.
		static std::vector<torch::Tensor> ParametersExcept(
			const std::vector<ModelParameter>& parameters,
			const std::vector<torch::Tensor>& excluded
		) {
			std::unordered_set<const c10::TensorImpl*> excludedImpls;
			for (const torch::Tensor& tensor : excluded)
				excludedImpls.insert(tensor.unsafeGetTensorImpl());

			std::vector<torch::Tensor> remaining;
			for (const auto& parameter : parameters)
				if (!excludedImpls.contains(parameter.tensor.unsafeGetTensorImpl()))
					remaining.push_back(parameter.tensor);

			return remaining;
		}

		RocketForge::Muon _muon;
		torch::Tensor _rate;
		std::unique_ptr<torch::optim::AdamW> _adam;
	};

}

std::unique_ptr<RocketForge::IModelOptimizer> RocketForge::MakeModelOptimizer(
	const std::vector<ModelParameter>& parameters,
	ModelOptimType type,
	const ModelOptimizerSettings& settings
) {
	if (type == ModelOptimType::MUON)
		return std::make_unique<MuonModelOptimizer>(parameters, settings);

	std::vector<torch::Tensor> tensors;
	tensors.reserve(parameters.size());
	for (const auto& parameter : parameters)
		tensors.push_back(parameter.tensor);

	if (type == ModelOptimType::WIENER_ADAM)
		return std::make_unique<WienerAdam>(std::move(tensors), settings);
	return std::make_unique<TorchModelOptimizer>(type, tensors, settings);
}
