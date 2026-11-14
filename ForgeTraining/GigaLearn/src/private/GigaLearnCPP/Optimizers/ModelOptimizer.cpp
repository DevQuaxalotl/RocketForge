#include "ModelOptimizer.h"

#include "MagSGD.h"
#include "Muon.h"

#include <torch/csrc/api/include/torch/serialize.h>
#include <torch/optim/adagrad.h>
#include <torch/optim/adam.h>
#include <torch/optim/adamw.h>
#include <torch/optim/rmsprop.h>

#include <fstream>
#include <unordered_map>
#include <unordered_set>

namespace {
	std::unique_ptr<torch::optim::Optimizer> MakeTorchOptimizer(
		GGL::ModelOptimType type,
		const std::vector<torch::Tensor>& parameters,
		const GGL::ModelOptimizerSettings& settings)
	{
		switch (type) {
		case GGL::ModelOptimType::ADAM:
			return std::make_unique<torch::optim::Adam>(parameters, torch::optim::AdamOptions(0).eps(settings.adamEpsilon));
		case GGL::ModelOptimType::ADAMW:
			return std::make_unique<torch::optim::AdamW>(parameters, torch::optim::AdamWOptions(0).eps(settings.adamEpsilon));
		case GGL::ModelOptimType::ADAGRAD:
			return std::make_unique<torch::optim::Adagrad>(parameters, 0);
		case GGL::ModelOptimType::RMSPROP:
			return std::make_unique<torch::optim::RMSprop>(parameters, 0);
		case GGL::ModelOptimType::MAGSGD:
			return std::make_unique<GGL::MagSGD>(parameters, 0);
		case GGL::ModelOptimType::MUON:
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

	class IModelOptimizer {
	public:
		virtual ~IModelOptimizer() = default;

		virtual void SetLearningRate(float learningRate) = 0;
		virtual void Step() = 0;
		virtual void Save(const std::filesystem::path& path) = 0;

		// Returns false, or throws, when the file holds another optimizer's state; the optimizer must then be rebuilt.
		// The learning rate must be set again after any load.
		virtual bool Load(const std::filesystem::path& path, const torch::Device& device) = 0;
	};

	class TorchModelOptimizer : public IModelOptimizer {
	public:
		TorchModelOptimizer(
			GGL::ModelOptimType type,
			const std::vector<torch::Tensor>& parameters,
			const GGL::ModelOptimizerSettings& settings)
			: _optimizer(MakeTorchOptimizer(type, parameters, settings)) {}

		void SetLearningRate(float learningRate) override {
			SetOptimizerLearningRate(*_optimizer, learningRate);
		}

		void Step() override {
			_optimizer->step();
			_optimizer->zero_grad();
		}

		void Save(const std::filesystem::path& path) override {
			torch::serialize::OutputArchive archive;
			_optimizer->save(archive);
			archive.save_to(path.string());
		}

		bool Load(const std::filesystem::path& path, const torch::Device& device) override {
			torch::serialize::InputArchive archive;
			archive.load_from(path.string(), device);
			_optimizer->load(archive);
			RestoreConfiguredOptions(*_optimizer);
			return true;
		}

	private:
		std::unique_ptr<torch::optim::Optimizer> _optimizer;
	};

	// Muon over the model's hidden weight matrices and AdamW over its remaining parameters, saved together in one file.
	class MuonModelOptimizer : public IModelOptimizer {
	public:
		MuonModelOptimizer(GGL::Model& model, bool readsObservation, const GGL::ModelOptimizerSettings& settings)
			: MuonModelOptimizer(model, GGL::SelectMuonMatrices(model, readsObservation), settings) {}

		void SetLearningRate(float learningRate) override {
			_muon.SetLearningRate(learningRate);
			SetOptimizerLearningRate(*_adam, learningRate);
		}

		void Step() override {
			_muon.Step();
			_adam->step();
			_adam->zero_grad();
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

		MuonModelOptimizer(GGL::Model& model, const std::vector<torch::Tensor>& muonMatrices, const GGL::ModelOptimizerSettings& settings)
			: _muon(muonMatrices, settings.muon) {

			torch::optim::AdamWOptions adamOptions(0);
			adamOptions.eps(settings.adamEpsilon).weight_decay(settings.muon.weightDecay);
			_adam = std::make_unique<torch::optim::AdamW>(ParametersExcept(model, muonMatrices), adamOptions);
		}

		// Compares by identity, so each parameter lands in exactly one half.
		static std::vector<torch::Tensor> ParametersExcept(GGL::Model& model, const std::vector<torch::Tensor>& excluded) {
			std::unordered_set<const c10::TensorImpl*> excludedImpls;
			for (const torch::Tensor& tensor : excluded)
				excludedImpls.insert(tensor.unsafeGetTensorImpl());

			std::vector<torch::Tensor> remaining;
			for (const torch::Tensor& parameter : model.parameters())
				if (!excludedImpls.contains(parameter.unsafeGetTensorImpl()))
					remaining.push_back(parameter);

			return remaining;
		}

		GGL::Muon _muon;
		std::unique_ptr<torch::optim::AdamW> _adam;
	};

	struct ModelOptimizerEntry {
		std::unique_ptr<IModelOptimizer> optimizer;
		bool readsObservation = false;
		float learningRate = 0;
	};
}

struct GGL::ModelOptimizerSet::Impl {
	ModelOptimizerSettings settings;
	std::unordered_map<Model*, ModelOptimizerEntry> byModel;

	std::unique_ptr<IModelOptimizer> MakeOptimizer(Model& model, bool readsObservation) const {
		if (model.config.optimType == ModelOptimType::MUON)
			return std::make_unique<MuonModelOptimizer>(model, readsObservation, settings);

		return std::make_unique<TorchModelOptimizer>(model.config.optimType, model.parameters(), settings);
	}

	ModelOptimizerEntry& Find(Model& model, const char* caller) {
		auto itr = byModel.find(&model);
		if (itr == byModel.end())
			RG_ERR_CLOSE("ModelOptimizerSet::" << caller << "(): model \"" << model.modelName << "\" has no optimizer");
		return itr->second;
	}
};

GGL::ModelOptimizerSet::ModelOptimizerSet() : impl(std::make_unique<Impl>()) {}

GGL::ModelOptimizerSet::~ModelOptimizerSet() = default;

void GGL::ModelOptimizerSet::Attach(ModelSet& models, const ModelOptimizerSettings& settings) {
	impl->settings = settings;
	impl->byModel.clear();

	// The shared head, or every model when there is none, is treated as reading the observation, so its first layer stays on AdamW.
	const bool hasSharedHead = models["shared_head"] != nullptr;
	for (Model* model : models) {
		ModelOptimizerEntry entry;
		entry.readsObservation = !hasSharedHead || std::string_view(model->modelName) == "shared_head";
		entry.optimizer = impl->MakeOptimizer(*model, entry.readsObservation);
		impl->byModel.emplace(model, std::move(entry));
	}
}

void GGL::ModelOptimizerSet::Clear() {
	impl->byModel.clear();
}

bool GGL::ModelOptimizerSet::Has(const Model& model) const {
	return impl->byModel.contains(const_cast<Model*>(&model));
}

void GGL::ModelOptimizerSet::SetLearningRate(Model& model, float learningRate) {
	ModelOptimizerEntry& entry = impl->Find(model, "SetLearningRate");
	entry.learningRate = learningRate;
	entry.optimizer->SetLearningRate(learningRate);
}

void GGL::ModelOptimizerSet::Step(Model& model) {
	impl->Find(model, "Step").optimizer->Step();
	model._seqHalfOutdated = true;
}

void GGL::ModelOptimizerSet::StepAll(ModelSet& models) {
	for (Model* model : models)
		Step(*model);
}

void GGL::ModelOptimizerSet::Save(ModelSet& models, const std::filesystem::path& folder) {
	for (Model* model : models)
		impl->Find(*model, "Save").optimizer->Save(model->GetSuffixedSavePath(folder, "_optim"));
}

void GGL::ModelOptimizerSet::Load(ModelSet& models, const std::filesystem::path& folder) {
	for (Model* model : models) {
		ModelOptimizerEntry& entry = impl->Find(*model, "Load");

		const std::filesystem::path path = model->GetSuffixedSavePath(folder, "_optim");
		if (!std::filesystem::exists(path)) {
			RG_LOG("WARNING: No optimizer found at " << path << ", optimizer will be reset");
			continue;
		}

		std::ifstream testStream(path, std::istream::ate | std::ios::binary);
		if (testStream.tellg() <= 0) {
			RG_LOG("WARNING: Saved optimizer at " << path << " is empty, optimizer will be reset");
			continue;
		}

		bool loaded = false;
		std::string failureReason;
		try {
			loaded = entry.optimizer->Load(path, model->device);
		} catch (const c10::Error& error) {
			failureReason = error.what_without_backtrace();
		} catch (const std::exception& error) {
			failureReason = error.what();
		}

		if (!loaded) {
			RG_LOG(
				"WARNING: Saved optimizer at " << path << " does not match the configured optimizer, optimizer will be reset"
				<< (failureReason.empty() ? "" : " (" + failureReason + ")"));
			entry.optimizer = impl->MakeOptimizer(*model, entry.readsObservation);
		}

		entry.optimizer->SetLearningRate(entry.learningRate);
	}
}
