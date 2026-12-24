#include <RocketForgeLearner/Training/TrainableGroup.h>
#include <RocketForgeLearner/Optimizers/ModelOptimizer.h>

#include <ATen/ops/_foreach_mul.h>
#include <ATen/ops/_foreach_norm.h>

#include <fstream>
#include <limits>

using namespace RocketForge;

namespace {
	std::vector<torch::Tensor> DefinedGradients(const std::vector<ModelParameter>& parameters) {
		std::vector<torch::Tensor> gradients;

		for (const auto& parameter : parameters) {
			if (parameter.tensor.grad().defined())
				gradients.push_back(parameter.tensor.grad().detach());
		}

		return gradients;
	}

	GradientClipMetrics MeasureClip(const std::vector<torch::Tensor>& gradients, float maxNorm) {
		if (gradients.empty())
			return {};

		std::vector<torch::Tensor> norms;
		for (const auto& gradient : gradients)
			norms.push_back(gradient.norm(2.0));

		const torch::Tensor norm = norms.size() == 1 ? norms.front() : torch::stack(norms).norm(2.0);
		return {norm, torch::clamp(maxNorm / (norm + 1e-6), 0.0, 1.0)};
	}
}

TrainableGroup::TrainableGroup(
	std::string name,
	std::vector<ModelParameter> parameters,
	ModelOptimType type,
	const ModelOptimizerSettings& settings,
	float gradClipNorm,
	std::filesystem::path saveFileName,
	std::optional<CustomOptimizerConfig> customOptimizer
) :

		_name(std::move(name)),
		_saveFileName(std::move(saveFileName)),
		_parameters(std::move(parameters)),
		_type(type),
		_settings(settings),
		_customOptimizer(std::move(customOptimizer)),
		_gradClipNorm(gradClipNorm) {
	if (_saveFileName.empty()) {
		std::string stem = _name;
		std::transform(stem.begin(), stem.end(), stem.begin(), [](unsigned char c) { return std::toupper(c); });
		_saveFileName = stem + "_OPTIM.lt";
	}

	ResetOptimizer();
}

TrainableGroup::TrainableGroup(
	Model& model,
	ModelOptimType type,
	const ModelOptimizerSettings& settings,
	float gradClipNorm,
	std::optional<CustomOptimizerConfig> customOptimizer
) :
		TrainableGroup(model.modelName, model.Parameters(), type, settings, gradClipNorm, {}, std::move(customOptimizer)) {
}

TrainableGroup::~TrainableGroup() = default;
TrainableGroup::TrainableGroup(TrainableGroup&&) noexcept = default;
TrainableGroup& TrainableGroup::operator=(TrainableGroup&&) noexcept = default;

IModelOptimizer& TrainableGroup::ActiveOptimizer() const {
	TORCH_CHECK(_optimizer, "No active optimizer for ", _name);
	return *_optimizer;
}

std::unique_ptr<IModelOptimizer> TrainableGroup::MakeOptimizer() const {
	if (_customOptimizer)
		return MakeCustomModelOptimizer(_name, _parameters, *_customOptimizer);

	return MakeModelOptimizer(_parameters, _type, _settings);
}

void TrainableGroup::SetLearningRate(float rate) {
	if (rate == _learningRate)
		return;
	_learningRate = rate;
	if (_optimizer)
		_optimizer->SetLearningRate(rate);
}

void TrainableGroup::ZeroGradients() {
	for (auto& parameter : _parameters)
		parameter.tensor.mutable_grad().reset();
}

GradientClipMetrics TrainableGroup::GradientClip(std::optional<float> maxNorm) const {
	return MeasureClip(DefinedGradients(_parameters), maxNorm.value_or(_gradClipNorm));
}

void TrainableGroup::ApplyGradientClip(const GradientClipMetrics& clip) {
	const auto gradients = DefinedGradients(_parameters);
	if (!gradients.empty())
		at::_foreach_mul_(gradients, clip.appliedScale);
}

GradientClipMetrics TrainableGroup::ClipGradients(std::optional<float> maxNorm) {
	const auto gradients = DefinedGradients(_parameters);
	const auto clip = MeasureClip(gradients, maxNorm.value_or(_gradClipNorm));
	if (!gradients.empty())
		at::_foreach_mul_(gradients, clip.appliedScale);

	return clip;
}

void TrainableGroup::BeginPass(int passIndex) {
	ActiveOptimizer().BeginPass(passIndex);
}

void TrainableGroup::BetweenGraphs(const torch::Tensor& clipScale) {
	ActiveOptimizer().BetweenGraphs(clipScale);
}

bool TrainableGroup::NeedsGradientMeasurement() const {
	return ActiveOptimizer().NeedsGradientMeasurement();
}

void TrainableGroup::PrepareCapturedStep() {
	if (NeedsGradientMeasurement())
		BetweenGraphs(GradientClip().appliedScale);
}

bool TrainableGroup::IsCaptureSafe() const {
	return _optimizer && _optimizer->IsCaptureSafe();
}

void TrainableGroup::Step() {
	ActiveOptimizer().Step();
}

torch::Tensor TrainableGroup::GradientsAreFinite() const {
	const auto gradients = DefinedGradients(_parameters);
	if (gradients.empty())
		return {};

	// The largest magnitude can't overflow the way a 2-norm can, and a NaN anywhere carries through to it.
	const std::vector<torch::Tensor> largest = at::_foreach_norm(gradients, std::numeric_limits<double>::infinity());
	return torch::isfinite(torch::stack(largest)).all();
}

void TrainableGroup::StepEagerly(GradientCheck check) {
	// A nonfinite gradient would carry into the weights and every optimizer moment it touches, so that step is dropped.
	if (check == GradientCheck::AlreadyChecked || AllGradientsAreFinite({this}))
		ActiveOptimizer().StepEagerly();
	else
		RG_LOG("Skipped an optimizer step for " << _name << ": its gradients aren't finite");

	ZeroGradients();
}

bool RocketForge::AllGradientsAreFinite(const std::vector<TrainableGroup*>& groups) {
	std::vector<torch::Tensor> flags;

	for (const TrainableGroup* group : groups) {
		if (const torch::Tensor finite = group->GradientsAreFinite(); finite.defined())
			flags.push_back(finite);
	}

	return flags.empty() || torch::stack(flags).all().item<bool>();
}

void TrainableGroup::ResetOptimizer() {
	++_optimizerGeneration;
	_optimizer = MakeOptimizer();
	_optimizer->SetLearningRate(_learningRate);
}

void TrainableGroup::ReleaseOptimizerState() {
	_optimizer.reset();
}

void TrainableGroup::ReportMetrics(Report& report) const {
	if (_optimizer)
		_optimizer->ReportMetrics(report);
}

void TrainableGroup::Save(const std::filesystem::path& folder) const {
	ActiveOptimizer().Save(folder / _saveFileName);
}

bool TrainableGroup::Load(const std::filesystem::path& folder, const c10::Device& device, bool required) {
	const auto path = folder / _saveFileName;
	std::string reason;

	if (!std::filesystem::is_regular_file(path)) {
		reason = "file missing";
	} else if (std::ifstream(path, std::ios::ate | std::ios::binary).tellg() <= 0) {
		reason = "file empty or unreadable";
	} else {
		try {
			std::unique_ptr<IModelOptimizer> restored = MakeOptimizer();

			if (restored->Load(path, device)) {
				restored->SetLearningRate(_learningRate);
				++_optimizerGeneration;
				_optimizer = std::move(restored);
				return true;
			}

			reason = "incompatible optimizer";
		} catch (const c10::Error& error) {
			reason = error.what_without_backtrace();
		} catch (const std::exception& error) {
			reason = error.what();
		}
	}

	TORCH_CHECK(!required, "Cannot restore required optimizer at ", path.string(), ": ", reason);
	RG_LOG("WARNING: Resetting optimizer at " << path << ": " << reason);
	ResetOptimizer();
	return false;
}
