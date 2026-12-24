#include "TrainableNetworks.h"

#include <algorithm>
#include <cctype>

using namespace RocketForge;

TrainableNetworks::TrainableNetworks(NetworkSet networks, const LearnerConfig& config) : _networks(std::move(networks)) {
	auto settings = config.training.optimizer;
	if (config.Algorithm() == LearnerAlgorithm::PPO)
		settings.wiener.stepsPerMeasurement = settings.wiener.EffectiveStepsPerMeasurement(config.PPO().epochs);

	for (Model* model : _networks.Models()) {
		TrainableGroup::Kind kind = TrainableGroup::Kind::CRITIC;
		if (model == &_networks.Policy())
			kind = TrainableGroup::Kind::POLICY;
		else if (model == _networks.SharedHead())
			kind = TrainableGroup::Kind::SHARED_HEAD;

		const GroupTrainingConfig& trained = GroupConfig(config, kind);
		auto group = std::make_unique<TrainableGroup>(
			*model,
			ResolveGroupOptimizer(config, kind),
			settings,
			trained.gradClipNorm,
			trained.customOptimizer
		);
		IncludeAuxiliary(*model, *group);
		_coreGroups.push_back(std::move(group));
	}

	SetLearningRates(config.training.policy.learningRate, config.training.critic.learningRate);
}

void TrainableNetworks::IncludeAuxiliary(Model& model, TrainableGroup& group) {
	TORCH_CHECK(group.Name() == model.modelName, "Optimizer group does not match model ", model.modelName);
	const bool inserted = _byName.emplace(group.Name(), Entry{&model, &group}).second;
	TORCH_CHECK(inserted, "Duplicate training group ", group.Name());
}

std::vector<Model*> TrainableNetworks::Models() const {
	std::vector<Model*> models;
	models.reserve(_byName.size());
	for (const auto& [name, entry] : _byName)
		models.push_back(entry.model);
	return models;
}

Model* TrainableNetworks::Find(std::string_view name) const {
	const auto found = _byName.find(name);
	return found == _byName.end() ? nullptr : found->second.model;
}

TrainableGroup& TrainableNetworks::GroupFor(const Model& model) const {
	const auto& entry = _byName.at(model.modelName);
	TORCH_CHECK(entry.model == &model, "Model is not attached to this learner: ", model.modelName);
	return *entry.group;
}

TrainableGroup& TrainableNetworks::PolicyGroup() const {
	return *_byName.at(POLICY_MODEL_NAME).group;
}

TrainableGroup& TrainableNetworks::CriticGroup(int index) const {
	return *_byName.at(CriticNetworkName(index)).group;
}

int TrainableNetworks::CriticGroupCount() const {
	return _networks.CriticNetworkCount();
}

TrainableGroup* TrainableNetworks::ValueTrunkGroup() const {
	const auto it = _byName.find(VALUE_TRUNK_MODEL_NAME);
	return it == _byName.end() ? nullptr : it->second.group;
}

TrainableGroup* TrainableNetworks::SharedHeadGroup() const {
	const auto it = _byName.find(SHARED_HEAD_MODEL_NAME);
	return it == _byName.end() ? nullptr : it->second.group;
}

void TrainableNetworks::SetLearningRates(float policy, float critic) {
	PolicyGroup().SetLearningRate(policy);
	for (int i = 0; i < CriticGroupCount(); ++i)
		CriticGroup(i).SetLearningRate(critic);

	if (auto* trunk = ValueTrunkGroup())
		trunk->SetLearningRate(critic);
	if (auto* shared = SharedHeadGroup())
		shared->SetLearningRate(CriticGroupCount() > 0 ? std::min(policy, critic) : policy);
	if (auto* histogram = _networks.Histogram())
		GroupFor(*histogram).SetLearningRate(critic);
}

void TrainableNetworks::ReleaseOptimizerState() {
	for (const auto& [name, entry] : _byName)
		entry.group->ReleaseOptimizerState();
}

void TrainableNetworks::ResetOptimizers() {
	for (const auto& [name, entry] : _byName)
		entry.group->ResetOptimizer();
}

void TrainableNetworks::BeginPass(int passIndex) {
	for (const auto& [name, entry] : _byName)
		entry.group->BeginPass(passIndex);
}

void TrainableNetworks::ReportMetrics(Report& report) const {
	for (const auto& [name, entry] : _byName)
		entry.group->ReportMetrics(report);
}

std::vector<TrainableGroup*> TrainableNetworks::Groups() const {
	std::vector<TrainableGroup*> groups;
	for (const auto& [name, entry] : _byName)
		groups.push_back(entry.group);

	return groups;
}

bool TrainableNetworks::StepAll(GradientCheck check) {
	const std::vector<TrainableGroup*> groups = Groups();
	const bool finite = check == GradientCheck::AlreadyChecked || AllGradientsAreFinite(groups);
	if (!finite)
		RG_LOG("Skipped an optimizer step: the gradients aren't finite");

	for (TrainableGroup* group : groups) {
		if (finite)
			group->StepEagerly(GradientCheck::AlreadyChecked);
		else
			group->ZeroGradients();
	}

	return finite;
}

void TrainableNetworks::Save(const std::filesystem::path& folder, bool includeOptimizer) const {
	for (const auto& [name, entry] : _byName) {
		entry.model->Save(folder);
		if (includeOptimizer)
			entry.group->Save(folder);
	}
}

void TrainableNetworks::RemoveObsoleteModelFiles(const std::filesystem::path& folder) const {
	auto removeGroup = [&](std::string stem) {
		std::transform(stem.begin(), stem.end(), stem.begin(), [](unsigned char c) { return std::toupper(c); });
		const bool weights = std::filesystem::remove(folder / (stem + ".lt"));
		const bool optimizer = std::filesystem::remove(folder / (stem + "_OPTIM.lt"));
		return weights || optimizer;
	};

	for (const char* name :
		 {SHARED_HEAD_MODEL_NAME,
		  VALUE_TRUNK_MODEL_NAME,
		  GOAL_CRITIC_MODEL_NAME,
		  AUX_CRITIC_MODEL_NAME,
		  REACH_PHI_MODEL_NAME,
		  REACH_PHI_POLICY_MODEL_NAME,
		  REACH_PHI_CRITIC_MODEL_NAME,
		  REACH_PSI_BALL_MODEL_NAME,
		  REACH_PSI_CAR_MODEL_NAME,
		  REACH_PSI_CARSTATE_MODEL_NAME}) {
		if (!Find(name))
			removeGroup(name);
	}

	// The on-disk ensemble uses consecutive filenames starting with CRITIC.lt and CRITIC2.lt.
	for (int index = CriticGroupCount();; ++index) {
		if (!removeGroup(CriticNetworkName(index)))
			break;
	}
}

void TrainableNetworks::Load(const std::filesystem::path& folder, torch::Device device) {
	_networks.Load(folder);

	for (const auto& [name, entry] : _byName) {
		if (!_networks.Find(name))
			entry.model->Load(folder, false);
		entry.group->Load(folder, device);
	}
}
