#include "TrainingAddOnSet.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Training/TrainableNetworks.h>

#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/serialize.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>
#include <set>

using namespace RocketForge;
using torch::Tensor;

namespace {
	// Keeps an add-on's files apart from the learner's own models, whatever the add-on and its networks are called.
	constexpr const char* NETWORK_NAME_PREFIX = "addon_";

	// A model's optimizer is saved under the model's file stem with this ending.
	constexpr std::string_view OPTIMIZER_FILE_ENDING = "_OPTIM";

	// The add-on's name and the network's both go into the network's file name.
	bool IsFileStem(const std::string& name) {
		const auto allowed = [](unsigned char c) { return std::isalnum(c) || c == '_' || c == '-'; };
		return !name.empty() && std::all_of(name.begin(), name.end(), allowed);
	}

	// A network's file has a second underscore, between its add-on's name and its own, so none can share this one.
	constexpr const char* STATE_FILE = "ADDON_STATE.lt";

	// Keeps two add-ons' labels and states of one name apart.
	std::string QualifiedName(const std::string& addOn, const std::string& name) {
		return addOn + "/" + name;
	}

	// Files are named by the upper-cased model name, so models whose names differ only in case share a file.
	std::string FileStem(std::string modelName) {
		std::transform(modelName.begin(), modelName.end(), modelName.begin(), [](unsigned char c) { return std::toupper(c); });
		return modelName;
	}

	// LibTorch's load takes any shape and ignores layers the module doesn't have, so this compares the two before it changes live weights.
	void CheckSavedLayout(torch::serialize::InputArchive& archive, const torch::nn::Module& module, const std::string& name) {
		const bool recurse = false, areParameters = false, areBuffers = true;
		std::set<std::string> expected;

		const auto checkTensors = [&](const torch::OrderedDict<std::string, Tensor>& tensors, bool readAsBuffers) {
			for (const auto& tensor : tensors) {
				Tensor saved;
				expected.insert(tensor.key());
				archive.read(tensor.key(), saved, readAsBuffers);
				TORCH_CHECK(
					saved.sizes() == tensor.value().sizes(),
					"Checkpoint architecture mismatch at ",
					name,
					".",
					tensor.key(),
					": expected ",
					tensor.value().sizes(),
					", got ",
					saved.sizes()
				);
			}
		};
		checkTensors(module.named_parameters(recurse), areParameters);
		checkTensors(module.named_buffers(recurse), areBuffers);

		for (const auto& child : module.named_children()) {
			if (!child.value()->is_serializable())
				continue;

			torch::serialize::InputArchive nested;
			expected.insert(child.key());
			archive.read(child.key(), nested);
			CheckSavedLayout(nested, *child.value(), name + "." + child.key());
		}

		for (const std::string& key : archive.keys())
			TORCH_CHECK(expected.contains(key), "Checkpoint architecture mismatch: unexpected ", name, ".", key);
	}

	// The built-in features the stage has on that only PPO's own update runs, as a list of the settings that turn them on.
	std::string UpdateFeatures(const LearnerConfig& config) {
		const PPOConfig& ppo = config.PPO();
		const std::pair<bool, const char*> features[] = {
			{ppo.useEntropyController.has_value(), "PPO().useEntropyController"},
			{ppo.useGoalCritic.has_value(), "PPO().useGoalCritic"},
			{ppo.useSelfImitation.has_value(), "PPO().useSelfImitation"},
			{ppo.useReachability.has_value(), "PPO().useReachability"},
			{config.policyUpdate.useFisherPenalty.has_value(), "policyUpdate.useFisherPenalty"},
			{config.policyUpdate.guidingPolicy.has_value(), "policyUpdate.guidingPolicy"}
		};
		std::string list;

		for (const auto& [isOn, setting] : features)
			if (isOn)
				list += (list.empty() ? "" : ", ") + std::string(setting);

		return list;
	}

	// What an add-on trains with in place of RocketForge's own, which only one add-on of a stage can; empty for nothing.
	std::string ReplacedPart(const TrainingAddOn& addOn) {
		if (addOn.ReplacesUpdate())
			return "the update";

		return addOn.ReplacesPolicyLoss() ? "the policy loss" : "";
	}

	// An add-on's own module, as the training groups and checkpoints handle a network. The add-on runs it itself.
	class ModuleNetwork final : public Model {
		static constexpr const char* MODULE_KEY = "module";

		std::shared_ptr<torch::nn::Module> _module;

	public:
		ModuleNetwork(std::string name, std::shared_ptr<torch::nn::Module> module, torch::Device moduleDevice) :
				_module(register_module(MODULE_KEY, std::move(module))) {
			modelName = std::move(name);
			device = moduleDevice;
			config.readsObservation = false;
			_module->to(moduleDevice);
		}

		std::vector<ModelParameter> Parameters() const override {
			std::vector<ModelParameter> result;
			for (const Tensor& parameter : _module->parameters())
				result.push_back({parameter, ParameterRole::Hidden});

			return result;
		}

		void Save(std::filesystem::path folder) override {
			torch::serialize::OutputArchive archive;
			_module->save(archive);
			archive.save_to(GetSavePath(folder).string());
		}

		void Load(std::filesystem::path folder, bool allowNotExist) override {
			const std::filesystem::path path = GetSavePath(folder);
			if (allowNotExist && !std::filesystem::exists(path))
				return;

			torch::serialize::InputArchive archive;
			archive.load_from(path.string(), device);
			CheckSavedLayout(archive, *_module, modelName);
			_module->load(archive);
		}
	};
}

RocketForge::TrainingAddOnSet::TrainingAddOnSet(
	const std::vector<TrainingAddOnConfig>& addOns,
	const LearnerConfig& config,
	TrainableNetworks& training,
	int obsWidth,
	int actions,
	torch::Device device
) {
	const Model* sharedHead = training.Networks().SharedHead();
	const Model* valueTrunk = training.Networks().ValueTrunk();
	const int featureWidth = sharedHead ? sharedHead->config.FeatureWidth() : obsWidth;
	const int valueFeatureWidth = valueTrunk ? valueTrunk->config.FeatureWidth() : featureWidth;
	std::set<std::string> names;

	for (const TrainingAddOnConfig& addOn : addOns) {
		if (!names.insert(addOn.name).second)
			throw std::invalid_argument("Training add-on \"" + addOn.name + "\" is listed twice");

		const nlohmann::json settings = TrainingAddOnRegistry::ResolveSettings(addOn.name, addOn.settings);

		// Names a network's file after the add-on and the network, and refuses a name that can't have a file of its own.
		const auto modelNameFor = [&](const std::string& kind, const std::string& name) {
			const std::string label = kind + " \"" + name + "\" of training add-on \"" + addOn.name + "\"";

			if (!IsFileStem(addOn.name) || !IsFileStem(name))
				throw std::invalid_argument(label + " needs both names made of letters, digits, '_' and '-', because they name its file");

			const std::string modelName = NETWORK_NAME_PREFIX + addOn.name + "_" + name;
			const std::string stem = FileStem(modelName);

			if (stem.ends_with(OPTIMIZER_FILE_ENDING))
				throw std::invalid_argument(label + " can't end in \"_optim\", which names an optimizer's file");

			const std::vector<Model*> models = training.Models();
			const auto sharesFile = [&](const Model* model) { return FileStem(model->modelName) == stem; };

			if (std::any_of(models.begin(), models.end(), sharesFile))
				throw std::invalid_argument(label + " would share the file " + stem + ".lt with another model");

			return modelName;
		};

		// trained is the TrainingHeadConfig or TrainingModuleConfig the add-on passed.
		const auto trainNetwork = [&](std::unique_ptr<Model> model, const auto& trained) -> Model& {
			TrainableGroup group(*model, ModelOptimType::ADAM, config.training.optimizer, trained.gradClipNorm, trained.customOptimizer);
			Network& added =
				*_networks.emplace_back(std::make_unique<Network>(Network{std::move(model), std::move(group), trained.learningRate}));
			training.IncludeAuxiliary(*added.model, added.group);

			return *added.model;
		};

		const auto addHead = [&](const std::string& name, const TrainingHeadConfig& head) -> Model& {
			const std::string modelName = modelNameFor("Head", name);
			ModelConfig net(PartialModelConfig{});
			net.layerSizes = head.layerSizes;
			net.activationType = head.activation.value_or(config.auxiliaryActivation);
			net.encoder = head.encoder;
			net.customEncoder = head.customEncoder;
			net.gameMode = config.networks.gameMode;
			net.numInputs = head.inputs;
			net.numOutputs = head.outputs;

			// A model that reads observations is run on them by the update's memory probe,
			// and its first layer counts as an observation input.
			net.readsObservation = head.readsObservations || net.HasEncoder();

			if (net.readsObservation) {
				const std::string label = "Head \"" + name + "\" of training add-on \"" + addOn.name + "\"";
				const int standardized = config.networks.StandardizedWidth(obsWidth);
				net.standardizedInputs = standardized;

				if (head.inputs != obsWidth)
					throw std::invalid_argument(label + " reads observations, so it needs " + std::to_string(obsWidth) + " inputs");
				if (config.obsStandardization.enabled && head.encoder && head.encoder->input.bigPadTokens)
					throw std::invalid_argument(label + " has the big-pad token, which can't be used with observation standardization");
				if (config.obsStandardization.enabled && net.StandardizedWidth() > standardized)
					throw std::invalid_argument(
						label + " has an encoder that standardizes the first " + std::to_string(net.StandardizedWidth()) +
						" observation features, but the stage only measures the first " + std::to_string(standardized)
					);
			}

			return trainNetwork(std::make_unique<Model>(modelName, net, device), head);
		};

		const auto addModule = [&](const std::string& name,
								   std::shared_ptr<torch::nn::Module> module,
								   const TrainingModuleConfig& trainingConfig) {
			const std::string modelName = modelNameFor("Module", name);
			if (!module || module->parameters().empty())
				throw std::invalid_argument("Module \"" + name + "\" of training add-on \"" + addOn.name + "\" has no parameters to train");

			trainNetwork(std::make_unique<ModuleNetwork>(modelName, std::move(module), device), trainingConfig);
		};

		std::vector<std::pair<std::string, Tensor>> states;
		const auto addState = [&](const std::string& name, Tensor state) {
			const std::string label = "State \"" + name + "\" of training add-on \"" + addOn.name + "\"";
			const auto sameName = [&](const auto& declared) { return declared.first == name; };

			if (name.empty() || !state.defined() || state.requires_grad())
				throw std::invalid_argument(label + " needs a name and a tensor that records no gradients");
			if (std::any_of(states.begin(), states.end(), sameName))
				throw std::invalid_argument(label + " is declared twice");

			states.emplace_back(name, std::move(state));
		};

		std::vector<std::pair<std::string, StepLabel>> labels;
		const auto addLabel = [&](const std::string& name, StepLabel read) {
			const std::string label = "Label \"" + name + "\" of training add-on \"" + addOn.name + "\"";
			const auto sameName = [&](const auto& declared) { return declared.first == name; };

			if (name.empty() || !read)
				throw std::invalid_argument(label + " needs a name and a function");
			if (std::any_of(labels.begin(), labels.end(), sameName))
				throw std::invalid_argument(label + " is declared twice");

			labels.emplace_back(name, std::move(read));
		};

		const TrainingAddOnBuild build{
			.settings = settings,
			.obsWidth = obsWidth,
			.featureWidth = featureWidth,
			.valueFeatureWidth = valueFeatureWidth,
			.actions = actions,
			.criticTrunk = valueTrunk != nullptr,
			.tickSkip = config.tickSkip,
			.gaeGamma = config.advantages.gamma,
			.gaeLambda = config.advantages.lambda,
			.rewardClipRange = config.advantages.ActiveRewardClipRange(),
			.device = device,
			.addHead = addHead,
			.addModule = addModule,
			.addState = addState,
			.addLabel = addLabel
		};
		std::unique_ptr<TrainingAddOn> built = TrainingAddOnRegistry::Build(addOn.name, build);
		const auto refuse = [&](const std::string& reason) {
			throw std::invalid_argument("Training add-on \"" + addOn.name + "\" " + reason);
		};

		if (built->AddsRewards() && config.critic.decomposed.enabled)
			refuse("adds rewards, which a decomposed critic can't train on because its rewards are split by value head");

		if (built->ReplacesPolicyLoss() && config.PPO().useEntropyController)
			refuse("replaces the policy loss, which the entropy controller can't measure; turn off PPO().useEntropyController");

		if (built->ReplacesUpdate()) {
			const std::string features = UpdateFeatures(config);
			if (!features.empty())
				refuse("replaces the update, which these built-in features are part of; turn off " + features);
		}

		if (!ReplacedPart(*built).empty())
			for (const Entry& entry : _addOns)
				if (const std::string part = ReplacedPart(*entry.addOn); !part.empty())
					refuse("replaces " + ReplacedPart(*built) + ", but \"" + entry.name + "\" already replaces " + part);

		_addOns.push_back({addOn.name, std::move(built), std::move(labels), std::move(states), {}});
	}
}

template <typename Visit>
void RocketForge::TrainingAddOnSet::ForEachWithColumns(
	const TrainingRows& shared,
	const std::vector<Tensor>& columns,
	int64_t start,
	int64_t stop,
	Visit&& visit
) const {
	size_t expected = 0;
	for (const Entry& entry : _addOns)
		expected += entry.columns.size();

	TORCH_CHECK(
		columns.size() == expected,
		"The batch holds ",
		columns.size(),
		" add-on columns, but the add-ons' last PrepareRollout set ",
		expected
	);
	size_t next = 0;

	for (const Entry& entry : _addOns) {
		std::map<std::string, Tensor> own;
		for (const std::string& name : entry.columns)
			own[name] = columns[next++].slice(0, start, stop);

		const TrainingRows rows{
			.obs = shared.obs,
			.actions = shared.actions,
			.actionMasks = shared.actionMasks,
			.advantages = shared.advantages,
			.returns = shared.returns,
			.valid = shared.valid,
			.validCount = shared.validCount,
			.features = shared.features,
			.probs = shared.probs,
			.logProbs = shared.logProbs,
			.entropies = shared.entropies,
			.entropyScale = shared.entropyScale,
			.rolloutLogProbs = shared.rolloutLogProbs,
			.valueFeatures = shared.valueFeatures,
			.columns = own,
			.networks = shared.networks
		};
		visit(entry, rows);
	}
}

void RocketForge::TrainingAddOnSet::ApplyLearningRates() {
	for (const auto& network : _networks)
		network->group.SetLearningRate(network->learningRate);
}

void RocketForge::TrainingAddOnSet::SetInputAffine(const Tensor& affine) {
	for (const auto& network : _networks) {
		Model& model = *network->model;
		if (!model.config.readsObservation)
			continue;

		const int64_t firstFeature = 0;
		model.SetInputAffine(affine.defined() ? affine.narrow(1, firstFeature, model.config.StandardizedWidth()) : affine);
	}
}

std::string RocketForge::TrainingAddOnSet::CaptureBlocker() const {
	for (const Entry& entry : _addOns)
		if (!entry.addOn->SupportsCapture())
			return entry.name;

	return {};
}

bool RocketForge::TrainingAddOnSet::ReplacesUpdate() const {
	return std::any_of(_addOns.begin(), _addOns.end(), [](const Entry& entry) { return entry.addOn->ReplacesUpdate(); });
}

void RocketForge::TrainingAddOnSet::RunUpdate(TrainingUpdate& update) {
	for (const Entry& entry : _addOns)
		if (entry.addOn->ReplacesUpdate())
			entry.addOn->Update(update);
}

std::vector<std::pair<std::string, size_t>> RocketForge::TrainingAddOnSet::UpdateColumns() const {
	std::vector<std::pair<std::string, size_t>> columns;
	size_t place = 0;

	for (const Entry& entry : _addOns) {
		for (const std::string& name : entry.columns) {
			if (entry.addOn->ReplacesUpdate())
				columns.emplace_back(name, place);
			++place;
		}
	}

	return columns;
}

bool RocketForge::TrainingAddOnSet::ReadsValueFeatures() const {
	return std::any_of(_addOns.begin(), _addOns.end(), [](const Entry& entry) { return entry.addOn->ReadsValueFeatures(); });
}

std::vector<RocketForge::RolloutLabel> RocketForge::TrainingAddOnSet::Labels() const {
	std::vector<RolloutLabel> result;

	for (const Entry& entry : _addOns)
		for (const auto& [name, read] : entry.labels)
			result.push_back({QualifiedName(entry.name, name), read});

	return result;
}

std::vector<Tensor> RocketForge::TrainingAddOnSet::RolloutValues(const RolloutValueRows& rows) {
	// A forward that records gradients here would tie the heads' weights to this stream, which a later graph capture refuses.
	torch::NoGradGuard noGrad;
	std::vector<Tensor> result;

	for (const Entry& entry : _addOns) {
		const Tensor values = entry.addOn->RolloutValues(rows);
		result.push_back(values.defined() ? values.to(torch::kFloat32) : values);
	}

	return result;
}

bool RocketForge::TrainingAddOnSet::AddsRewards() const {
	return std::any_of(_addOns.begin(), _addOns.end(), [](const Entry& entry) { return entry.addOn->AddsRewards(); });
}

std::map<std::string, Tensor> RocketForge::TrainingAddOnSet::ReadLabels(const Entry& entry, const AddOnRolloutSource& source) {
	std::map<std::string, Tensor> labels;
	for (const auto& [name, read] : entry.labels)
		labels[name] = source.label(QualifiedName(entry.name, name));

	return labels;
}

RolloutRewardRows RocketForge::TrainingAddOnSet::RowsFor(
	size_t index,
	const AddOnRolloutSource& source,
	const std::map<std::string, Tensor>& labels,
	const Tensor& rewards,
	Report& report
) {
	static const Tensor none;

	return {
		.labels = labels,
		.terminals = source.terminals,
		.arenaSteps = source.arenaSteps,
		.orange = source.orange,
		.rewards = rewards,
		.obs = source.obs,
		.truncObs = source.truncObs,
		.actions = source.actions,
		.actionMasks = source.actionMasks,
		.logProbs = source.logProbs,
		.policyProbs = source.policyProbs,
		.values = index < source.values.size() ? source.values[index] : none,
		.truncValues = index < source.truncValues.size() ? source.truncValues[index] : none,
		.report = report
	};
}

void RocketForge::TrainingAddOnSet::AddRewards(const AddOnRolloutSource& source, Tensor& rewards, Report& report) {
	torch::NoGradGuard noGrad;

	for (size_t i = 0; i < _addOns.size(); ++i) {
		const Entry& entry = _addOns[i];
		if (!entry.addOn->AddsRewards())
			continue;

		const std::map<std::string, Tensor> labels = ReadLabels(entry, source);
		Tensor added = entry.addOn->RolloutRewards(RowsFor(i, source, labels, rewards, report));
		if (!added.defined())
			continue;

		added = added.to(torch::kCPU, torch::kFloat32);

		// A nonfinite reward would stay in the running return scale, which every later rollout is divided by.
		TORCH_CHECK(
			added.sizes() == rewards.sizes() && added.isfinite().all().item<bool>(),
			"Training add-on \"",
			entry.name,
			"\" returned rewards that aren't one finite number for each of the rollout's ",
			rewards.size(0),
			" rows"
		);
		rewards = rewards + added;
		report["Add-Ons/" + entry.name + " Reward"] = added.mean().item<float>();
	}
}

std::vector<Tensor> RocketForge::TrainingAddOnSet::PrepareRollout(
	const AddOnRolloutSource& source,
	float returnScale,
	Tensor& advantages,
	Tensor& trains,
	Report& report
) {
	const int64_t rows = advantages.size(0);
	std::vector<Tensor> result;

	for (size_t i = 0; i < _addOns.size(); ++i) {
		Entry& entry = _addOns[i];
		const std::map<std::string, Tensor> labels = ReadLabels(entry, source);
		std::map<std::string, Tensor> columns;

		const std::vector<int64_t> advantageShape = advantages.sizes().vec();

		// A copy, because the add-on can write to the tensor it's given.
		const Tensor chosenBefore = trains.defined() ? trains.clone() : Tensor();
		RolloutRows view{RowsFor(i, source, labels, source.rewards, report), returnScale, advantages, columns, trains};
		entry.addOn->PrepareRollout(view);

		TORCH_CHECK(
			advantages.defined() && advantages.sizes().vec() == advantageShape,
			"Training add-on \"",
			entry.name,
			"\" changed the shape of the advantages"
		);

		if (trains.defined()) {
			trains = trains.cpu();
			TORCH_CHECK(
				trains.scalar_type() == torch::kBool && trains.dim() == 1 && trains.size(0) == rows,
				"Training add-on \"",
				entry.name,
				"\" has to choose the rows that train with one bool for each of the rollout's ",
				rows,
				" rows"
			);

			if (chosenBefore.defined())
				trains = trains.logical_and(chosenBefore);

			TORCH_CHECK(trains.any().item<bool>(), "Training add-on \"", entry.name, "\" left no row of the rollout to train on");
		} else {
			trains = chosenBefore;
		}

		entry.columns.clear();

		for (const auto& [name, column] : columns) {
			TORCH_CHECK(
				column.defined() && column.dim() > 0 && column.size(0) == rows,
				"Column \"",
				name,
				"\" of training add-on \"",
				entry.name,
				"\" needs one entry for each of the rollout's ",
				rows,
				" rows"
			);
			entry.columns.push_back(name);
			result.push_back(column);
		}
	}

	return result;
}

std::vector<std::vector<std::string>> RocketForge::TrainingAddOnSet::ColumnLayout() const {
	std::vector<std::vector<std::string>> layout;
	layout.reserve(_addOns.size());

	for (const Entry& entry : _addOns)
		layout.push_back(entry.columns);

	return layout;
}

Tensor RocketForge::TrainingAddOnSet::PolicyLossTerms(
	const TrainingRows& shared,
	const std::vector<Tensor>& columns,
	int64_t start,
	int64_t stop
) const {
	const auto replaces = [](const Entry& entry) { return entry.addOn->ReplacesPolicyLoss(); };
	if (std::none_of(_addOns.begin(), _addOns.end(), replaces))
		return {};

	Tensor terms;

	ForEachWithColumns(shared, columns, start, stop, [&](const Entry& entry, const TrainingRows& rows) {
		if (!replaces(entry))
			return;

		terms = entry.addOn->PolicyLoss(rows);
		TORCH_CHECK(
			terms.defined() && terms.dim() == 1 && terms.size(0) == stop - start,
			"Training add-on \"",
			entry.name,
			"\" needs a policy loss with one term for each of the ",
			stop - start,
			" rows"
		);
	});

	return terms;
}

void RocketForge::TrainingAddOnSet::AddLosses(
	const TrainingRows& shared,
	const std::vector<Tensor>& columns,
	int64_t start,
	int64_t stop,
	Tensor& loss
) {
	ForEachWithColumns(shared, columns, start, stop, [&](const Entry& entry, const TrainingRows& rows) {
		const Tensor term = entry.addOn->Loss(rows);
		if (!term.defined())
			return;

		TORCH_CHECK(
			term.dim() == 0,
			"Training add-on \"",
			entry.name,
			"\" returned a loss with ",
			term.dim(),
			" dimensions; a loss term is one number"
		);
		loss = loss.defined() ? loss + term : term;
	});
}

void RocketForge::TrainingAddOnSet::ClipGradients() {
	for (const auto& network : _networks)
		network->group.ClipGradients();
}

void RocketForge::TrainingAddOnSet::SaveState(const std::filesystem::path& folder) const {
	c10::Dict<std::string, Tensor> saved;

	for (const Entry& entry : _addOns)
		for (const auto& [name, state] : entry.states)
			saved.insert(QualifiedName(entry.name, name), state.cpu());

	const std::filesystem::path path = folder / STATE_FILE;

	// A save can reuse a folder that holds an earlier add-on's state.
	if (saved.empty()) {
		std::filesystem::remove(path);
		return;
	}

	const std::vector<char> bytes = torch::pickle_save(saved);
	std::ofstream file(path, std::ios::binary);
	file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
	file.close();

	if (!file)
		RG_ERR_CLOSE("Failed to write the training add-ons' state to " << path);
}

void RocketForge::TrainingAddOnSet::LoadState(const std::filesystem::path& folder) {
	const std::filesystem::path path = folder / STATE_FILE;
	const auto hasState = [](const Entry& entry) { return !entry.states.empty(); };

	if (std::none_of(_addOns.begin(), _addOns.end(), hasState) || !std::filesystem::exists(path))
		return;

	std::ifstream file(path, std::ios::binary);
	const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	if (!file.good() && !file.eof())
		RG_ERR_CLOSE("Failed to read the training add-ons' state from " << path);

	const auto saved = torch::pickle_load(bytes).to<c10::Dict<std::string, Tensor>>();
	torch::NoGradGuard noGrad;

	for (Entry& entry : _addOns) {
		for (auto& [name, state] : entry.states) {
			const auto found = saved.find(QualifiedName(entry.name, name));
			if (found == saved.end())
				continue;

			const Tensor value = found->value();
			TORCH_CHECK(
				value.sizes() == state.sizes() && value.scalar_type() == state.scalar_type(),
				"State \"",
				name,
				"\" of training add-on \"",
				entry.name,
				"\" was saved with another shape or type; rename it to start fresh"
			);
			state.copy_(value);
		}
	}
}

void RocketForge::TrainingAddOnSet::OnCheckpointLoaded() {
	for (const Entry& entry : _addOns)
		entry.addOn->OnCheckpointLoaded();
}

void RocketForge::TrainingAddOnSet::FinishUpdate(Report& report) {
	for (const Entry& entry : _addOns)
		entry.addOn->FinishUpdate(report);
}
