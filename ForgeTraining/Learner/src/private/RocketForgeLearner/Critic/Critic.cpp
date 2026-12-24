#include "Critic.h"
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeLearner/Critic/HlGauss/HlGaussLoss.h>
#include <RocketForgeLearner/Critic/PerModeCriticStats.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeLearner/Rollout/RolloutGrid.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/ModelNames.h>

using namespace RocketForge;
using torch::Tensor;

namespace {
	std::filesystem::path CriticNetworkFile(const std::filesystem::path& folder, int index, const std::string& suffix) {
		std::string name = RocketForge::CriticNetworkName(index) + suffix;
		for (char& c : name)
			c = (char)toupper(c);
		return folder / (name + ".lt");
	}

	// The ordered parameters of an ordinary critic are exactly its encoder followed by its private tail.
	void CopyValueParameterSections(RocketForge::Model& full, RocketForge::Model& body, RocketForge::Model& tail, bool split) {
		const auto flat = full.parameters();
		auto sections = body.parameters();
		const auto suffix = tail.parameters();
		sections.insert(sections.end(), suffix.begin(), suffix.end());
		TORCH_CHECK(sections.size() == flat.size(), "Incompatible critic parameter layout");

		for (size_t i = 0; i < sections.size(); ++i) {
			if (split)
				sections[i].copy_(flat[i]);
			else
				flat[i].copy_(sections[i]);
		}
	}

	// Returns this microbatch's share of the critic loss over its optimizer batch,
	// which has validRows rows that train, then padding up to paddedRows.
	torch::Tensor MainCriticLoss(
		const NetworkSet& modelSet,
		const torch::Tensor& features,
		const torch::Tensor& targets,
		const torch::Tensor& weights,
		const torch::Tensor& valid,
		const torch::Tensor& validCount,
		int64_t validRows,
		int64_t paddedRows,
		int64_t start,
		torch::Tensor* comparator
	) {
		const int networks = modelSet.CriticNetworkCount();
		std::vector<torch::Tensor> predictions;

		if (comparator) {
			// Handoff compares the histogram to the ensemble on every row; the caller masks the padding.
			// Reuse those forwards for the training slices.
			for (int index = 0; index < networks; index++) {
				const auto prediction = modelSet.Critic(index)->Forward(features).to(torch::kFloat);
				predictions.push_back(prediction);
				const auto values = prediction.detach().flatten().to(torch::kFloat64);
				*comparator = comparator->defined() ? *comparator + values : values;
			}

			*comparator /= static_cast<double>(networks);
		}

		const auto loss = [&](int index, int64_t offset, int64_t count) {
			const torch::Tensor target = targets.narrow(0, offset, count);
			const torch::Tensor values = (comparator ? predictions[index].narrow(0, offset, count)
													 : modelSet.Critic(index)->Forward(features.narrow(0, offset, count)).to(torch::kFloat))
											 .view_as(target);
			torch::Tensor errors = (values - target).square();
			if (weights.defined())
				errors = errors * weights.narrow(0, offset, count);

			// A row's term averages over its reward heads, so the loss is the mean over every head of every valid row.
			const torch::Tensor rowTerms = errors.dim() > 1 ? errors.flatten(1).mean(1) : errors;
			return RocketForge::ValidMean(rowTerms, valid.narrow(0, offset, count), validCount);
		};

		const CriticRowPartition partition{networks, validRows, paddedRows, start, features.size(0)};
		if (networks == 1)
			return loss(0, 0, partition.chunkRows);
		torch::Tensor total;

		for (int index = 0; index < networks; index++) {
			const auto [begin, count] = partition.Slice(index);

			if (count > 0 || partition.SharesRows()) {
				const torch::Tensor sliceLoss = loss(index, begin, count);
				total = total.defined() ? total + sliceLoss : sliceLoss;
			}
		}

		RG_ASSERT(total.defined());
		return partition.SharesRows() ? total / networks : total;
	}

	class ScalarCritic final : public Critic {
	public:
		ScalarCritic(NetworkSet& networks, const LearnerConfig& config) : Critic(networks, config) {
			if (config.UsesHlGauss()) {
				const auto& hl = *config.critic.useHlGauss;
				_edges = ModelManager::HistogramEdges(hl.bins, hl.support, networks.Policy().device);
				_histogram = CriticReadout(hl.bins, hl.support, networks.Policy().device);
				_live = hl.warmPasses == 0;
			}
		}

		// Histogram targets need a rows-by-bin-edges workspace.
		bool BoundsLossRows() const override { return _edges.defined(); }

		CriticReadout Readout() const override { return _live ? _histogram : CriticReadout(); }

		CriticLoss Loss(
			const ExperienceTensors& batch,
			int64_t start,
			int64_t stop,
			const Tensor& features,
			int epoch,
			int64_t batchOffset
		) override;

		// The first epoch also measures the handoff comparison.
		int64_t RecordingVariant(int epoch) const override { return _edges.defined() && epoch == 0; }

		void BeginPass() override {
			if (_edges.defined())
				_pass.Begin(_edges.device());
		}

		void FinishPass(Report& report) override {
			if (_edges.defined())
				_pass.Finish(*_config.critic.useHlGauss, _passes, _live, report);
		}

		std::optional<HlGaussCheckpoint> HistogramState() const override {
			if (!_edges.defined())
				return {};
			const auto& hl = *_config.critic.useHlGauss;
			return HlGaussCheckpoint{1, static_cast<int>(hl.bins), hl.support, hl.sigmaRatio, _passes, _live};
		}

		void RestoreHistogram(const std::optional<HlGaussCheckpoint>& state) override {
			_passes = state ? state->passes : 0;
			_live = state ? state->live : _edges.defined() && _config.critic.useHlGauss->warmPasses == 0;
		}

	private:
		Tensor _edges;
		CriticReadout _histogram;
		int64_t _passes = 0;
		bool _live = false;
		HlGaussPass _pass;
	};

	// Stands in for the critic of a stage that trains without one. The update never asks it for a loss.
	class AbsentCritic final : public Critic {
	public:
		AbsentCritic(NetworkSet& networks, const LearnerConfig& config) : Critic(networks, config) {}

		Tensor Values(const Tensor& features, Tensor*) const override {
			return torch::zeros({features.size(0)}, features.options().dtype(torch::kFloat32));
		}

		// Skips the critic's metrics, which would score values that nothing predicted.
		CriticTargets PrepareTargets(
			const RolloutTensors& tensors,
			const RolloutValues& values,
			const RolloutAdvantages& advantages,
			Report& report
		) override {
			return BuildTargets(tensors, values, advantages, report);
		}
	};

	class DecomposedCritic final : public Critic {
	public:
		DecomposedCritic(NetworkSet& networks, const LearnerConfig& config) : Critic(networks, config) {}

		Tensor RewardUnits(const Tensor& predictions) const override {
			TORCH_CHECK(_stats, "Decomposed rollout values require a configured reward head layout");
			return _stats->Denormalize(predictions);
		}

		PopArtStats* HeadStats() const override { return _stats.get(); }

		void SetHeadNames(const std::vector<std::string>& names) override;
		RewardStreams Streams(const RolloutTensors& tensors, const RolloutRewardHeads& heads) const override;
		CriticTargets BuildTargets(const RolloutTensors&, const RolloutValues&, const RolloutAdvantages&, Report&) override;

	private:
		std::unique_ptr<PopArtStats> _stats;
	};
}

CriticNeeds CriticNeeds::FromConfig(const LearnerConfig& config, int outputs) {
	return {outputs, config.critic.decomposed.enabled ? Units::Raw : Units::Scaled, UsesCriticTrunk(config)};
}

Critic::Critic(NetworkSet& networks, const LearnerConfig& config) :
		_networks(networks),
		_config(config),
		_needs(CriticNeeds::FromConfig(config, networks.Critic() ? networks.Critic()->config.numOutputs : 1)) {
}

std::unique_ptr<Critic> Critic::Create(NetworkSet& networks, const LearnerConfig& config) {
	if (!networks.Critic())
		return std::make_unique<AbsentCritic>(networks, config);
	if (config.critic.decomposed.enabled)
		return std::make_unique<DecomposedCritic>(networks, config);
	return std::make_unique<ScalarCritic>(networks, config);
}

void Critic::SetHeadNames(const std::vector<std::string>&) {
	TORCH_CHECK(false, "Reward head names require a decomposed critic");
}

void DecomposedCritic::SetHeadNames(const std::vector<std::string>& names) {
	TORCH_CHECK(names.size() == _needs.streams, "Invalid decomposed critic head layout");
	_stats = std::make_unique<PopArtStats>(names, _config.critic.decomposed.popArtBeta, _config.critic.decomposed.popArtSigmaFloor);
}

void Critic::SaveStats(nlohmann::json& stats) const {
	if (auto* heads = HeadStats())
		SaveValueHeads(stats, *heads);
}

ValueHeadsLoadResult Critic::LoadStats(const nlohmann::json& stats) {
	return LoadValueHeads(stats, HeadStats());
}

Tensor Critic::Predict(const Tensor& obs, Tensor* disagreement, const ValueInputHook& onValueInput) const {
	const Tensor features = _networks.ValueFeatures(_networks.SharedFeatures(obs));

	if (onValueInput)
		onValueInput(_networks.ValueTrunk() ? features : obs, features);

	return Values(features, disagreement);
}

Tensor Critic::Values(const Tensor& features, Tensor* disagreement) const {
	return _networks.CriticHeadsFromFeatures(features, disagreement, Readout());
}

Tensor Critic::RewardUnits(const Tensor& predictions) const {
	return predictions.flatten();
}

RewardStreams Critic::Streams(const RolloutTensors& tensors, const RolloutRewardHeads&) const {
	return {tensors.rewards, {}, {}};
}

RewardStreams DecomposedCritic::Streams(const RolloutTensors& tensors, const RolloutRewardHeads& heads) const {
	return {tensors.headRewards, heads.weights, heads.presence};
}

CriticTargets Critic::PrepareTargets(
	const RolloutTensors& tensors,
	const RolloutValues& values,
	const RolloutAdvantages& advantages,
	Report& report
) {
	const torch::Tensor& combinedValues = advantages.combinedValues;
	const std::vector<ModeCriticStats> modes =
		ComputePerModeCriticStats(combinedValues, advantages.targetValues, advantages.advantages, advantages.returns, tensors.playerCounts);

	for (const ModeCriticStats& mode : modes) {
		const std::string label = TeamSizeLabel(mode.playerCount);
		if (mode.explainedVariance.has_value())
			report["Critic/Explained Variance " + label] = *mode.explainedVariance;
		report["Critic/Value Error " + label] = mode.valueError;
		report["Critic/Advantage STD " + label] = mode.advantageStd;
		report["Critic/Mean Absolute Return " + label] = mode.avgAbsReturn;
		report["Critic/Mean Advantage " + label] = mode.meanAdvantage;
	}

	return BuildTargets(tensors, values, advantages, report);
}

CriticTargets Critic::BuildTargets(const RolloutTensors&, const RolloutValues&, const RolloutAdvantages& advantages, Report&) {
	return {advantages.targetValues, {}};
}

CriticTargets DecomposedCritic::BuildTargets(
	const RolloutTensors& tensors,
	const RolloutValues& values,
	const RolloutAdvantages& advantages,
	Report& report
) {
	TORCH_CHECK(_stats, "Decomposed critic targets require a configured reward head layout");
	CriticTargets targets;
	const torch::Tensor& presence = advantages.samplePresence;
	const torch::Tensor& sampleWeights = advantages.sampleWeights;
	targets.targets = ApplyPopArtUpdate(*_stats, _networks.Critics(), advantages.headGAE.headTargets, presence);

	const torch::Tensor sigmas = _stats->GetSigmas();
	targets.lossWeights = ComputeCriticLossWeights(presence, sampleWeights, sigmas, _config.critic.decomposed.lossWeighting);

	const auto& heads = _stats->GetHeads();
	const std::vector<ValueHeadStats> headStats =
		ComputeValueHeadStats(values.values, advantages.headGAE.headTargets, presence, sampleWeights, sigmas, tensors.playerCounts);
	const bool logDetailedHeadMetrics = _config.critic.decomposed.logDetailedHeadMetrics;
	const torch::Tensor means = _stats->GetMeans();

	for (size_t headIdx = 0; headIdx < heads.size(); headIdx++) {
		const std::string& name = heads[headIdx].name;
		report["Value Heads/" + name + " Sigma"] = sigmas[(int64_t)headIdx].item<float>();
		report["Value Heads/" + name + " Contribution Share"] = headStats[headIdx].contributionShare;

		if (logDetailedHeadMetrics) {
			report["Value Heads/" + name + " Mean"] = means[(int64_t)headIdx].item<float>();
			report["Value Heads/" + name + " Loss"] = headStats[headIdx].normalizedLoss;
		}

		for (const HeadModeStats& mode : headStats[headIdx].modes) {
			const std::string modeSuffix = " " + TeamSizeLabel(mode.playerCount);
			if (mode.explainedVariance.has_value())
				report["Value Heads/" + name + " Explained Variance" + modeSuffix] = *mode.explainedVariance;

			if (!logDetailedHeadMetrics)
				continue;

			if (mode.targetStd.has_value())
				report["Value Heads/" + name + " Target STD" + modeSuffix] = *mode.targetStd;
			report["Value Heads/" + name + " Contribution Share" + modeSuffix] = mode.contributionShare;
		}
	}

	report["Value Heads/Heads At Sigma Floor"] = _stats->CountHeadsAtFloor();
	return targets;
}

CriticLoss Critic::Loss(
	const ExperienceTensors& batch,
	int64_t start,
	int64_t stop,
	const Tensor& features,
	int epoch,
	int64_t batchOffset
) {
	const auto target = batch.targetValues.slice(0, start, stop);
	const auto weights = batch.criticLossWeights.defined() ? batch.criticLossWeights.slice(0, start, stop) : Tensor();
	return {
		MainCriticLoss(
			_networks,
			features,
			target,
			weights,
			batch.valid.slice(0, start, stop),
			batch.validCount,
			batch.validRows,
			batch.paddedRows,
			batchOffset + start,
			nullptr
		),
		{}
	};
}

CriticLoss ScalarCritic::Loss(
	const ExperienceTensors& batch,
	int64_t start,
	int64_t stop,
	const Tensor& features,
	int epoch,
	int64_t batchOffset
) {
	if (!_edges.defined())
		return Critic::Loss(batch, start, stop, features, epoch, batchOffset);

	const Tensor target = batch.targetValues.slice(0, start, stop);
	const Tensor valid = batch.valid.slice(0, start, stop);
	Tensor baseline;

	const auto regression = MainCriticLoss(
		_networks,
		_live ? features.detach() : features,
		target,
		{},
		valid,
		batch.validCount,
		batch.validRows,
		batch.paddedRows,
		batchOffset + start,
		epoch == 0 ? &baseline : nullptr
	);

	const auto histogram = _pass.Loss(
		*_networks.Histogram(),
		_live ? features : features.detach(),
		target,
		valid,
		batch.validCount,
		_edges,
		_histogram.Centers(),
		*_config.critic.useHlGauss,
		baseline
	);

	return {regression, histogram};
}

void Critic::SaveCheckpoint(const std::filesystem::path& folderPath) const {
	if (auto state = HistogramState()) {
		std::string error;
		TORCH_CHECK(JsonSaveToFile(*state, folderPath / "HLG_STATE.json", &error), error);
	}
}

Critic::RestorePlan Critic::PlanRestore(
	const std::filesystem::path& folder,
	bool bootstrap,
	bool remap,
	Model* goal,
	std::vector<Model*>& load
) const {
	const auto histogram = HlGaussCheckpoint::Read(folder);
	const bool savedGoal = CheckpointFolders::CheckpointUsesGoalCritic(folder);
	const bool savedTrunk = CheckpointFolders::CheckpointUsesCriticTrunk(folder);
	const int savedNetworks = CheckpointFolders::CheckpointCriticNetworks(folder);

	// Without critics there is nothing to rebuild from the saved ones.
	const std::vector<Model*> critics = _networks.Critics();
	const bool convert = !critics.empty() && savedTrunk != (_networks.ValueTrunk() != nullptr);
	TORCH_CHECK(!convert || _config.networks.critic.IsValid(), "Cannot fold a saved critic trunk into a linear critic");
	const auto hl = _config.UsesHlGauss() ? *_config.critic.useHlGauss : HlGaussConfig{};
	const bool compatible = histogram && histogram->bins == hl.bins && histogram->support == hl.support && !convert;
	const bool restoreHistogram = _config.UsesHlGauss() && compatible;

	if (_config.UsesHlGauss()) {
		TORCH_CHECK(!histogram || compatible || bootstrap, "Incompatible HL-Gauss support, bin count or trunk on resume");
		TORCH_CHECK(
			restoreHistogram || hl.warmPasses > 0 || hl.freshStart,
			"Starting HL-Gauss live from another checkpoint requires HL-Gauss Fresh Start"
		);

		if (restoreHistogram && !bootstrap && !std::filesystem::is_regular_file(folder / TRANSFER_OPTIMIZER_FILE_NAME)) {
			const auto path = folder / "HLG_OPTIM.lt";
			TORCH_CHECK(
				std::filesystem::is_regular_file(path) && std::filesystem::file_size(path) > 0,
				"Missing or empty HL-Gauss optimizer in ",
				folder.string()
			);
		}
	}

	// Splitting separate critics keeps only the first one's lower layers, as the shared trunk.
	// The other critics' output layers never trained on those, so only the first critic is restored and the others copy it.
	const bool splitsFlatCritics = convert && !savedTrunk;
	const int usableNetworks = splitsFlatCritics ? 1 : (int)critics.size();
	const int restoredNetworks = std::min(savedNetworks, usableNetworks);
	for (int index = restoredNetworks; index < (int)critics.size(); index++)
		std::erase(load, critics[index]);
	if (!restoreHistogram)
		std::erase(load, _networks.Histogram());
	if (!savedGoal)
		std::erase(load, goal);

	// A stage without critics reads none of the saved value files.
	if (!critics.empty()) {
		// Actor-only exports can bootstrap fresh values. A full resume or a saved critic optimizer requires the matching weights.
		const bool fullResume = !bootstrap && savedNetworks > 0 && std::filesystem::is_regular_file(folder / RUNNING_STATS_FILE_NAME);
		if (fullResume || savedGoal || savedTrunk || savedNetworks > 1 || std::filesystem::exists(folder / "CRITIC_OPTIM.lt"))
			TORCH_CHECK(std::filesystem::is_regular_file(folder / "CRITIC.lt"), "Missing CRITIC.lt in ", folder.string());

		for (int index = 1; index < restoredNetworks; index++) {
			const std::filesystem::path file = CriticNetworkFile(folder, index, "");
			TORCH_CHECK(std::filesystem::is_regular_file(file), "Missing ", file.filename().string(), " in ", folder.string());
		}

		if (savedGoal)
			TORCH_CHECK(std::filesystem::is_regular_file(folder / "GOAL_CRITIC.lt"), "Missing GOAL_CRITIC.lt in ", folder.string());
		if (savedTrunk)
			TORCH_CHECK(std::filesystem::is_regular_file(folder / "CRITIC_TRUNK.lt"), "Missing CRITIC_TRUNK.lt in ", folder.string());
	}

	if (convert || remap) {
		for (Model* critic : critics)
			std::erase(load, critic);
	}

	if (convert) {
		std::erase(load, _networks.ValueTrunk());
		std::erase(load, goal);
	}

	return {histogram, savedGoal, savedTrunk, convert, restoreHistogram, restoredNetworks};
}

void Critic::RestoreWeights(
	const std::filesystem::path& folder,
	const RestorePlan& plan,
	const std::vector<std::string>& savedNames,
	const std::vector<std::string>& headNames
) {
	const auto device = _networks.Policy().device;
	const bool remap = !savedNames.empty() || !headNames.empty();
	constexpr bool allowMissingFile = false;
	Model* trunk = _networks.ValueTrunk();
	const auto critics = _networks.Critics();

	if (plan.convert && std::filesystem::exists(folder / "CRITIC.lt")) {
		RG_NO_GRAD;

		ModelConfig full = _config.networks.BuildModelConfig(_config.networks.critic);
		full.numInputs = (trunk ? trunk : _networks.Critic())->config.numInputs;
		full.numOutputs = remap ? static_cast<int>(savedNames.size()) : _networks.Critic()->config.numOutputs;
		ModelConfig tailConfig = full;

		const auto bodyConfig = ModelManager::SplitValueTrunk(tailConfig);
		Model body(RocketForge::VALUE_TRUNK_MODEL_NAME, *bodyConfig, device);
		if (plan.savedTrunk)
			body.Load(folder, allowMissingFile);
		const bool splitFlatCheckpoint = !plan.savedTrunk;

		auto restore = [&](Model& destination) {
			Model flat(destination.modelName, full, device);
			Model tail(destination.modelName, tailConfig, device);

			if (plan.savedTrunk) {
				tail.Load(folder, allowMissingFile);
				CopyValueParameterSections(flat, body, tail, splitFlatCheckpoint);
				flat.SetInputAffine(body.GetInputAffine());
			} else {
				flat.Load(folder, allowMissingFile);
				CopyValueParameterSections(flat, body, tail, splitFlatCheckpoint);

				body.SetInputAffine(flat.GetInputAffine());
				trunk->CopyWeightsFrom(body);
			}

			Model& source = plan.savedTrunk ? flat : tail;
			if (remap)
				RemapCriticHeads(destination, source, savedNames, headNames);
			else
				destination.CopyWeightsFrom(source);
		};

		for (int index = 0; index < plan.restoredNetworks; index++)
			restore(*critics[index]);
		RG_LOG("Changed the critic's trunk layout and rebuilt the value optimizer state");
	} else if (remap) {
		auto restore = [&](Model& critic) {
			ModelConfig savedConfig = critic.config;
			savedConfig.numOutputs = static_cast<int>(savedNames.size());
			Model saved(critic.modelName, savedConfig, device);
			saved.Load(folder, allowMissingFile);
			RemapCriticHeads(critic, saved, savedNames, headNames);
		};
		for (int index = 0; index < plan.restoredNetworks; index++)
			restore(*critics[index]);
	}

	// Networks that weren't restored start as copies of the first, with fresh optimizer state.
	if (std::filesystem::exists(folder / "CRITIC.lt")) {
		for (int index = plan.restoredNetworks; index < (int)critics.size(); index++)
			critics[index]->CopyWeightsFrom(*critics[0]);
	}

	if (_config.UsesHlGauss() && !plan.restoreHistogram) {
		auto fresh = ModelManager::MakeHistogramHead(_networks.Critic()->config, _config.critic.useHlGauss->bins, device);
		_networks.Histogram()->CopyWeightsFrom(*fresh);
		if (!_networks.SharedHead() && !trunk)
			_networks.Histogram()->SetInputAffine(_networks.Critic()->GetInputAffine());
		RG_LOG("Initialized new HL-Gauss head from pass zero");
	} else if (_networks.Critic() && !_config.UsesHlGauss() && plan.histogram && plan.histogram->live) {
		RG_LOG("Using the saved scalar comparator in place of the live HL-Gauss value");
	}

	RestoreHistogram(plan.restoreHistogram ? plan.histogram : std::nullopt);
}
