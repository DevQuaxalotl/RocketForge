#include <RocketForgeLearner/AlgorithmValidation.h>
#include "PPOLearner.h"
#include <RocketForgeLearner/Training/PolicyUpdateState.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnSet.h>
#include <RocketForgeLearner/AddOns/SelfImitation/SelfImitation.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherPenalty.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherController.h>
#include <RocketForgeLearner/AddOns/Reachability/Reachability.h>
#include <RocketForgeLearner/AddOns/EntropyControl/EntropyController.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeLearner/Transfer/TransferUpdate.h>

#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>

#include <algorithm>
#include <fstream>
#include <ATen/Context.h>
#include <limits>
#include <optional>
#ifdef RG_CUDA_SUPPORT
#include <ATen/cuda/CUDAContext.h>
#endif

#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/Networks/ModelNames.h>

using namespace torch;

RocketForge::PPOLearner::~PPOLearner() = default;

RocketForge::Model* RocketForge::PPOLearner::GoalHead() const {
	return _goal ? &_goal->Head() : nullptr;
}

void RocketForge::PPOLearner::InitializeTraining(RocketForge::NetworkSet networks) {
	_policyUpdate.reset();
	_customSteps.clear();
	_training = std::make_unique<RocketForge::TrainableNetworks>(std::move(networks), _config);
	_critic = RocketForge::Critic::Create(Networks(), _config);
}

torch::Tensor RocketForge::PPOLearner::InferCriticHeads(torch::Tensor obs, torch::Tensor* disagreement, torch::Tensor* goalValues) const {
	if (!goalValues)
		return ValueCritic().Predict(obs, disagreement);

	TORCH_CHECK(_goal, "Goal critic predictions require an enabled goal critic");
	const auto readGoal = [&](const torch::Tensor& goalInput, const torch::Tensor&) { *goalValues = _goal->Values(goalInput); };

	return ValueCritic().Predict(obs, disagreement, readGoal);
}

torch::Tensor RocketForge::PPOLearner::PolicyProbs(const torch::Tensor& features, const torch::Tensor& actionMasks) const {
	const Tensor logits = Networks().Policy().Forward(features);
	const bool fp16 = _config.compute.trainingPrecision == TrainingPrecision::FP16;
	const NetworkInferenceSettings& inference = _config.networks.inference;
	const Tensor probs =
		PolicyProbsFromLogits(fp16 ? logits.to(kFloat) : logits, actionMasks, inference.temperature, inference.minActionProbability);

	return probs.to(kFloat);
}

torch::Tensor RocketForge::PPOLearner::InferPolicyProbs(const torch::Tensor& obs, const torch::Tensor& actionMasks) const {
	RG_NO_GRAD;
	const TrainingPrecision precision = _config.compute.trainingPrecision;
	AutocastGuard autocast(precision != TrainingPrecision::FP32, precision == TrainingPrecision::FP16 ? at::kHalf : at::kBFloat16);
	const int64_t rows = obs.size(0);
	std::vector<Tensor> chunks;

	for (int64_t start = 0; start < rows; start += MicroBatchRows()) {
		const int64_t stop = std::min(start + MicroBatchRows(), rows);
		chunks.push_back(PolicyProbs(Networks().SharedFeatures(obs.slice(0, start, stop)), actionMasks.slice(0, start, stop)));
	}

	return torch::cat(chunks);
}

RocketForge::PPOLearner::PPOLearner(
	int obsSize,
	int numActions,
	RocketForge::LearnerConfig& config,
	Device _device,
	bool initializeModels,
	int numCriticOutputs
) :
		device(_device),
		_config(config),
		_policyLearningRate(config.training.policy.learningRate),
		_criticLearningRate(config.training.critic.learningRate) {
	_config.networks.gameMode = static_cast<RocketSim::GameMode>(_config.gameMode);

	if (_config.rollout.microBatchSize == 0)
		_config.rollout.microBatchSize = _config.rollout.batchSize;

	const bool ppo = _config.Algorithm() == RocketForge::LearnerAlgorithm::PPO;
	const TrainingPrecision requested = _config.compute.trainingPrecision;
	_config.compute.trainingPrecision = ResolveTrainingPrecision(requested, device.is_cuda(), ppo);
	if (_config.compute.trainingPrecision != requested)
		RG_LOG("FP16 training needs PPO on CUDA, so this " << (ppo ? "CPU" : "PPG") << " learner trains in FP32 instead");

	const char* error = RocketForge::AlgorithmValidationError(_config, numCriticOutputs);
	TORCH_CHECK(!error, error);

	// Both algorithms use the same global matmul settings during training.
	at::globalContext().setAllowTF32CuBLAS(_config.compute.useTF32Matmul && device.is_cuda());

	// The GPU's BF16 capability is checked where the learner picks its device.
	TORCH_CHECK(_config.compute.trainingPrecision != TrainingPrecision::BF16 || device.is_cuda(), "BF16 training requires CUDA");

	InitFisherController();
	if (!initializeModels)
		return;
	RG_LOG("PPO training precision: " << TRAINING_PRECISION_NAMES.NameOf(_config.compute.trainingPrecision));
	_config.policyUpdate.policyObjective.mode = _config.policyUpdate.policyObjective.EffectivePPOMode();

	if (_config.PPO().useEntropyController.has_value())
		entropyController = std::make_unique<EntropyController>(_config);

	const RocketForge::CriticNeeds needs = RocketForge::CriticNeeds::FromConfig(_config, numCriticOutputs);
	const bool goal = RocketForge::FindGoalCritic(_config) != nullptr;
	const int bins = _config.UsesHlGauss() ? static_cast<int>(_config.critic.useHlGauss->bins) : 0;

	if (RocketForge::ResolveCriticNetworkCount(_config) == 0)
		RG_LOG("Training without a critic: unless a training add-on replaces the advantages, they are discounted reward sums");

	const RocketForge::NetworkShape shape{
		.obsSize = obsSize,
		.numActions = numActions,
		.criticOutputs = needs.streams,
		.criticNetworks = RocketForge::ResolveCriticNetworkCount(_config),
		.valueTrunk = needs.valueTrunk,
		.histogramBins = bins
	};
	std::unique_ptr<Model> goalHead;
	InitializeTraining(RocketForge::NetworkSet(_config.networks, shape, device, goal ? &goalHead : nullptr));
	if (goalHead)
		_goal = std::make_unique<RocketForge::GoalCritic>(std::move(goalHead), Training(), _config);

	if (_config.UsesReachability()) {
		auto& settings = *_config.PPO().useReachability;
		settings.activationType = settings.activationType.value_or(_config.auxiliaryActivation);

		reach = std::make_unique<Reachability>(
			settings,
			Training(),
			Networks().Policy().config.numInputs,
			numActions,
			device,
			_config.training.optimizer,
			static_cast<RocketSim::GameMode>(_config.gameMode)
		);

		// An unresolved seed (-1) keeps the state's default, so a bare learner stays reproducible.
		if (_config.randomSeed != -1)
			reach->state.seed = _config.randomSeed;
	}

	if (!_config.PPO().addOns.empty())
		_customAddOns = std::make_unique<TrainingAddOnSet>(_config.PPO().addOns, _config, Training(), obsSize, numActions, device);

	FinishNetworkSetup(obsSize, numActions);
}

void RocketForge::PPOLearner::FinishNetworkSetup(int obsSize, int numActions) {
	SetLearningRates(_policyLearningRate, _criticLearningRate);

	RG_LOG("Model parameter counts:");
	uint64_t total = 0;

	for (auto model : Models()) {
		uint64_t count = model->GetParamCount();
		RG_LOG("\t\"" << model->modelName << "\": " << Utils::NumToStr(count));
		total += count;
	}
	RG_LOG("\t[Total]: " << Utils::NumToStr(total));

	if (_config.policyUpdate.guidingPolicy) {
		RG_LOG("Guiding policy enabled, loading from " << _config.policyUpdate.guidingPolicy->path << "...");
		_guidingPolicyNetworks = RocketForge::NetworkSet(_config.networks, {obsSize, numActions}, device);
		const bool includeCritic = false;
		_guidingPolicyNetworks.Load(_config.policyUpdate.guidingPolicy->path, includeCritic);
	}
}

RocketForge::SelfImitation& RocketForge::PPOLearner::InitSelfImitation() {
	if (!_selfImitation) {
		ModelConfig critic = _config.networks.BuildModelConfig(_config.networks.critic);
		critic.numInputs = (Networks().ValueTrunk() ? Networks().ValueTrunk() : Networks().Critic())->config.numInputs;
		critic.numOutputs = Networks().Critic()->config.numOutputs;
		_selfImitation = std::make_unique<SelfImitation>(critic, _config, device, Networks().SharedHead() != nullptr);
	}
	return *_selfImitation;
}

void RocketForge::PPOLearner::PrepareSelfImitation(
	ExperienceTensors& batch,
	const Tensor& targets,
	const Tensor& values,
	const Tensor& scaledRewards,
	const Tensor& terminals,
	const Tensor& bootstrapStates,
	Report& report,
	const Tensor& stateRows
) {
	if (!_config.PPO().useSelfImitation) {
		batch.scoringReturns = Tensor();
		batch.silWeights = Tensor();
		return;
	}

	SelfImitation& selfImitation = InitSelfImitation();
	Tensor bootstraps;
	if (bootstrapStates.defined() && bootstrapStates.size(0) > 0)
		bootstraps = selfImitation.ScoringBootstraps(Networks().SharedHead(), bootstrapStates, MicroBatchRows());
	batch.scoringReturns = SelfImitation::ScoringReturns(scaledRewards, terminals, bootstraps, _config.advantages.gamma).to(device);

	// The stage's rows set how many optimizer steps the fit takes.
	// The machine's and the fitted rows only bound a pass's memory, so they never change what it learns.
	const int64_t stepRows = _config.rollout.OptimizerStepRows();
	selfImitation.Prepare(batch, targets, values, Networks().SharedHead(), stepRows, MicroBatchRows(), report, stateRows);
}

void RocketForge::PPOLearner::Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration) {
	Timer learnTimer = {};

	if (_customAddOns && _customAddOns->ReplacesUpdate())
		RunReplacedUpdate(experience, report, isFirstIteration);
	else
		RunPolicyUpdate(experience, report, isFirstIteration, _config.PPO().epochs, PolicyPhase::JointPPO);

	report["Timing/Learn Time"] = learnTimer.Elapsed();
}

void RocketForge::PPOLearner::EndTransfer() {
	if (!_transferGroup)
		return;

	_transferGroup->ZeroGradients();
	_transferUpdate.reset();
	_transferGroup.reset();

	// The transfer's first batch measured only the policy, so PPO's own first batch has to fit the microbatch again.
	_fittedMicroBatch = 0;
	_microBatchMeasured = false;
	Training().ResetOptimizers();
	SetLearningRates(_policyLearningRate, _criticLearningRate);
}

void RocketForge::PPOLearner::InitFisherController() {
	if (!fisherController && _config.policyUpdate.useFisherPenalty && _config.policyUpdate.useFisherPenalty->Adaptive())
		fisherController = std::make_unique<FisherController>(*_config.policyUpdate.useFisherPenalty);
}

double RocketForge::PPOLearner::FisherCoefficient() const {
	if (fisherController)
		return fisherController->Coefficient();
	return _config.policyUpdate.useFisherPenalty ? _config.policyUpdate.useFisherPenalty->coefficient : 0.0;
}

void RocketForge::PPOLearner::BeginTransfer(float learningRate, const std::filesystem::path& resumeFolder) {
	_policyUpdate.reset();
	_customSteps.clear();
	InitFisherController();
	std::vector<RocketForge::ModelParameter> parameters;

	// Existing transfer checkpoints index Adam moments in shared-head, then policy parameter order.
	for (Model* model : {Networks().SharedHead(), &Networks().Policy()}) {
		if (model) {
			const auto group = model->Parameters();
			parameters.insert(parameters.end(), group.begin(), group.end());
		}
	}

	ModelOptimizerSettings settings;
	settings.adamEpsilon = 1e-8;

	auto optimizer = std::make_unique<RocketForge::TrainableGroup>(
		"transfer",
		std::move(parameters),
		ModelOptimType::ADAM,
		settings,
		1.f,
		TRANSFER_OPTIMIZER_FILE_NAME
	);
	optimizer->SetLearningRate(learningRate);

	if (!resumeFolder.empty())
		optimizer->Load(resumeFolder, device, true);

	// PPO and self-imitation state can occupy device memory throughout a long transfer.
	// PPO creates fresh optimizer state when control returns to it.
	Training().ReleaseOptimizerState();
	if (entropyController)
		entropyController->Reset();
	_selfImitation.reset();
	_transferUpdate = std::make_unique<TransferUpdateState>(_config.randomSeed, device);
	_transferGroup = std::move(optimizer);
}

void RocketForge::PPOLearner::SaveAlgorithmState(const std::filesystem::path& folder) const {
	// A PPO save may reuse a directory that contained a partial PPG cycle.
	std::filesystem::remove(folder / PPG_AUX_BUFFER_FILE_NAME);
}

void RocketForge::PPOLearner::RemoveObsoleteCheckpointFiles(const std::filesystem::path& folder) const {
	Training().RemoveObsoleteModelFiles(folder);
	if (!_selfImitation)
		SelfImitation::RemoveCheckpoint(folder);
}

void RocketForge::PPOLearner::SaveTo(std::filesystem::path folderPath) {
	const int networks = Networks().CriticNetworkCount();

	// The enclosing Learner saves matching running stats before calling SaveTo on a full checkpoint.
	std::ifstream statsFile(folderPath / RUNNING_STATS_FILE_NAME);

	if (statsFile) {
		TORCH_CHECK(
			CheckpointFolders::CheckpointCriticNetworks(folderPath) == networks,
			"Checkpoint critic layout disagrees with RUNNING_STATS.json in ",
			folderPath.string()
		);
		const auto stats = nlohmann::json::parse(statsFile);
		TORCH_CHECK(
			stats.value("goal_critic", false) == (_goal != nullptr),
			"Goal critic layout disagrees with RUNNING_STATS.json in ",
			folderPath.string()
		);
		TORCH_CHECK(
			CheckpointFolders::StatsUseCriticTrunk(stats) == (Networks().ValueTrunk() != nullptr),
			"Critic trunk layout disagrees with RUNNING_STATS.json in ",
			folderPath.string()
		);
	}

	const bool histogram = Networks().Histogram() != nullptr;
	HlGaussCheckpoint::CheckDeclaration(folderPath, histogram);
	const bool marked = HlGaussCheckpoint::BeginWrite(folderPath, histogram);
	Training().Save(folderPath, !_transferGroup);
	SaveAlgorithmState(folderPath);
	if (_customAddOns)
		_customAddOns->SaveState(folderPath);
	if (reach)
		reach->Save(folderPath);
	else if (std::filesystem::exists(folderPath / Reachability::STATE_FILE)) {
		// A disabled save can reuse a directory containing older auxiliary weights.
		ReachTrainingState disabled;
		disabled.enabled = false;
		std::string error;
		TORCH_CHECK(JsonSaveToFile(disabled, folderPath / Reachability::STATE_FILE, &error), error);
	}

	if (_transferGroup) {
		_transferGroup->Save(folderPath);
	} else {
		if (_selfImitation)
			_selfImitation->Save(folderPath);

		// A PPO save supersedes supervised transfer in a reused checkpoint directory.
		const auto transferState = folderPath / TRANSFER_OPTIMIZER_FILE_NAME;
		if (std::filesystem::is_regular_file(transferState))
			std::filesystem::remove(transferState);
	}

	ValueCritic().SaveCheckpoint(folderPath);
	RemoveObsoleteCheckpointFiles(folderPath);
	if (marked)
		HlGaussCheckpoint::FinishWrite(folderPath, histogram, !_transferGroup);
}

void RocketForge::PPOLearner::LoadSelfImitation(const std::filesystem::path& folder) {
	_selfImitation.reset();
	if (_config.Algorithm() == RocketForge::LearnerAlgorithm::PPO && _config.PPO().useSelfImitation &&
		!std::filesystem::exists(folder / TRANSFER_OPTIMIZER_FILE_NAME) && SelfImitation::HasCheckpoint(folder))
		InitSelfImitation().Load(folder);
}

void RocketForge::PPOLearner::LoadFrom(std::filesystem::path folder, bool bootstrap) {
	LoadCheckpoint(folder, {}, {}, bootstrap);
}

void RocketForge::PPOLearner::LoadFromRemappingCriticHeads(
	std::filesystem::path folder,
	const std::vector<std::string>& savedNames,
	const std::vector<std::string>& names,
	bool bootstrap
) {
	LoadCheckpoint(folder, savedNames, names, bootstrap);
}

void RocketForge::PPOLearner::LoadCheckpoint(
	const std::filesystem::path& folder,
	const std::vector<std::string>& savedNames,
	const std::vector<std::string>& names,
	bool bootstrap
) {
	TORCH_CHECK(std::filesystem::is_directory(folder), "Invalid checkpoint folder: ", folder.string());
	const auto policyFile = Networks().Policy().GetSavePath(folder);
	TORCH_CHECK(std::filesystem::is_regular_file(policyFile), "Missing policy weights at ", policyFile.string());

	auto load = Models();
	const auto restore = ValueCritic().PlanRestore(folder, bootstrap, !savedNames.empty() || !names.empty(), GoalHead(), load);

	Networks().ValidateCheckpoint(folder);

	// The loss scale isn't saved, so training from a checkpoint always starts at the same one.
	_policyUpdate.reset();
	_customSteps.clear();
	_lossScaler = {};
	EndTransfer();

	if (reach)
		reach->PrepareLoad(load, folder);

	for (Model* model : load)
		model->Load(folder, true);

	if (Model* goal = GoalHead(); goal && !restore.savedGoal) {
		// LoadFrom can also switch checkpoints on an already-trained learner.
		Model fresh(RocketForge::GOAL_CRITIC_MODEL_NAME, goal->config, device);
		goal->CopyWeightsFrom(fresh);
	}

	ValueCritic().RestoreWeights(folder, restore, savedNames, names);
	Training().ResetOptimizers();

	const bool hasPpoOptimizers = !std::filesystem::exists(folder / TRANSFER_OPTIMIZER_FILE_NAME);
	_policyOptimizerRestored = hasPpoOptimizers;

	if (hasPpoOptimizers) {
		for (Model* model : load) {
			const bool required =
				(reach && reach->Find(model->modelName)) || (model == Networks().Histogram() && restore.restoreHistogram && !bootstrap);
			TrainableGroup& group = Training().GroupFor(*model);
			const bool restored = group.Load(folder, device, required);
			const bool trainsPolicy = &group == &Training().PolicyGroup() || &group == Training().SharedHeadGroup();

			if (trainsPolicy && !restored)
				_policyOptimizerRestored = false;
		}
	}

	LoadSelfImitation(folder);
	LoadAlgorithmState(folder, bootstrap);

	if (_customAddOns) {
		_customAddOns->LoadState(folder);
		_customAddOns->OnCheckpointLoaded();
	}

	SetLearningRates(_policyLearningRate, _criticLearningRate);
}

void RocketForge::PPOLearner::SetLearningRates(float policyLR, float criticLR) {
	_policyLearningRate = policyLR;
	_criticLearningRate = criticLR;

	Training().SetLearningRates(policyLR, criticLR);
	if (reach)
		reach->SetLearningRate(_config.PPO().useReachability->learningRate);
	if (Model* head = Networks().Histogram(); head && criticLR && _config.critic.useHlGauss->learningRate > 0)
		Training().GroupFor(*head).SetLearningRate(_config.critic.useHlGauss->learningRate);
	if (_goal)
		_goal->Group().SetLearningRate(RocketForge::FindGoalCritic(_config)->learningRate);
	if (_customAddOns)
		_customAddOns->ApplyLearningRates();
}
