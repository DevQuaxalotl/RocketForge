#include "PPGLearner.h"

#include <RocketForgeLearner/Training/PolicyUpdateState.h>

#include <algorithm>

#include <RLGymCPP/EnvSet/EnvSet.h>

#include <torch/nn/modules/loss.h>
#include <c10/util/ScopeExit.h>

using namespace torch;
using namespace RocketForge;

namespace {
	constexpr float ACTION_ZERO_PROB = 1e-11f;
}

RocketForge::PPGLearner::PPGLearner(
	int obsSize,
	int numActions,
	RocketForge::LearnerConfig& learnerConfig,
	torch::Device device,
	int64_t maxPhaseRows
) :
		PPOLearner(obsSize, numActions, learnerConfig, device, false),
		_auxBuffer(learnerConfig.PPG().auxiliary.phaseInterval, maxPhaseRows) {
	Config().policyUpdate.policyObjective.mode = PolicyObjective::ClippedPPO;

	MakePPGModels(obsSize, numActions);
	FinishNetworkSetup(obsSize, numActions);
	RG_LOG("PPG policy precision: " << TRAINING_PRECISION_NAMES.NameOf(Config().compute.trainingPrecision));
}

int64_t RocketForge::PPGLearner::MaxPhaseRows(const RLGC::EnvSet& envs, const RocketForge::LearnerConfig& config) {
	const int64_t target = std::max<int64_t>(1, config.rollout.timestepsPerIteration);
	const int64_t players = envs.state.numPlayers;
	const int64_t activeArenas =
		std::count_if(envs.state.gameStates.begin(), envs.state.gameStates.end(), [](const auto& state) { return !state.players.empty(); });
	TORCH_CHECK(activeArenas > 0, "PPG requires an arena with at least one player");

	return players * ((target - 1) / activeArenas + 1);
}

void RocketForge::PPGLearner::MakePPGModels(int obsSize, int numActions) {
	InitializeTraining(NetworkSet(Config().networks, {obsSize, numActions, 1, 1}, device));

	ModelConfig auxConfig{PartialModelConfig{}};
	const Model& policy = Networks().Policy();

	// PPG distills from the last hidden activation, including when it is the policy output.
	auxConfig.numInputs = policy.config.addOutputLayer ? policy.TrunkWidth() : policy.config.FeatureWidth();
	auxConfig.numOutputs = 1;

	auxConfig.activationType = Config().networks.critic.activationType;
	auxConfig.readsObservation = false;
	auxConfig.addLayerNorm = false;
	auxConfig.addOutputLayer = true;
	_auxCritic = std::make_unique<Model>(AUX_CRITIC_MODEL_NAME, auxConfig, device);

	const auto type = ResolveGroupOptimizer(Config(), TrainableGroup::Kind::CRITIC);
	_auxGroup = std::make_unique<TrainableGroup>(
		*_auxCritic,
		type,
		Config().training.optimizer,
		Config().PPG().auxiliary.gradClip,
		Config().training.critic.customOptimizer
	);
	Training().IncludeAuxiliary(*_auxCritic, *_auxGroup);
}

torch::Tensor RocketForge::PPGLearner::InferTrueCritic(torch::Tensor obs) {
	return ValueCritic().Values(obs).flatten();
}

torch::Tensor RocketForge::PPGLearner::InferAuxValue(torch::Tensor obs) {
	Model& policy = Networks().Policy();
	obs = policy.config.addOutputLayer ? Networks().PolicyTrunk(obs) : policy.Forward(obs);
	return AuxCritic().Forward(obs).flatten();
}

void RocketForge::PPGLearner::SetLearningRates(float policyLR, float criticLR) {
	PPOLearner::SetLearningRates(policyLR, criticLR);
	_auxGroup->SetLearningRate(policyLR);
}

void RocketForge::PPGLearner::Learn(ExperienceBuffer& experience, Report& report, bool isFirstIteration) {
	Timer learnTimer = {};

	// Policy phase: PPO on the policy alone, then the critic's own epochs.
	Timer policyTimer = {};
	RunPolicyPhase(experience, report, isFirstIteration);
	report["PPG/Policy Phase Time"] = policyTimer.Elapsed();

	// Keep the rollout for the auxiliary phase.
	_auxBuffer.Append(experience.data);
	report["PPG/Aux Buffer Timesteps"] = (double)_auxBuffer.Size();
	report["PPG/Policy Phases Since Aux"] = _auxBuffer.Phases().size();

	// Auxiliary phase: once the buffer holds enough policy phases, distill value into the policy network.
	if (_auxBuffer.Full()) {
		Timer auxTimer = {};
		RunAuxiliaryPhase(report);
		report["PPG/Aux Phase Time"] = auxTimer.Elapsed();
		_auxBuffer.Clear();
	} else {
		report["PPG/Aux Phase Ran"] = 0.0;
	}

	report["Timing/PPG Learn Time"] = learnTimer.Elapsed();
}

void RocketForge::PPGLearner::ReportSpeed(int stepsCollected, double iterationSeconds, Report& report) {
	_cycleSeconds += iterationSeconds;
	_cycleTimesteps += stepsCollected;

	report.SetPerSecond("PPG/Policy Phase Steps Per Second", stepsCollected, report["PPG/Policy Phase Time"]);
	if (report.Has("PPG/Aux Phase Time"))
		report.SetPerSecond("PPG/Auxiliary Phase Steps Per Second", report["PPG/Aux Buffer Timesteps"], report["PPG/Aux Phase Time"]);

	const bool auxPhaseCompleted = report.Has("PPG/Aux Phase Ran") && report["PPG/Aux Phase Ran"] != 0;

	if (auxPhaseCompleted) {
		if (_cycleSeconds > 0)
			_effectiveStepsPerSecond = _cycleTimesteps / _cycleSeconds;
		_cycleSeconds = 0;
		_cycleTimesteps = 0;
	}

	if (_effectiveStepsPerSecond > 0)
		report["Progress/Steps Per Second"] = _effectiveStepsPerSecond;
}

void RocketForge::PPGLearner::RunPolicyPhase(ExperienceBuffer& experience, Report& report, bool isFirstIteration) {
	const auto& ppg = Config().PPG();
	RunPolicyUpdate(experience, report, isFirstIteration, ppg.policyEpochs, PolicyPhase::ActorOnly);

	const Tensor criticBefore = isFirstIteration ? Tensor() : Networks().Critic()->CopyParams();
	const std::optional<double> criticLoss = RunCriticEpochs(experience);

	if (report.Has("Policy/KL Divergence"))
		report["PPG/Policy Mean KL Divergence"] = report["Policy/KL Divergence"];
	report["PPG/Policy Phase Policy Epochs"] = ppg.policyEpochs;
	report["PPG/Policy Phase Critic Epochs"] = ppg.criticEpochs;

	if (!isFirstIteration) {
		if (criticLoss)
			report["Critic/Loss"] = *criticLoss;
		report["Critic/Update Magnitude"] = (criticBefore - Networks().Critic()->CopyParams()).norm().item<float>();
	}
}

std::optional<double> RocketForge::PPGLearner::RunCriticEpochs(ExperienceBuffer& experience) {
	TensorAvgTracker criticLoss;

	// A zero critic learning rate trains nothing, so it also skips the epochs' shuffles.
	if (CriticLearningRate() == 0)
		return std::nullopt;

	const int64_t maxChunkRows = MicroBatchRows();

	for (int epoch = 0; epoch < Config().PPG().criticEpochs; epoch++) {
		Training().CriticGroup().BeginPass(epoch);
		auto batches = experience.GetPackedBatches(Config().rollout.batchSize, maxChunkRows);

		for (auto& batch : batches) {
			int64_t batchSize = batch.states.size(0);
			auto fnRunCriticMicroBatch = [&](int64_t start, int64_t stop) {
				// Accumulate memory microbatches into one optimizer step per PPO batch.
				const torch::Tensor valid = batch.valid.slice(0, start, stop);
				auto obs = batch.states.slice(0, start, stop);
				const auto loss = ValueCritic().Loss(batch, start, stop, obs, epoch).regression;
				loss.backward();

				// The loss is this microbatch's part of the batch mean.
				criticLoss.AddFiniteSum(loss.detach() * batch.validCount, valid.sum());
			};

			if (device.is_cpu()) {
				fnRunCriticMicroBatch(0, batchSize);
			} else {
				for (int64_t mbs = 0; mbs < batch.validRows; mbs += batch.chunkRows)
					fnRunCriticMicroBatch(mbs, RS_MIN(mbs + batch.chunkRows, batchSize));
			}

			Training().CriticGroup().ClipGradients();
			Training().CriticGroup().StepEagerly();
		}
	}

	return criticLoss.ReadMean();
}

void RocketForge::PPGLearner::BeginTransfer(float learningRate, const std::filesystem::path& resumeFolder) {
	PPOLearner::BeginTransfer(learningRate, resumeFolder);
	_auxBuffer.Clear();
}

void RocketForge::PPGLearner::SaveAlgorithmState(const std::filesystem::path& folder) const {
	_auxBuffer.Save(folder);
}

void RocketForge::PPGLearner::LoadAlgorithmState(const std::filesystem::path& folder, bool bootstrap) {
	_auxBuffer.Load(folder, Networks().Policy().config.numInputs, Networks().Policy().config.numOutputs, bootstrap);
}

torch::Tensor RocketForge::PPGLearner::CacheCurrentPolicyProbs(int64_t microBatchSize) {
	RG_NO_GRAD;
	Tensor targets = torch::empty({_auxBuffer.Size(), Networks().Policy().config.numOutputs}, torch::kFloat32);
	int64_t offset = 0;

	// Each slot already stores contiguous CPU rows in the order used by the auxiliary permutation.
	for (const auto& phase : _auxBuffer.Phases()) {
		for (int64_t start = 0; start < phase.states.size(0); start += microBatchSize) {
			const int64_t rows = std::min(microBatchSize, phase.states.size(0) - start);
			const Tensor states = phase.states.narrow(0, start, rows).to(device, true);
			const Tensor masks = phase.masks.narrow(0, start, rows).to(device, true);
			targets.narrow(0, offset + start, rows).copy_(Networks().PolicyProbs(states, masks));
		}

		offset += phase.states.size(0);
	}

	return targets;
}

void RocketForge::PPGLearner::RunAuxiliaryPhase(Report& report) {
	const auto& aux = Config().PPG().auxiliary;
	report["PPG/Aux Phase Ran"] = 1.0;

	if (aux.epochs == 0 || _auxBuffer.Size() == 0) {
		report["PPG/Aux Phase Skipped"] = 1.0;
		return;
	}

	auto mseLoss = torch::nn::MSELoss();
	const auto [auxBatchSize, auxMicroBatchSize] = AuxBatchSizes();

	// Freeze the clone targets after the final policy phase and before the first auxiliary step.
	torch::Tensor oldPolicyProbs = CacheCurrentPolicyProbs(auxMicroBatchSize);

	const float prevPolicyLR = PolicyLearningRate();
	const float prevCriticLR = CriticLearningRate();
	const auto restoreRates = c10::make_scope_exit([&] {
		if (aux.policyLR > 0 || aux.criticLR > 0)
			SetLearningRates(prevPolicyLR, prevCriticLR);
	});

	// The auxiliary phase can run at its own learning rates; the scope exit above restores the policy phase's.
	if (aux.policyLR > 0) {
		Training().PolicyGroup().SetLearningRate(aux.policyLR);
		_auxGroup->SetLearningRate(aux.policyLR);
	}

	if (aux.criticLR > 0) {
		Training().CriticGroup().SetLearningRate(aux.criticLR);
	}

	TensorAvgTracker avgAuxValueLoss;
	TensorAvgTracker avgCloneKL;
	TensorAvgTracker avgTrueCriticLoss;
	TensorAvgTracker avgTotalLoss;
	int64_t optimSteps = 0;

	for (int epoch = 0; epoch < aux.epochs; epoch++) {
		Training().PolicyGroup().BeginPass(epoch);
		Training().CriticGroup().BeginPass(epoch);
		_auxGroup->BeginPass(epoch);
		auto indices = torch::randperm(_auxBuffer.Size(), torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));

		for (int64_t start = 0; start < _auxBuffer.Size(); start += auxBatchSize) {
			int64_t stop = RS_MIN(start + auxBatchSize, _auxBuffer.Size());
			const float auxBatchSizeInv = 1.0f / (float)(stop - start);

			for (int64_t mbs = start; mbs < stop; mbs += auxMicroBatchSize) {
				int64_t microStop = RS_MIN(mbs + auxMicroBatchSize, stop);
				float microBatchRatio = (microStop - mbs) * auxBatchSizeInv;
				auto batchIdx = indices.slice(0, mbs, microStop);

				const auto rows = _auxBuffer.Gather(batchIdx);
				auto obs = rows.states.to(device, true);
				auto masks = rows.masks.to(device, true);
				auto targets = rows.targets.to(device, true);
				auto oldProbs = oldPolicyProbs.index_select(0, batchIdx).to(device, true);

				// Loss: stay close to the frozen policy while the aux head and the true critic fit the stored returns.
				auto curProbs = Networks().PolicyProbs(obs, masks);
				auto cloneKL = (oldProbs * ((oldProbs + ACTION_ZERO_PROB).log() - (curProbs + ACTION_ZERO_PROB).log())).sum(-1).mean();
				auto auxValues = InferAuxValue(obs).view_as(targets);
				auto auxValueLoss = mseLoss(auxValues, targets);
				auto trueCriticValues = InferTrueCritic(obs).view_as(targets);
				auto trueCriticLoss = mseLoss(trueCriticValues, targets);

				auto totalLoss =
					cloneKL * aux.policyCloneLossScale + auxValueLoss * aux.valueLossScale + trueCriticLoss * aux.trueCriticLossScale;

				(totalLoss * microBatchRatio).backward();

				// Each loss is a mean over the microbatch's rows, and the last microbatch can be short.
				const Tensor microRows = torch::full({}, (float)(microStop - mbs), torch::TensorOptions().device(device));
				avgCloneKL.AddMean(cloneKL, microRows);
				avgAuxValueLoss.AddMean(auxValueLoss, microRows);
				avgTrueCriticLoss.AddMean(trueCriticLoss, microRows);
				avgTotalLoss.AddMean(totalLoss, microRows);
			}

			Training().PolicyGroup().ClipGradients(aux.gradClip);
			_auxGroup->ClipGradients();
			Training().CriticGroup().ClipGradients(aux.gradClip);

			Training().PolicyGroup().StepEagerly();
			_auxGroup->StepEagerly();
			Training().CriticGroup().StepEagerly();

			optimSteps++;
		}
	}

	report["PPG/Aux Phase Skipped"] = 0.0;
	report["PPG/Aux Epochs"] = aux.epochs;
	report["PPG/Aux Batch Size"] = (double)auxBatchSize;
	report["PPG/Aux MicroBatch Size"] = (double)auxMicroBatchSize;
	report["PPG/Aux Optim Steps"] = (double)optimSteps;
	report["PPG/Aux Policy Clone KL"] = avgCloneKL.ReadMean().value_or(0);
	report["PPG/Aux Value Loss"] = avgAuxValueLoss.ReadMean().value_or(0);
	report["PPG/Aux True Critic Loss"] = avgTrueCriticLoss.ReadMean().value_or(0);
	report["PPG/Aux Total Loss"] = avgTotalLoss.ReadMean().value_or(0);
}

std::pair<int64_t, int64_t> RocketForge::PPGLearner::AuxBatchSizes() const {
	const auto& aux = Config().PPG().auxiliary;

	int64_t auxBatchSize = aux.batchSize > 0 ? aux.batchSize : Config().rollout.batchSize;
	if (auxBatchSize <= 0)
		auxBatchSize = _auxBuffer.Size();
	auxBatchSize = RS_MIN(auxBatchSize, _auxBuffer.Size());

	int64_t auxMicroBatchSize = device.is_cpu() ? auxBatchSize : MicroBatchRows();
	if (auxMicroBatchSize <= 0)
		auxMicroBatchSize = auxBatchSize;
	auxMicroBatchSize = RS_MIN(auxMicroBatchSize, auxBatchSize);

	return {auxBatchSize, auxMicroBatchSize};
}
