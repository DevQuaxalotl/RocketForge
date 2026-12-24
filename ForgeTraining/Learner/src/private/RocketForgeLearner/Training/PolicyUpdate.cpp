#include "UpdateAddOn.h"
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Advantages/AdvantageNormalization.h>
#include <RocketForgeLearner/Training/MicroBatchFit.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>
#include <RocketForgeLearner/Metrics/PhaseTimer.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/nn/utils/convert_parameters.h>
#include <algorithm>
#include <mutex>

#ifdef RG_CUDA_SUPPORT
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda_runtime_api.h>
#include <torch/cuda.h>
#endif

using namespace torch;
using RocketForge::PolicyGraphSettings;
using RocketForge::PolicyUpdateState;

namespace {
	constexpr const char* FORWARD_PHASE = "Timing/Phase Learn Forward";
	constexpr const char* BACKWARD_PHASE = "Timing/Phase Learn Backward";
	constexpr const char* GRAD_CLIP_PHASE = "Timing/Phase Learn Grad Clip";
	constexpr const char* OPTIMIZER_STEP_PHASE = "Timing/Phase Learn Optimizer Step";

	// Optimizer work that runs between the captured backward and step graphs, such as Wiener Adam's gradient statistics.
	constexpr const char* OPTIMIZER_MEASUREMENT_PHASE = "Timing/Phase Learn Optimizer Measurement";

	constexpr const char* METRIC_SYNC_PHASE = "Timing/Phase Learn Metric Sync";
	constexpr const char* BATCH_ADD_ONS_PHASE = "Timing/Phase Learn Batch Add-Ons";
	constexpr const char* SHUFFLE_ADD_ONS_PHASE = "Timing/Phase Learn Shuffle Add-Ons";

	constexpr int64_t MICRO_BATCH_PROBE_ROWS = 1024;

	// The probe runs only the networks' forward and backward passes. PPO's losses, add-ons and optimizer state need more on top.
	constexpr double PROBE_OVERHEAD = 1.5;

	// Leaves room for fragmentation and for allocations that grow later in training.
	constexpr double USABLE_FREE_MEMORY = 0.75;

	torch::Tensor CopyParamsNoSync(const RocketForge::Model* model) {
		return torch::nn::utils::parameters_to_vector(model->parameters()).detach();
	}
}

/** What one policy update pass trains, and the state its batches share. */
struct RocketForge::PPOLearner::UpdatePass {
	const UpdateAddOnList& addOns;
	std::vector<RocketForge::TrainableGroup*> groups;
	PolicyUpdateState& state;

	bool jointCritic;
	bool capture;
	bool trainPolicy;
	bool trainCritic;
	bool trainSharedHead;
	bool extraValueLoss;
	bool fp16;
	bool useAutocast;
	bool syncPhases;
	bool firstIteration;
	at::ScalarType trainingType;

	// Parameter handles are stable across this pass. Each backward can populate a different subset of their gradients.
	std::vector<Tensor> fp16Parameters;

	// The add-ons that fit a scoring head on the current batch.
	std::vector<RocketForge::UpdateAddOn*> scoring;

	int skippedSteps = 0;
};

/** One microbatch: rows [start, stop) of inputs, which begin at row batchOffset of the batch. */
struct RocketForge::PPOLearner::UpdateMicroBatch {
	const ExperienceTensors& inputs;
	int64_t start;
	int64_t stop;
	int64_t batchOffset;
	int64_t batchValidRows;
	int epoch;
};

void RocketForge::PPOLearner::RunPolicyUpdate(
	ExperienceBuffer& experience,
	Report& report,
	bool isFirstIteration,
	int epochs,
	PolicyPhase phase
) {
	// Choose the add-ons and whether the pass replays captured CUDA graphs.
	const bool jointCritic = phase == PolicyPhase::JointPPO;
	const auto addOns = MakeUpdateAddOns(jointCritic);
	const bool extraValueLoss = std::any_of(addOns.begin(), addOns.end(), [](const auto& addOn) { return addOn->NeedsValueFeatures(); });
	const bool sharedFeaturesRead =
		std::any_of(addOns.begin(), addOns.end(), [](const auto& addOn) { return addOn->NeedsSharedFeatures(); });

	PolicyUpdateState eagerState;
	PolicyGraphSettings settings{};
	std::vector<RocketForge::TrainableGroup*> groups;
	PolicyUpdateState* capturedState = ChooseCapturedState(addOns, jointCritic, experience, settings, groups);
	const bool capture = capturedState != nullptr;
	PolicyUpdateState& state = capture ? *capturedState : eagerState;
	auto& metrics = state.metrics;

	double metricSyncTime = 0;

	if (jointCritic)
		ValueCritic().BeginPass();

	const UpdateStart weightsBefore = isFirstIteration ? UpdateStart{} : WeightsBeforeUpdate(jointCritic);

	// One coefficient for the complete update, including subsequent optimizer batches and epochs.
	float coefficient = _config.policyUpdate.entropyScale.Get();
	for (auto& addOn : addOns)
		addOn->SetEntropyCoefficient(coefficient);

	const bool fp16 = _config.compute.trainingPrecision == TrainingPrecision::FP16;
	const bool useAutocast = _config.compute.trainingPrecision != TrainingPrecision::FP32;
	const bool trainPolicy = _policyLearningRate != 0;
	const bool trainCritic = jointCritic && Networks().Critic() && _criticLearningRate != 0;
	const bool trainSharedHead = Networks().SharedHead() && (trainPolicy || trainCritic || Networks().ValueTrunk() || sharedFeaturesRead);

	UpdatePass pass{
		addOns,
		std::move(groups),
		state,
		jointCritic,
		capture,
		trainPolicy,
		trainCritic,
		trainSharedHead,
		extraValueLoss,
		fp16,
		useAutocast,
		_config.compute.syncPhaseTimers,
		isFirstIteration,
		fp16 ? at::kHalf : at::kBFloat16
	};

	if (fp16)
		pass.fp16Parameters = TrainedParameters();

	const int64_t maxChunkRows = UpdateChunkRows(experience.data, report);

	// The first fitted update measures its first batch, whose losses, heads and add-ons the fit's probe can't run.
	bool measureFirstBatch = _fittedMicroBatch > 0 && !_microBatchMeasured;

	std::unique_ptr<PolicyUpdateState::StreamScope> streamScope;

	if (capture) {
		FillGraphSettings(pass, settings);
		streamScope = state.EnterStream(device, settings, pass.groups);
	}

	state.ClearMetrics();
	state.SetEntropyScale(coefficient, device);

	for (int epoch = 0; epoch < epochs; epoch++) {
		if (jointCritic)
			Training().BeginPass(epoch);
		else
			Training().PolicyGroup().BeginPass(epoch);

		for (auto& addOn : addOns)
			addOn->BeginPass(epoch);

		// Shuffle the experience into this epoch's batches and normalize their advantages.
		std::vector<ExperienceTensors> batches;
		{
			PhaseTimer shuffleTimer(report, SHUFFLE_PHASE, pass.syncPhases, device);
			batches = experience.GetPackedBatches(_config.rollout.batchSize, maxChunkRows);

			if (_config.policyUpdate.normalizeAdvantages) {
				for (auto& batch : batches)
					batch.advantages = NormalizeAdvantages(batch.advantages, _config.policyUpdate.advantageNormEpsilon, batch.valid);
			}
		}

		if (epoch == 0 && trainPolicy && !addOns.empty()) {
			PhaseTimer shuffleAddOnsTimer(report, SHUFFLE_ADD_ONS_PHASE, pass.syncPhases, device);

			for (auto& addOn : addOns)
				addOn->ObserveShuffle(experience.data, batches, streamScope ? &state : nullptr, report);
		}

		for (auto& batch : batches) {
			// Prepare the batch: the staged graph inputs and the add-ons' batch state.
			const int criticCount = trainCritic ? Networks().CriticNetworkCount() : 1;

			if (capture) {
				state.Stage(batch, 0, criticCount);
				state.BindGradients();
			}

			const int64_t batchRows = batch.states.size(0);

			if (measureFirstBatch)
				BeginFirstBatchMeasurement();

			pass.scoring.clear();

			if (!addOns.empty()) {
				PhaseTimer batchAddOnsTimer(report, BATCH_ADD_ONS_PHASE, pass.syncPhases, device);

				for (auto& addOn : addOns) {
					addOn->BeginBatch(batch, state, fp16 ? _lossScaler.Scale() : 1.f);
					if (addOn->FitsScoring())
						pass.scoring.push_back(addOn.get());
				}
			}

			// Forward and backward each microbatch, accumulating the batch's gradients.
			{
				std::optional<PhaseTimer> timer;
				if (capture)
					timer.emplace(report, "Timing/Phase Learn Graph Forward and Backward", pass.syncPhases, device);
				const int64_t variant = jointCritic ? ValueCritic().RecordingVariant(epoch) : 0;
				for (int64_t start = 0; start < batch.validRows; start += batch.chunkRows) {
					const int64_t stop = std::min(start + batch.chunkRows, batchRows);

					if (capture && start > 0)
						state.Stage(batch, start, criticCount);
					for (auto& addOn : addOns)
						addOn->StageChunk(start / batch.chunkRows);

					if (capture) {
						state.Microbatch(variant, [&] {
							RunMicroBatch(pass, {state.staged, 0, batch.chunkRows, start, batch.validRows, epoch}, report);
							for (auto* addOn : pass.scoring)
								addOn->ScoringBackward(state.staged, 0, batch.chunkRows);
						});
					} else {
						RunMicroBatch(pass, {batch, start, stop, 0, batch.validRows, epoch}, report);
					}
				}
			}

			// Clip and step the optimizers.
			ClipAndStep(pass, batch, report);

			if (measureFirstBatch) {
				RefitMicroBatchAfterFirstBatch(batch.chunkRows);
				measureFirstBatch = false;
			}
		}
	}

	// Report the pass.
	if (capture) {
		report["Debug/Training Graph Replays"] = state.Replays();
		report["Timing/Graph Recaptures"] = state.Recaptures();
	}

	ReportSkippedSteps(pass.skippedSteps, report);
	Training().ReportMetrics(report);

	state.ReadMetrics(metricSyncTime);

	// The critic's pass statistics and the add-ons' update statistics include every batch sampled this pass, rejected ones too,
	// so a single rejected batch discards the whole pass's update.
	if (jointCritic && pass.skippedSteps == 0)
		ValueCritic().FinishPass(report);

	for (auto& addOn : addOns)
		addOn->FinishUpdate(report, state, pass.skippedSteps == 0, isFirstIteration);

	ReportPolicyUpdate(pass, weightsBefore, metricSyncTime, report);

	report.Add(METRIC_SYNC_PHASE, metricSyncTime);

	if (streamScope)
		streamScope->Finish();
}

RocketForge::PolicyUpdateState* RocketForge::PPOLearner::ChooseCapturedState(
	const UpdateAddOnList& addOns,
	bool jointCritic,
	ExperienceBuffer& experience,
	PolicyGraphSettings& settings,
	std::vector<RocketForge::TrainableGroup*>& groups
) {
	const auto blocker = std::find_if(addOns.begin(), addOns.end(), [](const auto& addOn) { return !addOn->SupportsCapture(); });
	const std::string blockerName = blocker == addOns.end() ? "" : (*blocker)->CaptureBlocker();

	if (_config.compute.useTrainingGraphs && device.is_cuda() && blockerName.empty()) {
		for (Model* model : Models()) {
			if (jointCritic || model == &Networks().Policy())
				groups.push_back(&Training().GroupFor(*model));
		}

		for (auto& addOn : addOns)
			addOn->ConfigureGraph(settings, groups, experience.data);
	}

	if (!CanCapture(blockerName, groups)) {
		_policyUpdate.reset();
		return nullptr;
	}

	if (!_policyUpdate)
		_policyUpdate = std::make_unique<PolicyUpdateState>();
	return _policyUpdate.get();
}

bool RocketForge::PPOLearner::CanCapture(const std::string& blocker, const std::vector<TrainableGroup*>& groups) const {
	if (!_config.compute.useTrainingGraphs || !device.is_cuda())
		return false;

	const auto unsafe = std::find_if(groups.begin(), groups.end(), [](const auto* group) { return !group->IsCaptureSafe(); });
	if (blocker.empty() && unsafe == groups.end())
		return true;

	const std::string reason =
		blocker.empty() ? "the " + (*unsafe)->Name() + " optimizer can't step inside a graph" : blocker + " doesn't support them";
	static std::once_flag notice;
	std::call_once(notice, [&] { RG_LOG("Training CUDA graphs are off because " << reason); });

	return false;
}

void RocketForge::PPOLearner::FillGraphSettings(const UpdatePass& pass, PolicyGraphSettings& settings) const {
	const auto& objective = _config.policyUpdate.policyObjective;

	settings.trainPolicy = pass.trainPolicy;
	settings.trainCritic = pass.trainCritic;
	settings.trainShared = pass.trainSharedHead;
	settings.histogramLive = pass.jointCritic && ValueCritic().Readout().UsesHistogram();

	settings.objective = static_cast<int>(objective.mode);
	settings.clipRange = _config.policyUpdate.clipRange;
	settings.lowerClip = objective.lowerClip;
	settings.upperClip = objective.upperClip;
	FillGraphInputs(pass.groups, settings);
}

void RocketForge::PPOLearner::FillGraphInputs(const std::vector<TrainableGroup*>& groups, PolicyGraphSettings& settings) const {
	const auto& inference = _config.networks.inference;

	settings.maskEntropy = _config.policyUpdate.maskEntropy;
	settings.bf16 = _config.compute.trainingPrecision != TrainingPrecision::FP32;
	settings.fp16 = _config.compute.trainingPrecision == TrainingPrecision::FP16;
	settings.temperature = inference.temperature;
	settings.probabilityFloor = inference.minActionProbability;

	for (const auto* group : groups) {
		settings.generations.push_back(group->OptimizerGeneration());
		for (const auto& parameter : group->Parameters())
			settings.parameters.emplace_back(parameter.tensor.data_ptr(), parameter.tensor.requires_grad());
	}

	for (Model* model : Models()) {
		const auto& affine = model->GetInputAffine();
		settings.affineBuffers.push_back(affine.defined() ? affine.data_ptr() : nullptr);
	}
}

void RocketForge::PPOLearner::RunMicroBatch(UpdatePass& pass, const UpdateMicroBatch& micro, Report& report) {
	const ExperienceTensors& inputs = micro.inputs;
	const int64_t start = micro.start;
	const int64_t stop = micro.stop;
	PolicyUpdateState& state = pass.state;
	auto& metrics = state.metrics;
	const Tensor& entropyScale = state.entropyScale;
	const Tensor& validCount = inputs.validCount;

	std::optional<PhaseTimer> forwardTimer;
	if (!pass.capture)
		forwardTimer.emplace(report, FORWARD_PHASE, pass.syncPhases, device);

	// Normalize each microbatch by the batch's valid-row count so the accumulated loss is the batch mean.
	const Tensor valid = inputs.valid.slice(0, start, stop);
	const Tensor microValidCount = valid.sum();
	const Tensor microValidDivisor = microValidCount.clamp_min(1);

	auto acts = inputs.actions.slice(0, start, stop);
	auto obs = inputs.states.slice(0, start, stop);
	auto actionMasks = inputs.actionMasks.slice(0, start, stop);

	auto advantages = inputs.advantages.slice(0, start, stop);
	auto oldProbs = inputs.logProbs.slice(0, start, stop);

	// Forward the shared head and the policy.
	torch::Tensor features = obs;
	torch::Tensor probs, logProbs, logRatio, entropyRows, entropy, ratio, policyLoss, ppoLoss;
	{
		// Policy and value gradients flow back through the same shared features in the combined backward pass.
		AutocastGuard autocast(pass.useAutocast, pass.trainingType);
		if (pass.trainSharedHead)
			features = Networks().SharedFeatures(obs);

		if (pass.trainPolicy)
			probs = PolicyProbs(features, actionMasks);
	}

	const Tensor auxiliaryFeatures = pass.trainSharedHead && !pass.useAutocast ? features : Tensor();
	const RocketForge::UpdateSlice slice{
		inputs,
		start,
		stop,
		obs,
		actionMasks,
		valid,
		auxiliaryFeatures,
		state,
		features,
		probs,
		logProbs,
		entropyRows
	};

	// Policy loss: the PPO objective, or an add-on's in its place, minus the entropy bonus, plus the add-ons' policy terms.
	if (pass.trainPolicy) {
		{
			auto actions = EvaluatePolicyActions(probs, acts, actionMasks, _config.policyUpdate.maskEntropy);
			logProbs = actions.logProbs.view_as(oldProbs);
			entropyRows = actions.entropy;
			entropy = ValidMean(entropyRows, valid, validCount);
			metrics.entropy.AddTotals((entropyRows.detach() * valid).sum(), microValidCount);
		}

		logRatio = logProbs - oldProbs;
		ratio = logRatio.exp();

		Tensor policyTerms;

		for (auto& addOn : pass.addOns) {
			if (const Tensor replacement = addOn->ReplacementPolicyTerms(slice); replacement.defined())
				policyTerms = replacement;
		}

		if (!policyTerms.defined())
			policyTerms =
				PolicyLossTerms(logProbs, ratio, advantages, _config.policyUpdate.policyObjective, _config.policyUpdate.clipRange);

		policyLoss = ValidMean(policyTerms, valid, validCount);

		// Each team size can have its own coefficient; the entropy metric above stays the plain mean.
		const bool perRow = inputs.entropyCoefficients.defined();
		const Tensor bonusRows = perRow ? entropyRows * inputs.entropyCoefficients.slice(0, start, stop) : entropyRows;
		const Tensor entropyBonus = perRow ? ValidMean(bonusRows, valid, validCount) : entropy * entropyScale;

		// Loss metrics weigh each microbatch's mean by its rows, so a partly filled last microbatch counts for only its rows.
		const Tensor microPolicyLoss = ValidMean(policyTerms.detach(), valid, microValidDivisor);
		const Tensor microEntropyBonus = perRow ? ValidMean(bonusRows.detach(), valid, microValidDivisor)
												: ValidMean(entropyRows.detach(), valid, microValidDivisor) * entropyScale;
		const Tensor ratioRows = (microPolicyLoss != 0).to(microValidCount.scalar_type()) * microValidCount;
		metrics.policyLoss.AddMean(microPolicyLoss, microValidCount);
		metrics.policyLossAbs.AddMean(torch::abs(microPolicyLoss), microValidCount);
		metrics.entropyBonus.AddMean(microEntropyBonus, microValidCount);
		metrics.relativeEntropyLoss.AddMean(torch::nan_to_num(microEntropyBonus / microPolicyLoss), ratioRows);

		ppoLoss = policyLoss - entropyBonus;

		for (auto& addOn : pass.addOns)
			addOn->PolicyLoss(slice, probs, logProbs, microValidDivisor, ppoLoss);
	}

	// Value losses: the critic's, and any add-on that reads value features.
	torch::Tensor criticLoss;

	if (pass.trainCritic || pass.extraValueLoss) {
		AutocastGuard autocast(pass.useAutocast, pass.trainingType);
		const Tensor valueFeatures = Networks().ValueFeatures(features);

		if (pass.trainCritic) {
			const auto losses = ValueCritic().Loss(inputs, start, stop, valueFeatures, micro.epoch, micro.batchOffset);
			criticLoss = losses.Total();

			// The loss is this microbatch's part of the batch mean.
			if (pass.capture || !pass.firstIteration)
				state.criticLoss.AddFiniteSum(losses.regression.detach() * validCount, microValidCount);
		}

		for (auto& addOn : pass.addOns)
			addOn->ValueLoss(slice, valueFeatures, criticLoss);
	}

	if (pass.trainPolicy) {
		// SB3 estimates KL from the log ratio of the action actually played.
		{
			RG_NO_GRAD;

			const Tensor rowValid = valid.view_as(ratio);
			auto klTensor = (ratio - 1) - logRatio;
			metrics.divergence.AddTotals((klTensor * rowValid).sum(), microValidCount);

			auto clipped = (abs(ratio - 1) > _config.policyUpdate.clipRange).to(kFloat);
			metrics.clip.AddTotals((clipped * rowValid).sum(), microValidCount);

			const Tensor positive = (advantages.reshape_as(ratio) > 0) & (rowValid > 0);
			metrics.positiveAboveClip.AddTotals((positive & (ratio > 1 + _config.policyUpdate.clipRange)).sum(), positive.sum());
		}
	}

	for (auto& addOn : pass.addOns)
		addOn->AuxiliaryLoss(slice, ppoLoss);

	// Backward the combined loss.
	forwardTimer.reset();
	std::optional<PhaseTimer> backwardTimer;
	if (!pass.capture)
		backwardTimer.emplace(report, BACKWARD_PHASE, pass.syncPhases, device);

	Tensor loss = ppoLoss;
	if (criticLoss.defined())
		loss = loss.defined() ? loss + criticLoss : criticLoss;
	if (loss.defined())
		(pass.fp16 ? loss * _lossScaler.ScaleTensor(device) : loss).backward();
}

void RocketForge::PPOLearner::ClipAndStep(UpdatePass& pass, ExperienceTensors& batch, Report& report) {
	const int64_t batchRows = batch.states.size(0);
	Model* sharedHead = Networks().SharedHead();

	std::optional<PhaseTimer> clipTimer;
	if (!pass.capture)
		clipTimer.emplace(report, GRAD_CLIP_PHASE, pass.syncPhases, device);

	// A nonfinite gradient in any group rejects the whole step, which would otherwise carry it into weights and optimizer moments.
	// A captured update reads the flag on the host between its backward and step recordings.
	// A skipped batch clears every group's gradients, including scoring gradients a recording already accumulated.
	std::vector<TrainableGroup*> steppingGroups = pass.groups;
	if (!pass.capture)
		steppingGroups = pass.jointCritic ? Training().Groups() : std::vector<TrainableGroup*>{&Training().PolicyGroup()};

	if (!AcceptGradients(steppingGroups, pass.fp16Parameters)) {
		++pass.skippedSteps;
		return;
	}

	for (auto& addOn : pass.addOns)
		addOn->BeforeClip();

	auto clipGradients = [&] {
		if (pass.trainPolicy) {
			const auto policyGradClip = Training().PolicyGroup().ClipGradients();

			if (policyGradClip.norm.defined()) {
				pass.state.metrics.gradientNorm.Add(policyGradClip.norm);
				pass.state.metrics.appliedGradientScale.Add(policyGradClip.appliedScale);
			}
		}

		for (auto& addOn : pass.addOns)
			addOn->ClipGradients();

		// Clip the combined trunk gradient once, even when several heads share it.
		if (Model* trunk = Networks().ValueTrunk(); trunk && (pass.trainCritic || pass.extraValueLoss))
			Training().GroupFor(*trunk).ClipGradients();

		if (pass.trainCritic) {
			for (Model* critic : Networks().Critics())
				Training().GroupFor(*critic).ClipGradients();
			if (Model* histogram = Networks().Histogram())
				Training().GroupFor(*histogram).ClipGradients();
		}

		if (pass.trainSharedHead)
			Training().GroupFor(*sharedHead).ClipGradients();
	};

	if (pass.capture) {
		const auto clip = [&] {
			clipGradients();
			for (auto* addOn : pass.scoring)
				addOn->ClipScoringGradients();
		};
		StepInGraph(pass.state, pass.groups, clip, report);
	} else {
		clipGradients();

		// Scoring uses the pre-update features and is never reached for a rejected batch.
		for (auto* addOn : pass.scoring) {
			for (int64_t start = 0; start < batchRows; start += batch.chunkRows)
				addOn->ScoringBackward(batch, start, std::min(start + batch.chunkRows, batchRows));
		}

		clipTimer.reset();
		{
			PhaseTimer stepTimer(report, OPTIMIZER_STEP_PHASE, pass.syncPhases, device);
			if (pass.jointCritic)
				Training().StepAll(GradientCheck::AlreadyChecked);
			else if (pass.trainPolicy)
				Training().PolicyGroup().StepEagerly(GradientCheck::AlreadyChecked);
		}

		for (auto* addOn : pass.scoring)
			addOn->StepScoring(report);
	}

	for (auto& addOn : pass.addOns)
		addOn->FinishBatch(pass.state);
}

std::vector<Tensor> RocketForge::PPOLearner::TrainedParameters() const {
	std::vector<Tensor> result;

	for (const Model* model : Models()) {
		const std::vector<Tensor> parameters = model->parameters();
		result.insert(result.end(), parameters.begin(), parameters.end());
	}

	return result;
}

void RocketForge::PPOLearner::ReportSkippedSteps(int skippedSteps, Report& report) const {
	if (_config.compute.trainingPrecision == TrainingPrecision::FP16) {
		report["Optimizer/AMP Loss Scale"] = _lossScaler.Scale();
		report["Optimizer/AMP Skipped Steps"] = skippedSteps;
	} else {
		report["Optimizer/Skipped Steps"] = skippedSteps;
	}
}

bool RocketForge::PPOLearner::AcceptGradients(const std::vector<TrainableGroup*>& groups, at::TensorList scaledParameters) {
	const bool scaled = !scaledParameters.empty();
	if (scaled ? _lossScaler.UnscaleGradients(scaledParameters) : AllGradientsAreFinite(groups))
		return true;

	if (!scaled)
		RG_LOG("Skipped an optimizer step: the gradients aren't finite");
	for (auto* group : groups)
		group->ZeroGradients();

	return false;
}

void RocketForge::PPOLearner::StepInGraph(
	PolicyUpdateState& state,
	const std::vector<TrainableGroup*>& groups,
	const std::function<void()>& clip,
	Report& report
) {
	const bool syncPhases = _config.compute.syncPhaseTimers;
	const auto measures = [](const auto* group) { return group->NeedsGradientMeasurement(); };

	if (std::any_of(groups.begin(), groups.end(), measures)) {
		PhaseTimer measurementTimer(report, OPTIMIZER_MEASUREMENT_PHASE, syncPhases, device);
		for (auto* group : groups)
			group->PrepareCapturedStep();
	}

	PhaseTimer timer(report, "Timing/Phase Learn Graph Clip and Step", syncPhases, device);
	state.OptimizerStep([&] {
		clip();
		for (auto* group : groups)
			group->Step();
	});
	state.FinishBatch(groups);
}

RocketForge::PPOLearner::UpdateStart RocketForge::PPOLearner::WeightsBeforeUpdate(bool measureCritic) const {
	const auto copy = [](const Model* model) { return model ? CopyParamsNoSync(model) : Tensor(); };

	return {copy(&Networks().Policy()), copy(measureCritic ? Networks().Critic() : nullptr), copy(Networks().SharedHead())};
}

void RocketForge::PPOLearner::ReportUpdateMagnitudes(const UpdateStart& before, Report& report) const {
	const auto measure = [&](const char* name, const Tensor& weights, const Model* model) {
		if (weights.defined())
			report[name] = (weights - CopyParamsNoSync(model)).norm().item<float>();
	};

	measure("Policy/Update Magnitude", before.policy, &Networks().Policy());
	measure("Critic/Update Magnitude", before.critic, Networks().Critic());
	measure("Policy/Shared Head Update Magnitude", before.sharedHead, Networks().SharedHead());
}

void RocketForge::PPOLearner::ReportPolicyUpdate(
	const UpdatePass& pass,
	const UpdateStart& weightsBefore,
	double& metricSyncTime,
	Report& report
) {
	const auto& metrics = pass.state.metrics;

	// A frozen policy has no losses, and reporting them as 0 would look like a policy that stopped exploring.
	if (pass.trainPolicy) {
		report["Policy/Entropy"] = metrics.entropy.mean;
		report["Policy/KL Divergence"] = metrics.divergence.mean;
	}

	// The first update is excluded from the other metrics so it cannot set the dashboard scale.
	if (pass.firstIteration)
		return;

	if (pass.trainPolicy) {
		float policyLossAbs = metrics.policyLossAbs.mean;
		float entropyBonus = metrics.entropyBonus.mean;
		float policyLossAbsDenom = policyLossAbs > 1e-6f ? policyLossAbs : 1e-6f;

		report["Policy/Loss"] = metrics.policyLoss.mean;
		report["Debug/Policy Loss Abs"] = policyLossAbs;
		report["Debug/Policy Entropy Bonus"] = entropyBonus;
		report["Policy/Entropy Bonus Ratio"] = entropyBonus / policyLossAbsDenom;
		report["Debug/Policy Relative Entropy Loss"] = metrics.relativeEntropyLoss.mean;

		report["Policy/Clip Fraction"] = metrics.clip.mean;
		report["Debug/Policy Positive Advantage Above Clip Fraction"] = metrics.positiveAboveClip.mean;
		report["Policy/Gradient Norm"] = metrics.gradientNorm.mean;
		report["Debug/Policy Gradient Applied Scale"] = metrics.appliedGradientScale.mean;
	}

	Timer magnitudeTimer;
	ReportUpdateMagnitudes(weightsBefore, report);

	if (const std::optional<double> criticLoss = pass.state.criticLoss.ReadMean())
		report["Critic/Loss"] = *criticLoss;

	metricSyncTime += magnitudeTimer.Elapsed();
}

int64_t RocketForge::PPOLearner::UpdateChunkRows(const ExperienceTensors& data, Report& report) {
	// Dense CPU updates avoid chunk overhead unless the critic's loss needs its workspace bounded by the microbatch.
	if (device.is_cpu() && !_config.networks.UsesEntityObservations() && !ValueCritic().BoundsLossRows())
		return std::numeric_limits<int64_t>::max();

	const TrainingPrecision precision = _config.compute.trainingPrecision;
	const bool useAutocast = precision != TrainingPrecision::FP32;
	const int64_t rows = FittedMicroBatch(data, useAutocast, precision == TrainingPrecision::FP16 ? at::kHalf : at::kBFloat16);
	if (rows > 0)
		report["Progress/Micro Batch"] = static_cast<double>(rows);

	return rows;
}

int64_t RocketForge::PPOLearner::FittedMicroBatch(const ExperienceTensors& data, bool useAutocast, at::ScalarType trainingType) {
	const int64_t configured = _config.rollout.microBatchSize;
#ifdef RG_CUDA_SUPPORT
	if (!device.is_cuda() || !_config.compute.fitMicroBatchToMemory || data.states.size(0) == 0)
		return configured;
	if (_fittedMicroBatch)
		return _fittedMicroBatch;

	namespace Allocator = c10::cuda::CUDACachingAllocator;
	constexpr auto AGGREGATE = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
	const c10::DeviceIndex index = device.has_index() ? device.index() : c10::cuda::current_device();
	const int64_t rows = std::min(MICRO_BATCH_PROBE_ROWS, data.states.size(0));

	torch::cuda::synchronize(index);
	Allocator::resetPeakStats(index);
	const int64_t before = Allocator::getDeviceStats(index).allocated_bytes[AGGREGATE].current;

	{
		AutocastGuard autocast(useAutocast, trainingType);
		const Tensor states = data.states.narrow(0, 0, rows);
		std::vector<Tensor> losses, parameters;

		for (Model* model : Models()) {
			if (!model->config.readsObservation || model->config.numInputs != states.size(1))
				continue;
			losses.push_back(model->Forward(states).to(kFloat).square().mean());
			for (const Tensor& parameter : model->parameters())
				if (parameter.requires_grad())
					parameters.push_back(parameter);
		}

		// Gradients from autograd::grad leave the parameters' accumulated gradients untouched.
		if (!parameters.empty()) {
			constexpr bool RETAIN_GRAPH = false, CREATE_GRAPH = false, ALLOW_UNUSED = true;
			torch::autograd::grad({torch::stack(losses).sum()}, parameters, {}, RETAIN_GRAPH, CREATE_GRAPH, ALLOW_UNUSED);
		}
	}

	torch::cuda::synchronize(index);

	const auto stats = Allocator::getDeviceStats(index);
	const double bytesPerRow = std::max<double>(1, double(stats.allocated_bytes[AGGREGATE].peak - before)) / rows * PROBE_OVERHEAD;
	size_t freeBytes = 0, totalBytes = 0;
	C10_CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
	const double cached = double(stats.reserved_bytes[AGGREGATE].current - stats.allocated_bytes[AGGREGATE].current);
	const double availableBytes = double(freeBytes) + cached;
	_fittedMicroBatch = FitMicroBatchRows(availableBytes, bytesPerRow, configured, USABLE_FREE_MEMORY);

	if (_fittedMicroBatch < configured) {
		const double availableGiB = availableBytes / (1 << 30);
		RG_LOG(
			"Microbatch lowered from " << configured << " to " << _fittedMicroBatch << " rows"
									   << " to fit " << availableGiB << " GiB of free device memory"
		);
	}

	RG_LOG("Microbatch: " << _fittedMicroBatch << " rows");
	return _fittedMicroBatch;
#else
	return configured;
#endif
}

void RocketForge::PPOLearner::BeginFirstBatchMeasurement() {
#ifdef RG_CUDA_SUPPORT
	const c10::DeviceIndex index = device.has_index() ? device.index() : c10::cuda::current_device();
	torch::cuda::synchronize(index);
	c10::cuda::CUDACachingAllocator::resetPeakStats(index);
#endif
}

void RocketForge::PPOLearner::RefitMicroBatchAfterFirstBatch(int64_t chunkRows) {
	_microBatchMeasured = true;
#ifdef RG_CUDA_SUPPORT
	namespace Allocator = c10::cuda::CUDACachingAllocator;
	constexpr auto AGGREGATE = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
	const c10::DeviceIndex index = device.has_index() ? device.index() : c10::cuda::current_device();
	torch::cuda::synchronize(index);

	// The batch ran every loss, head and add-on and created the optimizer state, which the probe couldn't see.
	// What it left allocated, such as that optimizer state, is the base; the rest of its peak grows with the rows.
	const auto stats = Allocator::getDeviceStats(index);
	const double bytesPerRow =
		MeasuredBytesPerRow(stats.allocated_bytes[AGGREGATE].peak, stats.allocated_bytes[AGGREGATE].current, chunkRows);
	size_t freeBytes = 0, totalBytes = 0;
	C10_CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
	const double cached = double(stats.reserved_bytes[AGGREGATE].current - stats.allocated_bytes[AGGREGATE].current);
	const int64_t refit = FitMicroBatchRows(double(freeBytes) + cached, bytesPerRow, _fittedMicroBatch, USABLE_FREE_MEMORY);

	if (refit < _fittedMicroBatch) {
		RG_LOG("Microbatch refit from " << _fittedMicroBatch << " to " << refit << " rows after measuring the first batch");
		_fittedMicroBatch = refit;
	}
#endif
}
