#include "ReplacedUpdate.h"
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnSet.h>
#include <RocketForgeLearner/Advantages/AdvantageNormalization.h>
#include <RocketForgeLearner/Metrics/PhaseTimer.h>
#include <RocketForgeLearner/Training/PolicyObjective.h>

using namespace RocketForge;
using torch::Tensor;

namespace {
	constexpr const char* STEP_PHASE = "Timing/Phase Learn Custom Steps";

	// Optimizers and the critic treat pass 0 over a rollout as its fresh rows and don't tell later passes apart.
	constexpr int FRESH_PASS = 0, REPEATED_PASS = 1;

	// Rows [start, stop) of a column, which stays undefined when the batch doesn't have it.
	Tensor SliceRows(const Tensor& column, int64_t start, int64_t stop) {
		return column.defined() ? column.slice(0, start, stop) : column;
	}
}

UpdateBatch::UpdateBatch(std::shared_ptr<const Content> content) : _content(std::move(content)) {
}

int64_t UpdateBatch::Rows() const {
	return _content->rows.validRows;
}

PPOLearner::ReplacedUpdate::ReplacedUpdate(PPOLearner& learner, ExperienceBuffer& experience, Report& report, bool isFirstIteration) :
		_learner(learner),
		_experience(experience),
		_report(report),
		_isFirstIteration(isFirstIteration),
		_groups(learner.Training().Groups()) {
	if (Config().compute.trainingPrecision == TrainingPrecision::FP16)
		_scaledParameters = learner.TrainedParameters();

	const std::string blocker = learner.CustomAddOns()->CaptureBlocker();
	_capture = learner.CanCapture(blocker.empty() ? "" : "training add-on \"" + blocker + "\"", _groups);

	learner.ValueCritic().BeginPass();
}

void PPOLearner::ReplacedUpdate::SetPass(int pass) {
	if (_pass == pass)
		return;

	_pass = pass;
	_learner.Training().BeginPass(pass);
}

void PPOLearner::ReplacedUpdate::ReleaseGradients() {
	for (TrainableGroup* group : _groups)
		group->ZeroGradients();
}

UpdateRows PPOLearner::ReplacedUpdate::Rollout() const {
	const ExperienceTensors& data = _experience.data;
	Tensor training;
	if (data.valid.defined())
		training = (_experience.validRowIndices.defined() ? _experience.validRowIndices : data.valid.nonzero().flatten()).to(Device());

	// The learner reuses the rollout's storage, so every field is copied.
	const auto take = [&](const Tensor& column) {
		if (!column.defined())
			return Tensor();

		return training.defined() ? column.index_select(0, training) : column.clone();
	};

	UpdateRows rows{
		.obs = take(data.states),
		.actions = take(data.actions),
		.actionMasks = take(data.actionMasks),
		.rolloutLogProbs = take(data.logProbs),
		.advantages = take(data.advantages),
		.returns = take(data.targetValues),
		.entropyScale = take(data.entropyCoefficients)
	};

	for (const auto& [name, place] : _learner.CustomAddOns()->UpdateColumns())
		rows.columns[name] = take(data.addOnColumns.at(place));

	return rows;
}

std::vector<UpdateBatch> PPOLearner::ReplacedUpdate::Shuffle(int64_t batchRows) {
	const LearnerConfig& config = Config();
	TORCH_CHECK(batchRows >= 0, "A batch can't have ", batchRows, " rows");

	PhaseTimer timer(_report, SHUFFLE_PHASE, config.compute.syncPhaseTimers, Device());
	const int64_t maxChunkRows = _learner.UpdateChunkRows(_experience.data, _report);
	std::vector<ExperienceTensors> shuffled =
		_experience.GetPackedBatches(batchRows == 0 ? config.rollout.batchSize : batchRows, maxChunkRows);
	std::vector<UpdateBatch> batches;
	const bool fresh = !_shuffled;
	_shuffled = true;

	for (ExperienceTensors& rows : shuffled) {
		if (config.policyUpdate.normalizeAdvantages)
			rows.advantages = NormalizeAdvantages(rows.advantages, config.policyUpdate.advantageNormEpsilon, rows.valid);

		const bool fromRollout = true;
		batches.emplace_back(std::make_shared<const UpdateBatch::Content>(
			UpdateBatch::Content{std::move(rows), fresh, fromRollout, _learner.CustomAddOns()->UpdateColumns()}
		));
	}

	return batches;
}

UpdateBatch PPOLearner::ReplacedUpdate::MakeBatch(const UpdateRows& rows) {
	const int64_t count = rows.obs.defined() && rows.obs.dim() == 2 ? rows.obs.size(0) : 0;
	TORCH_CHECK(count > 0, "A batch needs observations, as [rows, features]");

	const auto place = [&](const std::string& name, const Tensor& column) {
		if (!column.defined())
			return Tensor();

		TORCH_CHECK(
			column.dim() > 0 && column.size(0) == count,
			"\"",
			name,
			"\" of a batch needs one entry for each of its ",
			count,
			" rows"
		);

		return column.detach().to(Device());
	};
	TORCH_CHECK(rows.actions.defined() && rows.actionMasks.defined(), "A batch needs the actions and the action masks of its rows");

	// One batch of every row: its shuffle only changes their order, and it packs them into chunks as the rollout's are.
	ExperienceBuffer buffer(_experience.seed, Device());
	buffer.data.states = place("obs", rows.obs);
	buffer.data.actions = place("actions", rows.actions);
	buffer.data.actionMasks = place("actionMasks", rows.actionMasks);
	buffer.data.logProbs = place("rolloutLogProbs", rows.rolloutLogProbs);
	buffer.data.advantages = place("advantages", rows.advantages);
	buffer.data.targetValues = place("returns", rows.returns);
	buffer.data.entropyCoefficients = place("entropyScale", rows.entropyScale);

	UpdateBatch::Content content{.fresh = rows.fresh};

	for (const auto& [name, column] : rows.columns) {
		TORCH_CHECK(column.defined(), "Column \"", name, "\" of a batch is undefined");
		content.columns.emplace_back(name, buffer.data.addOnColumns.size());
		buffer.data.addOnColumns.push_back(place(name, column));
	}

	// The size that fits in memory is probed once, so the whole rollout decides it and not a batch that can be small.
	const int64_t maxChunkRows = _learner.UpdateChunkRows(_experience.data, _report);
	content.rows = std::move(buffer.GetPackedBatches(count, maxChunkRows).front());

	return UpdateBatch(std::make_shared<const UpdateBatch::Content>(std::move(content)));
}

Tensor PPOLearner::ReplacedUpdate::PolicyProbs(const Tensor& obs, const Tensor& actionMasks) {
	return _learner.InferPolicyProbs(obs.to(Device()), actionMasks.to(Device()));
}

CustomStepState& PPOLearner::ReplacedUpdate::StateFor(const UpdateStep& step) {
	const auto [known, firstUse] = _steps.try_emplace(step.name, step);
	TORCH_CHECK(known->second == step, "Two kinds of step are named \"", step.name, "\"; give each its own name");

	std::unique_ptr<CustomStepState>& state = _learner._customSteps[step.name];
	if (!state)
		state = std::make_unique<CustomStepState>();

	return *state;
}

PolicyGraphSettings PPOLearner::ReplacedUpdate::GraphSettings(const StepPlan& plan) const {
	PolicyGraphSettings settings{};
	settings.trainPolicy = plan.step.policy;
	settings.trainCritic = plan.trainCritic;
	settings.trainShared = _learner.Networks().SharedHead() != nullptr;
	settings.stageValueTargets = plan.batch.rows.targetValues.defined();
	settings.stageEntropyCoefficients = true;
	settings.valueFeatures = plan.step.valueFeatures;
	settings.addOnLosses = plan.step.addOnLosses;
	settings.histogramLive = plan.trainCritic && _learner.Readout().UsesHistogram();

	if (plan.batch.fromRollout) {
		settings.addOnColumns = _learner.CustomAddOns()->ColumnLayout();
	} else {
		std::vector<std::string>& names = settings.addOnColumns.emplace_back();
		for (const auto& [name, place] : plan.batch.columns)
			names.push_back(name);
	}

	_learner.FillGraphInputs(_groups, settings);

	return settings;
}

bool PPOLearner::ReplacedUpdate::Step(const UpdateBatch& batch, const UpdateStep& step, const LossFunction& loss) {
	const UpdateBatch::Content& content = batch.Get();
	const ExperienceTensors& rows = content.rows;
	const bool trainCritic = step.criticLoss && _learner.Networks().Critic() && _learner.CriticLearningRate() != 0;

	TORCH_CHECK(content.fromRollout || !step.addOnLosses, "Other add-ons' losses only train on batches from Shuffle");
	TORCH_CHECK(!trainCritic || rows.targetValues.defined(), "The critic's loss needs a batch with returns");
	TORCH_CHECK(
		content.fromRollout || !trainCritic || !Config().critic.decomposed.enabled,
		"A decomposed critic's loss only trains on batches from Shuffle"
	);

	// An eager step would add to these gradients, and a recorded one would replace them or keep reading their memory.
	for (const TrainableGroup* group : _groups)
		for (const ModelParameter& parameter : group->Parameters())
			TORCH_CHECK(
				!parameter.tensor.grad().defined(),
				"Step \"",
				step.name,
				"\" found gradients that a backward pass of the update's own left on the ",
				group->Name(),
				"; call ApplyGradients first"
			);

	const bool fresh = content.takenSteps.insert(step.name).second && content.fresh;

	try {
		return TakeStep({step, content, loss, trainCritic, fresh ? FRESH_PASS : REPEATED_PASS});
	} catch (...) {
		ReleaseGradients();
		throw;
	}
}

bool PPOLearner::ReplacedUpdate::TakeStep(const StepPlan& plan) {
	const UpdateStep& step = plan.step;
	const ExperienceTensors& rows = plan.batch.rows;
	const torch::Device device = Device();
	const bool firstUse = !_steps.contains(step.name);
	CustomStepState& kept = StateFor(step);
	PolicyUpdateState& state = kept.update;
	SetPass(plan.pass);

	PhaseTimer timer(_report, STEP_PHASE, Config().compute.syncPhaseTimers, device);
	std::unique_ptr<PolicyUpdateState::StreamScope> stream;
	if (_capture)
		stream = state.EnterStream(device, GraphSettings(plan), _groups);

	if (firstUse) {
		state.ClearMetrics();
		state.SetEntropyScale(Config().policyUpdate.entropyScale.Get(), device);
	}

	const int criticCount = plan.trainCritic ? _learner.Networks().CriticNetworkCount() : 1;

	if (_capture) {
		state.Stage(rows, 0, criticCount);
		state.BindGradients();
	}

	// Each kind of step has its own losses. In a small batch, memory that doesn't grow with the rows would pass for memory that does.
	const bool measureMemory = !kept.memoryMeasured && _learner._fittedMicroBatch > 0 && rows.chunkRows >= _learner._fittedMicroBatch / 2;
	if (measureMemory)
		_learner.BeginFirstBatchMeasurement();

	const int64_t variant = plan.trainCritic ? _learner.ValueCritic().RecordingVariant(plan.pass) : 0;

	for (int64_t start = 0; start < rows.validRows; start += rows.chunkRows) {
		if (_capture) {
			if (start > 0)
				state.Stage(rows, start, criticCount);
			state.Microbatch(variant, [&] { RunChunk(plan, state, state.staged, 0, rows.chunkRows, start); });
		} else {
			const int64_t stop = std::min(start + rows.chunkRows, rows.paddedRows);
			const int64_t batchOffset = 0;
			RunChunk(plan, state, rows, start, stop, batchOffset);
		}
	}

	if (plan.trainCritic)
		_trainedCritic = true;

	const bool stepped = _learner.AcceptGradients(_groups, _scaledParameters);

	if (stepped) {
		const auto clip = [&] {
			for (TrainableGroup* group : _groups)
				group->ClipGradients();
		};

		if (_capture) {
			_learner.StepInGraph(state, _groups, clip, _report);
		} else {
			clip();
			_learner.Training().StepAll(GradientCheck::AlreadyChecked);
		}
	} else {
		++_skippedSteps;
	}

	if (_capture) {
		_replays += state.Replays();
		_recaptures += state.Recaptures();
		stream->Finish();
	}

	if (measureMemory) {
		_learner.RefitMicroBatchAfterFirstBatch(rows.chunkRows);
		kept.memoryMeasured = true;
	}

	return stepped;
}

void PPOLearner::ReplacedUpdate::RunChunk(
	const StepPlan& plan,
	PolicyUpdateState& state,
	const ExperienceTensors& inputs,
	int64_t start,
	int64_t stop,
	int64_t batchOffset
) {
	const UpdateStep& step = plan.step;
	const TrainingPrecision precision = Config().compute.trainingPrecision;
	const bool fp16 = precision == TrainingPrecision::FP16;
	NetworkSet& networks = _learner.Networks();

	const Tensor obs = inputs.states.slice(0, start, stop);
	const Tensor actions = inputs.actions.slice(0, start, stop);
	const Tensor actionMasks = inputs.actionMasks.slice(0, start, stop);
	const Tensor valid = inputs.valid.slice(0, start, stop);
	const Tensor advantages = SliceRows(inputs.advantages, start, stop);
	const Tensor returns = SliceRows(inputs.targetValues, start, stop);
	const Tensor rolloutLogProbs = SliceRows(inputs.logProbs, start, stop);
	const Tensor entropyScale = state.EntropyScaleRows(inputs, start, stop);

	std::map<std::string, Tensor> columns;
	for (const auto& [name, place] : plan.batch.columns)
		columns[name] = inputs.addOnColumns[place].slice(0, start, stop);

	Tensor loss;
	{
		AutocastGuard autocast(precision != TrainingPrecision::FP32, fp16 ? at::kHalf : at::kBFloat16);
		const Tensor features = networks.SharedFeatures(obs);
		Tensor probs, logProbs, entropies, valueFeatures;

		if (step.policy) {
			probs = _learner.PolicyProbs(features, actionMasks);
			const PolicyActionEvaluation taken = EvaluatePolicyActions(probs, actions, actionMasks, Config().policyUpdate.maskEntropy);
			logProbs = taken.logProbs.flatten();
			entropies = taken.entropy;

			const Tensor count = valid.sum();
			state.metrics.entropy.AddTotals((entropies.detach() * valid).sum(), count);

			if (rolloutLogProbs.defined()) {
				const Tensor logRatio = logProbs.detach() - rolloutLogProbs;
				state.metrics.divergence.AddTotals(((logRatio.exp() - 1 - logRatio) * valid).sum(), count);
			}
		}

		const bool othersReadValues = step.addOnLosses && _learner.CustomAddOns()->ReadsValueFeatures();
		if (step.valueFeatures || plan.trainCritic || othersReadValues)
			valueFeatures = networks.ValueFeatures(features);

		const TrainingRows rows{
			.obs = obs,
			.actions = actions,
			.actionMasks = actionMasks,
			.advantages = advantages,
			.returns = returns,
			.valid = valid,
			.validCount = inputs.validCount,
			.features = features,
			.probs = probs,
			.logProbs = logProbs,
			.entropies = entropies,
			.entropyScale = entropyScale,
			.rolloutLogProbs = rolloutLogProbs,
			.valueFeatures = valueFeatures,
			.columns = columns,
			.networks = networks
		};
		loss = plan.loss(rows);
		TORCH_CHECK(!loss.defined() || loss.dim() == 0, "The loss of step \"", step.name, "\" must be one number");

		if (step.addOnLosses)
			_learner.CustomAddOns()->AddLosses(rows, inputs.addOnColumns, start, stop, loss);

		if (plan.trainCritic) {
			const CriticLoss critic = _learner.ValueCritic().Loss(inputs, start, stop, valueFeatures, plan.pass, batchOffset);
			loss = loss.defined() ? loss + critic.Total() : critic.Total();

			// The loss is this chunk's part of the batch mean.
			state.criticLoss.AddFiniteSum(critic.regression.detach() * inputs.validCount, valid.sum());
		}
	}

	TORCH_CHECK(loss.defined() && loss.requires_grad(), "Step \"", step.name, "\" has no loss that reaches a network");
	(fp16 ? loss * _learner._lossScaler.ScaleTensor(Device()) : loss).backward();
}

bool PPOLearner::ReplacedUpdate::ApplyGradients(bool fresh) {
	SetPass(fresh ? FRESH_PASS : REPEATED_PASS);

	const at::TensorList unscaled = {};

	if (!_learner.AcceptGradients(_groups, unscaled)) {
		++_skippedSteps;
		return false;
	}

	for (TrainableGroup* group : _groups)
		group->ClipGradients();

	return _learner.Training().StepAll(GradientCheck::AlreadyChecked);
}

void PPOLearner::ReplacedUpdate::Finish() {
	TensorAvgTracker entropy, divergence, criticLoss;

	const auto merge = [](TensorAvgTracker& total, const TensorAvgTracker& step) {
		if (step.total.defined())
			total.AddTotals(step.total, step.count);
	};

	for (const auto& [name, step] : _steps) {
		const PolicyUpdateState& state = _learner._customSteps.at(name)->update;
		merge(entropy, state.metrics.entropy);
		merge(divergence, state.metrics.divergence);

		if (step.criticLoss)
			merge(criticLoss, state.criticLoss);
	}

	const auto report = [&](const char* name, const TensorAvgTracker& metric) {
		if (metric.total.defined())
			_report[name] = (metric.total / metric.count.clamp_min(1)).item<float>();
	};
	report("Policy/Entropy", entropy);
	report("Policy/KL Divergence", divergence);

	if (_trainedCritic) {
		// As in the built-in update, the first iteration's loss is left out so it can't set the dashboard scale.
		if (const std::optional<double> loss = criticLoss.ReadMean(); loss && !_isFirstIteration)
			_report["Critic/Loss"] = *loss;

		// The critic's statistics cover every batch, so a single rejected one discards them.
		if (_skippedSteps == 0)
			_learner.ValueCritic().FinishPass(_report);
	}

	if (_capture) {
		_report["Debug/Training Graph Replays"] = _replays;
		_report["Timing/Graph Recaptures"] = _recaptures;
	}

	_learner.ReportSkippedSteps(_skippedSteps, _report);
}

void PPOLearner::RunReplacedUpdate(ExperienceBuffer& experience, Report& report, bool isFirstIteration) {
	const bool measureCritic = true;
	const UpdateStart start = isFirstIteration ? UpdateStart{} : WeightsBeforeUpdate(measureCritic);

	ReplacedUpdate update(*this, experience, report, isFirstIteration);
	_customAddOns->RunUpdate(update);
	update.Finish();

	Training().ReportMetrics(report);
	_customAddOns->FinishUpdate(report);
	ReportUpdateMagnitudes(start, report);
}
