#include "TransferUpdate.h"
#include "TransferLearning.h"
#include <RocketForgeLearner/AddOns/Fisher/FisherController.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherPenalty.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Metrics/PhaseTimer.h>
#include <RocketForgeInference/Inference/ModelManager.h>

#include <array>
#include <limits>

using namespace RocketForge;
using torch::Tensor;

namespace {
	constexpr const char* SCORING_PHASE = "Timing/Phase Learn Transfer Scoring";
	constexpr const char* STEPS_PHASE = "Timing/Phase Learn Transfer Steps";

	// The imitation loss's columns in the experience's add-on columns, which are staged for recordings like any other.
	enum ImitationColumn { TARGETS_COLUMN, SHARED_MASKS_COLUMN };

	/** What scoring sums over the collection. One transfer brings every sum to the host. */
	enum ScoreSum {
		BAD_OBSERVATIONS,
		BAD_MASKS,
		BAD_LOGITS,
		SUPERVISED_ROWS,
		TEACHER_ENTROPY,
		STUDENT_ENTROPY,
		LOSS,
		MATCHES,
		PLAYED_ROWS,
		PLAYED_LOSS,
		PLAYED_MATCHES,
		SCORE_SUM_COUNT
	};

	/** One collection's rows on the training device. */
	struct TransferRows {
		Tensor studentObs, teacherObs, studentMasks, teacherMasks;

		/** Each row's teacher action for every student action; undefined when both use the same table. */
		Tensor actionMaps;

		/** Whether the student controlled the row's episode; undefined when the caller doesn't say. */
		Tensor studentPlayed;

		int64_t Count() const { return studentObs.size(0); }
	};

	int InputWidth(const NetworkSet& networks) {
		return (networks.SharedHead() ? *networks.SharedHead() : networks.Policy()).config.numInputs;
	}

	void CheckShapes(const TransferRows& rows, const NetworkSet& student, const NetworkSet& teacher) {
		TORCH_CHECK(
			rows.studentObs.dim() == 2 && rows.teacherObs.dim() == 2 && rows.studentObs.size(0) > 0 &&
				rows.studentObs.size(0) == rows.teacherObs.size(0),
			"Transfer requires nonempty paired observation rows"
		);

		const int64_t rowCount = rows.Count();
		TORCH_CHECK(
			!rows.studentPlayed.defined() || (rows.studentPlayed.dim() == 1 && rows.studentPlayed.size(0) == rowCount),
			"Transfer controller labels must match the number of observations"
		);
		TORCH_CHECK(
			rows.studentObs.size(1) == InputWidth(student) && rows.teacherObs.size(1) == InputWidth(teacher),
			"Transfer observation width does not match its policy"
		);

		const int64_t studentActions = student.Policy().config.numOutputs, teacherActions = teacher.Policy().config.numOutputs;
		TORCH_CHECK(
			rows.studentMasks.dim() == 2 && rows.teacherMasks.dim() == 2 && rows.studentMasks.size(0) == rowCount &&
				rows.teacherMasks.size(0) == rowCount && rows.studentMasks.size(1) == studentActions &&
				rows.teacherMasks.size(1) == teacherActions,
			"Transfer action masks must match the paired rows and policy action widths"
		);

		if (rows.actionMaps.defined()) {
			TORCH_CHECK(
				rows.actionMaps.sizes() == rows.studentMasks.sizes() &&
					(rows.actionMaps.scalar_type() == torch::kInt32 || rows.actionMaps.scalar_type() == torch::kInt64),
				"Transfer action maps must be integer teacher indices in student action order"
			);
		} else {
			TORCH_CHECK(studentActions == teacherActions, "Different action spaces require a transfer action map");
		}
	}

	/** Checks the maps before anything gathers with them, because an index out of range on the GPU ends the process. */
	void CheckActionMaps(const Tensor& maps, int64_t teacherActions) {
		const int64_t studentActions = maps.size(1);
		const Tensor outOfRange = ((maps < -1) | (maps >= teacherActions)).any();
		const Tensor sorted = std::get<0>(maps.sort(1));
		const Tensor left = sorted.slice(1, 0, studentActions - 1), right = sorted.slice(1, 1, studentActions);
		const Tensor repeated = ((left == right) & (left >= 0)).any();
		const Tensor faults = torch::stack({outOfRange, repeated}).cpu();

		TORCH_CHECK(!faults[0].item<bool>(), "Transfer action map index out of range");
		TORCH_CHECK(!faults[1].item<bool>(), "Transfer action map repeats a teacher index");
	}

	Tensor NotZeroOrOne(const Tensor& mask) {
		return ((mask != 0) & (mask != 1)).any();
	}
}

/** One update of a transfer: scores the student on a collection, then trains it to imitate the teacher there. */
class PPOLearner::TransferUpdate {
public:
	TransferUpdate(PPOLearner& learner, const NetworkSet& teacher, const TransferLearnConfig& config, Report& report);

	void Run(const TransferRows& rows);

private:
	/**
	 * Maps the teacher's distribution onto the student's actions for every row, which fills the experience,
	 * and reports how well the student already matches it. Returns how many rows have an action that both may take.
	 */
	int64_t Score(const TransferRows& rows, int64_t chunkRows);

	/** Trains on the experience's supervised rows. */
	void Train(int64_t chunkRows, bool fitted);

	/** One optimizer step; false when a nonfinite gradient skipped it. */
	bool Step(const ExperienceTensors& batch, FisherPenalty& fisher);

	/** Backpropagates the imitation loss of rows [start, stop) of inputs, as their share of the batch's mean. */
	void BackwardChunk(const ExperienceTensors& inputs, int64_t start, int64_t stop);

	/** Runs the forward passes in its scope in the training precision, as PPO's update does. */
	AutocastGuard TrainingAutocast() const;

	/** The teacher's action probabilities in FP32, from a forward pass in the training precision. */
	Tensor TeacherProbs(const Tensor& obs, const Tensor& mask) const;

	/** The student's FP32 logits at its inference temperature, from a forward pass in the training precision. */
	Tensor StudentLogits(const Tensor& obs) const;

	Tensor StudentLogProbs(const Tensor& logits, const Tensor& mask) const;

	/** Each row's entropy as a share of the most its actions allow. */
	Tensor RelativeEntropy(const Tensor& probs, const Tensor& mask) const;

	PolicyGraphSettings GraphSettings(const FisherPenalty& fisher) const;

	PPOLearner& _learner;
	const NetworkSet& _teacher;
	const TransferLearnConfig& _config;
	Report& _report;
	TransferUpdateState& _state;
	std::vector<TrainableGroup*> _groups;
	bool _fp16;

	/** The student's parameters in FP16, whose gradients carry the loss scale, and empty in the other precisions. */
	std::vector<Tensor> _scaledParameters;

	/** Whether steps record and replay CUDA graphs. */
	bool _capture;
};

PPOLearner::TransferUpdate::TransferUpdate(
	PPOLearner& learner,
	const NetworkSet& teacher,
	const TransferLearnConfig& config,
	Report& report
) :
		_learner(learner),
		_teacher(teacher),
		_config(config),
		_report(report),
		_state(*learner._transferUpdate),
		_groups{learner._transferGroup.get()},
		_fp16(learner._config.compute.trainingPrecision == TrainingPrecision::FP16) {
	if (_fp16) {
		for (const ModelParameter& parameter : learner._transferGroup->Parameters())
			_scaledParameters.push_back(parameter.tensor);
	}

	const std::string noBlocker;
	_capture = learner.CanCapture(noBlocker, _groups);
}

AutocastGuard PPOLearner::TransferUpdate::TrainingAutocast() const {
	const bool enabled = _learner._config.compute.trainingPrecision != TrainingPrecision::FP32;

	return AutocastGuard(enabled, _fp16 ? at::kHalf : at::kBFloat16);
}

Tensor PPOLearner::TransferUpdate::TeacherProbs(const Tensor& obs, const Tensor& mask) const {
	const AutocastGuard autocast = TrainingAutocast();
	const Tensor probs =
		ModelManager::InferPolicyProbsFromModels(_teacher, obs, mask, _config.teacherTemperature, _config.teacherProbabilityFloor);

	return probs.to(torch::kFloat32);
}

Tensor PPOLearner::TransferUpdate::StudentLogits(const Tensor& obs) const {
	const AutocastGuard autocast = TrainingAutocast();
	const NetworkSet& networks = _learner.Networks();
	const Tensor logits = networks.Policy().Forward(networks.SharedFeatures(obs));

	return logits.to(torch::kFloat32) / _learner._config.networks.inference.temperature;
}

Tensor PPOLearner::TransferUpdate::StudentLogProbs(const Tensor& logits, const Tensor& mask) const {
	return TransferLearning::ConditionalLogProbs(logits, mask, _learner._config.networks.inference.minActionProbability);
}

Tensor PPOLearner::TransferUpdate::RelativeEntropy(const Tensor& probs, const Tensor& mask) const {
	const Tensor entropy = -(probs * probs.clamp_min(TransferLearning::SAFE_POSITIVE_FLOOR).log()).sum(1);

	Tensor actions;
	if (_learner._config.policyUpdate.maskEntropy)
		actions = mask.sum(1).to(torch::kFloat32);
	else
		actions = torch::full_like(entropy, static_cast<double>(probs.size(1)));

	return torch::where(actions > 1, entropy / actions.clamp_min(2).log(), torch::zeros_like(entropy));
}

void PPOLearner::TransferUpdate::Run(const TransferRows& rows) {
	CheckShapes(rows, _learner.Networks(), _teacher);
	if (rows.actionMaps.defined())
		CheckActionMaps(rows.actionMaps, _teacher.Policy().config.numOutputs);

	// Without a size of its own, a transfer's microbatch is fitted to the device's memory like PPO's.
	ExperienceTensors& data = _state.experience.data;
	data.states = rows.studentObs;
	data.actionMasks = rows.studentMasks;
	const bool fitted = _config.microBatchSize == 0;
	const int64_t largestChunk = fitted ? _learner.UpdateChunkRows(data, _report) : _config.microBatchSize;
	const int64_t chunkRows = std::min(largestChunk, rows.Count());

	// The fit only measures the student. Scoring also runs the teacher, so it never takes more rows than one optimizer step.
	const int64_t stepRows = (rows.Count() + _config.stepsPerEpoch - 1) / _config.stepsPerEpoch;
	const int64_t supervisedRows = Score(rows, std::min(chunkRows, stepRows));
	_report["Transfer/Supervised Rows"] = supervisedRows;
	_report["Transfer/Skipped Rows"] = rows.Count() - supervisedRows;
	_report["Transfer/Microbatch Size"] = chunkRows;
	_report["Transfer/Optimizer Steps"] = 0;

	// No optimizer momentum or weight decay may run on an entirely unlabeled collection.
	if (supervisedRows > 0) {
		Train(chunkRows, fitted);
	} else {
		_report["Policy/Update Magnitude"] = 0;
	}
}

int64_t PPOLearner::TransferUpdate::Score(const TransferRows& rows, int64_t chunkRows) {
	RG_NO_GRAD;
	PhaseTimer timer(_report, SCORING_PHASE, _learner._config.compute.syncPhaseTimers, _learner.device);

	const int64_t rowCount = rows.Count();
	std::vector<Tensor> targets, sharedMasks;
	Tensor sums = torch::zeros({SCORE_SUM_COUNT}, torch::TensorOptions().dtype(torch::kFloat64).device(_learner.device));

	for (int64_t start = 0; start < rowCount; start += chunkRows) {
		const int64_t stop = std::min(start + chunkRows, rowCount);
		const Tensor studentObs = rows.studentObs.slice(0, start, stop), teacherObs = rows.teacherObs.slice(0, start, stop);
		const Tensor studentMask = rows.studentMasks.slice(0, start, stop), teacherMask = rows.teacherMasks.slice(0, start, stop);
		const Tensor map = rows.actionMaps.defined() ? rows.actionMaps.slice(0, start, stop).to(torch::kInt64) : Tensor();

		// The teacher's distribution over the actions that both may take, in the student's order.
		const Tensor teacher = TeacherProbs(teacherObs, teacherMask);
		const TransferLearning::Targets target =
			TransferLearning::MapTargets(teacher, teacherMask.to(torch::kBool), studentMask.to(torch::kBool), map);
		const Tensor supervised = target.mask.any(1);

		// How well the student matches it before this update.
		const Tensor logits = StudentLogits(studentObs);
		const Tensor logProbs = StudentLogProbs(logits, target.mask);
		const Tensor losses = TransferLearning::LossRows(logProbs, target, _config);
		const Tensor predicted = logProbs.masked_fill(target.mask.logical_not(), -std::numeric_limits<float>::infinity()).argmax(1);
		const Tensor matches = (predicted == target.probabilities.argmax(1)) & supervised;
		const Tensor legalProbs = StudentLogProbs(logits, studentMask).exp() * studentMask;
		const Tensor played =
			rows.studentPlayed.defined() ? rows.studentPlayed.slice(0, start, stop) & supervised : torch::zeros_like(supervised);

		std::array<Tensor, SCORE_SUM_COUNT> chunk;
		chunk[BAD_OBSERVATIONS] = (torch::isfinite(studentObs).all() & torch::isfinite(teacherObs).all()).logical_not();
		chunk[BAD_MASKS] = NotZeroOrOne(studentMask) | NotZeroOrOne(teacherMask);
		chunk[BAD_LOGITS] = torch::isfinite(logits).all().logical_not();
		chunk[SUPERVISED_ROWS] = supervised.sum();
		chunk[TEACHER_ENTROPY] = RelativeEntropy(teacher, teacherMask).sum();
		chunk[STUDENT_ENTROPY] = RelativeEntropy(legalProbs, studentMask).sum();
		chunk[LOSS] = losses.sum();
		chunk[MATCHES] = matches.sum();
		chunk[PLAYED_ROWS] = played.sum();
		chunk[PLAYED_LOSS] = (losses * played).sum();
		chunk[PLAYED_MATCHES] = (matches & played).sum();

		for (Tensor& sum : chunk)
			sum = sum.to(torch::kFloat64);
		sums.add_(torch::stack(chunk));

		targets.push_back(target.probabilities);
		sharedMasks.push_back(target.mask);
	}

	const Tensor host = sums.cpu();
	const double* sum = host.data_ptr<double>();
	TORCH_CHECK(sum[BAD_OBSERVATIONS] == 0, "Non-finite transfer observations");
	TORCH_CHECK(sum[BAD_MASKS] == 0, "Transfer action masks must contain only zero or one");
	TORCH_CHECK(sum[BAD_LOGITS] == 0, "Non-finite student logits during transfer");

	const double supervisedDivisor = std::max(1.0, sum[SUPERVISED_ROWS]);
	_report["Transfer/Old Policy Entropy"] = sum[TEACHER_ENTROPY] / rowCount;
	_report["Policy/Entropy"] = sum[STUDENT_ENTROPY] / rowCount;
	_report["Transfer/Learn Loss"] = sum[LOSS] / supervisedDivisor;
	_report["Transfer/Learn Accuracy"] = sum[MATCHES] / supervisedDivisor;

	if (sum[PLAYED_ROWS] > 0) {
		_report["Transfer/Student Episode Accuracy"] = sum[PLAYED_MATCHES] / sum[PLAYED_ROWS];
		_report["Transfer/Student Episode Loss"] = sum[PLAYED_LOSS] / sum[PLAYED_ROWS];
	}

	ExperienceTensors& data = _state.experience.data;
	data.addOnColumns.resize(2);
	data.addOnColumns[TARGETS_COLUMN] = torch::cat(targets);
	data.addOnColumns[SHARED_MASKS_COLUMN] = torch::cat(sharedMasks);
	const Tensor supervised = data.addOnColumns[SHARED_MASKS_COLUMN].any(1);
	data.valid = supervised.to(torch::kFloat32);
	_state.experience.validRowIndices = supervised.nonzero().flatten().cpu();

	return static_cast<int64_t>(sum[SUPERVISED_ROWS]);
}

PolicyGraphSettings PPOLearner::TransferUpdate::GraphSettings(const FisherPenalty& fisher) const {
	PolicyGraphSettings settings{};
	settings.trainPolicy = true;
	settings.trainShared = _learner.Networks().SharedHead() != nullptr;
	settings.addOnColumns = {{"transfer targets", "transfer shared masks"}};
	settings.fisher = fisher.GraphSettings();
	settings.transfer = TransferGraphSettings{
		_config.useHardActionLabels,
		_config.useKLDiv,
		_config.reverseKlFraction,
		_config.lossScale,
		_config.lossExponent
	};
	_learner.FillGraphInputs(_groups, settings);

	return settings;
}

void PPOLearner::TransferUpdate::Train(int64_t chunkRows, bool fitted) {
	const LearnerConfig& config = _learner._config;
	ExperienceBuffer& experience = _state.experience;
	TrainableGroup& group = *_learner._transferGroup;
	FisherPenalty fisher(_learner.Networks(), config, _learner.FisherCoefficient());

	const bool measureCritic = false;
	const UpdateStart weightsBefore = _learner.WeightsBeforeUpdate(measureCritic);

	// A resumed transfer has no shuffles to continue from, so every update seeds its own from the run's random numbers.
	const int64_t seedLimit = std::numeric_limits<int32_t>::max();
	experience.rng.seed(static_cast<unsigned int>(torch::randint(seedLimit, {1}, torch::kInt64).item<int64_t>()));

	bool measureMemory = fitted && _learner._fittedMicroBatch > 0 && !_learner._microBatchMeasured;
	int steps = 0, skippedSteps = 0;

	std::unique_ptr<PolicyUpdateState::StreamScope> stream;
	if (_capture)
		stream = _state.update.EnterStream(_learner.device, GraphSettings(fisher), _groups);

	for (int epoch = 0; epoch < _config.epochs; epoch++) {
		group.BeginPass(epoch);

		std::vector<ExperienceTensors> batches;
		{
			PhaseTimer timer(_report, SHUFFLE_PHASE, config.compute.syncPhaseTimers, _learner.device);
			batches = experience.SplitIntoBatches(_config.stepsPerEpoch, chunkRows);
		}

		PhaseTimer timer(_report, STEPS_PHASE, config.compute.syncPhaseTimers, _learner.device);

		for (const ExperienceTensors& batch : batches) {
			if (measureMemory)
				_learner.BeginFirstBatchMeasurement();

			if (Step(batch, fisher))
				steps++;
			else
				skippedSteps++;

			if (measureMemory) {
				_learner.RefitMicroBatchAfterFirstBatch(batch.chunkRows);
				measureMemory = false;
			}
		}
	}

	if (stream) {
		_report["Debug/Training Graph Replays"] = _state.update.Replays();
		_report["Timing/Graph Recaptures"] = _state.update.Recaptures();
		stream->Finish();
	}

	_report["Transfer/Optimizer Steps"] = steps;
	_learner.ReportSkippedSteps(skippedSteps, _report);
	_learner.ReportUpdateMagnitudes(weightsBefore, _report);

	// The penalty's statistics cover every batch, so a rejected one keeps them from the controller, as in PPO.
	const FisherPassStats fisherStats = fisher.ReportMetrics(_report, "Debug/Fisher Grad Norm Transfer");
	if (_learner.fisherController && skippedSteps == 0)
		_learner.fisherController->Update(fisherStats, _report);
}

bool PPOLearner::TransferUpdate::Step(const ExperienceTensors& batch, FisherPenalty& fisher) {
	PolicyUpdateState& state = _state.update;
	TrainableGroup& group = *_learner._transferGroup;
	constexpr int CRITIC_COUNT = 1;
	constexpr int64_t VARIANT = 0;

	if (_capture) {
		state.Stage(batch, 0, CRITIC_COUNT);
		state.BindGradients();
	} else {
		group.ZeroGradients();
	}

	// Imitation uses the shared labels. Fisher uses the full student mask for the same shuffled observations.
	fisher.BackwardBatch(
		batch.states.narrow(0, 0, batch.validRows),
		batch.actionMasks.narrow(0, 0, batch.validRows),
		_fp16 ? _learner._lossScaler.Scale() : 1.0,
		_capture ? &state : nullptr
	);

	for (int64_t start = 0; start < batch.validRows; start += batch.chunkRows) {
		if (_capture) {
			if (start > 0)
				state.Stage(batch, start, CRITIC_COUNT);
			state.Microbatch(VARIANT, [&] { BackwardChunk(state.staged, 0, batch.chunkRows); });
		} else {
			BackwardChunk(batch, start, start + batch.chunkRows);
		}
	}

	if (!_learner.AcceptGradients(_groups, _scaledParameters))
		return false;

	fisher.EndBatch();

	if (_capture) {
		const auto clip = [&] { group.ClipGradients(); };
		_learner.StepInGraph(state, _groups, clip, _report);
	} else {
		group.ClipGradients();
		group.StepEagerly(GradientCheck::AlreadyChecked);
	}

	return true;
}

void PPOLearner::TransferUpdate::BackwardChunk(const ExperienceTensors& inputs, int64_t start, int64_t stop) {
	const TransferLearning::Targets target{
		inputs.addOnColumns[TARGETS_COLUMN].slice(0, start, stop),
		inputs.addOnColumns[SHARED_MASKS_COLUMN].slice(0, start, stop)
	};
	const Tensor logProbs = StudentLogProbs(StudentLogits(inputs.states.slice(0, start, stop)), target.mask);
	const Tensor losses = TransferLearning::LossRows(logProbs, target, _config) * inputs.valid.slice(0, start, stop);
	const Tensor loss = losses.sum() / inputs.validCount;

	(_fp16 ? loss * _learner._lossScaler.ScaleTensor(_learner.device) : loss).backward();
}

void PPOLearner::TransferLearn(
	const NetworkSet& oldModels,
	Tensor newObs,
	Tensor oldObs,
	Tensor newActionMasks,
	Tensor oldActionMasks,
	Tensor actionMaps,
	Report& report,
	const TransferLearnConfig& transferLearnConfig,
	Tensor studentPlayed
) {
	TransferLearning::ValidateConfig(transferLearnConfig);
	const NetworkInferenceSettings& inference = _config.networks.inference;
	TORCH_CHECK(
		std::isfinite(inference.temperature) && inference.temperature > 0 && std::isfinite(inference.minActionProbability) &&
			inference.minActionProbability >= 0,
		"Transfer policy temperature must be positive and exploration floor nonnegative"
	);

	if (!_transferGroup)
		BeginTransfer(transferLearnConfig.lr);
	_transferGroup->SetLearningRate(transferLearnConfig.lr);

	const TransferRows rows{
		.studentObs = newObs.detach().to(device),
		.teacherObs = oldObs.detach().to(device),
		.studentMasks = newActionMasks.detach().to(device),
		.teacherMasks = oldActionMasks.detach().to(device),
		.actionMaps = actionMaps.defined() ? actionMaps.detach().to(device) : Tensor(),
		.studentPlayed = studentPlayed.defined() ? studentPlayed.detach().to(device, torch::kBool) : Tensor()
	};
	TransferUpdate(*this, oldModels, transferLearnConfig, report).Run(rows);

	// The collection's copy on the device isn't needed while the next one is collected.
	_transferUpdate->experience.data = ExperienceTensors();
	_transferUpdate->experience.validRowIndices = Tensor();
}
