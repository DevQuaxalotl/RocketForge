#include "Reachability.h"
#include <RocketForgeLearner/Training/TrainableNetworks.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/ops/_foreach_norm.h>
#include <torch/csrc/autograd/autograd.h>

#include <algorithm>

using namespace RocketForge;
using torch::Tensor;

namespace {
	constexpr int EMBEDDING_SIZE = 128;
	constexpr int64_t MAX_SAMPLED_ROWS = 512;
	constexpr int64_t MIN_CONTRASTIVE_ROWS = 2;
	constexpr int64_t MIN_BALL_ACCURACY_ROWS = 32;

	// Far below any real logit, which is at most 1 / REACH_TEMPERATURE in magnitude, yet finite so masked rows keep finite gradients.
	constexpr float MASKED_LOGIT = -1e9f;
	constexpr float MIN_VARIANCE = 1e-12f;

	// The order of the summed metrics; each update averages them in FinishUpdate.
	enum Metric : int64_t {
		CORE_LOSS,
		CAR_ACCURACY,
		BALL_ACCURACY,
		BALL_MEASURED,
		STATE_LOSS,
		STATE_ACCURACY,
		ROWS,
		MOVING_ROWS,
		POLICY_LOSS,
		CRITIC_LOSS,
		UPDATES,
		METRIC_COUNT
	};

	// The order of the summed gradient-share measurements of a coupled update.
	enum ShareMetric : int64_t { POLICY_SHARE, POLICY_FULL_SHARE, CRITIC_SHARE, CRITIC_FULL_SHARE, SHARE_MEASUREMENTS, SHARE_METRIC_COUNT };

	Tensor Normalize(const Tensor& input) {
		return input / input.norm(2, -1, true).clamp_min(1e-6f);
	}

	/** The mean over the weighted rows of the per-row `terms`. */
	Tensor WeightedMean(const Tensor& terms, const Tensor& weight, const Tensor& divisor) {
		return (terms * weight).sum() / divisor;
	}

	/** Penalizes embeddings that collapse together; `weight` selects the rows, and `divisor` is their count, at least 1. */
	Tensor SpreadPenalty(const Tensor& embedding, const Tensor& weight, const Tensor& divisor) {
		const Tensor rowWeight = weight.unsqueeze(1);
		const Tensor mean = (embedding * rowWeight).sum(0) / divisor;
		const Tensor variance = ((embedding - mean).square() * rowWeight).sum(0) / divisor;
		return 0.3f / (variance.clamp_min(MIN_VARIANCE).sqrt().mean() * std::sqrt(static_cast<float>(EMBEDDING_SIZE)) + 1e-4f);
	}

	struct ContrastiveResult {
		Tensor loss, accuracy;
	};

	/** Symmetric InfoNCE over the rows `weight` selects: each action matches its own goal against the other selected goals. */
	ContrastiveResult Contrastive(const Tensor& actions, const Tensor& goals, const Tensor& weight, const Tensor& count) {
		const Tensor logits = torch::matmul(actions, goals.t()) / REACH_TEMPERATURE;
		const Tensor absent = weight.le(0);
		const Tensor byRow = logits.masked_fill(absent.unsqueeze(0), MASKED_LOGIT);
		const Tensor byColumn = logits.masked_fill(absent.unsqueeze(1), MASKED_LOGIT);
		const Tensor rowNormalizers = byRow.logsumexp(1);
		const Tensor columnNormalizers = byColumn.logsumexp(0);
		const Tensor matched = logits.diagonal();
		const Tensor divisor = count.clamp_min(1);

		const Tensor crossEntropy =
			WeightedMean(rowNormalizers - matched, weight, divisor) + WeightedMean(columnNormalizers - matched, weight, divisor);
		const Tensor penalty =
			WeightedMean(rowNormalizers.square(), weight, divisor) + WeightedMean(columnNormalizers.square(), weight, divisor);

		const Tensor labels = torch::arange(actions.size(0), actions.options().dtype(torch::kLong));
		const Tensor rowHits = byRow.argmax(1).eq(labels).to(torch::kFloat);
		const Tensor columnHits = byColumn.argmax(0).eq(labels).to(torch::kFloat);
		const Tensor accuracy = (WeightedMean(rowHits, weight, divisor) + WeightedMean(columnHits, weight, divisor)) * 0.5f;
		return {crossEntropy + 0.01f * penalty + SpreadPenalty(goals, weight, divisor), accuracy};
	}

	/** The parameters ForwardTrunk with this head depth runs through. */
	std::vector<Tensor> TrunkParameters(const Model& model, int headDepth) {
		const std::vector<Tensor> head = model.HeadParameters(headDepth);
		std::vector<Tensor> trunk;

		for (const Tensor& parameter : model.parameters()) {
			const auto same = [&](const Tensor& headParameter) { return headParameter.is_same(parameter); };
			if (std::none_of(head.begin(), head.end(), same))
				trunk.push_back(parameter);
		}

		return trunk;
	}

	/** The head depth that leaves the first half of the hidden layers, rounded up, in the trunk, as the goal critic splits the critic. */
	int MiddleHeadDepth(const Model& model) {
		const int trunkLayers = static_cast<int>((model.config.layerSizes.size() + 1) / 2);
		return model.DenseLayerCount() - trunkLayers;
	}

	/** The norm of a set of gradients; an empty set is zero. */
	Tensor GradientNorm(const std::vector<Tensor>& gradients, const torch::TensorOptions& options) {
		return gradients.empty() ? torch::zeros({}, options) : torch::stack(at::_foreach_norm(gradients)).norm();
	}
}

void ReachTrainingState::Serialize(JsonArchive& ar) {
	int schemaVersion = 1;
	ar.Field("schema_version", schemaVersion);
	ar.Field("enabled", enabled);
	ar.Field("seed", seed);
	ar.Field("segments", segments);
	ar.Field("batches", batches);
	ar.Field("car_state_head", carStateHead);
	ar.Field("encoder_coupling", encoderCoupling);
	ar.Field("trained_timesteps", trainedTimesteps);
	ar.Field("gate", gate);
}

Reachability::Reachability(
	const ReachabilityConfig& config,
	TrainableNetworks& training,
	int featureSize,
	int actions,
	torch::Device device,
	const ModelOptimizerSettings& optimizer,
	RocketSim::GameMode gameMode
) :
		_config(config),
		_actions(actions),
		_gameMode(gameMode),
		_training(training) {
	TORCH_CHECK(config.IsValid(), "Invalid reachability learning rate, loss weight or diagnostic interval");
	ModelConfig net(PartialModelConfig{});
	net.layerSizes = {256, 256};
	net.activationType = config.activationType;
	net.numOutputs = EMBEDDING_SIZE;
	auto add = [&](const char* name, int inputs, bool readsObservation) {
		net.readsObservation = readsObservation;
		net.numInputs = inputs;
		auto model = std::make_unique<Model>(name, net, device);
		TrainableGroup group(*model, ModelOptimType::ADAM, optimizer, 0.5f);
		auto& head = _heads.emplace(name, Head{std::move(model), std::move(group)}).first->second;
		training.IncludeAuxiliary(*head.model, head.group);
	};

	if (config.encoderCoupling) {
		const NetworkSet& networks = training.Networks();
		Model& policy = networks.Policy();
		Model* critic = networks.Critic(0);
		Model* valueTrunk = networks.ValueTrunk();
		TORCH_CHECK(critic, "Reach encoder coupling needs a critic");

		// A one-hidden-layer critic puts its only hidden layer in the trunk and leaves just the output in the head.
		const Model& criticFeatures = valueTrunk ? *valueTrunk : *critic;
		TORCH_CHECK(
			!policy.config.layerSizes.empty() && !criticFeatures.config.layerSizes.empty(),
			"Reach encoder coupling needs a hidden layer in both the policy and the critic"
		);

		_policyHeadDepth = MiddleHeadDepth(policy);
		const int policyWidth = policy.TrunkWidth(_policyHeadDepth);
		int criticWidth = 0;

		// An existing value trunk already ends at the middle hidden layer.
		if (valueTrunk) {
			criticWidth = valueTrunk->config.FeatureWidth();
		} else {
			_criticHeadDepth = MiddleHeadDepth(*critic);
			criticWidth = critic->TrunkWidth(_criticHeadDepth);
		}

		const bool readsObservation = false;
		add(REACH_PHI_POLICY_MODEL_NAME, policyWidth + actions, readsObservation);
		add(REACH_PHI_CRITIC_MODEL_NAME, criticWidth + actions, readsObservation);
	} else {
		add(REACH_PHI_MODEL_NAME, featureSize + actions, !training.Networks().SharedHead());
	}

	add(REACH_PSI_CAR_MODEL_NAME, 6, true);
	add(REACH_PSI_BALL_MODEL_NAME, 6, true);
	if (config.carStateHead)
		add(REACH_PSI_CARSTATE_MODEL_NAME, 6, true);
	state.carStateHead = config.carStateHead;
}

std::vector<Model*> Reachability::Models() const {
	std::vector<Model*> models;
	for (const auto& [name, head] : _heads)
		models.push_back(head.model.get());
	return models;
}

Model* Reachability::Find(std::string_view name) const {
	const auto it = _heads.find(name);
	return it == _heads.end() ? nullptr : it->second.model.get();
}

void Reachability::ClipGradients() {
	for (auto& [name, head] : _heads)
		head.group.ClipGradients();
}

void Reachability::SetLearningRate(float learningRate) {
	for (auto& [name, head] : _heads)
		head.group.SetLearningRate(learningRate);
}

Tensor Reachability::EncodeActions(const Tensor& features, const Tensor& actions, Model* phi) {
	if (!phi)
		phi = Find(Coupled() ? REACH_PHI_POLICY_MODEL_NAME : REACH_PHI_MODEL_NAME);

	auto shape = actions.sizes().vec();
	shape.push_back(_actions);
	Tensor oneHot = torch::zeros(shape, features.options().dtype(torch::kFloat));
	oneHot.scatter_(-1, actions.to(torch::kLong).unsqueeze(-1), 1.f);

	// Diagnostic draws share a feature row. A broadcast view lets the concatenation copy it directly into the model input.
	const Tensor rows = actions.dim() == 1 ? features : features.unsqueeze(1).expand({-1, actions.size(1), -1});
	const Tensor input = torch::cat({rows, oneHot}, -1).reshape({actions.numel(), features.size(1) + _actions});
	return Normalize(phi->Forward(input));
}

Tensor Reachability::EncodeGoals(Model& head, const Tensor& goals) {
	return Normalize(head.Forward(goals));
}

void Reachability::SampleBatch(int64_t validRows, int64_t chunkRows, const torch::Device& device) {
	TORCH_CHECK(validRows > 0 && chunkRows > 0, "Reachability sampling needs a packed batch");
	const int64_t slots = std::min(MAX_SAMPLED_ROWS, chunkRows);
	const int64_t chunks = (validRows + chunkRows - 1) / chunkRows;

	// Each row holds the chunk's sampled indices, padded with -1, then its training rows and the batch's.
	const int64_t width = slots + 2;
	Tensor samples = torch::full({chunks, width}, -1, torch::TensorOptions().dtype(torch::kLong).pinned_memory(device.is_cuda()));
	int64_t* row = samples.data_ptr<int64_t>();

	for (int64_t chunk = 0; chunk < chunks; ++chunk, row += width) {
		const int64_t available = std::min(chunkRows, validRows - chunk * chunkRows);
		const int64_t count = std::min(slots, available);
		row[slots] = available;
		row[slots + 1] = validRows;
		if (count < MIN_CONTRASTIVE_ROWS)
			continue;

		// One generator per chunk, seeded by the batch counter, so a resumed segment draws the same rows.
		auto generator = at::detail::createCPUGenerator(state.seed + state.batches++);
		const Tensor order = torch::randperm(available, generator, torch::kLong);
		std::copy_n(order.data_ptr<int64_t>(), count, row);
	}

	constexpr bool NON_BLOCKING = true;
	_batchSamples = samples.to(device, NON_BLOCKING);
	if (!_stagedSamples.defined() || _stagedSamples.size(0) != width || _stagedSamples.device() != device)
		_stagedSamples = torch::empty({width}, _batchSamples.options());
	const auto floats = torch::TensorOptions().dtype(torch::kFloat).device(device);
	if (!_metrics.defined() || _metrics.device() != device)
		_metrics = torch::zeros({METRIC_COUNT}, floats);

	if (Coupled() && (!_shareSums.defined() || _shareSums.device() != device))
		_shareSums = torch::zeros({SHARE_METRIC_COUNT}, floats);
}

void Reachability::StageChunk(int64_t chunk) {
	_stagedSamples.copy_(_batchSamples[chunk]);
}

Reachability::EncoderFeatures Reachability::CoupledFeatures(const Tensor& obs, bool detached) {
	const NetworkSet& networks = _training.Networks();
	const Tensor input = networks.SharedFeatures(obs);
	Model* valueTrunk = networks.ValueTrunk();

	EncoderFeatures features{
		networks.Policy().ForwardTrunk(input, _policyHeadDepth),
		valueTrunk ? valueTrunk->Forward(input) : networks.Critic(0)->ForwardTrunk(input, _criticHeadDepth),
	};

	if (detached)
		return {features.policy.detach(), features.critic.detach()};

	return features;
}

std::vector<Tensor> Reachability::PolicyTrunkParameters() const {
	return TrunkParameters(_training.Networks().Policy(), _policyHeadDepth);
}

std::vector<Tensor> Reachability::CriticTrunkParameters() const {
	const NetworkSet& networks = _training.Networks();
	if (Model* valueTrunk = networks.ValueTrunk())
		return valueTrunk->parameters();

	return TrunkParameters(*networks.Critic(0), _criticHeadDepth);
}

Reachability::ChunkLoss Reachability::StagedChunkLoss(
	Model* shared,
	const ExperienceTensors& batch,
	int64_t start,
	const Tensor& sharedFeatures,
	bool detachedFeatures
) {
	TORCH_CHECK(batch.reachGoals.defined() && batch.reachBallMoved.defined(), "Missing reachability hindsight targets");
	TORCH_CHECK(_stagedSamples.defined(), "Reachability loss needs SampleBatch and StageChunk first");
	const int64_t slots = _stagedSamples.size(0) - 2;
	const Tensor drawn = _stagedSamples.narrow(0, 0, slots);
	const Tensor local = drawn.clamp_min(0);
	const Tensor rows = local + start;
	Tensor trains = drawn.ge(0);

	if (batch.reachValid.defined())
		trains = trains.logical_and(batch.reachValid.index_select(0, rows));

	const Tensor weight = trains.to(torch::kFloat);
	const Tensor count = weight.sum();
	const Tensor actions = batch.actions.index_select(0, rows);
	const Tensor goals = batch.reachGoals.index_select(0, rows);
	const Tensor divisor = count.clamp_min(1);
	const Tensor zero = torch::zeros_like(count);

	const Tensor movingWeight = weight * batch.reachBallMoved.index_select(0, rows).ne(0).to(torch::kFloat);
	const Tensor movingRows = movingWeight.sum();
	const Tensor ballMeasured = movingRows.ge(MIN_BALL_ACCURACY_ROWS).to(torch::kFloat);

	struct EncoderLoss {
		Tensor loss, carAccuracy, ballAccuracy;
	};

	// The ball head always runs, so the graph keeps one shape; too few moving rows leaves its loss out.
	auto encoderLoss = [&](const Tensor& sa) {
		const auto car = Contrastive(sa, EncodeGoals(*Find(REACH_PSI_CAR_MODEL_NAME), goals.select(1, 0)), weight, count);
		const auto ball = Contrastive(sa, EncodeGoals(*Find(REACH_PSI_BALL_MODEL_NAME), goals.select(1, 1)), movingWeight, movingRows);
		const Tensor loss =
			car.loss + SpreadPenalty(sa, weight, divisor) + torch::where(movingRows.ge(MIN_CONTRASTIVE_ROWS), ball.loss, zero);
		return EncoderLoss{loss, car.accuracy, ball.accuracy};
	};

	Tensor sa;
	EncoderLoss core;
	Tensor policyLoss = zero, criticLoss = zero;

	if (Coupled()) {
		const EncoderFeatures features = CoupledFeatures(batch.states.index_select(0, rows), detachedFeatures);
		sa = EncodeActions(features.policy, actions, Find(REACH_PHI_POLICY_MODEL_NAME));
		const EncoderLoss policy = encoderLoss(sa);
		const EncoderLoss critic = encoderLoss(EncodeActions(features.critic, actions, Find(REACH_PHI_CRITIC_MODEL_NAME)));

		// The mean keeps the loss on one encoder's scale, so the loss weight means the same coupled or not.
		constexpr float MEAN_OF_TWO = 0.5f;
		core = EncoderLoss{
			(policy.loss + critic.loss) * MEAN_OF_TWO,
			(policy.carAccuracy + critic.carAccuracy) * MEAN_OF_TWO,
			(policy.ballAccuracy + critic.ballAccuracy) * MEAN_OF_TWO,
		};
		policyLoss = policy.loss;
		criticLoss = critic.loss;
	} else {
		Tensor features;

		if (sharedFeatures.defined()) {
			features = sharedFeatures.index_select(0, local);
		} else {
			const Tensor obs = batch.states.index_select(0, rows);
			features = shared ? shared->Forward(obs) : obs;
		}

		sa = EncodeActions(features, actions);
		core = encoderLoss(sa);
	}

	Tensor stateAccuracy = zero, stateLoss = zero;
	if (Model* head = Find(REACH_PSI_CARSTATE_MODEL_NAME)) {
		// A fresh car-state detector must not perturb the shared state/action representation.
		const auto carState = Contrastive(sa.detach(), EncodeGoals(*head, goals.select(1, 2)), weight, count);
		stateAccuracy = carState.accuracy;
		stateLoss = carState.loss;
	}

	// The chunk's share of the batch's training rows, so the chunks' losses add up to one batch-weighted loss.
	const Tensor active = count.ge(MIN_CONTRASTIVE_ROWS).to(torch::kFloat);
	const Tensor fraction = _stagedSamples[slots].to(torch::kFloat) / _stagedSamples[slots + 1].to(torch::kFloat);
	const Tensor scale = fraction * _config.lossWeight * active;

	const Tensor measures = torch::stack({
		core.loss.detach() * scale,
		core.carAccuracy,
		core.ballAccuracy * ballMeasured,
		ballMeasured,

		stateLoss.detach() * scale,
		stateAccuracy,
		count,
		movingRows,

		policyLoss.detach() * scale,
		criticLoss.detach() * scale,
		torch::ones_like(count),
	});

	return {(core.loss + stateLoss) * scale, measures * active};
}

Tensor Reachability::Loss(Model* shared, const ExperienceTensors& batch, int64_t start, const Tensor& sharedFeatures) {
	// The networks' share comes from AddEncoderGradients, so the recorded loss trains only the reachability heads.
	const bool detachedFeatures = true;
	const ChunkLoss chunk = StagedChunkLoss(shared, batch, start, sharedFeatures, detachedFeatures);
	_metrics.add_(chunk.measures);
	return chunk.loss;
}

void Reachability::AddEncoderGradients(const ExperienceTensors& batch) {
	if (!Coupled() || !_batchSamples.defined())
		return;

	const std::vector<Tensor> policyParameters = PolicyTrunkParameters();
	std::vector<Tensor> parameters = policyParameters;
	const std::vector<Tensor> criticParameters = CriticTrunkParameters();
	parameters.insert(parameters.end(), criticParameters.begin(), criticParameters.end());

	// Every chunk's sampled rows again, now through the networks and without metrics, gives reachability's trunk gradient.
	Tensor loss;
	const bool detachedFeatures = false;

	for (int64_t chunk = 0; chunk < _batchSamples.size(0); ++chunk) {
		StageChunk(chunk);
		const Tensor chunkLoss = StagedChunkLoss(nullptr, batch, chunk * batch.chunkRows, {}, detachedFeatures).loss;
		loss = loss.defined() ? loss + chunkLoss : chunkLoss;
	}

	const bool retainGraph = false, createGraph = false, allowUnused = true;
	const std::vector<Tensor> gradients = torch::autograd::grad({loss}, parameters, {}, retainGraph, createGraph, allowUnused);
	const float ramp = static_cast<float>(CouplingScale());
	const float target = _config.encoderCoupling->gradShare * ramp;
	const auto options = _shareSums.options();

	// Scales reachability's gradient to the target share of the rest of the trunk's gradient, never above its own size,
	// and returns the share it added and the share the whole gradient would have been. All of it stays on the device.
	auto couple = [&](size_t begin, size_t end) {
		std::vector<Tensor> reach, rest;
		std::vector<size_t> indices;

		for (size_t i = begin; i < end; ++i) {
			if (!gradients[i].defined())
				continue;

			const Tensor& current = parameters[i].grad();
			reach.push_back(gradients[i]);
			rest.push_back(current.defined() ? current : torch::zeros_like(gradients[i]));
			indices.push_back(i);
		}

		constexpr float MIN_NORM = 1e-12f;
		const Tensor reachNorm = GradientNorm(reach, options).clamp_min(MIN_NORM);
		const Tensor restNorm = GradientNorm(rest, options);

		// A trunk with no other gradient this pass gets nothing added, and reports no share rather than one near 1e12.
		const Tensor fullShare = torch::where(restNorm > MIN_NORM, reachNorm / restNorm.clamp_min(MIN_NORM), torch::zeros_like(restNorm));
		const Tensor scale = (target * restNorm / reachNorm).clamp_max(ramp);

		if (ramp > 0) {
			for (size_t i = 0; i < indices.size(); ++i) {
				Tensor& grad = parameters[indices[i]].mutable_grad();
				const Tensor added = reach[i] * scale;
				grad = grad.defined() ? grad.add_(added) : added;
			}
		}

		return std::pair{scale * fullShare, fullShare};
	};

	const auto [policyShare, policyFullShare] = couple(0, policyParameters.size());
	const auto [criticShare, criticFullShare] = couple(policyParameters.size(), parameters.size());
	_shareSums.add_(torch::stack({policyShare, policyFullShare, criticShare, criticFullShare, torch::ones({}, options)}));
}

void Reachability::FinishUpdate(Report& report, bool acceptGateSample) {
	state.gate.lastAccuracy = -1;
	if (!_metrics.defined())
		return;

	// A copy even on the CPU, where cpu() would return the sums that zero_ then clears.
	constexpr bool NON_BLOCKING = false, COPY = true;
	const Tensor sums = _metrics.to(torch::kCPU, torch::kFloat, NON_BLOCKING, COPY);
	_metrics.zero_();

	// The share sums belong to this update whether or not it trained, so they never leak into the next report.
	Tensor shareSums;

	if (Coupled() && _shareSums.defined()) {
		shareSums = _shareSums.to(torch::kCPU, torch::kFloat, NON_BLOCKING, COPY);
		_shareSums.zero_();
	}

	const auto* values = sums.data_ptr<float>();
	const float updates = values[UPDATES];
	if (updates == 0)
		return;

	report["Reach/Aux Loss"] = values[CORE_LOSS] / updates;
	report["Reach/Car Accuracy"] = values[CAR_ACCURACY] / updates;

	if (values[BALL_MEASURED] > 0) {
		report["Reach/Ball Accuracy"] = values[BALL_ACCURACY] / values[BALL_MEASURED];
		if (acceptGateSample)
			state.gate.lastAccuracy = std::min(values[CAR_ACCURACY] / updates, values[BALL_ACCURACY] / values[BALL_MEASURED]);
	}

	if (_config.carStateHead) {
		report["Reach/Car State Loss"] = values[STATE_LOSS] / updates;
		report["Reach/Car State Accuracy"] = values[STATE_ACCURACY] / updates;
	}

	report["Reach/Training Rows"] = values[ROWS];
	report["Reach/Moving Ball Rows"] = values[MOVING_ROWS];

	if (!Coupled())
		return;

	report["Reach/Coupling"] = CouplingScale();
	report["Reach/Policy Aux Loss"] = values[POLICY_LOSS] / updates;
	report["Reach/Critic Aux Loss"] = values[CRITIC_LOSS] / updates;

	if (!shareSums.defined())
		return;

	const auto* shares = shareSums.data_ptr<float>();
	const float measurements = shares[SHARE_MEASUREMENTS];
	if (measurements == 0)
		return;

	report["Reach/Policy Grad Share"] = shares[POLICY_SHARE] / measurements;
	report["Reach/Policy Full Grad Share"] = shares[POLICY_FULL_SHARE] / measurements;
	report["Reach/Critic Grad Share"] = shares[CRITIC_SHARE] / measurements;
	report["Reach/Critic Full Grad Share"] = shares[CRITIC_FULL_SHARE] / measurements;
}

void Reachability::Save(const std::filesystem::path& folder) {
	std::string error;
	TORCH_CHECK(JsonSaveToFile(state, folder / STATE_FILE, &error), error);
}

void Reachability::PrepareLoad(std::vector<Model*>& load, const std::filesystem::path& folder) {
	const bool saved = std::filesystem::is_regular_file(folder / STATE_FILE);
	ReachTrainingState restored{};
	restored.seed = state.seed;

	if (saved) {
		const auto checkpoint = JsonLoadFromFileWithSchema<ReachTrainingState>(folder / STATE_FILE, "schema_version", 1);
		TORCH_CHECK(
			checkpoint.ok,
			"Invalid reachability state in ",
			folder.string(),
			": ",
			checkpoint.errors.empty() ? std::string() : checkpoint.errors.front().ToString()
		);

		restored = checkpoint.value;
		const auto& gate = restored.gate;
		auto probability = [](float value) { return value >= 0 && value <= 1; };

		TORCH_CHECK(
			probability(gate.accuracyEMA) && probability(gate.agreementEMA) && (gate.lastAccuracy == -1 || probability(gate.lastAccuracy)),
			"Invalid reachability evidence in ",
			folder.string()
		);
	}

	// Coupled and uncoupled action encoders read different inputs, so a switch starts the new ones fresh and restarts the warmup.
	const bool coupled = Coupled();
	if (restored.encoderCoupling != coupled)
		restored.trainedTimesteps = 0;

	for (Model* head : Models()) {
		const std::string_view name = head->modelName;
		const bool rawActionEncoder = name == REACH_PHI_MODEL_NAME;
		const bool coupledActionEncoder = name == REACH_PHI_POLICY_MODEL_NAME || name == REACH_PHI_CRITIC_MODEL_NAME;
		const bool expected = saved && restored.enabled && (name != REACH_PSI_CARSTATE_MODEL_NAME || restored.carStateHead) &&
			(!rawActionEncoder || !restored.encoderCoupling) && (!coupledActionEncoder || restored.encoderCoupling);

		if (expected) {
			TORCH_CHECK(
				std::filesystem::is_regular_file(head->GetSavePath(folder)),
				"Incomplete reachability checkpoint: ",
				head->modelName
			);
		} else {
			TORCH_CHECK(saved || !std::filesystem::exists(head->GetSavePath(folder)), "Missing reachability state in ", folder.string());
			std::erase(load, head);
			Model fresh(head->modelName, head->config, head->device);
			head->CopyWeightsFrom(fresh);
		}
	}

	if (restored.enabled)
		state = restored;
	else {
		const auto seed = state.seed;
		state = {};
		state.seed = seed;
	}

	state.carStateHead = _config.carStateHead;
	state.encoderCoupling = coupled;
}
