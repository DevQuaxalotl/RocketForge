#include "SelfImitation.h"
#include <RocketForgeLearner/Training/PolicyObjective.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>
#include <torch/serialize.h>

using namespace RocketForge;
using torch::Tensor;

namespace {
	constexpr char COUNTERS_FILE[] = "SIL_UPDATES.lt";

	ModelConfig UpperReturnConfig(int inputs, ModelActivationType activation, bool readsObservation) {
		ModelConfig config(PartialModelConfig{});
		config.layerSizes = { 256, 256 };
		config.activationType = activation;
		config.addLayerNorm = false;
		config.numInputs = inputs;
		config.readsObservation = readsObservation;
		config.numOutputs = 1;
		return config;
	}

	ModelConfig ScalarConfig(ModelConfig config, bool readsObservation) {
		config.readsObservation = readsObservation;
		config.numOutputs = 1;
		return config;
	}

	Tensor ExpectileTerms(const Tensor& prediction, const Tensor& target, float tau) {
		Tensor residual = target - prediction.flatten();
		return torch::where(residual > 0, tau, 1.f - tau) * residual.square();
	}

	Tensor ExpectileLoss(const Tensor& prediction, const Tensor& target, float tau) {
		return ExpectileTerms(prediction, target, tau).mean();
	}

	Tensor Features(Model* shared, const Tensor& states) {
		torch::NoGradGuard guard;
		return shared ? shared->Forward(states) : states;
	}

	// ATen quantile limits its input to 2^24 elements. The fallback uses the same linear interpolation.
	Tensor AdmissionThreshold(const Tensor& values, double quantile) {
		if (values.numel() <= (1 << 24))
			return values.quantile(quantile);
		const double position = quantile * (values.numel() - 1);
		const int64_t lower = static_cast<int64_t>(position);
		Tensor sorted = std::get<0>(values.sort());
		return torch::lerp(sorted[lower], sorted[lower + 1], position - lower);
	}
}

SelfImitation::SelfImitation(
	const ModelConfig& critic,
	const RocketForge::LearnerConfig& config,
	torch::Device device,
	bool sharedFeatures
) :
		_settings(*config.PPO().useSelfImitation),
		_upperReturn(
			"sil_return",
			UpperReturnConfig(critic.numInputs, _settings.returnActivation.value_or(config.auxiliaryActivation), !sharedFeatures),
			device
		),
		_scoringMean("sil_scoring_mean", ScalarConfig(critic, !sharedFeatures), device),
		_scoringUpper1("sil_scoring_upper1", ScalarConfig(critic, !sharedFeatures), device),
		_scoringUpper2("sil_scoring_upper2", ScalarConfig(critic, !sharedFeatures), device),
		_returnGroup(_upperReturn, ModelOptimType::ADAM, config.training.optimizer, _settings.scoringGradClipNorm) {
	// The scoring heads are copies of the critic and train with its optimizer; the return predictor uses Adam.
	const ModelOptimType criticOptimizer = RocketForge::ResolveGroupOptimizer(config, RocketForge::TrainableGroup::Kind::CRITIC);
	for (Model* head : {&_scoringMean, &_scoringUpper1, &_scoringUpper2})
		_scoringGroups.emplace_back(
			*head,
			criticOptimizer,
			config.training.optimizer,
			_settings.scoringGradClipNorm,
			config.training.critic.customOptimizer
		);
	_returnGroup.SetLearningRate(_settings.returnLearningRate);
}

Tensor SelfImitation::ScoringReturns(const Tensor& scaledRewards, const Tensor& terminals,
	const Tensor& truncationBootstraps, float gamma) {
	TORCH_CHECK(scaledRewards.device().is_cpu() && terminals.device().is_cpu()
		&& scaledRewards.dim() == 1 && terminals.sizes() == scaledRewards.sizes(),
		"SIL scoring returns require one CPU terminal flag per rollout reward");

	const Tensor ends = terminals.contiguous();
	const int64_t truncations = (ends == RLGC::TerminalType::TRUNCATED).sum().item<int64_t>();
	const int64_t bootstrapCount = truncationBootstraps.defined() ? truncationBootstraps.numel() : 0;
	TORCH_CHECK(bootstrapCount == truncations,
		"SIL scoring returns need one bootstrap per truncated row: ", truncations, " truncated rows, ", bootstrapCount, " bootstraps");

	Tensor result = scaledRewards.contiguous().clone();
	const Tensor bootstraps = bootstrapCount > 0 ? truncationBootstraps.to(torch::kCPU, torch::kFloat32).contiguous() : Tensor();
	float* rows = result.data_ptr<float>();
	const int8_t* terminal = ends.const_data_ptr<int8_t>();
	const float* bootstrap = bootstraps.defined() ? bootstraps.const_data_ptr<float>() : nullptr;
	int64_t nextBootstrap = truncations;
	double future = 0;
	for (int64_t i = result.numel(); i-- > 0;) {
		// A truncation or a rollout cut ends what was observed, not the episode, so the scoring head's prediction stands in for the rest.
		double tail = 0;
		if (terminal[i] == RLGC::TerminalType::NOT_TERMINAL)
			tail = gamma * future;
		else if (terminal[i] == RLGC::TerminalType::TRUNCATED)
			tail = gamma * bootstrap[--nextBootstrap];

		future = (rows[i] > 1.f ? rows[i] : 0.f) + tail;
		rows[i] = static_cast<float>(future);
	}
	return result;
}

Tensor SelfImitation::ScoringBootstraps(Model* shared, const Tensor& bootstrapStates, int64_t microBatchSize) {
	torch::NoGradGuard guard;
	const int64_t rows = bootstrapStates.size(0);
	Tensor result = torch::empty({ rows });
	for (int64_t begin = 0; begin < rows; begin += microBatchSize) {
		const int64_t end = std::min(begin + microBatchSize, rows);
		Tensor features = Features(shared, bootstrapStates.slice(0, begin, end));
		result.slice(0, begin, end).copy_(_scoringMean.Forward(features).flatten().cpu());
	}
	return result.clamp_min(0);
}

Tensor SelfImitation::Weights(const Tensor& targets, const Tensor& values, const Tensor& upperReturns,
	const Tensor& headroom, double admissionQuantile, Report& report) {
	torch::NoGradGuard guard;
	Tensor excess = targets - upperReturns;
	Tensor admitted = excess > AdmissionThreshold(excess, admissionQuantile);
	if (headroom.defined())
		admitted = admitted & (headroom >= AdmissionThreshold(headroom, admissionQuantile));

	Tensor residual = targets - values;
	Tensor cap = 2.f * ((residual.numel() > 1 ? residual.std() : torch::zeros_like(residual)) + 1e-8f);
	Tensor weights = torch::minimum(residual.clamp_min(0), cap) * admitted;
	report["SIL/Frac"] = admitted.to(torch::kFloat32).mean().item<float>();
	report["SIL/Mean W"] = (weights.sum() / admitted.sum().clamp_min(1)).item<float>();
	return weights;
}

void SelfImitation::Prepare(
	ExperienceTensors& batch,
	const Tensor& targets,
	const Tensor& values,
	Model* shared,
	int64_t stepRows,
	int64_t microBatchSize,
	Report& report,
	const Tensor& stateRows
) {
	torch::NoGradGuard guard;
	const bool useScoring = _scoringUpdates >= _settings.scoringWarmupUpdates;
	const bool useReturns = _returnUpdates >= _settings.returnWarmupUpdates;
	const int64_t rows = targets.numel();
	const torch::Device device = batch.states.device();

	batch.silWeights = Tensor();

	report["SIL/Gate Uses Hpos"] = useReturns && useScoring;
	report["SIL/Frac"] = 0;
	report["SIL/Mean W"] = 0;
	if (useReturns) {
		Tensor upper = torch::empty_like(targets);
		Tensor headroom = useScoring ? torch::empty_like(targets) : Tensor();
		for (int64_t begin = 0; begin < rows; begin += microBatchSize) {
			const int64_t end = std::min(begin + microBatchSize, rows);
			const Tensor obs =
				stateRows.defined() ? batch.states.index_select(0, stateRows.slice(0, begin, end)) : batch.states.slice(0, begin, end);
			Tensor features = Features(shared, obs);
			upper.slice(0, begin, end).copy_(_upperReturn.Forward(features).flatten());
			if (useScoring) {
				Tensor optimistic = torch::minimum(_scoringUpper1.Forward(features), _scoringUpper2.Forward(features));
				headroom.slice(0, begin, end).copy_((optimistic - _scoringMean.Forward(features)).relu().flatten());
			}
		}
		batch.silWeights = Weights(targets, values, upper, headroom, _settings.admissionQuantile, report).to(device);
	}

	const int64_t sampleCount = std::min(rows, _settings.maxReturnRows);
	const int64_t chunk = std::max<int64_t>(8192, stepRows);
	Tensor indices = torch::randperm(rows, torch::kLong).slice(0, 0, sampleCount);
	torch::AutoGradMode fit(true);
	for (int64_t start = 0; start < sampleCount; start += chunk) {
		const int64_t stop = std::min(start + chunk, sampleCount);
		for (int64_t begin = start; begin < stop; begin += microBatchSize) {
			const int64_t end = std::min(begin + microBatchSize, stop);
			Tensor idx = indices.slice(0, begin, end);
			Tensor obsRows = idx.to(device);
			if (stateRows.defined())
				obsRows = stateRows.index_select(0, obsRows);
			Tensor features = Features(shared, batch.states.index_select(0, obsRows));
			Tensor loss = ExpectileLoss(_upperReturn.Forward(features), targets.index_select(0, idx).to(device), _settings.returnExpectile);
			(loss * (double(end - begin) / (stop - start))).backward();
		}

		_returnGroup.StepEagerly();
	}
	++_returnUpdates;
}

void SelfImitation::TrainScoring(Model* shared, const Tensor& states, const Tensor& returns, const Tensor& valid, const Tensor& validCount) {
	Tensor features = Features(shared, states);
	Tensor terms = (_scoringMean.Forward(features).flatten() - returns).square();
	for (Model* head : { &_scoringUpper1, &_scoringUpper2 })
		terms = terms + ExpectileTerms(head->Forward(features), returns, _settings.scoringExpectile);
	ValidMean(terms, valid, validCount).backward();
}

void SelfImitation::StepScoring(float criticLR) {
	for (auto& group : _scoringGroups) {
		group.SetLearningRate(criticLR);
		group.ClipGradients();
		group.StepEagerly();
	}
}

bool SelfImitation::HasCheckpoint(const std::filesystem::path& folder) {
	if (std::filesystem::exists(folder / COUNTERS_FILE))
		return true;
	for (const auto& entry : std::filesystem::directory_iterator(folder)) {
		if (entry.path().filename().string().starts_with("SIL_") && entry.path().extension() == ".lt")
			RG_ERR_CLOSE("Incomplete SIL checkpoint in " << folder << ": missing " << COUNTERS_FILE);
	}
	return false;
}

void SelfImitation::RemoveCheckpoint(const std::filesystem::path& folder) {
	for (const std::string stem : {"SIL_RETURN", "SIL_SCORING_MEAN", "SIL_SCORING_UPPER1", "SIL_SCORING_UPPER2"}) {
		std::filesystem::remove(folder / (stem + ".lt"));
		std::filesystem::remove(folder / (stem + "_OPTIM.lt"));
	}

	std::filesystem::remove(folder / COUNTERS_FILE);
}

void SelfImitation::Save(const std::filesystem::path& folder) {
	for (Model* head : {&_upperReturn, &_scoringMean, &_scoringUpper1, &_scoringUpper2})
		head->Save(folder);
	_returnGroup.Save(folder);
	for (auto& group : _scoringGroups)
		group.Save(folder);
	torch::save(torch::tensor({ _returnUpdates, _scoringUpdates }, torch::kInt64), (folder / COUNTERS_FILE).string());
}

void SelfImitation::Load(const std::filesystem::path& folder) {
	for (Model* head : {&_upperReturn, &_scoringMean, &_scoringUpper1, &_scoringUpper2})
		head->Load(folder, false);
	_returnGroup.Load(folder, _upperReturn.device);

	for (auto& group : _scoringGroups)
		group.Load(folder, _upperReturn.device);

	Tensor counts;
	torch::load(counts, (folder / COUNTERS_FILE).string());
	TORCH_CHECK(counts.scalar_type() == torch::kInt64 && counts.dim() == 1 && counts.numel() == 2
		&& counts.min().item<int64_t>() >= 0, "Invalid SIL warm-up counters");

	_returnUpdates = counts[0].item<int64_t>();
	_scoringUpdates = counts[1].item<int64_t>();
}
