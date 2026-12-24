#include "FisherPenalty.h"
#include <RocketForgeLearner/Training/PolicyUpdateState.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <torch/csrc/autograd/autograd.h>
#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_div.h>
#include <ATen/ops/_foreach_norm.h>
#include <ATen/ops/_foreach_sub.h>
#include <algorithm>
#include <numeric>

using namespace RocketForge;
using torch::Tensor;

namespace {
	Tensor LogProbabilityForScore(const Tensor& probability) {
		const Tensor safe = probability.clamp_min(1e-30);
		// Subtracting a constant log probability preserves both derivatives.
		// Taking the log at a ratio of one avoids overflow in its second backward for rare legal actions.
		return (safe / safe.detach()).log();
	}

	/**
	 * Adds to the parameters' gradients what torch::autograd::backward would.
	 * Autograd adds each parameter's gradient with a kernel of its own, which for a small sample costs as much as the matrix products.
	 */
	void AccumulateGradients(const std::vector<Tensor>& outputs, const std::vector<Tensor>& seeds, const std::vector<Tensor>& parameters) {
		const bool createGraph = false, allowUnused = true;
		const std::vector<Tensor> gradients = torch::autograd::grad(outputs, parameters, seeds, std::nullopt, createGraph, allowUnused);
		std::vector<Tensor> totals, increments;

		for (size_t i = 0; i < parameters.size(); ++i) {
			if (!gradients[i].defined())
				continue;

			Tensor& total = parameters[i].mutable_grad();

			if (total.defined()) {
				totals.push_back(total);
				increments.push_back(gradients[i]);
			} else {
				// Autograd may return a view, or one tensor for two parameters.
				total = gradients[i].clone(at::MemoryFormat::Contiguous);
			}
		}

		const torch::NoGradGuard noGrad;
		if (!totals.empty())
			at::_foreach_add_(totals, increments);
	}
}

FisherPenalty::FisherPenalty(RocketForge::NetworkSet& models, const RocketForge::LearnerConfig& config, double coefficient) :
		_models(models),
		_settings(config.policyUpdate.useFisherPenalty.value_or(FisherPenaltyConfig{})),
		_temperature(config.networks.inference.temperature),
		_minActionProbability(config.networks.inference.minActionProbability),
		_coefficient(coefficient) {
	if (coefficient <= 0)
		return;

	for (RocketForge::Model* model : {models.SharedHead(), &models.Policy()}) {
		if (!model)
			continue;
		for (const Tensor& parameter : model->parameters())
			if (parameter.requires_grad())
				_trainedParameters.push_back(parameter);
	}

	if (_settings.gradientProbe)
		_policyParameters = models.Policy().parameters();
}

std::optional<FisherGraphSettings> FisherPenalty::GraphSettings() const {
	if (_coefficient <= 0)
		return std::nullopt;

	const int64_t fullRows = std::min(_settings.rowsPerBatch, _settings.rowsPerChunk);

	return FisherGraphSettings{_settings.estimator, fullRows, _settings.rowsPerBatch % fullRows};
}

void FisherPenalty::BackwardBatch(Tensor observations, Tensor masks, double lossScale, PolicyUpdateState* recordings) {
	const int64_t batchRows = observations.size(0);
	if (_coefficient <= 0 || batchRows == 0)
		return;

	// An overflow bypasses EndBatch. Release its snapshots before allocating the next backward graph.
	_batchPolicyPenaltyGrads.clear();
	const torch::Device device = _models.Policy().device;
	const c10::impl::ExcludeDispatchKeyGuard fp32(at::autocast::get_autocast_dispatch_key_from_device_type(device.type()));

	// PPO and transfer shuffle before forming optimizer batches, so the prefix is a uniform sample without replacement.
	const int64_t sampled = std::min(batchRows, _settings.rowsPerBatch);
	const auto options = torch::TensorOptions().device(device).dtype(torch::kFloat32);
	const Tensor draws = _settings.estimator == FisherEstimator::ActionProjection
		? torch::randint(0, 2, {sampled, _models.Policy().config.numOutputs}, options).mul_(2).sub_(1)
		: torch::rand({sampled, 1}, options);

	for (int64_t start = 0; start < sampled; start += _settings.rowsPerChunk) {
		const int64_t rows = std::min(_settings.rowsPerChunk, sampled - start);
		const double chunkFraction = static_cast<double>(rows) / sampled;
		const Tensor obs = observations.narrow(0, start, rows);
		const Tensor mask = masks.narrow(0, start, rows);
		const Tensor chunkDraws = draws.narrow(0, start, rows);
		const double termWeight = chunkFraction * lossScale, statWeight = batchRows * chunkFraction;

		auto* chunk = recordings ? recordings->FisherChunkFor(rows) : nullptr;
		if (chunk)
			RecordedChunk(*chunk, *recordings, obs, mask, chunkDraws, termWeight, statWeight);
		else
			AddChannelScores(BackwardChunk(obs, mask, chunkDraws, termWeight), statWeight);
	}

	std::vector<Tensor> gradients;
	for (const Tensor& parameter : _policyParameters)
		if (parameter.grad().defined())
			gradients.push_back(parameter.grad());

	if (!gradients.empty()) {
		const torch::NoGradGuard noGrad;
		const std::vector<Tensor> penalties = at::_foreach_div(gradients, lossScale);
		size_t next = 0;
		for (const Tensor& parameter : _policyParameters)
			_batchPolicyPenaltyGrads.push_back(parameter.grad().defined() ? penalties[next++] : Tensor());
	}

	_representedRows += batchRows;
	_sampledRows += sampled;
	++_batches;
}

std::vector<Tensor> FisherPenalty::BackwardChunk(
	Tensor observations,
	Tensor masks,
	Tensor draws,
	double termWeight,
	const Tensor& termScale
) {
	auto [logits, hidden] = _models.PolicyWithActivations(observations.detach().to(torch::kFloat32));
	TORCH_CHECK(!hidden.empty(), "Fisher requires a policy or shared hidden layer. Turn Fisher Penalty off for a linear policy.");
	Tensor probs = PolicyProbsFromLogits(logits, masks, _temperature, _minActionProbability);
	Tensor logScores, scoreWeights;
	if (_settings.estimator == FisherEstimator::ActionProjection) {
		// E[(sum_a s_a sqrt(p_a) d log p_a)^2] = sum_a p_a (d log p_a)^2 for independent random signs s_a.
		// The weights stay fixed in the second backward, matching the sampled estimator's fixed action.
		scoreWeights = probs.detach().sqrt() * draws;
		logScores = LogProbabilityForScore(probs);
	} else {
		Tensor actions;
		{
			torch::NoGradGuard noGrad;
			Tensor cumulative = probs.cumsum(1);
			cumulative = cumulative / cumulative.slice(1, -1).clamp_min(1e-30);
			actions = cumulative.le(draws).sum(1, true).clamp_max(probs.size(1) - 1);
		}

		// The sampled action stays fixed in the second backward. An entirely masked row contributes a constant zero score.
		logScores = LogProbabilityForScore(probs.gather(1, actions));
		scoreWeights = torch::ones_like(logScores);
	}

	// Seeding the log scores with fixed weights differentiates their weighted sum directly.
	const bool retainGraph = true, createGraph = true;
	const auto gradients = torch::autograd::grad({logScores}, hidden, {scoreWeights}, retainGraph, createGraph);
	const Tensor scale =
		termScale.defined() ? termScale : torch::scalar_tensor(_coefficient * termWeight / hidden.size(), logits.options());
	std::vector<Tensor> scoreSeeds;
	std::vector<Tensor> siteScores;
	for (size_t i = 0; i < hidden.size(); ++i) {
		Tensor channelScore = hidden[i] * gradients[i];
		// Zeroing one encoder channel removes it at every token in the row. Sum its effects before squaring.
		if (channelScore.dim() == 3)
			channelScore = channelScore.sum(1);

		Tensor channelScores = channelScore.square().mean(0);
		scoreSeeds.push_back(scale.expand_as(channelScores));
		siteScores.push_back(std::move(channelScores));
	}

	// Each channel has the same derivative in the weighted sum. Only the per-channel values are reported.
	AccumulateGradients(siteScores, scoreSeeds, _trainedParameters);
	for (Tensor& scores : siteScores)
		scores = scores.detach();

	return siteScores;
}

void FisherPenalty::RecordedChunk(
	FisherChunkBuffers& chunk,
	PolicyUpdateState& recordings,
	const Tensor& observations,
	const Tensor& masks,
	const Tensor& draws,
	double termWeight,
	double statWeight
) {
	if (!chunk.termScale.defined()) {
		// The first backward discovers the site count used to scale subsequent replays.
		const auto scores = BackwardChunk(observations, masks, draws, termWeight);
		AddChannelScores(scores, statWeight);
		chunk.observations = torch::empty_like(observations);
		chunk.masks = torch::empty_like(masks);
		chunk.draws = torch::empty_like(draws);
		chunk.termScale = torch::empty({}, draws.options());
		chunk.channelScores.resize(scores.size());

		return;
	}

	chunk.observations.copy_(observations);
	chunk.masks.copy_(masks);
	chunk.draws.copy_(draws);
	chunk.termScale.fill_(_coefficient * termWeight / chunk.channelScores.size());

	// Read the graph outputs before the next graph can reuse temporary storage in the shared pool.
	recordings.RunFisherChunk(observations.size(0), [&] {
		chunk.channelScores = BackwardChunk(chunk.observations, chunk.masks, chunk.draws, termWeight, chunk.termScale);
	});
	AddChannelScores(chunk.channelScores, statWeight);
}

void FisherPenalty::AddChannelScores(const std::vector<Tensor>& channelScores, double statWeight) {
	for (size_t i = 0; i < channelScores.size(); ++i) {
		if (_channelScoreSums.size() <= i)
			_channelScoreSums.push_back(channelScores[i] * statWeight);
		else
			_channelScoreSums[i].add_(channelScores[i], statWeight);
	}
}

void FisherPenalty::EndBatch() {
	if (_batchPolicyPenaltyGrads.empty())
		return;

	std::vector<Tensor> penalties, combined, primary;
	for (size_t i = 0; i < _policyParameters.size(); ++i) {
		const Tensor& gradient = _policyParameters[i].grad();
		const Tensor& penalty = _batchPolicyPenaltyGrads[i];

		if (penalty.defined()) {
			penalties.push_back(penalty);
			combined.push_back(gradient);
			primary.push_back(penalty);
		} else if (gradient.defined()) {
			primary.push_back(gradient);
		}
	}

	_batchPolicyPenaltyGrads.clear();
	if (penalties.empty())
		return;

	const Tensor penaltyNorm = torch::stack(at::_foreach_norm(penalties)).norm();

	// Reuse the private snapshots for the negative primary gradients. Their sign drops out of the norm.
	at::_foreach_sub_(penalties, combined);
	const Tensor primaryNorm = torch::stack(at::_foreach_norm(primary)).norm();
	_penaltyNormSum = _penaltyNormSum.defined() ? _penaltyNormSum + penaltyNorm : penaltyNorm;
	_primaryNormSum = _primaryNormSum.defined() ? _primaryNormSum + primaryNorm : primaryNorm;
	++_measuredBatches;
}

FisherPassStats FisherPenalty::ReportMetrics(Report& report, const char* primaryNormName) const {
	FisherPassStats stats;
	if (!_batches)
		return stats;

	report["Optimizer/Fisher Coefficient"] = _coefficient;
	report["Debug/Fisher Rows"] = static_cast<double>(_sampledRows) / _batches;
	report["Debug/Fisher Sites"] = static_cast<double>(_channelScoreSums.size());

	// Copy all layers once. Reporting and adaptive control use the same per-channel means on the host.
	const Tensor scores = (torch::cat(_channelScoreSums) / static_cast<double>(_representedRows)).to(torch::kCPU, torch::kDouble);
	const double* channel = scores.data_ptr<double>();
	double scoreSum = 0, maxChannel = 0, peakRatio = 0;
	size_t peakSite = 0;
	for (size_t site = 0; site < _channelScoreSums.size(); ++site) {
		const int64_t width = _channelScoreSums[site].numel();
		const auto& channels = stats.channelScores.emplace_back(channel, channel + width);
		channel += width;
		const double siteMax = *std::max_element(channels.begin(), channels.end());
		const double siteSum = std::accumulate(channels.begin(), channels.end(), 0.0);
		scoreSum += siteSum;
		const double siteMean = siteSum / width;
		const double ratio = siteMean > 0 ? siteMax / siteMean : 0;
		report["Debug/Fisher Peak Ratio Site " + std::to_string(site)] = ratio;

		maxChannel = std::max(maxChannel, siteMax);
		if (ratio > peakRatio) {
			peakRatio = ratio;
			peakSite = site;
		}
	}

	const double score = scoreSum / _channelScoreSums.size();
	report["Debug/Fisher P"] = score;
	report["Optimizer/Fisher Penalty"] = score * _coefficient;
	report["Optimizer/Fisher Max Channel KL"] = maxChannel / 2;
	report["Debug/Fisher Peak Ratio"] = peakRatio;
	report["Debug/Fisher Peak Site"] = static_cast<double>(peakSite);

	if (_measuredBatches) {
		const double primary = _primaryNormSum.item<double>() / _measuredBatches;
		const double penalty = _penaltyNormSum.item<double>() / _measuredBatches;
		report[primaryNormName] = primary;
		report["Debug/Fisher Grad Norm Penalty"] = penalty;
		if (primary > 0) {
			stats.gradShare = penalty / primary;
			report["Optimizer/Fisher Grad Share"] = stats.gradShare;
		}
		if (primary + penalty > 0)
			report["Debug/Fisher Grad Fraction"] = penalty / (primary + penalty);
	}

	return stats;
}
