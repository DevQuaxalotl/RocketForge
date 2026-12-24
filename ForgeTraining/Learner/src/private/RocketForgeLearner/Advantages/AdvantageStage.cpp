#include "AdvantageStage.h"
#include <RocketForgeLearner/Advantages/GAE.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnSet.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeInference/Core/FrameworkTorch.h>

using namespace RocketForge;

AdvantageStage::AdvantageStage(const RocketForge::LearnerConfig& config, CriticNeeds needs) :
		_config(config.advantages),
		_needs(needs),
		_targetLambda(config.Algorithm() == RocketForge::LearnerAlgorithm::PPO ? config.advantages.criticTargetLambda : std::nullopt),
		_precision(config.compute.trainingPrecision),
		_ppo(config.Algorithm() == RocketForge::LearnerAlgorithm::PPO) {
	if (_config.standardizeReturns && needs.units == CriticNeeds::Units::Scaled)
		_returnStat.emplace();
}

ReturnScale AdvantageStage::Scale() const {
	return {_returnStat ? static_cast<float>(_returnStat->GetSTD()) : 1.f, !_returnStat || _returnStat->count >= 2};
}

void AdvantageStage::SaveStats(nlohmann::json& stats) const {
	if (_returnStat)
		JsonSave(*_returnStat, stats["return_stat"]);
}

void AdvantageStage::LoadStats(const nlohmann::json& stats) {
	if (!_returnStat)
		return;

	_returnStat.emplace();
	if (!stats.contains("return_stat"))
		return;

	const std::vector<JsonError> errors = JsonLoad(stats.at("return_stat"), *_returnStat);
	for (const JsonError& error : errors)
		RG_LOG("AdvantageStage::LoadStats(): return statistics reset: " << error);

	if (!errors.empty())
		_returnStat.emplace();
}

RolloutValues AdvantageStage::Predict(
	RolloutTensors& tensors,
	const Critic& critic,
	const GoalCritic* goalCritic,
	TrainingAddOnSet* addOns,
	int64_t maxChunkRows,
	Report& report
) const {
	const bool nonBlockingTransfer = true;
	const bool decomposedCritic = _needs.units == CriticNeeds::Units::Raw;
	const bool trainingDeviceIsCpu = critic.Device().is_cpu();

	torch::Tensor disagreementSum;
	int64_t valueCells = 0;
	const TrainingPrecision precision = ResolveTrainingPrecision(_precision, !trainingDeviceIsCpu, _ppo);

	using Tensors = std::vector<torch::Tensor>;

	// The goal critic and a bot's add-ons read the value features of the critic's own forward.
	auto inferValues = [&](torch::Tensor states, torch::Tensor* goal, Tensors* addOnValues) {
		torch::Tensor difference;
		Critic::ValueInputHook valueInputHook;
		if (goal || addOnValues)
			valueInputHook = [&](const torch::Tensor& goalInput, const torch::Tensor& valueFeatures) {
				if (goal)
					*goal = goalCritic->Values(goalInput);
				if (addOnValues)
					*addOnValues = addOns->RolloutValues({states, valueFeatures});
			};

		torch::Tensor values;
		{
			AutocastGuard autocast(precision != TrainingPrecision::FP32, precision == TrainingPrecision::FP16 ? at::kHalf : at::kBFloat16);
			values = critic.Predict(states, &difference, valueInputHook).to(torch::kFloat);
		}

		if (difference.defined()) {
			disagreementSum = disagreementSum.defined() ? disagreementSum + difference : difference;
			valueCells += values.numel();
		}

		return decomposedCritic ? values : values.flatten();
	};

	// Microbatched on the GPU, and with the goal critic, to bound the device memory one forward takes.
	auto predict = [&](const torch::Tensor& states, torch::Tensor& goal, Tensors& addOnValues, const torch::Tensor& indices = {}) {
		const int64_t rows = indices.defined() ? indices.numel() : states.size(0);
		auto batch = [&](int64_t start, int64_t end) {
			return indices.defined() ? states.index_select(0, indices.slice(0, start, end)) : states.slice(0, start, end);
		};
		const int64_t chunk = trainingDeviceIsCpu && !goalCritic ? rows : maxChunkRows;

		// The caller copies the values to the host once every forward is queued.
		if (rows <= chunk)
			return inferValues(batch(0, rows), goalCritic ? &goal : nullptr, addOns ? &addOnValues : nullptr);

		Tensors chunks, goalChunks;
		std::vector<Tensors> addOnChunks;

		for (int64_t start = 0; start < rows; start += chunk) {
			const int64_t end = std::min(start + chunk, rows);
			torch::Tensor goalChunk;
			Tensors addOnChunk;
			chunks.push_back(inferValues(batch(start, end), goalCritic ? &goalChunk : nullptr, addOns ? &addOnChunk : nullptr));
			RG_ASSERT(chunks.back().size(0) == end - start);
			if (goalCritic)
				goalChunks.push_back(goalChunk);

			addOnChunks.resize(addOnChunk.size());
			for (size_t i = 0; i < addOnChunk.size(); ++i)
				if (addOnChunk[i].defined())
					addOnChunks[i].push_back(addOnChunk[i]);
		}

		if (goalCritic)
			goal = torch::cat(goalChunks);

		addOnValues.assign(addOnChunks.size(), torch::Tensor());
		for (size_t i = 0; i < addOnChunks.size(); ++i)
			if (!addOnChunks[i].empty())
				addOnValues[i] = torch::cat(addOnChunks[i]);

		return torch::cat(chunks);
	};

	if (!trainingDeviceIsCpu) {
		tensors.deviceStates = tensors.states.to(critic.Device(), nonBlockingTransfer);
		tensors.deviceActionMasks = tensors.actionMasks.to(critic.Device(), nonBlockingTransfer);
		if (tensors.nextTruncStates.defined() && !tensors.deviceNextTruncStates.defined())
			tensors.deviceNextTruncStates = tensors.nextTruncStates.to(critic.Device(), nonBlockingTransfer);
	}

	RolloutValues values = {};
	values.values = predict(
		trainingDeviceIsCpu ? tensors.states : tensors.deviceStates,
		values.goalValues,
		values.addOnValues,
		tensors.trainingIndices
	);

	if (tensors.nextTruncStates.defined())
		values.truncValues = predict(
			trainingDeviceIsCpu ? tensors.nextTruncStates : tensors.deviceNextTruncStates,
			values.goalTruncValues,
			values.addOnTruncValues
		);

	// Waiting for the first forward before queueing the second would leave the GPU idle while the CPU launches it.
	for (torch::Tensor* result : {&values.values, &values.goalValues, &values.truncValues, &values.goalTruncValues})
		if (result->defined())
			*result = result->cpu();

	for (Tensors* results : {&values.addOnValues, &values.addOnTruncValues})
		for (torch::Tensor& result : *results)
			if (result.defined())
				result = result.cpu();

	if (valueCells > 0)
		report["Critic/Twin Disagreement"] = (disagreementSum / valueCells).item<float>();

	// Value heads output normalized values; GAE needs reward units.
	if (decomposedCritic) {
		values.values = critic.RewardUnits(values.values);
		if (values.truncValues.defined())
			values.truncValues = critic.RewardUnits(values.truncValues);
	}

	return values;
}

RolloutAdvantages AdvantageStage::Estimate(
	const RolloutTensors& tensors,
	const RolloutValues& values,
	const RewardStreams& streams,
	bool scaledRewards,
	Report& report
) const {
	ReturnScale scale = Scale();

	// A new model has no return statistics yet, so its first rollout is scaled by its own returns.
	// In raw reward units, the critic would fit values that the next update's scale makes wrong.
	if (_returnStat && !scale.ready) {
		const bool needsScaledRewards = false;
		const torch::Tensor returns = Estimate(tensors, values, streams, scale, needsScaledRewards, report).returns;

		WelfordStat firstReturns;
		firstReturns.Increment(TENSOR_TO_VEC<float>(returns));
		scale.stddev = static_cast<float>(firstReturns.GetSTD());
	}

	return Estimate(tensors, values, streams, scale, scaledRewards, report);
}

RolloutAdvantages AdvantageStage::Estimate(
	const RolloutTensors& tensors,
	const RolloutValues& values,
	const RewardStreams& streams,
	ReturnScale scale,
	bool scaledRewards,
	Report& report
) const {
	RolloutAdvantages result;
	result.returnScaleReady = scale.ready;

	if (_needs.units == CriticNeeds::Units::Raw) {
		result.sampleWeights = streams.weights;
		result.samplePresence = streams.presence;

		result.headGAE = ComputeDecomposedGAE(
			streams.rewards,
			tensors.terminals,
			values.values,
			values.truncValues,
			streams.weights,
			_config.gamma,
			_config.lambda
		);

		result.advantages = result.headGAE.advantages;
		result.targetValues = result.headGAE.targetValues;
		result.returns = result.headGAE.returns;
		result.combinedValues = result.headGAE.valPreds;

		if (scaledRewards)
			result.scaledRewards = (streams.rewards * streams.weights).sum(1);
	} else {
		const float rewardClipRange = _config.ActiveRewardClipRange();
		float clipped;

		GAE::Compute(
			streams.rewards,
			tensors.terminals,
			values.values,
			values.truncValues,
			result.advantages,
			result.targetValues,
			result.returns,
			clipped,
			_config.gamma,
			_config.lambda,
			scale.stddev,
			rewardClipRange,
			_targetLambda
		);

		result.combinedValues = values.values;
		if (scale.stddev != 0)
			result.returnScale = scale.stddev;

		if (scaledRewards) {
			result.scaledRewards = scale.stddev != 0 ? streams.rewards / scale.stddev : streams.rewards;
			if (scale.stddev != 0 && rewardClipRange > 0)
				result.scaledRewards = result.scaledRewards.clamp(-rewardClipRange, rewardClipRange);
		}

		report["Rewards/Clipped Reward Portion"] = clipped;
		if (_targetLambda)
			report["Critic/Target Lambda"] = *_targetLambda;
	}

	return result;
}

void AdvantageStage::ObserveReturns(const RolloutAdvantages& advantages, Report& report) {
	const torch::Tensor& returns = advantages.returns;

	if (_returnStat) {
		report["Critic/Returns STD"] = advantages.returnScale;

		const int numToIncrement = RS_MIN(_config.maxReturnSamples, returns.size(0));

		if (numToIncrement > 0) {
			torch::Tensor selectedReturns = returns.index_select(0, torch::randint(returns.size(0), {(int64_t)numToIncrement}));
			_returnStat->Increment(TENSOR_TO_VEC<float>(selectedReturns));
		}
	}

	report["Critic/Mean Absolute Return"] = returns.abs().mean().item<float>();
	report["Debug/Critic Iteration Returns STD"] = returns.std(/*unbiased*/ false).item<float>();
	report["Critic/Mean Absolute Advantage"] = advantages.advantages.abs().mean().item<float>();
	report["Debug/Critic Mean Advantage"] = advantages.advantages.mean().item<float>();
	report["Debug/Critic Advantage STD"] = advantages.advantages.std(false).item<float>();
	report["Critic/Mean Absolute Value Target"] = advantages.targetValues.abs().mean().item<float>();
}
