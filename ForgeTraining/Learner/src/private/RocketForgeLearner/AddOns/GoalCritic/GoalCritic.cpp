#include "GoalCritic.h"
#include <RocketForgeLearner/Training/PolicyObjective.h>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

using namespace RocketForge;
using torch::Tensor;

namespace {
	struct TeamMeans {
		double sums[2] = {};
		int counts[2] = {};
	};

	/**
	 * Numbers each row's arena step from zero, returning the number of distinct steps.
	 * One rollout's keys span its steps times its arenas, so they index a table directly;
	 * a key range much wider than the row count falls back to hashing.
	 */
	size_t NumberArenaSteps(const std::vector<GoalCriticRow>& rows, std::vector<uint32_t>& groups) {
		groups.resize(rows.size());
		if (rows.empty())
			return 0;

		const auto [low, high] =
			std::minmax_element(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.arenaStep < b.arenaStep; });
		const uint64_t first = low->arenaStep;
		const uint64_t span = high->arenaStep - first + 1;
		constexpr uint64_t DENSE_SPAN_PER_ROW = 4;

		if (span <= DENSE_SPAN_PER_ROW * rows.size()) {
			for (size_t i = 0; i < rows.size(); ++i)
				groups[i] = static_cast<uint32_t>(rows[i].arenaStep - first);
			return span;
		}

		std::unordered_map<uint64_t, uint32_t> numbers;
		numbers.reserve(rows.size());
		for (size_t i = 0; i < rows.size(); ++i)
			groups[i] = numbers.try_emplace(rows[i].arenaStep, static_cast<uint32_t>(numbers.size())).first->second;
		return numbers.size();
	}

	// A single collected team (historical opponents or a focused scenario) cannot estimate the common offset.
	Tensor Project(
		const Tensor& values,
		const std::vector<GoalCriticRow>& rows,
		const std::vector<uint32_t>& groupOfRow,
		size_t groupCount,
		const int8_t* terminals,
		double* fraction = nullptr
	) {
		std::vector<TeamMeans> groups(groupCount);
		Tensor result = values.contiguous().clone();
		float* data = result.data_ptr<float>();
		size_t index = 0;
		for (size_t i = 0; i < rows.size(); ++i) {
			if (terminals && terminals[i] != RLGC::TerminalType::TRUNCATED)
				continue;
			TeamMeans& group = groups[groupOfRow[i]];
			group.sums[rows[i].orange] += data[index++];
			++group.counts[rows[i].orange];
		}

		index = 0;
		size_t corrected = 0;
		for (size_t i = 0; i < rows.size(); ++i) {
			if (terminals && terminals[i] != RLGC::TerminalType::TRUNCATED)
				continue;
			const TeamMeans& group = groups[groupOfRow[i]];
			if (group.counts[0] && group.counts[1]) {
				data[index] -= static_cast<float>(0.5 * (group.sums[0] / group.counts[0] + group.sums[1] / group.counts[1]));
				++corrected;
			}
			++index;
		}
		if (fraction)
			*fraction = static_cast<double>(corrected) / index;
		return result;
	}

	struct GoalMetrics {
		double valueMean = 0, valueAbsMean = 0, projectedMean = 0;
		int64_t outcomes = 0;
		double valueCorrelation = 0, advantageCorrelation = 0;
	};

	/**
	 * Measures the reported statistics in double precision over the rows' plain arrays.
	 * The correlations compare values and advantages with the sign of each nonzero return, using population deviations.
	 */
	GoalMetrics MeasureGoalCritic(const Tensor& values, const Tensor& projected, const Tensor& returns, const Tensor& advantages) {
		constexpr float MIN_OUTCOME = 1e-6f;
		constexpr double CORRELATION_EPSILON = 1e-8;
		const int64_t n = values.numel();
		const float* value = values.const_data_ptr<float>();
		const float* projection = projected.const_data_ptr<float>();
		const float* outcome = returns.const_data_ptr<float>();
		const float* advantage = advantages.const_data_ptr<float>();
		GoalMetrics metrics;
		double outcomeValueSum = 0, signSum = 0, outcomeAdvantageSum = 0;

		for (int64_t i = 0; i < n; ++i) {
			metrics.valueMean += value[i];
			metrics.valueAbsMean += std::abs(value[i]);
			metrics.projectedMean += projection[i];

			if (std::abs(outcome[i]) > MIN_OUTCOME) {
				++metrics.outcomes;
				outcomeValueSum += value[i];
				outcomeAdvantageSum += advantage[i];
				signSum += outcome[i] > 0 ? 1 : -1;
			}
		}

		metrics.valueMean /= n;
		metrics.valueAbsMean /= n;
		metrics.projectedMean /= n;

		if (!metrics.outcomes)
			return metrics;

		const double count = static_cast<double>(metrics.outcomes);
		const double valueCenter = outcomeValueSum / count, advantageCenter = outcomeAdvantageSum / count, signCenter = signSum / count;
		double valueCovariance = 0, advantageCovariance = 0, valueSquares = 0, advantageSquares = 0, signSquares = 0;

		for (int64_t i = 0; i < n; ++i) {
			if (std::abs(outcome[i]) <= MIN_OUTCOME)
				continue;

			const double sign = (outcome[i] > 0 ? 1 : -1) - signCenter;
			const double valueOffset = value[i] - valueCenter, advantageOffset = advantage[i] - advantageCenter;
			valueCovariance += valueOffset * sign;
			advantageCovariance += advantageOffset * sign;
			valueSquares += valueOffset * valueOffset;
			advantageSquares += advantageOffset * advantageOffset;
			signSquares += sign * sign;
		}

		const double signDeviation = std::sqrt(signSquares / count);
		metrics.valueCorrelation = valueCovariance / count / (std::sqrt(valueSquares / count) * signDeviation + CORRELATION_EPSILON);
		metrics.advantageCorrelation =
			advantageCovariance / count / (std::sqrt(advantageSquares / count) * signDeviation + CORRELATION_EPSILON);
		return metrics;
	}
}

RolloutLabel RocketForge::GoalCritic::Label() {
	return {"goal", [](const RLGC::Player& player, const RLGC::GameState&, std::optional<RocketSim::Team> concedingTeam) {
				return concedingTeam ? (player.team == *concedingTeam ? -1.f : 1.f) : 0.f;
			}};
}

std::vector<GoalCriticRow> RocketForge::GoalCriticRows(const Tensor& rewards, const Tensor& arenaSteps, const Tensor& orange) {
	const int64_t count = rewards.numel();
	TORCH_CHECK(arenaSteps.numel() == count && orange.numel() == count, "Goal critic rows need one reward, arena step and team per row");
	const Tensor rewardValues = rewards.to(torch::kCPU, torch::kFloat32).contiguous();
	const Tensor stepValues = arenaSteps.to(torch::kCPU, torch::kInt64).contiguous();
	const Tensor teamValues = orange.to(torch::kCPU, torch::kUInt8).contiguous();
	const float* reward = rewardValues.const_data_ptr<float>();
	const int64_t* step = stepValues.const_data_ptr<int64_t>();
	const uint8_t* team = teamValues.const_data_ptr<uint8_t>();
	std::vector<GoalCriticRow> rows(static_cast<size_t>(count));

	for (int64_t i = 0; i < count; ++i)
		rows[i] = {static_cast<uint64_t>(step[i]), reward[i], team[i] != 0};

	return rows;
}

Tensor RocketForge::PrepareGoalCritic(
	const std::vector<GoalCriticRow>& rows,
	const Tensor& terminals,
	const Tensor& values,
	const Tensor& truncValues,
	float gamma,
	float lambda,
	float beta,
	Tensor& policyAdvantages,
	Report& report
) {
	torch::NoGradGuard guard;
	const int64_t n = static_cast<int64_t>(rows.size());
	TORCH_CHECK(
		n > 0 && values.numel() == n && policyAdvantages.dim() == 1 && policyAdvantages.numel() == n && terminals.numel() == n,
		"Goal critic rollout rows must align with the main advantages"
	);
	TORCH_CHECK(terminals.device().is_cpu() && values.device().is_cpu() && policyAdvantages.device().is_cpu()
		&& (!truncValues.defined() || truncValues.device().is_cpu()), "Goal GAE requires CPU rollout tensors");
	const Tensor flags = terminals.contiguous();
	const int8_t* terminal = flags.const_data_ptr<int8_t>();
	Tensor rewards = torch::empty({n});
	float* reward = rewards.data_ptr<float>();
	int64_t truncations = 0;
	for (int64_t i = 0; i < n; ++i) {
		reward[i] = rows[i].reward;
		truncations += terminal[i] == RLGC::TerminalType::TRUNCATED;
	}
	TORCH_CHECK(truncations == (truncValues.defined() ? truncValues.numel() : 0), "Goal critic bootstrap row count mismatch");

	std::vector<uint32_t> groupOfRow;
	const size_t groupCount = NumberArenaSteps(rows, groupOfRow);
	double corrected;
	Tensor projected = Project(values, rows, groupOfRow, groupCount, nullptr, &corrected);
	Tensor bootstrap = truncations ? Project(truncValues, rows, groupOfRow, groupCount, terminal) : Tensor();
	Tensor goalAdvantages, targets, returns;
	float clipFraction;
	GAE::Compute(rewards, flags, projected, bootstrap, goalAdvantages, targets, returns, clipFraction, gamma, lambda, 0, 0);

	const GoalMetrics metrics = MeasureGoalCritic(values.contiguous(), projected, returns.contiguous(), goalAdvantages.contiguous());
	report["Goal Critic/Mean Value"] = metrics.valueMean;
	report["Debug/Goal Critic Value Abs Mean"] = metrics.valueAbsMean;
	report["Goal Critic/Zero-Sum Mean"] = metrics.projectedMean;
	report["Goal Critic/Zero-Sum Corrected Share"] = corrected;
	report["Goal Critic/Outcome Rows Share"] = static_cast<double>(metrics.outcomes) / n;

	// Correlations over a handful of outcomes are noise.
	constexpr int64_t MIN_CORRELATION_OUTCOMES = 100;

	if (metrics.outcomes > MIN_CORRELATION_OUTCOMES) {
		report["Goal Critic/Value-Outcome Correlation"] = metrics.valueCorrelation;
		report["Goal Critic/Advantage-Outcome Correlation"] = metrics.advantageCorrelation;
	}

	const float mainStd = n > 1 ? policyAdvantages.std().item<float>() : 0.f;
	const float goalStd = n > 1 ? goalAdvantages.std().item<float>() : 0.f;
	if (beta > 0 && mainStd > 1e-8f && goalStd > 1e-8f) {
		const float scale = beta * mainStd / goalStd;
		Tensor injection = scale * (goalAdvantages - goalAdvantages.mean());
		policyAdvantages = policyAdvantages + injection;
		report["Goal Critic/Blend Beta"] = beta;
		report["Goal Critic/Blend Scale"] = scale;

		const float* injected = injection.const_data_ptr<float>();
		double injectedAbsSum = 0;
		for (int64_t i = 0; i < n; ++i)
			injectedAbsSum += std::abs(injected[i]);
		report["Goal Critic/Injected Advantage"] = injectedAbsSum / n;
	}
	return targets;
}

GoalCritic::GoalCritic(std::unique_ptr<Model> head, RocketForge::TrainableNetworks& training, const RocketForge::LearnerConfig& config) :
		_head(std::move(head)),
		_group(
			*_head,
			RocketForge::ResolveGroupOptimizer(config, RocketForge::TrainableGroup::Kind::CRITIC),
			config.training.optimizer,
			config.training.critic.gradClipNorm,
			config.training.critic.customOptimizer
		),
		_config(config) {
	training.IncludeAuxiliary(*_head, _group);
}

Tensor GoalCritic::Values(const Tensor& features) const {
	return _head->Forward(features).flatten().to(torch::kFloat32);
}

Tensor GoalCritic::Loss(const ExperienceTensors& batch, int64_t start, int64_t stop, const Tensor& features, const Tensor& rowCount) const {
	const Tensor errors = (Values(features) - batch.goalTargets.slice(0, start, stop)).square();
	return ValidMean(errors, batch.valid.slice(0, start, stop), rowCount);
}

Tensor GoalCritic::Prepare(
	const std::vector<GoalCriticRow>& rows,
	const Tensor& terminals,
	const Tensor& values,
	const Tensor& truncValues,
	Tensor& policyAdvantages,
	Report& report
) const {
	const auto& goal = *_config.PPO().useGoalCritic;

	return PrepareGoalCritic(
		rows,
		terminals,
		values,
		truncValues,
		goal.Gamma(_config.tickSkip),
		_config.advantages.lambda,
		goal.beta,
		policyAdvantages,
		report
	);
}
