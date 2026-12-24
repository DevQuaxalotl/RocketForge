#include "ReachGate.h"
#include "ReachGoals.h"

using namespace RocketForge;
using torch::Tensor;

namespace {
	float Sigmoid(float x) {
		return 1.f / (1.f + std::exp(-x));
	}

	float SmoothStep(float x, float low, float high) {
		const float t = std::clamp((x - low) / (high - low), 0.f, 1.f);
		return t * t * (3.f - 2.f * t);
	}
}

Tensor RocketForge::ReachMultipliers(
	const Tensor& ownScores,
	const Tensor& opponentScores,
	std::span<const ReachTouch> touches,
	std::span<const int8_t> terminals,
	int tickSkip,
	ReachGateState& state,
	Report& report
) {
	const int64_t n = ownScores.size(0);

	TORCH_CHECK(
		tickSkip > 0 && n > 0 && ownScores.sizes() == torch::IntArrayRef({n, 2}) && opponentScores.sizes() == torch::IntArrayRef({n, 1}) &&
			touches.size() == n && terminals.size() == n && terminals.back(),
		"Expected complete, row-aligned reachability segments"
	);

	TORCH_CHECK(ownScores.is_cpu() && opponentScores.is_cpu(), "Reachability gate scores must be on the CPU");
	const auto own = ownScores.accessor<float, 2>();
	const auto opp = opponentScores.accessor<float, 2>();

	const int smooth = ReachWindow(4, tickSkip);
	const int window = ReachWindow(8, tickSkip);
	const int horizon = ReachWindow(45, tickSkip);

	std::vector<float> controlSmooth(n), scoreSmooth(n);
	Tensor result = torch::ones({n}, torch::kFloat);
	int64_t labelled = 0, correct = 0, start = 0, nextEvent = 0;
	double selfSum = 0, oppSum = 0, netSum = 0;

	for (int64_t i = 0; i < n; ++i) {
		const int64_t low = std::max(start, i - smooth + 1);
		float relative = 0, score = 0;

		for (int64_t j = low; j <= i; ++j) {
			relative += own[j][0] - opp[j][0];
			score += own[j][1];
		}

		controlSmooth[i] = relative / (i - low + 1);
		scoreSmooth[i] = score / (i - low + 1);
		selfSum += own[i][0];
		oppSum += opp[i][0];
		netSum += own[i][1];

		// Consecutive decisions can share the same next touch. A terminal ends the search for its segment.
		if (touches[i].hasOpponent && i - start >= window && !terminals[i]) {
			nextEvent = std::max(nextEvent, i + 1);
			while (!touches[nextEvent].self && !touches[nextEvent].opponent && !terminals[nextEvent])
				++nextEvent;

			const auto& touch = touches[nextEvent];

			if (nextEvent - i <= horizon && touch.self != touch.opponent) {
				const float deltaControl = controlSmooth[i] - controlSmooth[i - window];
				++labelled;
				correct += (deltaControl > 0) == touch.self;
			}
		}

		if (terminals[i])
			start = i + 1;
	}

	constexpr float decay = 0.99f;
	if (state.lastAccuracy >= 0)
		state.accuracyEMA = decay * state.accuracyEMA + (1.f - decay) * state.lastAccuracy;

	if (labelled) {
		const float agreement = static_cast<float>(correct) / labelled;
		state.agreementEMA = decay * state.agreementEMA + (1.f - decay) * agreement;
		report["Reach/Touch Pred Agreement"] = agreement;
	}

	const float beta = std::min(SmoothStep(state.accuracyEMA, 0.30f, 0.55f), SmoothStep(state.agreementEMA, 0.55f, 0.65f));

	// A closed gate still updates its evidence, but every multiplier is already one.
	if (beta > 0) {
		float* factors = result.data_ptr<float>();
		start = 0;

		for (int64_t i = 0; i < n; ++i) {
			if (touches[i].hasOpponent) {
				const bool hasHistory = i - start >= window;
				const float deltaControl = hasHistory ? controlSmooth[i] - controlSmooth[i - window] : 0.f;
				const float deltaScore = hasHistory ? scoreSmooth[i] - scoreSmooth[i - window] : 0.f;
				const float control = Sigmoid((own[i][0] - opp[i][0]) / 10.f);
				const float scoring = Sigmoid(own[i][1] / 10.f);
				const float level = std::sqrt(control * scoring);
				const float progress = 2.f * Sigmoid(0.5f * (deltaControl + deltaScore));
				factors[i] = 0.2f + 0.8f * std::clamp(level * progress, 0.f, 1.f);
			}

			if (terminals[i])
				start = i + 1;
		}

		result = 1.f - beta * (1.f - result);
	}

	report["Reach/Beta"] = beta;
	report["Reach/Acc EMA"] = state.accuracyEMA;
	report["Reach/Agree EMA"] = state.agreementEMA;

	report["Reach/Touch Labels"] = labelled;
	report["Reach/Scored Rows"] = n;
	report["Reach/Rho Car Us Mean"] = selfSum / n;
	report["Reach/Rho Car Opp Mean"] = oppSum / n;
	report["Reach/Rho Score Mean"] = netSum / n;
	report["Reach/Gate Mult Mean"] = beta > 0 ? result.mean().item<float>() : 1.f;

	return result;
}

bool RocketForge::HasReachGatedRewards(const RLGC::EnvSet& env) {
	for (const auto& arenaRewards : env.rewards)
		for (const auto& reward : arenaRewards)
			if (reward.reachGated)
				return true;
	return false;
}

void RocketForge::ReachRewardMass::ClearPlayers(int firstPlayer, int playerCount) {
	std::fill_n(_positive.begin() + firstPlayer, playerCount, 0.f);
}

void RocketForge::ReachRewardMass::ObserveReward(int firstPlayer, const RLGC::WeightedReward& reward, const RLGC::FList& output) {
	if (!reward.reachGated)
		return;

	for (size_t i = 0; i < output.size(); ++i)
		_positive[firstPlayer + i] += std::max(0.f, output[i] * reward.weight);
}

Tensor RocketForge::GateHeadRewards(const Tensor& rewards, const Tensor& weights, const Tensor& selected, const Tensor& multipliers) {
	// Decomposed GAE consumes unweighted heads. Eligibility is determined in weighted units.
	return torch::where(selected.to(torch::kBool) & ((rewards * weights) > 0), rewards * multipliers.unsqueeze(1), rewards);
}
