#pragma once
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeInference/Core/FrameworkTorch.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <span>

namespace RocketForge {
	struct ReachTouch {
		bool self, opponent, hasOpponent;
	};

	struct ReachGateState {
		float lastAccuracy = -1, accuracyEMA = 0, agreementEMA = 0;

		void Serialize(JsonArchive& ar) {
			ar.Field("last_accuracy", lastAccuracy);
			ar.Field("accuracy_ema", accuracyEMA);
			ar.Field("agreement_ema", agreementEMA);
		}
	};

	/** Scores are CPU floats in player-segment order. A terminal is the final action of its segment. */
	torch::Tensor ReachMultipliers(
		const torch::Tensor& ownScores,
		const torch::Tensor& opponentScores,
		std::span<const ReachTouch> touches,
		std::span<const int8_t> terminals,
		int tickSkip,
		ReachGateState& state,
		Report& report
	);

	/** Whether any arena selects a reward for reachability gating. */
	bool HasReachGatedRewards(const RLGC::EnvSet& env);

	/**
	 * Each player's positive weighted reward from gated components on the current step: the share the scalar gate may remove.
	 * Lives as long as the collector that registered it with the EnvSet.
	 */
	class ReachRewardMass final : public RLGC::RewardObserver {
	public:
		explicit ReachRewardMass(int numPlayers) : _positive(numPlayers) {}

		/** Sets the players' gated mass to zero. */
		void ClearPlayers(int firstPlayer, int playerCount) override;

		/** Adds each player's positive weighted value when the reward is selected for gating, and nothing otherwise. */
		void ObserveReward(int firstPlayer, const RLGC::WeightedReward& reward, const RLGC::FList& output) override;

		float Positive(int player) const { return _positive[player]; }

	private:
		std::vector<float> _positive;
	};

	torch::Tensor GateHeadRewards(
		const torch::Tensor& rewards,
		const torch::Tensor& weights,
		const torch::Tensor& selected,
		const torch::Tensor& multipliers
	);
}
