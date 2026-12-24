#pragma once
#include <RocketForgeInference/Core/Framework.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <array>
#include <random>
#include <span>

namespace RocketForge {
	inline constexpr uint8_t INVALID_REACH_SEGMENT = 2;
	using ReachGoal = std::array<float, 6>;

	struct AchievedGoals {
		ReachGoal carBall, ball, carState;
		static AchievedGoals FromPlayer(const RLGC::Player& player, const RLGC::GameState& state, bool carStateHead);
	};

	/** Writes one target row per action. The last achieved state follows the final action. */
	void WriteReachTargets(
		std::span<const AchievedGoals> achieved,
		int tickSkip,
		bool carStateHead,
		std::mt19937_64& random,
		std::span<float> goals,
		std::span<uint8_t> moved
	);

	inline int ReachWindow(int eightTickDecisions, int tickSkip) {
		return std::max(1, (8 * eightTickDecisions + tickSkip / 2) / tickSkip);
	}
}
