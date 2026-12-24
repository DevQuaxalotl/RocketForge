#pragma once

#include <RLGymCPP/Gamestates/GameState.h>

#include <functional>
#include <optional>
#include <string>

namespace RocketForge {
	/** A float read from each player on every step; the grid stores it under name. */
	struct RolloutLabel {
		std::string name;

		/** concedingTeam is set only on the step a goal is recorded. */
		std::function<float(const RLGC::Player&, const RLGC::GameState&, std::optional<RocketSim::Team> concedingTeam)> read;
	};
}
