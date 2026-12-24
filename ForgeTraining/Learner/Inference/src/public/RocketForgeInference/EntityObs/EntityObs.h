#pragma once

#include <RocketForgeInference/Core/Framework.h>
#include <RLGymCPP/ObsBuilders/AdvancedObs.h>
#include <RLGymCPP/ObsBuilders/CarSlots.h>

namespace RocketForge {
	/** Fixed-width entity observation from the controlled car's perspective. See EntityObsLayout.h. */
	class EntityObs final : public RLGC::AdvancedObs {
	public:
		explicit EntityObs(int maxTeamSize);

		/** Starts an episode: each player's car slots get a new order (see CarSlots.h). */
		void Reset(const RLGC::GameState& initialState) override;

		RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override;

		/** Replaces the contents of out. Throws std::invalid_argument when a team has more cars than maxTeamSize. */
		void BuildObsInto(const RLGC::Player& player, const RLGC::GameState& state, RLGC::FList& out) override;

	private:
		int _maxTeamSize;
		int _width;
		RLGC::CarSlotOrders _slotOrders;
	};
}
