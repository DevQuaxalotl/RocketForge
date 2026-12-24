#pragma once

#include "ObsBuilder.h"

namespace RLGC {
	// NOTE: This is not based on AdvancedObs in Python RLGym; its layout is RocketForge's own.
	class AdvancedObs : public ObsBuilder {
	public:

		constexpr static float
			POS_COEF = 1 / 5000.f,
			VEL_COEF = 1 / 2300.f,
			ANG_VEL_COEF = 1 / 3.f;

		/** Floats AppendPlayerFeatures writes per car, and the position of its demolished flag among them. */
		constexpr static int PLAYER_FEATURES = 29, PLAYER_DEMO_INDEX = 27;

		virtual void AddPlayerToObs(FList& obs, const Player& player, bool inv, const PhysState& ball);

		virtual FList BuildObs(const Player& player, const GameState& state) override;

		/** Reuses caller storage for the stock builder; subclasses keep virtual BuildObs dispatch. */
		void BuildObsInto(const Player& player, const GameState& state, FList& out) override;

	protected:
		/** Shares the stock car layout with builders that already computed team-relative physics. */
		static void AppendPlayerFeatures(FList& obs, const Player& player, const PhysState& phys, const PhysState& ball);

		/** Appends the ball, the player's previous action and the boost pads: everything before the per-player blocks. */
		void AddSharedObs(FList& obs, const Player& player, const GameState& state, bool inv, const PhysState& ball);

		/** Appends controls and the 34 canonical Soccar boost-pad timers; refuses modes and states with another pad count. */
		void AddActionAndPads(FList& obs, const Player& player, const GameState& state, bool inv);

	private:
		void FillObs(const Player& player, const GameState& state, FList& out, bool directGroups);
	};
}