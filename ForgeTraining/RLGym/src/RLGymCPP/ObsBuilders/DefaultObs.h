#pragma once
#include "ObsBuilder.h"

// https://github.com/AechPro/rocket-league-gym-sim/blob/main/rlgym_sim/utils/obs_builders/default_obs.py
namespace RLGC {
	class DefaultObs : public ObsBuilder {
	public:

		Vec posCoef;
		float velCoef, angVelCoef;
		DefaultObs(
			Vec posCoef = Vec(1 / CommonValues::SIDE_WALL_X, 1 / CommonValues::BACK_WALL_Y, 1 / CommonValues::CEILING_Z),
			float velCoef = 1 / CommonValues::CAR_MAX_SPEED,
			float angVelCoef = 1 / CommonValues::CAR_MAX_ANG_VEL
		) : posCoef(posCoef), velCoef(velCoef), angVelCoef(angVelCoef) {

		}

		/** Floats AddPlayerToObs writes per car, and the position of its demolished flag among them. */
		constexpr static int PLAYER_FEATURES = 19, PLAYER_DEMO_INDEX = 18;

		virtual void AddPlayerToObs(FList& obs, const Player& player, bool inv);

		virtual FList BuildObs(const Player& player, const GameState& state);

		/** Reuses caller storage for the stock builder; subclasses keep virtual BuildObs dispatch. */
		void BuildObsInto(const Player& player, const GameState& state, FList& out) override;

	protected:
		/** Appends the 34 Soccar boost-pad flags; refuses modes and states with another pad count. */
		static void AddBoostPads(FList& obs, const GameState& state, bool inv);

	private:
		void FillObs(const Player& player, const GameState& state, FList& out, bool directGroups);
	};
}