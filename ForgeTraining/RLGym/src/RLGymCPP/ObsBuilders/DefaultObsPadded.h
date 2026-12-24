#pragma once
#include "CarSlots.h"
#include "DefaultObs.h"

namespace RLGC {
	/**
	 * Version of DefaultObs that supports a varying number of players (i.e. 1v1, 2v2, 3v3, etc.).
	 * Maximum player count can be however high you want.
	 * Opponent and teammate slots are shuffled once per episode to prevent slot bias,
	 * and a demolished car shows only its respawn timer (see CarSlots.h).
	 */
	class DefaultObsPadded : public DefaultObs {
	public:

		int maxPlayers;

		/** A builder for teams of up to maxPlayers cars, with DefaultObs's scales. */
		DefaultObsPadded(
			int maxPlayers,
			Vec posCoef = Vec(1 / CommonValues::SIDE_WALL_X, 1 / CommonValues::BACK_WALL_Y, 1 / CommonValues::CEILING_Z),
			float velCoef = 1 / CommonValues::CAR_MAX_SPEED,
			float angVelCoef = 1 / CommonValues::CAR_MAX_ANG_VEL
		) : DefaultObs(posCoef, velCoef, angVelCoef), maxPlayers(maxPlayers) {

		}

		/** The player's observation, with every other car's slot padded to maxPlayers per team. */
		virtual FList BuildObs(const Player& player, const GameState& state);

		/** Starts an episode: each player's car slots get a new order. A subclass that overrides it should call it. */
		void Reset(const GameState& initialState) override;

	protected:
		/**
		 * Called after each car's features are written: the observed player's own car first, then each other car.
		 * Hides a demolished car; a subclass that writes its own car features handles demolished cars itself.
		 */
		virtual void FinishCar(FList& record, const Player& car);

		/** Moves each side's records, cars then empty slots, to the player's slot order for this episode. */
		virtual void ArrangeCars(std::vector<FList>& teammates, std::vector<FList>& opponents, const Player& player);

	private:
		CarSlotOrders _slotOrders;
	};

	/**
	 * DefaultObsPadded as first released (see BehaviorVersion.h):
	 * both sides' slots are shuffled every step, and a demolished car keeps its last state.
	 */
	class DefaultObsPaddedV1 : public DefaultObsPadded {
	public:
		using DefaultObsPadded::DefaultObsPadded;

	protected:
		void FinishCar(FList& record, const Player& car) override {}

		void ArrangeCars(std::vector<FList>& teammates, std::vector<FList>& opponents, const Player& player) override;
	};
}
