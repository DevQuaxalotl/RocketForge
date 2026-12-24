#pragma once

#include "AdvancedObs.h"
#include "CarSlots.h"

namespace RLGC {
	/**
	 * AdvancedObs with zero-filled slots for missing teammates and opponents,
	 * so the observation size depends only on maxPlayers and one network can play every team size up to it.
	 *
	 * Each team's cars and empty slots are shuffled once per episode, and a demolished car shows only its respawn timer
	 * (see CarSlots.h), so at maxPlayers = 1 the output equals AdvancedObs's while both cars are on the field.
	 */
	class AdvancedObsPadded : public AdvancedObs {
	public:
		/** Largest team size this builder accepts; usually the Agent's maxTeamSize. */
		int maxPlayers;

		/** A builder for teams of up to maxPlayers cars. */
		explicit AdvancedObsPadded(int maxPlayers);

		/** The player's observation: its own car and the ball, then each other car's slot, padded to maxPlayers per team. */
		FList BuildObs(const Player& player, const GameState& state) override;

		/** Reuses caller storage for the stock builders; subclasses keep virtual BuildObs dispatch. */
		void BuildObsInto(const Player& player, const GameState& state, FList& out) override;

		/** Starts an episode: each player's car slots get a new order. A subclass that overrides it should call it. */
		void Reset(const GameState& initialState) override;

	protected:
		/**
		 * Called after a car's features are written to obs[begin, begin + size):
		 * the observed player's own car first, then each other car.
		 * Hides a demolished car; a subclass that writes its own car features handles demolished cars itself.
		 */
		virtual void FinishCar(FList& obs, size_t begin, size_t size, const Player& car);

		/**
		 * Called after one side's slotCount records of recordSize floats, its cars then its empty slots, are written from obs[begin].
		 * Moves them to the player's slot order for this episode.
		 */
		virtual void ArrangeSide(FList& obs, size_t begin, const Player& player, bool teammates, int slotCount, size_t recordSize);

	private:
		CarSlotOrders _slotOrders;

		void FillPaddedObs(const Player& player, const GameState& state, FList& obs);
	};

	/**
	 * AdvancedObsPadded as first released (see BehaviorVersion.h):
	 * cars keep their state.players order, and a demolished car keeps its last state.
	 */
	class AdvancedObsPaddedV1 : public AdvancedObsPadded {
	public:
		using AdvancedObsPadded::AdvancedObsPadded;

	protected:
		void FinishCar(FList& obs, size_t begin, size_t size, const Player& car) override {}

		void ArrangeSide(FList& obs, size_t begin, const Player& player, bool teammates, int slotCount, size_t recordSize) override {}
	};
}
