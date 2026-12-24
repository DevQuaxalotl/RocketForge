#pragma once

#include "../BasicTypes/Lists.h"
#include "../Framework.h"
#include "../Gamestates/Player.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <random>
#include <unordered_map>
#include <vector>

// How the padded observation builders lay out the other cars and encode demolished ones.
namespace RLGC {
	/** A demolished car respawns after 3 seconds, so its scaled timer runs from 1 down to 0. */
	inline constexpr float DEMO_RESPAWN_TIMER_COEF = 1 / 3.f;

	/**
	 * Zeroes obs[begin, begin + size) for a demolished player, keeping only its respawn timer at begin + demoIndex.
	 * A demolished car's position and motion are those it had when it was hit, which the network shouldn't act on.
	 * Does nothing for a car on the field.
	 */
	inline void ZeroDemoedCar(FList& obs, size_t begin, size_t size, size_t demoIndex, const Player& player) {
		if (!player.isDemoed)
			return;

		std::fill(obs.begin() + begin, obs.begin() + begin + size, 0.f);
		obs[begin + demoIndex] = player.demoRespawnTimer * DEMO_RESPAWN_TIMER_COEF;
	}

	/**
	 * Each observed player's order for the other cars' slots, drawn once per episode.
	 * A dense network reads each slot with its own weights, so with a fixed order it learns meanings tied to slot
	 * positions, such as which slot is empty in 2v2. Attention reads the cars as a set and is unaffected.
	 * The order holds for a whole episode, so the policy plays consistently and the critic's errors from slot order
	 * mostly cancel between consecutive steps instead of adding noise to every advantage.
	 * A builder that holds one serves a single arena, since the orders belong to that arena's episode.
	 */
	class CarSlotOrders {
	public:
		/** Forgets every order, so each player draws a new one when it is next observed. Call it when an episode starts. */
		void Reset() { _orders.clear(); }

		/**
		 * The player's slot positions: one per teammate slot, then one per opponent slot,
		 * each part a permutation of its own slots.
		 * The first call after Reset draws them from RocketSim's random engine, which an environment scopes to each arena.
		 */
		const std::vector<int>& For(const Player& player, int teammateSlots, int opponentSlots) {
			std::vector<int>& order = _orders[player.carId];
			if (order.size() == size_t(teammateSlots + opponentSlots))
				return order;

			order.resize(teammateSlots + opponentSlots);
			std::iota(order.begin(), order.begin() + teammateSlots, 0);
			std::iota(order.begin() + teammateSlots, order.end(), 0);

			std::default_random_engine& rng = ::Math::GetRandEngine();
			std::shuffle(order.begin(), order.begin() + teammateSlots, rng);
			std::shuffle(order.begin() + teammateSlots, order.end(), rng);
			return order;
		}

	private:
		std::unordered_map<uint32_t, std::vector<int>> _orders;
	};

	/**
	 * Moves the count car records of blockSize floats starting at begin so that record i lands in slot positions[i].
	 * When presenceBegin is given, the count presence bits starting there move with their records.
	 */
	inline void PlaceCarSlots(
		FList& obs,
		size_t begin,
		const int* positions,
		int count,
		size_t blockSize,
		std::optional<size_t> presenceBegin = {}
	) {
		thread_local FList scratch;
		scratch.assign(obs.begin() + begin, obs.begin() + begin + count * blockSize);

		for (int i = 0; i < count; ++i) {
			const auto record = scratch.begin() + i * blockSize;
			std::copy(record, record + blockSize, obs.begin() + begin + positions[i] * blockSize);
		}

		if (!presenceBegin)
			return;

		scratch.assign(obs.begin() + *presenceBegin, obs.begin() + *presenceBegin + count);
		for (int i = 0; i < count; ++i)
			obs[*presenceBegin + positions[i]] = scratch[i];
	}
}
