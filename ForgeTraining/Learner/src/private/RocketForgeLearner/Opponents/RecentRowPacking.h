#pragma once

#include <cstdint>
#include <span>

namespace RocketForge {
	/** One group step's opponent-arena rows and the recent version that controls each. */
	struct RecentRowOwners {
		/** Group-local row indices. */
		std::span<const int64_t> rows;

		/** For each of rows, the ensemble slot that controls it, or -1 for a learner row. */
		std::span<const int64_t> slots;

		/** One bit per slot that controls any row. */
		uint32_t usedSlots = 0;
	};

	/**
	 * Returns how many rows each slot's slice should hold when the busiest slot controls busiestSlotRows of them, at most maxRows.
	 * It keeps previousCapacity while the rows fit and don't leave it mostly empty, since a captured graph bakes the capacity in.
	 * Pass 0 as previousCapacity when no earlier capacity is worth keeping.
	 */
	int64_t PackedRowCapacity(int64_t busiestSlotRows, int64_t maxRows, int64_t previousCapacity);

	/**
	 * Packs each used slot's rows into its own slice of packedRows, in ascending slot order, and returns the slices' capacity.
	 * The unused end of a slice repeats the slot's first row, so every entry is a valid row.
	 * positions receives each row's index in packedRows, or -1 for a learner row.
	 * At least one slot must be used, no slot may control more than maxRows rows,
	 * and packedRows must hold maxRows entries per used slot.
	 */
	int64_t PackRecentRows(
		const RecentRowOwners& owners,
		int64_t maxRows,
		int64_t previousCapacity,
		std::span<int64_t> packedRows,
		std::span<int64_t> positions
	);
}
