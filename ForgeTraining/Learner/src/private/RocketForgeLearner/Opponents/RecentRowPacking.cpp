#include "RecentRowPacking.h"

#include <RLGymCPP/Framework.h>

#include <algorithm>
#include <array>
#include <bit>
#include <limits>

namespace {
	// Capacities are rounded up to a multiple of this.
	constexpr int64_t CAPACITY_QUANTUM = 16;

	// The fewest spare rows a slot gets.
	constexpr int64_t MIN_HEADROOM = 8;

	// Large slots get a sixth of their rows as spare rows instead.
	constexpr int64_t HEADROOM_DIVISOR = 6;
}

int64_t RocketForge::PackedRowCapacity(int64_t busiestSlotRows, int64_t maxRows, int64_t previousCapacity) {
	// Add spare rows, round up to a multiple of the quantum, and cap at maxRows.
	const int64_t withHeadroom = busiestSlotRows + std::max(MIN_HEADROOM, busiestSlotRows / HEADROOM_DIVISOR);
	const int64_t rounded = (withHeadroom + CAPACITY_QUANTUM - 1) / CAPACITY_QUANTUM * CAPACITY_QUANTUM;
	const int64_t target = std::min(maxRows, rounded);

	// Changing the capacity recaptures the CUDA graph, which is slow, so keep the old one unless it is too small or mostly empty.
	const bool fits = busiestSlotRows <= previousCapacity;
	const bool mostlyEmpty = busiestSlotRows * 2 <= previousCapacity && target <= previousCapacity - 2 * CAPACITY_QUANTUM;

	return fits && !mostlyEmpty ? previousCapacity : target;
}

int64_t RocketForge::PackRecentRows(
	const RecentRowOwners& owners,
	int64_t maxRows,
	int64_t previousCapacity,
	std::span<int64_t> packedRows,
	std::span<int64_t> positions
) {
	// Count the rows each slot controls, with one counter per bit of the slot mask.
	std::array<int64_t, std::numeric_limits<uint32_t>::digits> slotRows = {};
	for (const int64_t slot : owners.slots)
		if (slot >= 0)
			++slotRows[slot];

	// Every slice has the same length, so the busiest slot decides it.
	const int64_t busiestSlotRows = *std::max_element(slotRows.begin(), slotRows.end());
	RG_ASSERT(busiestSlotRows > 0 && busiestSlotRows <= maxRows);
	const int64_t capacity = PackedRowCapacity(busiestSlotRows, maxRows, previousCapacity);

	// Example: rows {2, 3, 6, 7} owned by slots {5, -1, 1, 1}, with a capacity of 3, give
	// packedRows {6, 7, 6,  2, 2, 2} (slot 1, then slot 5) and positions {3, -1, 0, 1}.
	std::array<int64_t, std::numeric_limits<uint32_t>::digits> packed = {};

	for (size_t i = 0; i < owners.rows.size(); ++i) {
		const int64_t slot = owners.slots[i];

		if (slot < 0) {
			positions[i] = -1;
			continue;
		}

		// The slot's slice number is how many used slots are below it.
		const int64_t slice = std::popcount(owners.usedSlots & ((uint32_t{1} << slot) - 1));
		const int64_t sliceStart = slice * capacity;

		// Pad the whole slice with the slot's first row; later rows overwrite the padding.
		if (packed[slot] == 0)
			std::fill_n(packedRows.begin() + sliceStart, capacity, owners.rows[i]);

		positions[i] = sliceStart + packed[slot]++;
		packedRows[positions[i]] = owners.rows[i];
	}

	return capacity;
}
