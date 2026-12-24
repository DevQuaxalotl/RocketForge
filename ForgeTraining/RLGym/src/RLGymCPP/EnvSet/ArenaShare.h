#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace RLGC {
	/**
	 * Rounds an exact arena count for a share of a group's arenas to whole arenas.
	 * A share above 0 gets at least one arena, and a share below the whole group leaves at least one arena of the other kind,
	 * so a group of one arena only takes the share when it covers the whole group.
	 */
	inline int RoundArenaCount(int arenas, double exactCount) {
		if (exactCount <= 0)
			return 0;

		if (exactCount >= arenas)
			return arenas;

		if (arenas == 1)
			return 0;

		return (int)std::clamp<long long>(std::llround(exactCount), 1, arenas - 1);
	}

	/**
	 * Rounds several groups' exact arena counts together by largest remainder,
	 * so the total is the rounded sum and each group is within one arena of its exact count.
	 * Ties go to the lower group index.
	 */
	inline std::vector<int> ApportionArenas(const std::vector<double>& exactCounts) {
		std::vector<int> counts(exactCounts.size());
		std::vector<size_t> order(exactCounts.size());
		double total = 0;
		int assigned = 0;

		for (size_t group = 0; group < exactCounts.size(); group++) {
			counts[group] = (int)std::floor(exactCounts[group]);
			assigned += counts[group];
			total += exactCounts[group];
		}

		std::iota(order.begin(), order.end(), size_t{ 0 });
		std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
			return exactCounts[a] - counts[a] > exactCounts[b] - counts[b];
		});

		const int remaining = (int)std::llround(total) - assigned;
		for (int i = 0; i < remaining && i < (int)order.size(); i++)
			counts[order[i]]++;

		return counts;
	}
}
