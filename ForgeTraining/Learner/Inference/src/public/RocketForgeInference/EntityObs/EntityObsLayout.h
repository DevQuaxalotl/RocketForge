#pragma once

#include <limits>
#include <stdexcept>

namespace RocketForge::EntityObsLayout {
	/**
	 * Rows contain self, ball, contiguous other-car records, then one presence bit per car slot.
	 * Each record ends with features measured from the controlled car, and the self record keeps the boost pads after them.
	 */
	inline constexpr int SELF = 75, BALL = 17, CAR = 43;
	inline constexpr int CARS_BEGIN = SELF + BALL;

	/** The row width for a team capacity. Throws std::invalid_argument when maxTeamSize < 1 or the width overflows an int. */
	inline int Width(int maxTeamSize) {
		const long long width = CARS_BEGIN + (2LL * maxTeamSize - 1) * (CAR + 1);
		if (maxTeamSize < 1 || width > std::numeric_limits<int>::max())
			throw std::invalid_argument("EntityObs requires a positive representable team capacity");
		return static_cast<int>(width);
	}

	/**
	 * The number of other-car slots in a row of this width, which is odd: one fewer teammate than opponent slots.
	 * Throws std::invalid_argument when the width doesn't match the layout.
	 */
	inline int CarSlots(int width) {
		if (width <= CARS_BEGIN || (width - CARS_BEGIN) % (CAR + 1) != 0)
			throw std::invalid_argument("Entity attention input width does not match the packed observation layout");
		const int carSlots = (width - CARS_BEGIN) / (CAR + 1);
		if (carSlots % 2 == 0)
			throw std::invalid_argument("Entity attention requires one fewer teammate slot than opponent slots");
		return carSlots;
	}
}
