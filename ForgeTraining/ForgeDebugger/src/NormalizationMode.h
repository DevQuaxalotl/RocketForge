#pragma once
#include <cstdint>

namespace ForgeDebug {

	enum class NormalizationMode : uint8_t {
		/** The weighted value itself, not compared with anything. */
		RAW_WEIGHTED,

		/** Each reward against the most it can pay in either direction, by its declared range. */
		PER_REWARD_NORMALIZED,

		/** Each reward against the most any reward of its category can pay. */
		CATEGORY_NORMALIZED,

		/** Each reward against the most any reward of either category can pay. */
		PROPORTIONAL_EVENT_CONTINUOUS
	};

	constexpr int NORMALIZATION_MODE_COUNT = 4;

}
