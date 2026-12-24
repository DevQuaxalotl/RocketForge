#pragma once

#include <cstdint>

namespace RocketForge {
	/** How the fused Wiener step treats one parameter. */
	enum class WienerStepKind : int32_t {
		/** A vector without coordinate gains, updated with its Adam direction. */
		VECTOR,

		/** A vector whose Adam direction is scaled by its coordinate gains. */
		VECTOR_WITH_GAIN,

		/** A matrix without a filter, updated with its Adam direction. */
		MATRIX,

		/** A matrix whose direction is filtered before the blend applies it. */
		MATRIX_TO_FILTER,
	};
}
