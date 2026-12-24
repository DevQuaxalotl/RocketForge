#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>

namespace RocketForge {
	enum class RecentOpponentSampling { Uniform, Observe, Hard };

	inline const EnumNames<RecentOpponentSampling> RECENT_OPPONENT_SAMPLING_NAMES = { {
		{ RecentOpponentSampling::Uniform, "Uniform" },
		{ RecentOpponentSampling::Observe, "Observe" },
		{ RecentOpponentSampling::Hard, "Hard" }
	} };
}
