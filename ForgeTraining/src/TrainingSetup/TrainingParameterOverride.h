#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>

#include <string>
#include <vector>

namespace RocketForgeTraining {

	/** Kind of setting a StageParameterOverride replaces. */
	enum class StageParameterOverrideKind {
		RewardWeight,
		Hyperparameter,
	};

	/** One named override applied after the selected training stage builds its defaults. */
	struct StageParameterOverride {
		StageParameterOverrideKind kind = StageParameterOverrideKind::Hyperparameter;
		std::string group;
		std::string name;
		std::string value;

		bool operator==(const StageParameterOverride&) const = default;

		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** base followed by later, where an entry of later replaces any entry of base with the same kind, group and name. */
	std::vector<StageParameterOverride> LayerParameterOverrides(
		std::vector<StageParameterOverride> base,
		const std::vector<StageParameterOverride>& later
	);
}
