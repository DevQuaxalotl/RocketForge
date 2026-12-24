#include "TrainingParameterOverride.h"

std::vector<RocketForgeTraining::StageParameterOverride> RocketForgeTraining::LayerParameterOverrides(
	std::vector<StageParameterOverride> base,
	const std::vector<StageParameterOverride>& later
) {
	for (const StageParameterOverride& override : later) {
		std::erase_if(base, [&override](const StageParameterOverride& existing) {
			return existing.kind == override.kind && existing.group == override.group && existing.name == override.name;
		});
		base.push_back(override);
	}

	return base;
}
