#include "ForgeSettings.h"

// Serialization lives in ForgeSettingsJson.cpp and validation in ForgeSettingsValidation.cpp.

namespace RocketForgeTraining {

	bool IsChainStart(const ForgeSettings& settings, size_t stageIndex)
	{
		return stageIndex == 0 || settings.stages[stageIndex].startsNewChain;
	}
}
