#include "Reward.h"

#include "../TypeName.h"

#include <cstring>

using namespace RLGC;

std::vector<float> RLGC::Reward::GetAllRewards(const GameState& state, bool isFinal) {

	std::vector<float> rewards = std::vector<float>(state.players.size());
	for (int i = 0; i < state.players.size(); i++) {
		rewards[i] = GetReward(state.players[i], state, isFinal);
	}

	return rewards;
}

void RLGC::Reward::GetAllRewardsInto(const GameState& state, bool isFinal, std::vector<float>& out) {
	out = GetAllRewards(state, isFinal);
}

std::string RLGC::GetRewardTypeName(const std::type_info& type) {
	// Not StableTypeName: reward names feed setup hashes and critic heads, so a template's name keeps this older trimming.
	std::string rewardName = ReadableTypeName(type);

	// Trim the string to after cetain keys
	{
		constexpr const char* TRIM_KEYS[] = {
			"::", // Namespace separator
			" " // Any spaces
		};
		for (const char* key : TRIM_KEYS) {
			size_t idx = rewardName.rfind(key);
			if (idx == std::string::npos)
				continue;

			rewardName.erase(rewardName.begin(), rewardName.begin() + idx + strlen(key));
		}
	}

	return rewardName;
}

std::string RLGC::Reward::GetName() {
	if (_cachedName.empty())
		_cachedName = GetRewardTypeName(typeid(*this));

	return _cachedName;
}
