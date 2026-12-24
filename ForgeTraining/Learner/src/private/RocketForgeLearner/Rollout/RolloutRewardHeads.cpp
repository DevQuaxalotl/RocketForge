#include "RolloutRewardHeads.h"
#include <RLGymCPP/EnvSet/EnvSet.h>

using namespace RocketForge;

RolloutRewardHeads RocketForge::ReadRolloutRewardHeads(const RLGC::EnvSet& env, const torch::Tensor& rowArenas) {
	RolloutRewardHeads result;
	if (!env.rewardHeadLayout)
		return result;

	const RLGC::RewardHeadLayout& layout = *env.rewardHeadLayout;
	const int64_t numHeads = layout.GetNumHeads();
	torch::Tensor arenaIndices = rowArenas.to(torch::kInt64);

	// Adaptive reward weights can change after collection and before advantage computation.
	RLGC::DimList2<float> weightTable = layout.BuildWeightTable(env.rewards);
	const RLGC::DimList2<uint8_t>& presenceTable = layout.GetPresence();
	const int64_t numArenas = (int64_t)weightTable.size[0];

	result.weights = torch::from_blob(weightTable.data.data(), {numArenas, numHeads}, torch::kFloat32).index_select(0, arenaIndices);
	result.presence = torch::from_blob(const_cast<uint8_t*>(presenceTable.data.data()), {numArenas, numHeads}, torch::kUInt8)
						  .to(torch::kFloat32)
						  .index_select(0, arenaIndices);

	return result;
}
