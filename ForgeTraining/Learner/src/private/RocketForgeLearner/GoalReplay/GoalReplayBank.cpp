#include "GoalReplayBank.h"

#include <algorithm>

using namespace RocketForge;

RocketForge::GoalReplayBank::GoalReplayBank(const GoalReplayConfig& config) : _config(config) {
	for (int edge = 0; edge <= config.bucketCount; edge++)
		_bucketEdgeTicks.push_back(GoalReplayConfig::Ticks(config.firstLeadSeconds + edge * config.bucketSeconds));
}

int RocketForge::GoalReplayBank::BucketOf(uint64_t leadTicks) const {
	const uint64_t first = _bucketEdgeTicks.front(), last = _bucketEdgeTicks.back();
	if (leadTicks < first || leadTicks > last)
		return -1;

	// The last bucket includes its end, so a lead of exactly the last edge still lands in it.
	const auto upper = std::upper_bound(_bucketEdgeTicks.begin(), _bucketEdgeTicks.end(), leadTicks);
	const int bucket = static_cast<int>(upper - _bucketEdgeTicks.begin()) - 1;

	return std::min(bucket, _config.bucketCount - 1);
}

GoalReplayBank::AdmitResult RocketForge::GoalReplayBank::Admit(uint64_t layout, int bucket, Entry entry, uint64_t timesteps) {
	Buckets& buckets = _layouts[layout];
	if (buckets.empty())
		buckets.resize(_config.bucketCount);

	for (const std::vector<Entry>& states : buckets)
		for (const Entry& banked : states)
			if (banked.snapshot.fingerprint == entry.snapshot.fingerprint)
				return AdmitResult::Duplicate;

	std::vector<Entry>& states = buckets[bucket];
	if ((int)states.size() >= _config.statesPerBucket)
		return AdmitResult::BucketFull;

	entry.id = _nextId++;
	entry.bankedAt = timesteps;
	entry.uses = 0;
	states.push_back(std::move(entry));

	return AdmitResult::Banked;
}

const GoalReplayBank::Entry* RocketForge::GoalReplayBank::Choose(uint64_t layout) const {
	const auto found = _layouts.find(layout);
	if (found == _layouts.end())
		return nullptr;

	const Buckets& buckets = found->second;
	int filledBuckets = 0;
	for (const std::vector<Entry>& states : buckets)
		filledBuckets += !states.empty();

	if (filledBuckets == 0)
		return nullptr;

	int pick = RocketSim::Math::RandInt(0, filledBuckets);

	for (const std::vector<Entry>& states : buckets) {
		if (states.empty())
			continue;

		if (pick-- == 0)
			return &states[RocketSim::Math::RandInt(0, (int)states.size())];
	}

	return nullptr;
}

void RocketForge::GoalReplayBank::CountUse(uint64_t layout, uint64_t id) {
	const auto found = _layouts.find(layout);
	if (found == _layouts.end())
		return;

	// A state can expire before the replay that chose it is counted.
	for (std::vector<Entry>& states : found->second) {
		const auto entry = std::find_if(states.begin(), states.end(), [id](const Entry& banked) { return banked.id == id; });
		if (entry == states.end())
			continue;

		if (++entry->uses >= _config.maxUses)
			states.erase(entry);
		return;
	}
}

int RocketForge::GoalReplayBank::Expire(uint64_t timesteps) {
	int expired = 0;

	for (auto& [layout, buckets] : _layouts) {
		for (std::vector<Entry>& states : buckets) {
			expired += static_cast<int>(std::erase_if(states, [&](const Entry& banked) {
				return timesteps - banked.bankedAt > static_cast<uint64_t>(_config.maxAgeTimesteps);
			}));
		}
	}

	return expired;
}

int RocketForge::GoalReplayBank::StatesInBucket(int bucket) const {
	int states = 0;
	for (const auto& [layout, buckets] : _layouts)
		states += static_cast<int>(buckets[bucket].size());

	return states;
}
