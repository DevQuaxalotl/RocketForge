#include "RewardDebugCollector.h"
#include <cmath>
#include <algorithm>

namespace ForgeDebug {

	namespace {
		// The largest size the reward can reach in either direction. A penalty's peak is its lowest value.
		float PeakWeightedMagnitude(const RewardDebugData& reward) {
			const float largest = std::max(std::abs(reward.declaredRange.minValue), std::abs(reward.declaredRange.maxValue));
			return largest * std::abs(reward.weight);
		}

		// Keeps 0 at 0 and the sign as it is, so a penalty always shows as negative.
		void NormalizeBy(RewardDebugData& reward, float peak) {
			const float smallestPeak = 1e-9f;
			const auto normalize = [&](float weighted) { return peak < smallestPeak ? 0.f : std::clamp(weighted / peak, -1.f, 1.f); };

			reward.normalizedValue = normalize(reward.weightedValue);
			reward.lastEventNormalizedValue = normalize(reward.lastEventWeightedValue);
		}
	}

	void RewardDebugCollector::Initialize(const std::vector<RLGC::WeightedReward>& inRewards) {
		desiredByName.clear();
		episodeIndex = 0;
		BindRewards(inRewards);
	}

	void RewardDebugCollector::Rebind(const std::vector<RLGC::WeightedReward>& inRewards) {
		BindRewards(inRewards);
	}

	void RewardDebugCollector::BindRewards(const std::vector<RLGC::WeightedReward>& inRewards) {
		rewards = inRewards;
		eventTrackers.clear();
		eventTrackerMap.clear();
		episodeAbsWeightedSums.assign(rewards.size(), 0.f);
		episodeAbsHeadContributionSums.clear();
		frameNumber = 0;
		playerIndex = 0;
		gameTimeSeconds = 0.0;
		criticEstimate.reset();
		latestSnapshot = {};

		for (int i = 0; i < (int)rewards.size(); i++) {
			const RLGC::WeightedReward& wr = rewards[i];
			const RLGC::RewardCategory cat = wr.reward->GetCategory();

			if (cat == RLGC::RewardCategory::EVENT) {
				EventDecayTracker tracker;
				tracker.decayDuration = config.eventDecayDuration;
				eventTrackerMap.push_back((int)eventTrackers.size());
				eventTrackers.push_back(tracker);
			} else {
				eventTrackerMap.push_back(-1);
			}
		}

		roster.clear();
		roster.reserve(rewards.size());
		for (int i = 0; i < (int)rewards.size(); ++i) {
			RewardRosterEntry entry;
			entry.name = rewards[i].reward->GetName();
			entry.category = rewards[i].reward->GetCategory();
			entry.index = i;
			roster.push_back(std::move(entry));
		}

		desiredDebugEnabled.assign(rewards.size(), 0);
		for (int i = 0; i < (int)rewards.size(); i++) {
			const auto chosen = desiredByName.find(roster[i].name);
			const bool desired = chosen != desiredByName.end() ? chosen->second : rewards[i].reward->IsDebugEnabled();
			desiredDebugEnabled[i] = desired ? 1 : 0;
		}

		RecomputeEffective();
	}

	void RewardDebugCollector::SyncWeights(const std::vector<RLGC::WeightedReward>& src) {
		const int count = std::min((int)rewards.size(), (int)src.size());
		for (int i = 0; i < count; i++)
			rewards[i].weight = src[i].weight;
	}

	void RewardDebugCollector::RecordStep(const std::vector<float>& earnedRewards,
		const std::vector<float>& trainingRewards,
		float deltaTime,
		const RLGC::Player& player,
		const RLGC::GameState& state) {

		// Step 1: Update ALL event trackers.
		// In Training mode, use training rewards so that events triggered by teammates/opponents
		// (whose value ZeroSum spreads to the sampled player) also fire the decay tracker.
		// For event rewards, ZeroSum of all-zero inputs is also zero, so no false positives.
		// In Earned mode, use earned rewards so only events the sampled player triggered fire.
		const std::vector<float>& eventSourceValues = (config.rewardDisplayMode == RewardDisplayMode::TRAINING)
			? trainingRewards : earnedRewards;

		for (int i = 0; i < (int)rewards.size(); i++) {
			const int trackerIdx = eventTrackerMap[i];
			if (trackerIdx < 0)
				continue;

			const float eventVal = (i < (int)eventSourceValues.size()) ? eventSourceValues[i] : 0.f;
			eventTrackers[trackerIdx].Update(deltaTime);
			if (std::abs(eventVal) > 1e-6f)
				eventTrackers[trackerIdx].RecordEvent(eventVal);
		}

		gameTimeSeconds += deltaTime;

		// Step 2: Select which reward values to display and detect events from, based on current mode
		const std::vector<float>& displayValues = eventSourceValues;

		// Step 3: Build snapshot from only debug-enabled rewards
		RewardDebugSnapshot snapshot;
		snapshot.frameNumber = frameNumber++;
		snapshot.roster = roster;
		snapshot.rewards.reserve(rewards.size());
		snapshot.normMode = config.normMode;
		snapshot.rewardDisplayMode = config.rewardDisplayMode;
		snapshot.forceDebugAll = config.forceDebugAll;
		snapshot.playerIndex = playerIndex;
		snapshot.playerCarId = player.carId;
		snapshot.playerTeam = (int)player.team;
		snapshot.totalContinuousWeighted = 0.f;
		snapshot.totalEventWeighted = 0.f;
		snapshot.totalWeighted = 0.f;
		snapshot.gameTimeSeconds = gameTimeSeconds;
		snapshot.episodeIndex = episodeIndex;
		snapshot.critic = criticEstimate;

		if (snapshot.critic) {
			for (CriticHeadDebugData& head : snapshot.critic->heads) {
				float& sum = episodeAbsHeadContributionSums[head.name];
				sum += std::abs(head.contribution);
				head.episodeAbsContributionSum = sum;
			}
		}

		for (int i = 0; i < (int)rewards.size(); i++) {
			const RLGC::WeightedReward& wr = rewards[i];
			const float rawVal = (i < (int)displayValues.size()) ? displayValues[i] : 0.f;
			const float weightedVal = rawVal * wr.weight;

			if (i >= (int)episodeAbsWeightedSums.size())
				episodeAbsWeightedSums.resize(rewards.size(), 0.f);
			episodeAbsWeightedSums[i] += std::abs(weightedVal);

			if (!wr.reward->IsDebugEnabled())
				continue;

			RewardDebugData data;
			data.name = roster[i].name;
			data.category = roster[i].category;
			data.rawValue = rawVal;
			data.weight = wr.weight;
			data.weightedValue = weightedVal;
			data.episodeAbsWeightedSum = episodeAbsWeightedSums[i];
			data.declaredRange = wr.reward->GetValueRange();
			data.eventFiredThisFrame = false;
			data.eventDecayValue = 0.f;
			data.lastEventWeightedValue = 0.f;
			data.lastEventNormalizedValue = 0.f;
			data.normalizedValue = 0.f;
			data.debugLines = wr.reward->GetDebugLines(player, state);

			if (data.category == RLGC::RewardCategory::EVENT) {
				const int trackerIdx = eventTrackerMap[i];
				data.eventDecayValue = eventTrackers[trackerIdx].GetDecayValue();
				data.eventFiredThisFrame = std::abs(rawVal) > 1e-6f;
				data.lastEventWeightedValue = eventTrackers[trackerIdx].GetLastValue() * wr.weight;
				snapshot.totalEventWeighted += data.weightedValue;
			} else {
				snapshot.totalContinuousWeighted += data.weightedValue;
			}

			snapshot.totalWeighted += data.weightedValue;
			snapshot.rewards.push_back(std::move(data));
		}

		ApplyNormalization(snapshot);
		latestSnapshot = std::move(snapshot);
	}

	const RewardDebugSnapshot& RewardDebugCollector::GetSnapshot() const {
		return latestSnapshot;
	}

	void RewardDebugCollector::SetCriticEstimate(std::optional<CriticDebugData> estimate) {
		criticEstimate = std::move(estimate);
	}

	void RewardDebugCollector::BeginEpisode() {
		episodeIndex++;
	}

	void RewardDebugCollector::SetNormalizationMode(NormalizationMode mode) {
		config.normMode = mode;
	}

	void RewardDebugCollector::SetRewardDisplayMode(RewardDisplayMode mode) {
		if (config.rewardDisplayMode != mode) {
			config.rewardDisplayMode = mode;
			ResetEpisodeTotals();
		}
	}

	void RewardDebugCollector::SetForceDebugAll(bool enabled) {
		config.forceDebugAll = enabled;
		RecomputeEffective();
	}

	void RewardDebugCollector::RecomputeEffective() {
		for (int i = 0; i < (int)rewards.size(); i++) {
			const bool effective = config.forceDebugAll
				|| (i < (int)desiredDebugEnabled.size() && desiredDebugEnabled[i]);
			rewards[i].reward->SetDebugEnabled(effective);
			roster[i].desiredEnabled = desiredDebugEnabled[i] != 0;
		}
	}

	void RewardDebugCollector::SetRewardDebugEnabled(int index, bool enabled) {
		if (index < 0 || index >= (int)desiredDebugEnabled.size())
			return;
		desiredDebugEnabled[index] = enabled ? 1 : 0;
		desiredByName[roster[index].name] = enabled;
		RecomputeEffective();
	}

	void RewardDebugCollector::SetRewardDebugEnabled(const std::string& name, bool enabled) {
		desiredByName[name] = enabled;
		for (int i = 0; i < (int)roster.size(); i++)
			if (roster[i].name == name)
				desiredDebugEnabled[i] = enabled ? 1 : 0;

		RecomputeEffective();
	}

	void RewardDebugCollector::SetDebugSelection(const std::vector<std::string>& enabledNames) {
		for (auto& [name, desired] : desiredByName)
			desired = false;
		for (const RewardRosterEntry& entry : roster)
			desiredByName[entry.name] = false;
		for (const std::string& name : enabledNames)
			desiredByName[name] = true;

		for (int i = 0; i < (int)roster.size(); i++)
			desiredDebugEnabled[i] = desiredByName[roster[i].name] ? 1 : 0;

		RecomputeEffective();
	}

	std::vector<RewardRosterEntry> RewardDebugCollector::BuildRoster() const {
		return roster;
	}

	void RewardDebugCollector::SetPlayerIndex(int idx) {
		idx = std::max(0, idx);
		if (playerIndex != idx) {
			playerIndex = idx;
			ResetEpisodeTotals();
		}
	}

	void RewardDebugCollector::ResetEpisodeTotals() {
		std::fill(episodeAbsWeightedSums.begin(), episodeAbsWeightedSums.end(), 0.f);
		episodeAbsHeadContributionSums.clear();
	}

	void RewardDebugCollector::Reset() {
		frameNumber = 0;
		playerIndex = 0;
		gameTimeSeconds = 0.0;
		episodeIndex++;
		criticEstimate.reset();
		latestSnapshot = {};
		ResetEpisodeTotals();
		for (auto& tracker : eventTrackers)
			tracker.Reset();
	}

	void RewardDebugCollector::ApplyNormalization(RewardDebugSnapshot& snapshot) const {
		switch (config.normMode) {
		case NormalizationMode::RAW_WEIGHTED:
			NormalizeRawWeighted(snapshot);
			break;
		case NormalizationMode::PER_REWARD_NORMALIZED:
			NormalizePerReward(snapshot);
			break;
		case NormalizationMode::CATEGORY_NORMALIZED:
			NormalizeByCategory(snapshot);
			break;
		case NormalizationMode::PROPORTIONAL_EVENT_CONTINUOUS:
			NormalizeProportional(snapshot);
			break;
		}
	}

	void RewardDebugCollector::NormalizeRawWeighted(RewardDebugSnapshot& snapshot) const {
		for (RewardDebugData& reward : snapshot.rewards) {
			reward.normalizedValue = reward.weightedValue;
			reward.lastEventNormalizedValue = reward.lastEventWeightedValue;
		}
	}

	void RewardDebugCollector::NormalizePerReward(RewardDebugSnapshot& snapshot) const {
		for (RewardDebugData& reward : snapshot.rewards)
			NormalizeBy(reward, PeakWeightedMagnitude(reward));
	}

	void RewardDebugCollector::NormalizeByCategory(RewardDebugSnapshot& snapshot) const {
		float continuousPeak = 0.f;
		float eventPeak = 0.f;

		for (const RewardDebugData& reward : snapshot.rewards) {
			float& peak = reward.category == RLGC::RewardCategory::EVENT ? eventPeak : continuousPeak;
			peak = std::max(peak, PeakWeightedMagnitude(reward));
		}

		for (RewardDebugData& reward : snapshot.rewards)
			NormalizeBy(reward, reward.category == RLGC::RewardCategory::EVENT ? eventPeak : continuousPeak);
	}

	void RewardDebugCollector::NormalizeProportional(RewardDebugSnapshot& snapshot) const {
		// The reference is the single strongest reward, not the sum of them.
		float peak = 0.f;
		for (const RewardDebugData& reward : snapshot.rewards)
			peak = std::max(peak, PeakWeightedMagnitude(reward));

		for (RewardDebugData& reward : snapshot.rewards)
			NormalizeBy(reward, peak);
	}

}
