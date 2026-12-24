#include "OpponentCohort.h"

using namespace RocketForge;
using namespace std;

void OpponentSampleTracker::AddSamples(uint64_t category, uint64_t total) {
	_categorySamples += category;
	_totalSamples += total;
	if (_totalSamples <= _sampleWindow)
		return;

	const double scale = _sampleWindow / _totalSamples;
	_categorySamples *= scale;
	_totalSamples *= scale;
}

void OpponentRotationClock::Observe(uint64_t totalTimesteps) {
	const uint64_t currentBucket = totalTimesteps / _intervalTimesteps;

	if (!_initialized) {
		_lastObservedBucket = currentBucket;
		_initialized = true;
		return;
	}

	if (currentBucket <= _lastObservedBucket)
		return;

	_pendingRotations += currentBucket - _lastObservedBucket;
	_lastObservedBucket = currentBucket;
}

void RecentOpponentStack::Update(
	vector<PolicyVersionKey> availableVersions,
	const map<PolicyVersionKey, int>& activeArenaCounts,
	uint64_t totalTimesteps,
	const map<PolicyVersionKey, double>* drawShares
) {
	_rotationClock.Observe(totalTimesteps);

	sort(availableVersions.begin(), availableVersions.end(), [](const PolicyVersionKey& a, const PolicyVersionKey& b) {
		if (a.timesteps != b.timesteps)
			return a.timesteps < b.timesteps;
		return a.sourceVersionId < b.sourceVersionId;
	});
	availableVersions.erase(unique(availableVersions.begin(), availableVersions.end()), availableVersions.end());

	const set<PolicyVersionKey> availableSet(availableVersions.begin(), availableVersions.end());
	Prune(availableSet, activeArenaCounts);

	const int slotCount = std::min(_selectableCapacity, static_cast<int>(availableVersions.size()));

	while ((int)_selectable.size() < slotCount) {
		optional<PolicyVersionKey> candidate = SelectForSlot(availableVersions, drawShares);
		if (!candidate.has_value())
			break;
		_selectable.push_back(candidate.value());
	}

	if (!_rotationClock.IsPending() || _draining.has_value() || _selectable.empty() ||
		(int)_selectable.size() < (drawShares ? slotCount : _selectableCapacity))
		return;

	optional<PolicyVersionKey> candidate = SelectForSlot(availableVersions, drawShares);

	if (!candidate.has_value()) {
		_rotationClock.ClearPending();
		return;
	}

	const size_t replacementIdx = RandomIndex(_selectable.size());
	Replace(replacementIdx, candidate.value(), activeArenaCounts);
}

optional<PolicyVersionKey> RecentOpponentStack::SelectForEpisode() {
	if (_selectable.empty())
		return nullopt;

	return _selectable[RandomIndex(_selectable.size())];
}

vector<PolicyVersionKey> RecentOpponentStack::GetProtectedVersions() const {
	vector<PolicyVersionKey> result = _selectable;
	if (_draining.has_value())
		result.push_back(_draining.value());

	return result;
}

optional<PolicyVersionKey> RecentOpponentStack::SelectForSlot(
	const vector<PolicyVersionKey>& availableVersions,
	const map<PolicyVersionKey, double>* drawShares
) const {
	if (drawShares && !availableVersions.empty()) {
		vector<double> weights;
		double totalWeight = 0.0;

		for (const PolicyVersionKey& version : availableVersions) {
			weights.push_back(_draining == version ? 0.0 : drawShares->at(version));
			totalWeight += weights.back();
		}

		// discrete_distribution requires a positive total, which fails when only the draining version is available.
		if (totalWeight <= 0.0)
			return nullopt;

		discrete_distribution<size_t> sample(weights.begin(), weights.end());
		return availableVersions[sample(_randomEngine)];
	}

	vector<PolicyVersionKey> unused;
	for (const PolicyVersionKey& version : availableVersions)
		if (!IsUsed(version))
			unused.push_back(version);

	return unused.empty() ? nullopt : optional<PolicyVersionKey>(unused[RandomIndex(unused.size())]);
}

StaticOpponentCohort::StaticOpponentCohort(
	vector<StaticOpponentCandidate> candidates,
	int selectableCapacity,
	uint64_t rotationIntervalTimesteps,
	uint64_t randomSeed
) :
		OpponentCohort(selectableCapacity, rotationIntervalTimesteps, randomSeed),
		_candidates(NormalizeCandidates(std::move(candidates))) {
	for (const StaticOpponentCandidate& candidate : _candidates) {
		_candidateVersions.insert(candidate.versionIndex);
		_maxTeamSizeByVersion[candidate.versionIndex] = candidate.maxTeamSize;
		_maxAvailableTeamSize = std::max(_maxAvailableTeamSize, candidate.maxTeamSize);
	}
}

void StaticOpponentCohort::Update(const map<int, int>& activeArenaCounts, uint64_t totalTimesteps) {
	_rotationClock.Observe(totalTimesteps);
	Prune(_candidateVersions, activeArenaCounts);

	// Only the first fill can lack a version for the largest team size: the candidates never change, and rotations keep one.
	if (!HasCompatibleVersion(_maxAvailableTeamSize)) {
		const optional<int> compatibilityAnchor = SelectRandomUnused(true);
		if (compatibilityAnchor && (int)_selectable.size() < _selectableCapacity)
			_selectable.push_back(*compatibilityAnchor);
	}

	while ((int)_selectable.size() < _selectableCapacity) {
		const optional<int> candidate = SelectRandomUnused(false);
		if (!candidate.has_value())
			break;
		_selectable.push_back(candidate.value());
	}

	if (!_rotationClock.IsPending() || _draining.has_value() || (int)_selectable.size() < _selectableCapacity)
		return;

	const optional<pair<int, int>> replacement = SelectRandomReplacement();

	if (!replacement.has_value()) {
		_rotationClock.ClearPending();
		return;
	}

	const int incoming = replacement->first;
	const int replacementIdx = replacement->second;
	Replace(replacementIdx, incoming, activeArenaCounts);
}

bool StaticOpponentCohort::HasCompatibleVersion(int teamSize) const {
	return any_of(_selectable.begin(), _selectable.end(), [&](int versionIndex) { return MaxTeamSize(versionIndex) >= teamSize; });
}

optional<int> StaticOpponentCohort::SelectForEpisode(int teamSize) {
	vector<int> compatible;

	for (int versionIndex : _selectable) {
		if (MaxTeamSize(versionIndex) >= teamSize)
			compatible.push_back(versionIndex);
	}

	return compatible.empty() ? nullopt : optional<int>(compatible[RandomIndex(compatible.size())]);
}

vector<StaticOpponentCandidate> StaticOpponentCohort::NormalizeCandidates(vector<StaticOpponentCandidate> values) {
	sort(values.begin(), values.end(), [](const StaticOpponentCandidate& a, const StaticOpponentCandidate& b) {
		return a.versionIndex < b.versionIndex;
	});

	vector<StaticOpponentCandidate> normalized;

	for (const StaticOpponentCandidate& value : values) {
		if (value.versionIndex < 0)
			continue;

		if (!normalized.empty() && normalized.back().versionIndex == value.versionIndex) {
			normalized.back().maxTeamSize = std::max(normalized.back().maxTeamSize, value.maxTeamSize);
			continue;
		}

		normalized.push_back({value.versionIndex, std::max(value.maxTeamSize, 1)});
	}

	return normalized;
}

int StaticOpponentCohort::MaxTeamSize(int versionIndex) const {
	const auto itr = _maxTeamSizeByVersion.find(versionIndex);
	return itr != _maxTeamSizeByVersion.end() ? itr->second : 0;
}

optional<int> StaticOpponentCohort::SelectRandomUnused(bool requireMaximumCompatibility) const {
	vector<int> unused;

	for (const StaticOpponentCandidate& candidate : _candidates) {
		if (IsUsed(candidate.versionIndex) || (requireMaximumCompatibility && candidate.maxTeamSize < _maxAvailableTeamSize))
			continue;
		unused.push_back(candidate.versionIndex);
	}

	return unused.empty() ? nullopt : optional<int>(unused[RandomIndex(unused.size())]);
}

optional<pair<int, int>> StaticOpponentCohort::SelectRandomReplacement() const {
	vector<pair<int, int>> replacements;

	for (const StaticOpponentCandidate& incoming : _candidates) {
		if (IsUsed(incoming.versionIndex))
			continue;

		for (int replacementIdx = 0; replacementIdx < (int)_selectable.size(); replacementIdx++) {
			bool preservesMaximumCompatibility = incoming.maxTeamSize >= _maxAvailableTeamSize;
			for (int idx = 0; idx < (int)_selectable.size() && !preservesMaximumCompatibility; idx++)
				preservesMaximumCompatibility = idx != replacementIdx && MaxTeamSize(_selectable[idx]) >= _maxAvailableTeamSize;

			if (preservesMaximumCompatibility)
				replacements.emplace_back(incoming.versionIndex, replacementIdx);
		}
	}

	return replacements.empty() ? nullopt : optional<pair<int, int>>(replacements[RandomIndex(replacements.size())]);
}
