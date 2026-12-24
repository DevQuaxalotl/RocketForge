#include "RecentOpponentPfsp.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <optional>

using namespace RocketForge;
using namespace std;

namespace {
	constexpr double WEIGHT_FLOOR = 0.02;
	const double EMA_ALPHA = 1.0 - std::exp2(-1.0 / 10.0);

	// JsonArchive accepts numeric conversions, including negative integers converted to unsigned counters.
	bool IsCount(const nlohmann::json& entry, const char* key, uint64_t maximum) {
		const auto it = entry.find(key);
		return it != entry.end() && it->is_number_integer() && it->get<uint64_t>() <= maximum;
	}

	struct SavedMatchup {
		PfspMatchup matchup;
		PfspEstimate estimate;

		void Serialize(JsonArchive& ar) {
			if (ar.IsLoading()) {
				const auto& node = *ar.RawLoad();
				if (!ar.Contains("source_version_id") || !ar.Contains("goal_share") ||
					!IsCount(node, "timesteps", INT64_MAX) || !IsCount(node, "learner_players", INT_MAX) ||
					!IsCount(node, "opponent_players", INT_MAX) || !IsCount(node, "observations", INT64_MAX) ||
					!IsCount(node, "goals", INT64_MAX))
					return;
			}
			ar.Field("source_version_id", matchup.version.sourceVersionId);
			ar.Field("timesteps", matchup.version.timesteps);
			ar.Field("learner_players", matchup.teams.learner);
			ar.Field("opponent_players", matchup.teams.opponent);
			ar.Field("goal_share", estimate.goalShare);
			ar.Field("observations", estimate.observations);
			ar.Field("goals", estimate.goals);
		}
	};

	string ModeLabel(const PfspTeamSizes& teams) {
		return to_string(teams.learner) + "v" + to_string(teams.opponent);
	}

	string MetricSuffix(const PolicyVersionKey& version) {
		return version.sourceVersionId + "_" + to_string(version.timesteps);
	}
}

PfspEstimate RecentOpponentPfsp::Estimate(const PfspMatchup& matchup) const {
	const auto it = _estimates.find(matchup);
	return it == _estimates.end() ? PfspEstimate{} : it->second;
}

void RecentOpponentPfsp::Observe(const PfspMatchup& matchup, const PfspTally& tally) {
	const uint64_t goals = tally.learnerGoals + tally.opponentGoals;
	if (!goals)
		return;

	PfspEstimate& estimate = _estimates[matchup];
	++estimate.observations;
	estimate.goals += goals;
	const double alpha = std::max(EMA_ALPHA, 1.0 / estimate.observations);
	estimate.goalShare += alpha * (static_cast<double>(tally.learnerGoals) / goals - estimate.goalShare);
}

PfspDistribution RecentOpponentPfsp::PrepareDistribution(const vector<PolicyVersionKey>& versions, const map<PfspTeamSizes, int>& formats) {
	PfspDistribution result;
	for (const PolicyVersionKey& version : versions)
		result.emplace(version, 0.0);
	std::erase_if(_estimates, [&](const auto& entry) { return !result.contains(entry.first.version); });
	if (result.empty())
		return result;

	double formatTotal = 0;
	vector<double> weights;
	weights.reserve(result.size());
	for (const auto& [sizes, count] : formats) {
		weights.clear();
		double weightTotal = 0;
		for (const auto& [version, share] : result) {
			const double deficit = 1.0 - Estimate({ version, sizes }).SamplingGoalShare();
			const double weight = std::max(deficit * deficit, WEIGHT_FLOOR);
			weights.push_back(weight);
			weightTotal += weight;
		}

		const double scale = count / weightTotal;
		size_t index = 0;
		for (auto& [version, share] : result)
			share += scale * weights[index++];
		formatTotal += count;
	}

	for (auto& [version, share] : result)
		share = formatTotal > 0 ? share / formatTotal : 1.0 / result.size();

	return result;
}

void RecentOpponentPfsp::FinishIteration(const map<PfspMatchup, PfspTally>& tallies, const PfspDistribution& drawShares, Report& report) {
	struct ModeGoals {
		uint64_t learnerGoals = 0;
		uint64_t goals = 0;
		optional<double> worstShare;
	};

	set<PolicyVersionKey> faced;
	map<string, ModeGoals> modes;
	uint64_t goals = 0;

	for (const auto& [matchup, tally] : tallies) {
		Observe(matchup, tally);
		if (tally.learnerSamples)
			faced.insert(matchup.version);

		goals += tally.learnerGoals + tally.opponentGoals;
		const string version = MetricSuffix(matchup.version);
		report.Add("Debug/PFSP Version Samples " + version, tally.learnerSamples);
		report.Add("Debug/PFSP Version Goals " + version, tally.learnerGoals + tally.opponentGoals);

		ModeGoals& mode = modes[ModeLabel(matchup.teams)];
		mode.learnerGoals += tally.learnerGoals;
		mode.goals += tally.learnerGoals + tally.opponentGoals;
	}

	// The estimates cover every selectable version that has had a goal scored, including those no arena played this iteration.
	for (const auto& [matchup, estimate] : _estimates) {
		const auto mode = modes.find(ModeLabel(matchup.teams));
		if (mode != modes.end())
			mode->second.worstShare = std::min(mode->second.worstShare.value_or(estimate.goalShare), estimate.goalShare);
	}

	// The pool's goal share this iteration, and the smoothed share against the version that beats the learner most.
	for (const auto& [label, mode] : modes) {
		if (mode.goals > 0)
			report["Opponents/PFSP Goal Share " + label] = mode.learnerGoals / static_cast<double>(mode.goals);
		if (mode.worstShare)
			report["Opponents/PFSP Worst Goal Share " + label] = *mode.worstShare;
	}

	double largestShare = 0;
	for (const auto& [version, share] : drawShares)
		largestShare = std::max(largestShare, share);

	if (!drawShares.empty())
		report["Opponents/PFSP Largest Target Share"] = largestShare;

	report["Opponents/PFSP Versions Faced"] = faced.size();
	report["Debug/PFSP Eligible Goals"] = goals;
}

void RecentOpponentPfsp::SerializeCheckpoint(JsonArchive& ar, const string& buildName, bool kickoffOnly) {
	string build = buildName;
	bool savedKickoffOnly = kickoffOnly;
	vector<SavedMatchup> entries;
	if (ar.IsSaving()) {
		entries.reserve(_estimates.size());
		for (const auto& [matchup, estimate] : _estimates)
			entries.push_back({ matchup, estimate });
	}

	ar.Field("build", build);
	ar.Field("kickoff_only", savedKickoffOnly);
	if (ar.IsLoading()) {
		_estimates.clear();
		if (!ar.Contains("build") || !ar.Contains("kickoff_only") || !ar.GetErrors().empty() || build != buildName ||
			savedKickoffOnly != kickoffOnly)
			return;
	}

	ar.Field("entries", entries);
	if (ar.IsLoading() && ar.GetErrors().empty()) {
		for (const SavedMatchup& entry : entries) {
			const auto& [learners, opponents] = entry.matchup.teams;
			const double share = entry.estimate.goalShare;
			if (learners > 0 && opponents > 0 && entry.estimate.observations > 0 &&
				entry.estimate.goals >= entry.estimate.observations && share >= 0 && share <= 1)
				_estimates[entry.matchup] = entry.estimate;
		}
	}
}
