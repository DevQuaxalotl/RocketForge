#pragma once

#include <RocketForgeLearner/Versions/PolicyVersionManager.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <compare>
#include <tuple>

namespace RocketForge {
	struct PfspTeamSizes {
		int learner = 0;
		int opponent = 0;
		auto operator<=>(const PfspTeamSizes&) const = default;
	};

	struct PfspMatchup {
		PolicyVersionKey version;
		PfspTeamSizes teams;

		bool operator<(const PfspMatchup& other) const {
			return std::tie(version, teams) < std::tie(other.version, other.teams);
		}
	};
	using PfspDistribution = std::map<PolicyVersionKey, double>;

	struct PfspTally {
		uint64_t learnerGoals = 0;
		uint64_t opponentGoals = 0;
		uint64_t learnerSamples = 0;
	};

	struct PfspEstimate {
		double goalShare = 0.5;
		uint64_t observations = 0;
		uint64_t goals = 0;

		/** Two prior goals for each side limit a single goal's influence on early draws. */
		double SamplingGoalShare() const {
			return (goalShare * goals + 2.0) / (static_cast<double>(goals) + 4.0);
		}
	};

	/** One observation per scored rollout and matchup, regardless of how many arenas played it. */
	class RecentOpponentPfsp {
	public:
		PfspEstimate Estimate(const PfspMatchup& matchup) const;
		void Observe(const PfspMatchup& matchup, const PfspTally& tally);

		/**
		 * Drops evidence for retired versions and mixes the per-format draw probabilities
		 * in the same proportions for every version in the current pool.
		 */
		PfspDistribution PrepareDistribution(const std::vector<PolicyVersionKey>& versions, const std::map<PfspTeamSizes, int>& formats);

		void FinishIteration(const std::map<PfspMatchup, PfspTally>& tallies, const PfspDistribution& drawShares, Report& report);

		/**
		 * Saves or restores the goal-share estimates.
		 * They carry over across every stage of the same build, and restart when the build or the kickoff-only scope changes,
		 * since the estimates then describe other versions or other games.
		 */
		void SerializeCheckpoint(JsonArchive& ar, const std::string& buildName, bool kickoffOnly);

	private:
		std::map<PfspMatchup, PfspEstimate> _estimates;
	};
}
