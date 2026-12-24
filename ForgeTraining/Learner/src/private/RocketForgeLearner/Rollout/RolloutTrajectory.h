#pragma once
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeLearner/AddOns/Reachability/ReachGoals.h>
#include <RocketForgeLearner/AddOns/Reachability/ReachGate.h>

#include <algorithm>
#include <optional>

namespace RocketForge {
	/** End offset in segmentGoals, including the final state for a segment with a target seed. */
	struct ClosedReachSegment {
		size_t end = 0;
		std::optional<uint64_t> seed;
	};

	/** Trajectory rows in contiguous player columns. */
	struct RolloutTrajectory {
		RLGC::FList states, rewards, logProbs;

		/** Obs after each truncated step, in step order, for the critic's bootstrap value. */
		RLGC::FList nextStates;

		/** One value per reward head per step; empty without the decomposed critic. */
		RLGC::FList headRewards;

		/** Each step's arena; filled only when the decomposed critic or the entropy controller needs it. */
		std::vector<int32_t> arenaIndices;

		std::vector<uint8_t> actionMasks;
		std::vector<int8_t> terminals;

		/** 1 on a row truncated only because the iteration's T steps ran out; its episode goes on in the next iteration. */
		std::vector<uint8_t> cuts;

		std::vector<int8_t> playerCounts;
		std::vector<int64_t> actions;

		/** Absolute decision and player indices for rollout diagnostic callbacks. */
		std::vector<int64_t> rowSteps;
		std::vector<int32_t> rowPlayers;

		/**
		 * One per row: its arena-step key, goal label and team; filled only with the goal critic.
		 * A grid fills it only in Snapshot, from its label storage.
		 */
		std::vector<RocketForge::GoalCriticRow> goalRows;
		std::vector<RocketForge::AchievedGoals> segmentGoals;

		/** Seeds are assigned at segment boundaries. Each worker writes one player's targets at the rollout cut. */
		std::vector<ClosedReachSegment> closedSegments;

		std::vector<float> reachGoals, positiveMarked;
		std::vector<uint8_t> reachMoved;

		/** A row in this trajectory. A compact snapshot uses -1 when the opponent row was discarded. */
		std::vector<int64_t> opponentRows;
		std::vector<RocketForge::ReachTouch> touches;

		/** Multipliers for valid rows, in consumption order. */
		torch::Tensor reachFactors;

		/**
		 * One for a learner row. Opponents, non-focus cars in focus scenarios and discarded episodes have zero.
		 * The grid indexes these rows directly. Diagnostic snapshots compact them.
		 */
		std::vector<uint8_t> valid;

		/** Empties the lists and keeps their capacity, so long runs don't reallocate every episode. */
		void Clear();

		/**
		 * Keeps only the valid rows of every per-row list, in order, and empties valid.
		 * nextStates stays as it is, since only a valid truncated row has a bootstrap obs.
		 */
		void CompactToValidRows() {
			const size_t length = Length();
			RG_ASSERT(valid.size() == length);

			if (std::find(valid.begin(), valid.end(), uint8_t{0}) == valid.end()) {
				valid.clear();
				return;
			}

			if (!opponentRows.empty()) {
				std::vector<int64_t> compactIndex(length, -1);
				int64_t next = 0;

				for (size_t row = 0; row < length; ++row) {
					if (valid[row])
						compactIndex[row] = next++;
				}

				for (int64_t& opponent : opponentRows)
					opponent = opponent >= 0 ? compactIndex.at(opponent) : -1;
			}

			auto compact = [&](auto& list) {
				if (list.empty())
					return;

				const size_t stride = list.size() / length;
				size_t kept = 0;

				for (size_t row = 0; row < length; row++) {
					if (!valid[row])
						continue;
					if (kept != row)
						std::copy_n(list.begin() + row * stride, stride, list.begin() + kept * stride);
					kept++;
				}

				list.resize(kept * stride);
			};

			compact(states);
			compact(rewards);
			compact(logProbs);
			compact(headRewards);
			compact(arenaIndices);
			compact(actionMasks);
			compact(terminals);
			compact(cuts);
			compact(playerCounts);
			compact(actions);
			compact(rowSteps);
			compact(rowPlayers);
			compact(goalRows);
			compact(reachGoals);
			compact(reachMoved);
			compact(positiveMarked);
			compact(touches);
			compact(opponentRows);

			valid.clear();
		}

		size_t Length() const { return actions.size(); }
	};
}
