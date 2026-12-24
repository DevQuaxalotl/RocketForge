#pragma once

#include "RecentOpponentPfsp.h"
#include <RLGymCPP/EnvSet/ArenaShare.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

namespace RocketForge {
	/** An arena's team sizes, and whether its state setters train only a focus car. */
	struct ArenaFormat {
		int blue = 0;
		int orange = 0;
		bool focus = false;
	};

	/** The configured shares of learner samples that face recent and static opponents. */
	struct OpponentShares {
		float recent = 0.f;
		float statics = 0.f;

		/** Takes each share as configured (0 when its kind is off), scaled down together when they sum above 1. */
		static OpponentShares FromConfig(float recentPercent, float staticPercent) {
			OpponentShares shares = { std::max(recentPercent, 0.f), std::max(staticPercent, 0.f) };
			const float total = shares.Total();
			if (total > 1.f) {
				shares.recent /= total;
				shares.statics /= total;
			}

			return shares;
		}

		float Total() const { return recent + statics; }
		float StaticFraction() const { return Total() > 0 ? statics / Total() : 0.f; }
	};

	enum class OpponentChoice { SELF_PLAY, STATIC, RECENT };

	/** Which of an arena's teams some opponent can play: the smaller one, the larger one, or both when they are the same size. */
	struct OpponentSides {
		bool smallerTeam = false;
		bool largerTeam = false;
	};

	/**
	 * The columns a normal arena trains per episode on average, and how many of them face an opponent.
	 * The learner's team is drawn uniformly, so each team is the opponent's side in half the episodes;
	 * a side no opponent can play leaves that half to self-play, which trains every car.
	 */
	struct ArenaColumns {
		double trained = 0;
		double facingOpponent = 0;
	};

	inline ArenaColumns ColumnsOf(const ArenaFormat& format, OpponentSides sides) {
		const int smaller = std::min(format.blue, format.orange);
		const int larger = std::max(format.blue, format.orange);
		const int cars = smaller + larger;

		// The opponent playing the smaller team leaves the learner the larger one, and the other way round.
		const double smallerSide = sides.smallerTeam ? larger : 0;
		const double largerSide = sides.largerTeam ? smaller : 0;
		return {
			((sides.smallerTeam ? larger : cars) + (sides.largerTeam ? smaller : cars)) / 2.0,
			(smallerSide + largerSide) / 2.0,
		};
	}

	/**
	 * Fixes which normal arenas play against opponents, 1 per opponent arena.
	 * In a group of A arenas of n cars, an opponent arena trains c columns of which o face an opponent (ColumnsOf),
	 * so a sample share s needs x = s·n·A / (o − s·c + s·n) opponent arenas; for equal teams on both sides that is 2s·A/(1+s).
	 * Arena counts are rounded jointly over the team-size groups (RLGC::ApportionArenas) and spread over each group's indices.
	 * A group with a share above 0 gets at least one opponent arena, as focus scenarios do, so a small share still meets opponents.
	 * Focus arenas and arenas with one team empty are left out: a focus arena trains one car either way, so it rolls per episode.
	 * Recent versions play either team; a static opponent plays a team no larger than maxStaticTeamSize,
	 * and its share counts towards a group only when it fits the smaller team.
	 */
	inline std::vector<uint8_t> AllocateOpponentArenas(
		const std::vector<ArenaFormat>& arenas, const OpponentShares& shares, int maxStaticTeamSize) {

		std::vector<uint8_t> opponentArenas(arenas.size(), 0);
		std::map<std::pair<int, int>, std::vector<int>> groupIndices;
		std::vector<std::pair<int, int>> groupOrder;
		for (int index = 0; index < (int)arenas.size(); index++) {
			const ArenaFormat& format = arenas[index];
			if (format.focus || format.blue == 0 || format.orange == 0)
				continue;

			const std::pair<int, int> key = { std::min(format.blue, format.orange), std::max(format.blue, format.orange) };
			std::vector<int>& indices = groupIndices[key];
			if (indices.empty())
				groupOrder.push_back(key);
			indices.push_back(index);
		}

		std::vector<double> exactCounts;
		for (const std::pair<int, int>& key : groupOrder) {
			const bool recent = shares.recent > 0;
			const bool statics = shares.statics > 0 && maxStaticTeamSize > 0;
			const OpponentSides sides = {
				recent || (statics && maxStaticTeamSize >= key.first),
				recent || (statics && maxStaticTeamSize >= key.second),
			};
			const double share = std::min(1.0, (double)shares.recent + (sides.smallerTeam && statics ? shares.statics : 0.f));
			const ArenaColumns columns = ColumnsOf({ key.first, key.second, false }, sides);
			const double cars = key.first + key.second;
			const double denominator = columns.facingOpponent - share * columns.trained + share * cars;
			const double arenas = (double)groupIndices[key].size();
			exactCounts.push_back(share > 0 && columns.facingOpponent > 0 ? std::min(arenas, share * cars * arenas / denominator) : 0);
		}

		std::vector<int> counts = RLGC::ApportionArenas(exactCounts);
		for (size_t group = 0; group < groupOrder.size(); group++) {
			if (exactCounts[group] > 0)
				counts[group] = std::max(counts[group], 1);
		}

		for (size_t group = 0; group < groupOrder.size(); group++) {
			const std::vector<int>& indices = groupIndices[groupOrder[group]];
			for (int arena = 0; arena < counts[group]; arena++)
				opponentArenas[indices[(int)((arena + 0.5) * indices.size() / counts[group])]] = 1;
		}

		return opponentArenas;
	}

	/**
	 * Picks an episode's opponent from one uniform roll.
	 * A focus arena faces an opponent when the roll is below the share of the kinds that can play it, and reuses the rest of the roll for the kind.
	 * The kind is static below the static fraction, else recent; a kind that can't play this episode gives way to the other.
	 */
	inline OpponentChoice ChooseOpponentKind(
		float roll, bool focusArena, bool opponentArena, const OpponentShares& shares, bool staticUsable, bool recentUsable) {

		float kindRoll = roll;
		if (focusArena) {
			const float chance = shares.recent + (staticUsable ? shares.statics : 0.f);
			if (roll >= chance)
				return OpponentChoice::SELF_PLAY;
			kindRoll = roll / chance;
		} else if (!opponentArena) {
			return OpponentChoice::SELF_PLAY;
		}

		const bool prefersStatic = kindRoll < shares.StaticFraction();
		if (prefersStatic ? staticUsable : !recentUsable && staticUsable)
			return OpponentChoice::STATIC;
		if (recentUsable)
			return OpponentChoice::RECENT;
		return OpponentChoice::SELF_PLAY;
	}

	/**
	 * The learner columns an iteration is expected to train, one per trained car.
	 * A focus arena trains its focus car alone; a normal arena trains its ColumnsOf for the sides an opponent can play,
	 * which are none for a self-play arena.
	 */
	inline double CountTrainedColumns(const std::vector<ArenaFormat>& arenas, const std::vector<OpponentSides>& sides) {
		double columns = 0;
		for (size_t index = 0; index < arenas.size(); index++) {
			const ArenaFormat& format = arenas[index];
			if (format.focus)
				columns += 1;
			else if (format.blue == 0 || format.orange == 0)
				columns += format.blue + format.orange;
			else
				columns += ColumnsOf(format, sides[index]).trained;
		}

		return columns;
	}

	/** Steps each column runs for an iteration of the given timesteps, rounded up and at least 1. */
	inline int64_t StepsForColumns(int64_t timesteps, double columns) {
		if (columns <= 0)
			return std::max<int64_t>(timesteps, 1);
		return std::max<int64_t>((int64_t)std::ceil(timesteps / columns), 1);
	}

	/**
	 * Counts the team-size pairings PFSP weighs every recent version by, each both ways round.
	 * With opponentArenas, only the normal opponent arenas count, since only they face an opponent every episode;
	 * without, every two-team arena counts.
	 */
	inline std::map<PfspTeamSizes, int> CountPfspFormats(const std::vector<ArenaFormat>& arenas, const std::vector<uint8_t>* opponentArenas) {
		std::map<PfspTeamSizes, int> formats;
		for (size_t index = 0; index < arenas.size(); index++) {
			const ArenaFormat& format = arenas[index];
			if (format.blue == 0 || format.orange == 0)
				continue;
			if (opponentArenas && (format.focus || !(*opponentArenas)[index]))
				continue;

			++formats[{ format.blue, format.orange }];
			++formats[{ format.orange, format.blue }];
		}

		return formats;
	}
}
