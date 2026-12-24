#include "DropshotMetrics.h"

#include <RLGymCPP/Gamestates/DropshotTileLayout.h>

#include <algorithm>
#include <cmath>

using namespace RLGC;
using namespace RocketForge;

namespace {
	constexpr int HALF = RLConst::Dropshot::NUM_TILES_PER_TEAM;
	constexpr int TICKS_PER_MINUTE = 60 * CommonValues::TICKS_PER_SECOND;
	constexpr int NO_DAMAGE = 0;
	using Tile = DropshotTileState;

	void Sample(Report::Avg& average, double value) {
		average.total += value;
		average.count++;
	}
}

void RocketForge::DropshotMetrics::Totals::Resolve(ArenaHistory& history, int tiles) {
	if (!history.lastTouch)
		return;

	resolved++;
	damage += tiles;
	history.lastTouch.reset();
}

void RocketForge::DropshotMetrics::Totals::ObserveImpact(const GameState& state, int side, int changes) {
	impacts++;
	affected += changes;

	// The ball loses its charge on impact. A car hit in the same step can raise it before that reset.
	constexpr int LEVEL_TWO_CAPACITY = 7;
	const int minimumCharge = changes > LEVEL_TWO_CAPACITY ? 3 : (changes > 1 ? 2 : 1);
	const int charge = std::max(minimumCharge, state.prev->ball.dsInfo.chargeLevel);
	if (charge >= 1 && charge <= 3)
		charges[charge - 1]++;
}

std::optional<Team> RocketForge::DropshotMetrics::Totals::ObserveTouches(ArenaHistory& history, const GameState& state) {
	// A rebound touch must not take credit for the impact that preceded it.
	const auto& info = state.ball.dsInfo;
	const bool hitFloor = info.hasDamaged && info.lastDamageTick >= state.prev->lastTickCount && info.lastDamageTick < state.lastTickCount;
	const Player* before = nullptr;
	const Player* after = nullptr;

	for (const Player& player : state.players) {
		if (!player.ballTouchedStep)
			continue;

		const uint64_t tick = player.ballHitInfo.tickCountWhenHit;
		const Player*& latest = hitFloor && tick > info.lastDamageTick ? after : before;

		// Each earlier touch in the same window resolves without damage.
		if (latest)
			resolved++;

		if (!latest || tick > latest->ballHitInfo.tickCountWhenHit)
			latest = &player;
	}

	if (before) {
		Resolve(history, NO_DAMAGE);
		history.lastTouch = before->team;
	}

	if (after)
		return after->team;

	return std::nullopt;
}

void RocketForge::DropshotMetrics::Observe(size_t arena, const GameState& state, bool terminal) {
	if (_arenas.size() <= arena)
		_arenas.resize(arena + 1);

	ArenaHistory& history = _arenas[arena];
	if (state.gameMode != GameMode::DROPSHOT || !state.prev || state.dropshotTiles.size() != DropshotTileLayout::TILE_AMOUNT ||
		state.prev->dropshotTiles.size() != state.dropshotTiles.size()) {
		history = {};
		return;
	}

	const auto isBlue = [](const Player& player) { return player.team == Team::BLUE; };
	const int blue = static_cast<int>(std::count_if(state.players.begin(), state.players.end(), isBlue));
	const int orange = static_cast<int>(state.players.size()) - blue;

	Totals& sums = _byTeamSizes[{std::max(blue, orange), std::min(blue, orange)}];
	sums.steps++;
	sums.ticks += std::llround(state.deltaTime * CommonValues::TICKS_PER_SECOND);

	const auto laterTouch = sums.ObserveTouches(history, state);

	int holes[2] = {};

	for (int side = 0; side < 2; side++) {
		int changes = 0, previousHoles = 0;

		for (int i = side * HALF; i < (side + 1) * HALF; i++) {
			const int before = state.prev->dropshotTiles[i];
			const int now = state.dropshotTiles[i];
			previousHoles += before == Tile::STATE_BROKEN;
			holes[side] += now == Tile::STATE_BROKEN;
			sums.crackedTileSteps += now == Tile::STATE_DAMAGED;
			if (now <= before)
				continue;

			sums.cracks += before == Tile::STATE_FULL;
			sums.breaks += now == Tile::STATE_BROKEN;
			changes++;
		}

		if (changes) {
			sums.ObserveImpact(state, side, changes);
			const bool opponentFloor = history.lastTouch && static_cast<int>(*history.lastTouch) != side;
			sums.Resolve(history, opponentFloor ? changes : NO_DAMAGE);
		}

		// Only a repair clears the clock. A timeout or scoring on the opposite half can leave this hole open.
		auto& elapsed = history.holeSeconds[side];
		if (!holes[side])
			elapsed.reset();
		else if (!previousHoles)
			elapsed = 0;
		else if (elapsed)
			*elapsed += state.deltaTime;

		sums.openTileSteps += holes[side];
	}

	if (laterTouch) {
		sums.Resolve(history, NO_DAMAGE);
		history.lastTouch = laterTouch;
	}

	if (state.goalScored) {
		const int conceded = state.ball.pos.y < 0 ? 0 : 1;
		sums.goals++;
		Sample(sums.open, holes[conceded]);
		Sample(sums.ownOpen, holes[1 - conceded]);
		if (history.holeSeconds[conceded])
			Sample(sums.finishSeconds, *history.holeSeconds[conceded]);
	}

	if (terminal || state.goalScored)
		sums.Resolve(history, NO_DAMAGE);
}

void RocketForge::DropshotMetrics::Totals::Write(Report& report, int largerTeam, int smallerTeam) const {
	const std::string suffix = " " + TeamSizeLabel(largerTeam + smallerTeam);
	const std::string player = "Player" + std::to_string(largerTeam) + "v" + std::to_string(smallerTeam) + "/";
	const auto ratio = [&](const std::string& key, double numerator, uint64_t denominator) {
		report.AddAvg(key, Report::Avg{numerator, denominator});
	};

	ratio("Gameplay/Goals Per Minute" + suffix, goals * TICKS_PER_MINUTE, ticks);
	ratio(player + "Tiles Damaged Per Minute", cracks * TICKS_PER_MINUTE, ticks);
	ratio(player + "Tiles Broken Per Minute", breaks * TICKS_PER_MINUTE, ticks);
	ratio(player + "Damage Per Touch", damage, resolved);
	ratio(player + "Tiles Damaged Per Impact", affected, impacts);
	ratio(player + "Average Impact Charge", charges[0] + 2 * charges[1] + 3 * charges[2], charges[0] + charges[1] + charges[2]);
	report.AddAvg(player + "Open Tiles When Scoring", open);
	report.AddAvg(player + "Own Open Tiles When Scoring", ownOpen);
	report.AddAvg(player + "Time From First Hole To Goal", finishSeconds);

	ratio("Debug/Dropshot Open Tiles" + suffix, openTileSteps, steps);
	ratio("Debug/Dropshot Cracked Tiles" + suffix, crackedTileSteps, steps);

	for (size_t i = 0; i < charges.size(); i++)
		ratio("Debug/Dropshot Charge " + std::to_string(i + 1) + " Impact Share" + suffix, charges[i], impacts);
}

void RocketForge::DropshotMetrics::Flush(Report& report) {
	for (auto& [teamSizes, sums] : _byTeamSizes) {
		if (sums.steps) {
			sums.Write(report, teamSizes.first, teamSizes.second);
			sums = {};
		}
	}
}
