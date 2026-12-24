#include <RocketForgeLearner/Ratings/DropshotSkillFloors.h>

#include <RLGymCPP/Gamestates/DropshotTileLayout.h>

#include <algorithm>
#include <array>
#include <random>

using namespace RocketForge;
using namespace RocketSim;

namespace {
	struct FloorCondition {
		const char* name;
		int cracked;
		int broken;
	};

	constexpr std::array<FloorCondition, DropshotSkillFloors::CONDITIONS> FLOORS = {{
		{"Fresh", 0, 0},
		{"Light", 10, 5},
		{"Medium", 20, 10},
		{"Heavy", 25, 20},
	}};

	constexpr int HALF = RLConst::Dropshot::NUM_TILES_PER_TEAM;

	// The ordered layout's second half is orange in engine order. Blue uses the same indices rotated 180 degrees.
	const Vec& TilePosition(int index) {
		return RLGC::DropshotTileLayout::GetTileLocation(HALF + index);
	}

	DropshotTilesState MakeFloor(const FloorCondition& condition, uint64_t seed) {
		DropshotTilesState tiles;
		if (!condition.broken)
			return tiles;

		// Grow adjacent holes from several impact sites, then grow a cracked rim around the holes.
		// Each tile joins the frontier once, so a site near a wall still gets the requested total.
		std::mt19937_64 rng(seed);
		std::array<bool, HALF> seen{};
		std::vector<int> frontier;
		constexpr int HOLES_PER_EXTRA_SITE = 5;
		const int sites = condition.broken / HOLES_PER_EXTRA_SITE + 1;

		while (static_cast<int>(frontier.size()) < sites) {
			const int index = static_cast<int>(rng() % HALF);

			if (!seen[index]) {
				seen[index] = true;
				frontier.push_back(index);
			}
		}

		constexpr float NEIGHBOR_LIMIT = RLConst::Dropshot::TILE_WIDTH_X * 1.1f;

		for (int placed = 0; placed < condition.broken + condition.cracked; placed++) {
			RG_ASSERT(static_cast<size_t>(placed) < frontier.size());
			const int index = frontier[placed];

			const auto damage = placed < condition.broken ? DropshotTileState::STATE_BROKEN : DropshotTileState::STATE_DAMAGED;
			for (auto& half : tiles.states)
				half[index].damageState = damage;

			const size_t firstNeighbor = frontier.size();

			for (int other = 0; other < HALF; other++) {
				if (!seen[other] && TilePosition(index).DistSq2D(TilePosition(other)) < NEIGHBOR_LIMIT * NEIGHBOR_LIMIT) {
					seen[other] = true;
					frontier.push_back(other);
				}
			}

			std::shuffle(frontier.begin() + firstNeighbor, frontier.end(), rng);
		}

		return tiles;
	}
}

void RocketForge::DropshotSkillFloors::Prepare(std::vector<PolicyMatchSnapshot>& starts, const std::vector<uint64_t>& seeds) {
	RG_ASSERT(starts.size() == seeds.size());

	for (size_t i = 0; i < starts.size(); i++) {
		const int indexInBlock = static_cast<int>(i % CONDITIONS);
		PlaceFloor(starts[i], seeds[i - indexInBlock], indexInBlock, seeds[i]);
	}
}

void RocketForge::DropshotSkillFloors::PlaceFloor(PolicyMatchSnapshot& start, uint64_t blockSeed, int indexInBlock, uint64_t floorSeed) {
	RG_ASSERT(indexInBlock >= 0 && indexInBlock < CONDITIONS);

	std::mt19937_64 rng(blockSeed);
	auto order = FLOORS;
	std::shuffle(order.begin(), order.end(), rng);

	start.dropshotTiles = std::make_shared<const DropshotTilesState>(MakeFloor(order[indexInBlock], floorSeed));
}

int RocketForge::DropshotSkillFloors::BrokenTilesPerSide(const PolicyMatchSnapshot& start) {
	if (!start.dropshotTiles)
		return 0;

	// Both halves have the same damage.
	const auto& half = start.dropshotTiles->states[0];

	return (int)std::count_if(std::begin(half), std::end(half), [](const DropshotTileState& tile) {
		return tile.damageState == DropshotTileState::STATE_BROKEN;
	});
}

void RocketForge::DropshotSkillFloors::Record(Report& report, const PolicyMatchFinish& finish, std::optional<Team> learnerTeam) {
	if (!finish.task.snapshot.dropshotTiles)
		return;

	// Read the assigned snapshot, since the live floor includes damage from this game.
	const int broken = BrokenTilesPerSide(finish.task.snapshot);

	const auto condition =
		std::find_if(FLOORS.begin(), FLOORS.end(), [broken](const FloorCondition& floor) { return floor.broken == broken; });
	RG_ASSERT(condition != FLOORS.end());

	const std::string prefix = std::string("Debug/Skill Dropshot ") + condition->name;
	const std::string suffix = " " + TeamSizeLabel(2 * finish.task.teamSize);
	report.Add(prefix + " Games" + suffix, 1);
	report.AddAvg(prefix + " Game Seconds" + suffix, finish.state.episodeTime);
	report.AddAvg(prefix + " Timeout Share" + suffix, !finish.goalScored);

	if (learnerTeam && finish.goalScored)
		report.AddAvg(prefix + " Win Share" + suffix, finish.scoringTeam == *learnerTeam);
}
