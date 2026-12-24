#pragma once
#include "../Framework.h"

namespace RLGC::DropshotTileLayout {
	constexpr int TILE_AMOUNT = RLConst::Dropshot::TEAM_AMOUNT * RLConst::Dropshot::NUM_TILES_PER_TEAM;

	/** Where RocketSim's DropshotTilesState keeps a tile. */
	struct EngineTile {
		int team, index;
	};

	/**
	 * The floor tiles' centers, sorted by y and then x, the order RLBot's packet uses.
	 * The floor is point-symmetric, so tile i and tile TILE_AMOUNT - 1 - i mirror each other.
	 */
	const Vec& GetTileLocation(int tile);

	EngineTile GetEngineTile(int tile);
}
