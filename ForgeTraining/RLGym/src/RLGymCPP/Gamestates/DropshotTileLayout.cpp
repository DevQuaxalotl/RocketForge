#include "DropshotTileLayout.h"

#include <array>

using namespace RLGC;

namespace {
	struct Layout {
		std::array<Vec, DropshotTileLayout::TILE_AMOUNT> locations;
		std::array<DropshotTileLayout::EngineTile, DropshotTileLayout::TILE_AMOUNT> engineTiles;
	};

	// Rebuilds RocketSim's tile grid from its public constants; blue's tiles are orange's negated.
	Layout BuildLayout() {
		using namespace RLConst::Dropshot;

		// Orange's side in the engine's order: rows from the center line outward, each row along +x.
		std::array<Vec, NUM_TILES_PER_TEAM> orange;
		int engineIndex = 0;
		float y = TILE_OFFSET_Y;

		for (int row = 0, rowTiles = TILES_IN_FIRST_ROW; row < NUM_TILE_ROWS; row++, rowTiles--) {
			const float rowStartX = -(TILE_WIDTH_X * rowTiles / 2) + TILE_WIDTH_X / 2;

			for (int column = 0; column < rowTiles; column++, engineIndex++)
				orange[engineIndex] = Vec(rowStartX + TILE_WIDTH_X * column, y, 0);

			y += ROW_OFFSET_Y;
		}

		RG_ASSERT(engineIndex == NUM_TILES_PER_TEAM);

		// Orange's tiles already run outward from the center and along +x, which is sorted by y and then x.
		// Negating them reverses both, so blue's tiles in reverse engine order are sorted too, and come first.
		constexpr int BLUE = 0, ORANGE = 1;
		Layout layout;

		for (int i = 0; i < NUM_TILES_PER_TEAM; i++) {
			const int blueEngineIndex = NUM_TILES_PER_TEAM - 1 - i;
			layout.locations[i] = orange[blueEngineIndex] * -1;
			layout.engineTiles[i] = {BLUE, blueEngineIndex};

			layout.locations[NUM_TILES_PER_TEAM + i] = orange[i];
			layout.engineTiles[NUM_TILES_PER_TEAM + i] = {ORANGE, i};
		}

		return layout;
	}

	const Layout& GetLayout() {
		static const Layout layout = BuildLayout();
		return layout;
	}
}

const Vec& RLGC::DropshotTileLayout::GetTileLocation(int tile) {
	RG_ASSERT(tile >= 0 && tile < TILE_AMOUNT);
	return GetLayout().locations[tile];
}

DropshotTileLayout::EngineTile RLGC::DropshotTileLayout::GetEngineTile(int tile) {
	RG_ASSERT(tile >= 0 && tile < TILE_AMOUNT);
	return GetLayout().engineTiles[tile];
}
