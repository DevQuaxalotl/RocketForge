#include "DropshotKickoffState.h"

using namespace RLGC;

RLGC::DropshotKickoffState::DropshotKickoffState(float newMatchChance) : _newMatchChance(newMatchChance) {
	setterType = StateSetterType::Kickoff;
}

void RLGC::DropshotKickoffState::ResetArena(Arena* arena) {
	if (arena->gameMode != GameMode::DROPSHOT)
		RG_ERR_CLOSE("DropshotKickoffState: the arena plays " << GAMEMODE_STRS[(int)arena->gameMode] << ", not Dropshot");

	DropshotTilesState tiles = arena->GetDropshotTilesState();

	if (arena->IsBallScored()) {
		if (Math::RandFloat() < _newMatchChance) {
			tiles = {};
		} else {
			// Blue's floor is the half at negative y, so a ball that fell through there scored against blue.
			const Team conceding = arena->ball->GetState().pos.y < 0 ? Team::BLUE : Team::ORANGE;
			for (DropshotTileState& tile : tiles.states[(int)conceding])
				tile = {};
		}
	}

	// The kickoff repairs the whole floor, so the kept floor goes back afterwards.
	_kickoff.ResetArena(arena);
	arena->SetDropshotTilesState(tiles);
}
