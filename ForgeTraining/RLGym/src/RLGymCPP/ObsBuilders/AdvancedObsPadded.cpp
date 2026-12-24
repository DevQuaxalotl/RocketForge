#include "AdvancedObsPadded.h"
#include <RLGymCPP/Gamestates/StateUtil.h>

RLGC::AdvancedObsPadded::AdvancedObsPadded(int maxPlayers) : maxPlayers(maxPlayers) {
	if (maxPlayers < 1)
		RG_ERR_CLOSE("AdvancedObsPadded: maxPlayers must be at least 1, got " << maxPlayers);
}

RLGC::FList RLGC::AdvancedObsPadded::BuildObs(const Player& player, const GameState& state) {
	FList obs;
	FillPaddedObs(player, state, obs);
	return obs;
}

void RLGC::AdvancedObsPadded::BuildObsInto(const Player& player, const GameState& state, FList& out) {
	// A derived builder may override BuildObs, which this direct path would skip.
	const std::type_info& type = typeid(*this);

	if (type != typeid(AdvancedObsPadded) && type != typeid(AdvancedObsPaddedV1)) {
		ObsBuilder::BuildObsInto(player, state, out);
		return;
	}

	FillPaddedObs(player, state, out);
}

void RLGC::AdvancedObsPadded::FillPaddedObs(const Player& player, const GameState& state, FList& obs) {
	obs.clear();

	bool inv = player.team == Team::ORANGE;
	auto ball = InvertPhys(state.ball, inv);

	AddSharedObs(obs, player, state, inv, ball);

	const size_t selfStart = obs.size();
	AddPlayerToObs(obs, player, inv, ball);
	const size_t playerObsSize = obs.size() - selfStart;
	FinishCar(obs, selfStart, playerObsSize, player);

	for (bool sameTeam : { true, false }) {
		const int slotCount = sameTeam ? maxPlayers - 1 : maxPlayers;
		const size_t sideStart = obs.size();
		int filledSlots = 0;

		for (const Player& otherPlayer : state.players) {
			if (otherPlayer.carId == player.carId || (otherPlayer.team == player.team) != sameTeam)
				continue;

			if (filledSlots == slotCount)
				RG_ERR_CLOSE("AdvancedObsPadded: Too many " << (sameTeam ? "teammates" : "opponents")
					<< " for Obs, maximum is " << slotCount);

			const size_t record = obs.size();
			AddPlayerToObs(obs, otherPlayer, inv, ball);
			FinishCar(obs, record, playerObsSize, otherPlayer);
			filledSlots++;
		}

		obs.resize(obs.size() + (slotCount - filledSlots) * playerObsSize, 0.f);
		ArrangeSide(obs, sideStart, player, sameTeam, slotCount, playerObsSize);
	}
}

void RLGC::AdvancedObsPadded::Reset(const GameState& initialState) {
	_slotOrders.Reset();
}

void RLGC::AdvancedObsPadded::FinishCar(FList& obs, size_t begin, size_t size, const Player& car) {
	if (size == PLAYER_FEATURES)
		ZeroDemoedCar(obs, begin, size, PLAYER_DEMO_INDEX, car);
}

void RLGC::AdvancedObsPadded::ArrangeSide(
	FList& obs,
	size_t begin,
	const Player& player,
	bool teammates,
	int slotCount,
	size_t recordSize
) {
	const std::vector<int>& positions = _slotOrders.For(player, maxPlayers - 1, maxPlayers);
	PlaceCarSlots(obs, begin, positions.data() + (teammates ? 0 : maxPlayers - 1), slotCount, recordSize);
}
