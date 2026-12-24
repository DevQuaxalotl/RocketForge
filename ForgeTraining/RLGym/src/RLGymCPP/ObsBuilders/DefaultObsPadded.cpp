#include "DefaultObsPadded.h"
#include "../Gamestates/StateUtil.h"

namespace {
	/** Moves record i to slot positions[i]. */
	void PlaceInSlots(std::vector<RLGC::FList>& records, const int* positions) {
		std::vector<RLGC::FList> placed(records.size());
		for (size_t i = 0; i < records.size(); i++)
			placed[positions[i]] = std::move(records[i]);

		records = std::move(placed);
	}
}

RLGC::FList RLGC::DefaultObsPadded::BuildObs(const Player& player, const GameState& state) {
	FList result = {};

	bool inv = player.team == Team::ORANGE;

	auto ball = InvertPhys(state.ball, inv);

	result += ball.pos * posCoef;
	result += ball.vel * velCoef;
	result += ball.angVel * angVelCoef;

	for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
		result += player.prevAction[i];

	AddBoostPads(result, state, inv);

	FList selfObs = {};
	AddPlayerToObs(selfObs, player, inv);
	FinishCar(selfObs, player);
	result += selfObs;
	int playerObsSize = selfObs.size();

	std::vector<FList> teammates = {}, opponents = {};

	for (auto& otherPlayer : state.players) {
		if (otherPlayer.carId == player.carId)
			continue;

		FList playerObs = {};
		AddPlayerToObs(
			playerObs,
			otherPlayer,
			inv
		);
		FinishCar(playerObs, otherPlayer);
		((otherPlayer.team == player.team) ? teammates : opponents).push_back(playerObs);
	}

	if (teammates.size() > maxPlayers - 1)
		RG_ERR_CLOSE("DefaultObsPadded: Too many teammates for Obs, maximum is " << (maxPlayers - 1));
	
	if (opponents.size() > maxPlayers)
		RG_ERR_CLOSE("DefaultObsPadded: Too many opponents for Obs, maximum is " << maxPlayers);

	for (int i = 0; i < 2; i++) {
		auto& playerList = i ? teammates : opponents;
		int targetCount = i ? maxPlayers - 1 : maxPlayers;

		while (playerList.size() < targetCount) {
			FList pad = FList(playerObsSize);
			playerList.push_back(pad);
		}
	}

	ArrangeCars(teammates, opponents, player);

	for (auto& teammate : teammates)
		result += teammate;
	for (auto& opponent : opponents)
		result += opponent;

	return result;
}

void RLGC::DefaultObsPadded::Reset(const GameState& initialState) {
	_slotOrders.Reset();
}

void RLGC::DefaultObsPadded::FinishCar(FList& record, const Player& car) {
	if (record.size() == PLAYER_FEATURES)
		ZeroDemoedCar(record, 0, record.size(), PLAYER_DEMO_INDEX, car);
}

void RLGC::DefaultObsPadded::ArrangeCars(std::vector<FList>& teammates, std::vector<FList>& opponents, const Player& player) {
	const std::vector<int>& positions = _slotOrders.For(player, maxPlayers - 1, maxPlayers);
	PlaceInSlots(teammates, positions.data());
	PlaceInSlots(opponents, positions.data() + maxPlayers - 1);
}

void RLGC::DefaultObsPaddedV1::ArrangeCars(std::vector<FList>& teammates, std::vector<FList>& opponents, const Player& player) {
	std::shuffle(teammates.begin(), teammates.end(), ::Math::GetRandEngine());
	std::shuffle(opponents.begin(), opponents.end(), ::Math::GetRandEngine());
}
