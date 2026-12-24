#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/Gamestates/StateUtil.h>
#include <RLGymCPP/ObsBuilders/CarSlots.h>

using namespace RLGC;
using namespace RocketForge;

RocketForge::EntityObs::EntityObs(int maxTeamSize) : _maxTeamSize(maxTeamSize), _width(EntityObsLayout::Width(maxTeamSize)) {
}

void RocketForge::EntityObs::Reset(const GameState& initialState) {
	_slotOrders.Reset();
}

FList RocketForge::EntityObs::BuildObs(const Player& player, const GameState& state) {
	FList out;
	BuildObsInto(player, state, out);
	return out;
}

void RocketForge::EntityObs::BuildObsInto(const Player& player, const GameState& state, FList& out) {
	const bool invert = player.team == Team::ORANGE;
	const PhysState self = InvertPhys(player, invert);
	const PhysState ball = InvertPhys(state.ball, invert);
	out.clear();
	out.reserve(_width);
	AppendPlayerFeatures(out, player, self, ball);
	ZeroDemoedCar(out, 0, PLAYER_FEATURES, PLAYER_DEMO_INDEX, player);

	// The car's velocity in its own frame and its speed go before the pads, which end the record.
	// A demolished car has no velocity to measure.
	const Vec ownVelocity = player.isDemoed ? Vec() : self.rotMat.Dot(self.vel) * VEL_COEF;
	const float motion[] = {ownVelocity.x, ownVelocity.y, ownVelocity.z, ownVelocity.Length()};

	if (state.gameMode == RocketSim::GameMode::HOOPS) {
		const std::vector<bool>& pads = state.GetBoostPads(invert);
		const std::vector<float>& padTimers = state.GetBoostPadTimers(invert);
		constexpr int HOOPS_PADS = CommonValues::BOOST_LOCATIONS_AMOUNT_HOOPS;

		if (state.GetBoostLocationAmount() != HOOPS_PADS || pads.size() != HOOPS_PADS || padTimers.size() != HOOPS_PADS) {
			RG_ERR_CLOSE(
				"EntityObs expected " << HOOPS_PADS << " Hoops boost pads and timers, got " << pads.size() << " pads and "
									  << padTimers.size() << " timers"
			);
		}

		for (int i = 0; i < player.prevAction.ELEM_AMOUNT; i++)
			out += player.prevAction[i];

		out.insert(out.end(), std::begin(motion), std::end(motion));

		for (int i = 0; i < HOOPS_PADS; i++)
			out += pads[i] ? 1.f : 1.f / (1.f + padTimers[i]);

		// Pad the remaining Soccar pad slots with zeros so EntityObsLayout stays fixed-width across modes.
		out.resize(out.size() + (CommonValues::BOOST_LOCATIONS_AMOUNT - HOOPS_PADS), 0.f);
	} else {
		AddActionAndPads(out, player, state, invert);
		out.insert(out.end() - CommonValues::BOOST_LOCATIONS_AMOUNT, std::begin(motion), std::end(motion));
	}

	const Vec ballOffset = self.rotMat.Dot(ball.pos - self.pos) * POS_COEF;
	const Vec ballMotion = self.rotMat.Dot(ball.vel - self.vel) * VEL_COEF;
	out += ball.pos * POS_COEF;
	out += ball.vel * VEL_COEF;
	out += ball.angVel * ANG_VEL_COEF;
	out += ballOffset;
	out += ballMotion;
	out += ballOffset.Length();
	out += ballMotion.Length();

	// Side 0 holds the teammates, side 1 the opponents.
	const int capacities[2] = {_maxTeamSize - 1, _maxTeamSize};
	int counts[2] = {};

	for (int side = 0; side < 2; ++side) {
		const bool teammate = side == 0;

		for (const Player& other : state.players) {
			if (other.carId == player.carId || (other.team == player.team) != teammate)
				continue;
			if (counts[side] == capacities[side])
				throw std::invalid_argument("EntityObs team exceeds maxTeamSize");

			const PhysState car = InvertPhys(other, invert);
			const Vec offset = self.rotMat.Dot(car.pos - self.pos) * POS_COEF;
			const size_t record = out.size();
			AppendPlayerFeatures(out, other, car, ball);
			out += offset;
			out += self.rotMat.Dot(car.vel - self.vel) * VEL_COEF;
			ZeroDemoedCar(out, record, out.size() - record, PLAYER_DEMO_INDEX, other);

			// The teammate flag says which team the car is on, so a demolished car keeps it.
			out += static_cast<float>(teammate);

			// The car's facing in the controlled car's frame, which a demolished car on either side doesn't have, and its distance.
			const bool facing = !player.isDemoed && !other.isDemoed;
			out += facing ? self.rotMat.Dot(car.rotMat.forward) : Vec();
			out += facing ? self.rotMat.Dot(car.rotMat.up) : Vec();
			out += other.isDemoed ? 0.f : offset.Length();
			++counts[side];
		}

		out.resize(out.size() + (capacities[side] - counts[side]) * EntityObsLayout::CAR, 0.f);
	}

	// Demolished cars are present. Only the empty slots are hidden from attention.
	for (int side = 0; side < 2; ++side) {
		out.insert(out.end(), counts[side], 1.f);
		out.insert(out.end(), capacities[side] - counts[side], 0.f);
	}

	const size_t carsBegin = EntityObsLayout::CARS_BEGIN;
	const size_t presenceBegin = carsBegin + (2 * _maxTeamSize - 1) * EntityObsLayout::CAR;
	const int teammateSlots = capacities[0];
	const std::vector<int>& positions = _slotOrders.For(player, teammateSlots, capacities[1]);
	PlaceCarSlots(out, carsBegin, positions.data(), teammateSlots, EntityObsLayout::CAR, presenceBegin);
	PlaceCarSlots(
		out,
		carsBegin + teammateSlots * EntityObsLayout::CAR,
		positions.data() + teammateSlots,
		capacities[1],
		EntityObsLayout::CAR,
		presenceBegin + teammateSlots
	);

	RG_ASSERT(out.size() == static_cast<size_t>(_width));
}
