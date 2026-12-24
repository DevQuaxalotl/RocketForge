#include "ReachGoals.h"
#include <bit>

using namespace RocketForge;
using namespace RLGC;

namespace {
	ReachGoal Canonical(const Vec& pos, const Vec& vel, float sign) {
		return {sign * pos.x / 4096.f, sign * pos.y / 6000.f, pos.z / 2044.f, sign * vel.x / 6000.f, sign * vel.y / 6000.f, vel.z / 6000.f};
	}
}

AchievedGoals AchievedGoals::FromPlayer(const Player& player, const GameState& state, bool carStateHead) {
	const float sign = player.team == Team::ORANGE ? -1.f : 1.f;
	const Vec relativePos = state.ball.pos - player.pos;
	const Vec relativeVel = state.ball.vel - player.vel;
	const auto& basis = player.rotMat;
	AchievedGoals result{};
	result.carBall = {
		relativePos.Dot(basis.forward) / 2300.f,
		relativePos.Dot(basis.right) / 2300.f,
		relativePos.Dot(basis.up) / 2300.f,
		relativeVel.Dot(basis.forward) / 2300.f,
		relativeVel.Dot(basis.right) / 2300.f,
		relativeVel.Dot(basis.up) / 2300.f
	};
	result.ball = Canonical(state.ball.pos, state.ball.vel, sign);
	if (carStateHead)
		result.carState = Canonical(player.pos, player.vel, sign);
	return result;
}

void RocketForge::WriteReachTargets(
	std::span<const AchievedGoals> achieved,
	int tickSkip,
	bool carStateHead,
	std::mt19937_64& random,
	std::span<float> goals,
	std::span<uint8_t> moved
) {
	RG_ASSERT(tickSkip > 0 && !achieved.empty());
	const int rows = static_cast<int>(achieved.size()) - 1;
	RG_ASSERT(moved.size() == rows && goals.size() == moved.size() * (carStateHead ? 18 : 12));

	// EnvSet terminates non-finite physics before resetting. Its final state cannot be a hindsight label.
	const auto finite = [](const ReachGoal& goal) {
		return std::all_of(goal.begin(), goal.end(), [](float x) { return (std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u; });
	};
	const auto& final = achieved.back();

	if (!finite(final.carBall) || !finite(final.ball) || (carStateHead && !finite(final.carState))) {
		std::fill(goals.begin(), goals.end(), 0.f);
		std::fill(moved.begin(), moved.end(), INVALID_REACH_SEGMENT);
		return;
	}

	const int ballWindow = ReachWindow(45, tickSkip);
	const int carWindow = ReachWindow(10, tickSkip);
	const bool ballMoved = std::any_of(achieved.begin(), achieved.end(), [](const AchievedGoals& state) {
		const auto& b = state.ball;
		constexpr float threshold = 300.f / 6000.f;
		return b[3] * b[3] + b[4] * b[4] + b[5] * b[5] >= threshold * threshold;
	});
	std::fill(moved.begin(), moved.end(), ballMoved);
	std::uniform_real_distribution<float> uniform;
	auto draw = [&](int count) {
		const float u = uniform(random);
		return 1 + std::min(count - 1, static_cast<int>(u * u * count));
	};
	auto output = goals.begin();
	auto append = [&](const ReachGoal& goal) { output = std::copy(goal.begin(), goal.end(), output); };

	for (int row = 0; row < rows; ++row) {
		const int remaining = rows - row;
		const int span = std::min(ballWindow, remaining);
		int ballOffset;

		if (uniform(random) < 0.5f) {
			// Goalward hindsight keeps the fixed net query represented in the training distribution.
			ballOffset = 1;
			for (int offset = 2; offset <= span; ++offset)
				if (achieved[row + offset].ball[1] > achieved[row + ballOffset].ball[1])
					ballOffset = offset;
		} else {
			ballOffset = draw(span);
		}

		append(achieved[row + draw(std::min(carWindow, remaining))].carBall);
		append(achieved[row + ballOffset].ball);
		if (carStateHead)
			append(achieved[row + draw(std::min(45, remaining))].carState);
	}
}
