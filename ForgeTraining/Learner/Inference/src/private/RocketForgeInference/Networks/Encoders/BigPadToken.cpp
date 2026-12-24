#include "BigPadToken.h"
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/ObsBuilders/AdvancedObs.h>
#include <torch/torch.h>
#include <span>
#include <vector>

using namespace RocketForge;
using namespace RocketForge::Entity;
using torch::Tensor;
namespace Layout = RocketForge::EntityObsLayout;

namespace {
	constexpr int PADS = RLGC::CommonValues::BOOST_LOCATIONS_AMOUNT;

	// The controlled car's record starts with its scaled position, then its rotation's forward and up vectors.
	constexpr int POSITION_COLUMN = 0, FORWARD_COLUMN = 3, UP_COLUMN = 6, AXES = 3;

	// Value, position in the car's frame, distance.
	constexpr int PAD_FEATURES = 5;

	// Big pads sit higher than small ones in both Soccar (73 vs 70) and Hoops (72 vs 64).
	constexpr float BIG_PAD_HEIGHT = 71.f;

	std::span<const RocketSim::Vec> PadLocations(RocketSim::GameMode gameMode) {
		if (gameMode == RocketSim::GameMode::HOOPS)
			return RLGC::CommonValues::BOOST_LOCATIONS_HOOPS;
		return RLGC::CommonValues::BOOST_LOCATIONS;
	}

	// The controlled car's [rows, 3, 3] rotation, with its forward, right and up vectors as rows.
	// A demolished car's zeroed pose gives zeros.
	Tensor CarRotation(const Tensor& rows) {
		const Tensor forward = rows.narrow(1, FORWARD_COLUMN, AXES), up = rows.narrow(1, UP_COLUMN, AXES);

		// RocketSim's rotation rows are forward, right and up, with right = up x forward.
		return torch::stack({forward, torch::linalg_cross(up, forward, -1), up}, 1);
	}

	std::vector<int> BigPads(RocketSim::GameMode gameMode) {
		const std::span<const RocketSim::Vec> locations = PadLocations(gameMode);
		std::vector<int> pads;

		for (size_t pad = 0; pad < locations.size(); ++pad)
			if (locations[pad].z > BIG_PAD_HEIGHT)
				pads.push_back(static_cast<int>(pad));

		return pads;
	}
}

TokenGroup BigPadToken::Group(RocketSim::GameMode gameMode) {
	return {GroupKind::Pads, 1, static_cast<int>(BigPads(gameMode).size()) * PAD_FEATURES};
}

BigPadToken::BigPadToken(torch::nn::Module& owner, RocketSim::GameMode gameMode) {
	const std::span<const RocketSim::Vec> locations = PadLocations(gameMode);
	const std::vector<int> pads = BigPads(gameMode);
	std::vector<float> positions;

	for (int pad : pads) {
		const RocketSim::Vec& location = locations[pad];
		const float scale = RLGC::AdvancedObs::POS_COEF;
		positions.insert(positions.end(), {location.x * scale, location.y * scale, location.z * scale});
	}

	// NOTE: Checkpoints store these buffers by name, so renaming one stops saved encoders from loading.
	_order = owner.register_buffer("grouped_pad_order", torch::tensor(std::vector<int64_t>(pads.begin(), pads.end())));
	_positions = owner.register_buffer("grouped_pad_positions", torch::tensor(positions).reshape({1, int64_t(pads.size()), AXES}));
}

Tensor BigPadToken::Features(const Tensor& rows) const {
	const Tensor position = rows.narrow(1, POSITION_COLUMN, AXES).unsqueeze(1);
	const Tensor rotation = CarRotation(rows).unsqueeze(1);
	const Tensor offset = (_positions.to(rows.scalar_type()) - position).unsqueeze(-2);
	const Tensor relative = (offset * rotation).sum(-1);

	// The norm's gradient is zero rather than NaN at a zero offset.
	constexpr double EUCLIDEAN = 2;
	const bool keepDim = true;
	const Tensor distance = torch::linalg_vector_norm(relative, EUCLIDEAN, {-1}, keepDim, std::nullopt);

	// Converting a model to another type converts its integer buffers too, but any type holds these small indices exactly.
	const Tensor values = rows.narrow(1, Layout::SELF - PADS, PADS).index_select(1, _order.to(at::kLong)).unsqueeze(-1);
	return torch::cat({values, relative, distance}, -1).reshape({rows.size(0), 1, _positions.size(1) * PAD_FEATURES});
}
