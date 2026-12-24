#pragma once

#include <RocketForgeInference/Networks/Encoders/EncoderPlan.h>
#include <RocketSim/GameMode.h>
#include <torch/nn/module.h>

namespace RocketForge {
	/**
	 * One token for the six big boost pads, built from an EntityObs v1 row's pad values and the controlled car's pose.
	 * It concatenates each big pad's value, position in the car's frame and distance, in a fixed order.
	 */
	class BigPadToken {
	public:
		/** The token group that Features fills for the given game mode. */
		static Entity::TokenGroup Group(RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR);

		/** Registers the pad constants for `gameMode` as buffers of `owner`, so they follow its device and are saved with it. */
		explicit BigPadToken(torch::nn::Module& owner, RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR);

		/** The token's [rows, 1, features] features for [rows, width] EntityObs v1 rows. */
		torch::Tensor Features(const torch::Tensor& rows) const;

	private:
		// The big pads' indices among all the pads, and their positions in that order, scaled like the car's position.
		torch::Tensor _order, _positions;
	};
}
