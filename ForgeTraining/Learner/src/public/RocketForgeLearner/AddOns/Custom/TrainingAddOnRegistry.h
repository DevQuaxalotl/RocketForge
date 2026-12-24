#pragma once

#include "TrainingAddOn.h"
#include <RocketForgeLearner/CustomParts/CustomPartRegistry.h>

namespace RocketForge {
	/** The add-ons that stages name in PPOConfig::addOns, by the name each passed to REGISTER_TRAINING_ADDON. */
	class TrainingAddOnRegistry : public CustomPartRegistry<TrainingAddOnRegistry, TrainingAddOn, TrainingAddOnBuild> {
	public:
		static constexpr const char* KIND = "training add-on";
	};
}

/**
 * Registers TYPE, a RocketForge::TrainingAddOn with a constructor taking `const RocketForge::TrainingAddOnBuild&`, under NAME.
 * Write it in the add-on's own .cpp file in the bot's training plan.
 * NAME is persisted in saved setups, so renaming it starts a new segment for existing models.
 */
#define REGISTER_TRAINING_ADDON(NAME, TYPE)                                                                                                \
	ROCKETFORGE_REGISTER_NAMED(RocketForge::TrainingAddOnRegistry, NAME, RocketForge::TrainingAddOnRegistry::MakeFactory<TYPE>())
