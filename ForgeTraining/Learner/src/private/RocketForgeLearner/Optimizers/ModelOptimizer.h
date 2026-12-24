#pragma once

#include "IModelOptimizer.h"
#include <RocketForgeLearner/Optimizers/CustomOptimizerConfig.h>
#include <RocketForgeLearner/Optimizers/ModelOptimizerSettings.h>
#include <RocketForgeInference/Networks/Model.h>

namespace RocketForge {
	std::unique_ptr<IModelOptimizer> MakeModelOptimizer(
		const std::vector<RocketForge::ModelParameter>& parameters,
		ModelOptimType type,
		const ModelOptimizerSettings& settings
	);

	/** Builds a registered optimizer over the parameters of the network with this name. Throws as CustomOptimizerRegistry::Build does. */
	std::unique_ptr<IModelOptimizer> MakeCustomModelOptimizer(
		const std::string& network,
		const std::vector<RocketForge::ModelParameter>& parameters,
		const CustomOptimizerConfig& config
	);
}
