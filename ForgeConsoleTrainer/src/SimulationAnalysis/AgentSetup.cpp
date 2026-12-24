#include "AgentSetup.h"

#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <algorithm>
#include <optional>

namespace RocketForge::SimulationAnalysis
{
	AgentSetupSnapshot LoadAgentSetup(const std::filesystem::path& path)
	{
		auto setup = LoadModelAgentSetup(path);
		if (!setup)
			throw std::runtime_error("No agent setup in " + path.string());
		return *setup;
	}

	float LoadMinActionProbability(const std::filesystem::path& path) {
		const std::optional<TrainingSetupSnapshot> setup = LoadTrainingSetupSnapshot(path);
		if (!setup)
			return 0;

		const auto recorded = std::ranges::find_if(setup->hyperparameters, [](const TrainingSetupParameter& parameter) {
			return parameter.group == "Training" && parameter.name == "Min Action Probability";
		});

		if (recorded == setup->hyperparameters.end())
			return 0;

		float probability = 0;
		if (!TryParseOverrideFloat(recorded->value, probability))
			throw std::runtime_error("Can't read Min Action Probability \"" + recorded->value + "\" in " + path.string());

		return probability;
	}
}