#pragma once

#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>

#include <filesystem>

namespace RocketForge::SimulationAnalysis
{
	/** Loads agent setup metadata from training_setup.json or a raw agent_setup JSON file. */
	RocketForge::AgentSetupSnapshot LoadAgentSetup(const std::filesystem::path& path);

	/** The minimum action probability that a training_setup.json recorded for sampling, or 0 when the file has none. */
	float LoadMinActionProbability(const std::filesystem::path& path);
}