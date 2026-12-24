#pragma once

#include "Agent.h"

#include <RocketForgeInference/Core/NamedRegistry.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

/**
 * Registers an agent type with the AgentRegistry.
 * Agent files build as OBJECT libraries that CMake links into each executable,
 * so the registration runs even when nothing references the agent.
 * Keep the registration in the agent's .cpp file.
 */
#define REGISTER_AGENT(NAME, TYPE) ROCKETFORGE_REGISTER_NAMED(AgentRegistry, NAME, []() { return std::make_unique<TYPE>(); })

using AgentFactory = std::function<std::unique_ptr<Agent>()>;

/** The registered agents, by the name each passed to REGISTER_AGENT. */
class AgentRegistry : public RocketForge::NamedRegistry<AgentRegistry, AgentFactory> {
public:
	static constexpr const char* KIND = "agent";

	static std::vector<std::string> GetAvailableAgents() { return Names(); }
};
