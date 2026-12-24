#pragma once

#include <RocketForgeInference/Agents/Agent.h>

/** Inference-only RocketForge registration for the published Necto policy. */
class NectoAgent final : public Agent
{
public:
	NectoAgent();
	std::unique_ptr<Agent> Clone() const override { return std::make_unique<NectoAgent>(*this); }

	std::unique_ptr<RocketForge::NetworkSet> MakeInferenceNetworks(int obsSize, int numActions, const c10::Device& device) const override;
};

/** Inference-only RocketForge registration for the published Nexto policy. */
class NextoAgent final : public Agent
{
public:
	NextoAgent();
	std::unique_ptr<Agent> Clone() const override { return std::make_unique<NextoAgent>(*this); }

	std::unique_ptr<RocketForge::NetworkSet> MakeInferenceNetworks(int obsSize, int numActions, const c10::Device& device) const override;
};

/** Inference-only RocketForge registration for the published Element policy. */
class ElementAgent final : public Agent
{
public:
	ElementAgent();
	std::unique_ptr<Agent> Clone() const override { return std::make_unique<ElementAgent>(*this); }

	std::unique_ptr<RocketForge::NetworkSet> MakeInferenceNetworks(int obsSize, int numActions, const c10::Device& device) const override;
};
