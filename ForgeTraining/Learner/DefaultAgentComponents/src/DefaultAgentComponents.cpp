#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentComponentRegistry.h>
#include <RocketForgeInference/Agents/BehaviorVersion.h>

#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/AdvancedObs.h>
#include <RLGymCPP/ObsBuilders/AdvancedObsPadded.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>

REGISTER_OBS_BUILDER(RocketForge::ENTITY_OBS_BUILDER_NAME, [](const Agent& agent) {
	return std::make_unique<RocketForge::EntityObs>(agent.maxTeamSize);
})

REGISTER_OBS_BUILDER(RocketForge::DEFAULT_OBS_BUILDER_NAME, [](const Agent& agent) {
	return RocketForge::MakeForBehaviorVersion<RLGC::DefaultObsPadded, RLGC::DefaultObsPaddedV1>(agent.behaviorVersion, agent.maxTeamSize);
})

REGISTER_OBS_BUILDER("DefaultObs", [](const Agent&) {
	return std::make_unique<RLGC::DefaultObs>();
})

REGISTER_OBS_BUILDER("AdvancedObs", [](const Agent&) {
	return std::make_unique<RLGC::AdvancedObs>();
})

REGISTER_OBS_BUILDER(RocketForge::DENSE_OBS_BUILDER_NAME, [](const Agent& agent) {
	return RocketForge::MakeForBehaviorVersion<RLGC::AdvancedObsPadded, RLGC::AdvancedObsPaddedV1>(
		agent.behaviorVersion,
		agent.maxTeamSize
	);
})

REGISTER_ACTION_PARSER(RocketForge::DEFAULT_ACTION_PARSER_NAME, [](const Agent& agent) {
	return RocketForge::MakeForBehaviorVersion<RLGC::DefaultAction, RLGC::DefaultActionV1>(agent.behaviorVersion);
})
