#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentComponentRegistry.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/AdvancedObsPadded.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>

namespace
{
	struct RegistryTestObsBuilder : RLGC::ObsBuilder
	{
		explicit RegistryTestObsBuilder(int maxTeamSize) : maxTeamSize(maxTeamSize) {}

		void Reset(const RLGC::GameState& initialState) override
		{
			resetCalled = true;
		}

		RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override
		{
			if (!resetCalled)
				throw std::runtime_error("test observation builder was not reset");
			return { static_cast<float>(maxTeamSize) };
		}

		int maxTeamSize;
		bool resetCalled = false;
	};

	struct RegistryTestActionParser : RLGC::ActionParser
	{
		explicit RegistryTestActionParser(int tickSkip) : tickSkip(tickSkip) {}

		RLGC::Action ParseAction(int actionIdx, const RLGC::Player& player, const RLGC::GameState& state) override
		{
			return {};
		}

		int GetActionAmount() override
		{
			return tickSkip;
		}

		int tickSkip;
	};

	void AssertObsBuilderResolves(Agent& agent, const std::string& obsBuilderName)
	{
		agent.obsBuilderName = obsBuilderName;
		std::unique_ptr<RLGC::ObsBuilder> obsBuilder(agent.MakeObsBuilder());
		ASSERT_TRUE(obsBuilder != nullptr);
	}

	void AssertActionParserResolves(Agent& agent, const std::string& actionParserName)
	{
		agent.actionParserName = actionParserName;
		std::unique_ptr<RLGC::ActionParser> actionParser(agent.MakeActionParser());
		ASSERT_TRUE(actionParser != nullptr);
	}
}

REGISTER_OBS_BUILDER("RegistryTestObs", [](const Agent& agent) {
	return std::make_unique<RegistryTestObsBuilder>(agent.maxTeamSize);
})

REGISTER_ACTION_PARSER("RegistryTestAction", [](const Agent& agent) {
	return std::make_unique<RegistryTestActionParser>(agent.tickSkip);
})

TEST(AgentComponentRegistry, CustomComponentsResolveFromSavedNames)
{
	Agent agent;
	agent.obsBuilderName = "RegistryTestObs";
	agent.actionParserName = "RegistryTestAction";
	agent.maxTeamSize = 3;
	agent.tickSkip = 6;

	std::unique_ptr<RLGC::ObsBuilder> obsBuilder(agent.MakeObsBuilder());
	auto* registryObs = dynamic_cast<RegistryTestObsBuilder*>(obsBuilder.get());
	ASSERT_TRUE(registryObs != nullptr);
	ASSERT_EQ(registryObs->maxTeamSize, 3);

	std::unique_ptr<RLGC::ActionParser> actionParser(agent.MakeActionParser());
	auto* registryAction = dynamic_cast<RegistryTestActionParser*>(actionParser.get());
	ASSERT_TRUE(registryAction != nullptr);
	ASSERT_EQ(registryAction->tickSkip, 6);
}

TEST(AgentComponentRegistry, DefaultNamesStillResolve)
{
	Agent agent;
	agent.obsBuilderName.clear();
	agent.actionParserName.clear();

	std::unique_ptr<RLGC::ObsBuilder> obsBuilder(agent.MakeObsBuilder());
	std::unique_ptr<RLGC::ActionParser> actionParser(agent.MakeActionParser());
	ASSERT_TRUE(obsBuilder != nullptr);
	ASSERT_TRUE(actionParser != nullptr);

	const std::vector<std::string> obsNames = ObsBuilderRegistry::GetAvailableObsBuilders();
	ASSERT_TRUE(std::find(obsNames.begin(), obsNames.end(), "DefaultObsPadded") != obsNames.end());
	ASSERT_TRUE(std::find(obsNames.begin(), obsNames.end(), "DefaultObs") != obsNames.end());
	ASSERT_TRUE(std::find(obsNames.begin(), obsNames.end(), "AdvancedObs") != obsNames.end());
	ASSERT_TRUE(std::find(obsNames.begin(), obsNames.end(), "AdvancedObsPadded") != obsNames.end());

	const std::vector<std::string> actionNames = ActionParserRegistry::GetAvailableActionParsers();
	ASSERT_TRUE(std::find(actionNames.begin(), actionNames.end(), "DefaultAction") != actionNames.end());
}

TEST(AgentComponentRegistry, GetObsSizeResetsBuilderBeforeFirstObservation)
{
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	Agent agent;
	agent.obsBuilderName = "RegistryTestObs";
	agent.maxTeamSize = 3;

	ASSERT_EQ(agent.GetObsSize(), 1);
}

TEST(AgentComponentRegistry, LinkedExampleBotComponentNamesResolve)
{
	std::unique_ptr<Agent> example = AgentRegistry::Create("example-agent");
	ASSERT_TRUE(example != nullptr);
	ASSERT_EQ(example->agentName, std::string("example-agent"));
	const bool usesAttention = example->sharedHead.HasEncoder() || example->policy.HasEncoder() || example->critic.HasEncoder();
	ASSERT_EQ(example->ObsBuilderName(), usesAttention ? "EntityObs" : "AdvancedObsPadded");
	ASSERT_EQ(example->actionParserName, std::string("DefaultAction"));

	AssertObsBuilderResolves(*example, example->ObsBuilderName());
	AssertActionParserResolves(*example, "DefaultAction");
}

TEST(AgentComponentRegistry, AChosenObsBuilderSurvivesTheNetworkHelpers) {
	Agent agent;
	ASSERT_EQ(agent.ObsBuilderName(), RocketForge::DEFAULT_OBS_BUILDER_NAME);

	agent.ConfigureDenseNetwork();
	ASSERT_EQ(agent.ObsBuilderName(), RocketForge::DENSE_OBS_BUILDER_NAME);

	agent.ConfigureEntityEncoder({.width = 32, .readout = {RocketForge::Entity::SelfToken{}}});
	ASSERT_EQ(agent.ObsBuilderName(), RocketForge::ENTITY_OBS_BUILDER_NAME);

	// A builder the bot chooses wins, in either order.
	agent.obsBuilderName = RocketForge::DEFAULT_OBS_BUILDER_NAME;
	agent.ConfigureDenseNetwork();
	ASSERT_EQ(agent.ObsBuilderName(), RocketForge::DEFAULT_OBS_BUILDER_NAME);
	agent.ConfigureEntityEncoder({.width = 32, .readout = {RocketForge::Entity::SelfToken{}}});
	ASSERT_EQ(agent.ObsBuilderName(), RocketForge::DEFAULT_OBS_BUILDER_NAME);
}

TEST(AgentComponentRegistry, ObsSizeNeedsATeamSize) {
	Agent agent;
	agent.maxTeamSize = 0;

	ASSERT_THROW(agent.GetObsSize(), std::invalid_argument);
}

TEST(AgentComponentRegistry, UnknownNamesThrow)
{
	Agent agent;
	agent.obsBuilderName = "MissingObsForRegistryTest";
	agent.actionParserName = "MissingActionForRegistryTest";

	bool sawObsThrow = false;
	try
	{
		std::unique_ptr<RLGC::ObsBuilder> obsBuilder(agent.MakeObsBuilder());
	}
	catch (const std::runtime_error& e)
	{
		sawObsThrow = std::string(e.what()).find("Unknown obs builder") != std::string::npos;
	}
	ASSERT_TRUE(sawObsThrow);

	bool sawActionThrow = false;
	try
	{
		std::unique_ptr<RLGC::ActionParser> actionParser(agent.MakeActionParser());
	}
	catch (const std::runtime_error& e)
	{
		sawActionThrow = std::string(e.what()).find("Unknown action parser") != std::string::npos;
	}
	ASSERT_TRUE(sawActionThrow);
}

TEST(AgentComponentRegistry, StockComponentsFollowTheBehaviorVersion) {
	for (const int version : {RocketForge::FIRST_BEHAVIOR_VERSION, RocketForge::BEHAVIOR_VERSION_2}) {
		SCOPED_TRACE(version);
		Agent agent;
		agent.behaviorVersion = version;
		const bool version1 = version == RocketForge::FIRST_BEHAVIOR_VERSION;

		agent.obsBuilderName = RocketForge::DEFAULT_OBS_BUILDER_NAME;
		const std::unique_ptr<RLGC::ObsBuilder> defaultObs(agent.MakeObsBuilder());
		ASSERT_TRUE(dynamic_cast<RLGC::DefaultObsPadded*>(defaultObs.get()) != nullptr);
		EXPECT_EQ(dynamic_cast<RLGC::DefaultObsPaddedV1*>(defaultObs.get()) != nullptr, version1);

		agent.obsBuilderName = RocketForge::DENSE_OBS_BUILDER_NAME;
		const std::unique_ptr<RLGC::ObsBuilder> denseObs(agent.MakeObsBuilder());
		ASSERT_TRUE(dynamic_cast<RLGC::AdvancedObsPadded*>(denseObs.get()) != nullptr);
		EXPECT_EQ(dynamic_cast<RLGC::AdvancedObsPaddedV1*>(denseObs.get()) != nullptr, version1);

		agent.actionParserName = RocketForge::DEFAULT_ACTION_PARSER_NAME;
		const std::unique_ptr<RLGC::ActionParser> actionParser(agent.MakeActionParser());
		ASSERT_TRUE(dynamic_cast<RLGC::DefaultAction*>(actionParser.get()) != nullptr);
		EXPECT_EQ(dynamic_cast<RLGC::DefaultActionV1*>(actionParser.get()) != nullptr, version1);
	}
}
