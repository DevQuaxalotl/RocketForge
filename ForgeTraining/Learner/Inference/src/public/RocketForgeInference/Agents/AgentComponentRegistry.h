#pragma once

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>
#include <RocketForgeInference/Core/NamedRegistry.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

class Agent;

namespace RocketForge {
	/** The observation builder of an agent that neither chooses one nor calls a network helper. */
	inline constexpr const char* DEFAULT_OBS_BUILDER_NAME = "DefaultObsPadded";

	/** The builder Agent::ConfigureDenseNetwork prefers. */
	inline constexpr const char* DENSE_OBS_BUILDER_NAME = "AdvancedObsPadded";

	/** The builder Agent::ConfigureEntityEncoder prefers for the stock entity layout. */
	inline constexpr const char* ENTITY_OBS_BUILDER_NAME = "EntityObs";

	inline constexpr const char* DEFAULT_ACTION_PARSER_NAME = "DefaultAction";
}

using ObsBuilderFactory = std::function<std::unique_ptr<RLGC::ObsBuilder>(const Agent&)>;
using ActionParserFactory = std::function<std::unique_ptr<RLGC::ActionParser>(const Agent&)>;

/**
 * Registers an observation builder factory by the setup name saved with trained models.
 * Factories receive the selected Agent so custom obs builders can use saved settings.
 */
#define REGISTER_OBS_BUILDER(NAME, ...) ROCKETFORGE_REGISTER_NAMED(ObsBuilderRegistry, NAME, __VA_ARGS__)

/**
 * Registers an action parser factory by the setup name saved with trained models.
 * Factories receive the selected Agent so custom parsers can use saved settings.
 */
#define REGISTER_ACTION_PARSER(NAME, ...) ROCKETFORGE_REGISTER_NAMED(ActionParserRegistry, NAME, __VA_ARGS__)

/** The observation builders saved agent setups name, by the name each passed to REGISTER_OBS_BUILDER. */
class ObsBuilderRegistry : public RocketForge::NamedRegistry<ObsBuilderRegistry, ObsBuilderFactory> {
public:
	static constexpr const char* KIND = "obs builder";

	static std::vector<std::string> GetAvailableObsBuilders() { return Names(); }
};

/** The action parsers saved agent setups name, by the name each passed to REGISTER_ACTION_PARSER. */
class ActionParserRegistry : public RocketForge::NamedRegistry<ActionParserRegistry, ActionParserFactory> {
public:
	static constexpr const char* KIND = "action parser";

	static std::vector<std::string> GetAvailableActionParsers() { return Names(); }
};
