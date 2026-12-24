#include <RocketForgeInference/Agents/AgentModelConfig.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>
#include <RLGymCPP/BallPrediction/ProfiledObsBuilder.h>
#include <RocketForgeInference/Agents/AgentComponentRegistry.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Networks/Model.h>

#include <RLGymCPP/ActionParsers/ActionParser.h>
#include <RLGymCPP/Gamestates/GameState.h>
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>

using namespace RocketSim;
using namespace RLGC; // RLGymCPP

Agent::Agent()
{
	agentName = "agent";
	actionParserName = RocketForge::DEFAULT_ACTION_PARSER_NAME;
	gameMode = GameMode::SOCCAR;
	sharedHead.layerSizes = {256};
	sharedHead.addOutputLayer = false;
	policy.layerSizes = {256, 256, 256};
	critic.layerSizes = {256, 256, 256};
}

void Agent::ConfigureDenseNetwork(std::vector<int> sharedHeadLayers) {
	_presetObsBuilderName = RocketForge::DENSE_OBS_BUILDER_NAME;

	sharedHead = {};
	sharedHead.layerSizes = std::move(sharedHeadLayers);
	sharedHead.addOutputLayer = false;
	policy.layerSizes = critic.layerSizes = {256, 256, 256, 256, 256};
	ClearHeadEncoders();
}

void Agent::ConfigureEntityEncoder(RocketForge::Entity::EncoderPlan plan, std::vector<int> sharedHeadLayers) {
	plan.Validate();

	// A plan with input groups reads a custom layout, which only the bot's own builder produces.
	if (plan.input.groups.empty())
		_presetObsBuilderName = RocketForge::ENTITY_OBS_BUILDER_NAME;

	sharedHead = {};
	sharedHead.layerSizes = std::move(sharedHeadLayers);
	sharedHead.addOutputLayer = false;
	policy.layerSizes = critic.layerSizes = {256, 256, 256, 256};
	ClearHeadEncoders();

	if (sharedHead.IsValid())
		sharedHead.encoder = std::move(plan);
	else
		policy.encoder = critic.encoder = std::move(plan);
}

void Agent::ConfigureCustomEncoder(std::string name, nlohmann::json settings, std::vector<int> sharedHeadLayers) {
	// Empty braces make a null value, which is how a caller writes an encoder with no settings.
	if (settings.is_null())
		settings = nlohmann::json::object();
	if (!settings.is_object())
		throw std::invalid_argument("The settings of encoder \"" + name + "\" must be a JSON object");

	RocketForge::CustomEncoderConfig encoder{std::move(name), std::move(settings)};
	encoder.Shape();

	sharedHead = {};
	sharedHead.layerSizes = std::move(sharedHeadLayers);
	sharedHead.addOutputLayer = false;
	policy.layerSizes = critic.layerSizes = {256, 256, 256, 256};
	ClearHeadEncoders();

	if (sharedHead.IsValid())
		sharedHead.customEncoder = std::move(encoder);
	else
		policy.customEncoder = critic.customEncoder = std::move(encoder);
}

void Agent::ClearHeadEncoders() {
	for (RocketForge::PartialModelConfig* head : {&policy, &critic}) {
		head->encoder.reset();
		head->customEncoder.reset();
	}
}

std::string Agent::ObsBuilderName() const {
	if (!obsBuilderName.empty())
		return obsBuilderName;
	if (!_presetObsBuilderName.empty())
		return _presetObsBuilderName;
	return RocketForge::DEFAULT_OBS_BUILDER_NAME;
}

ObsBuilder* Agent::MakeObsBuilder() const
{
	return ObsBuilderRegistry::Create(ObsBuilderName(), *this).release();
}

int Agent::GetBallPredictionEngineVersion() const
{
	const int prediction = ballPredictionEngineVersion == 0 ? trainingEngineVersion : ballPredictionEngineVersion;
	if (!RocketSim::IsEngineVersion(trainingEngineVersion) || !RocketSim::IsEngineVersion(prediction))
		throw std::invalid_argument(
			agentName +
			": the training and ball-prediction simulators must be 2 or 3 for RocketSim, or an added engine's number (100 or more); got " +
			std::to_string(trainingEngineVersion) + " and " + std::to_string(prediction)
		);

	return prediction;
}

ObsBuilder* Agent::MakeConfiguredObsBuilder() const
{
	const RocketSim::EngineId prediction = RocketSim::EngineFromVersion(GetBallPredictionEngineVersion());

	ObsBuilder* obsBuilder = MakeObsBuilder();
	if (!obsBuilder)
		throw std::runtime_error("Agent " + agentName + " made no observation builder");

	return new ProfiledObsBuilder(obsBuilder, prediction);
}

int Agent::GetObsSize() const {
	if (maxTeamSize < 1)
		throw std::invalid_argument("Agent " + agentName + " needs a maxTeamSize of at least 1");

	if (GetStage() == RocketSimStage::UNINITIALIZED) {
		const bool silent = true;
		Init(CollisionMeshesFolder(), silent);
	}

	ArenaConfig arenaConfig = {};
	arenaConfig.engine = EngineFromVersion(trainingEngineVersion);
	std::unique_ptr<Arena> arena(Arena::Create(gameMode, arenaConfig));
	if (!arena)
		throw std::runtime_error("Cannot create an arena to measure the observation size of agent " + agentName);

	for (int i = 0; i < maxTeamSize; i++) {
		arena->AddCar(Team::BLUE, carConfig);
		arena->AddCar(Team::ORANGE, carConfig);
	}

	GameState gameState(arena.get());
	std::unique_ptr<ObsBuilder> obsBuilder(MakeConfiguredObsBuilder());
	obsBuilder->Reset(gameState);
	return static_cast<int>(obsBuilder->BuildObs(gameState.players[0], gameState).size());
}

int Agent::GetMaxBenchmarkTeamSize() const
{
	return maxTeamSize;
}

ActionParser* Agent::MakeActionParser() const
{
	const std::string name = actionParserName.empty() ? RocketForge::DEFAULT_ACTION_PARSER_NAME : actionParserName;
	return ActionParserRegistry::Create(name, *this).release();
}

std::unique_ptr<RocketForge::NetworkSet> Agent::MakeInferenceNetworks(int obsSize, int numActions, const c10::Device& device) const {
	RocketForge::NetworkSetConfig config;
	config.sharedHead = RocketForge::ResolveModelConfig(*this, sharedHead);
	config.policy = RocketForge::ResolveModelConfig(*this, policy);
	config.critic = RocketForge::ResolveModelConfig(*this, critic);
	config.addLayerNorm = addLayerNorm;
	config.gameMode = gameMode;

	return std::make_unique<RocketForge::NetworkSet>(config, RocketForge::NetworkShape{obsSize, numActions}, device);
}
 