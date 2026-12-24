
#include "ExampleAgent.h"

#include <RocketForgeInference/Agents/AgentRegistry.h>

// Required for Agent to be selectable by executables
REGISTER_AGENT("example-agent", ExampleTrainingAgent)

ExampleTrainingAgent::ExampleTrainingAgent()
{
	agentName = "example-agent";

	// These are the defaults for new training builds; RLBot and Model Benchmark restore each policy's saved setup.

	/**************** Simulation ****************/

	// RocketSim v3 needs Rust to build (see tools/setup/install_rust); 2 trains on RocketSim v2, which doesn't.
	// A prediction engine of 0 follows the training engine.
	trainingEngineVersion = 3;
	ballPredictionEngineVersion = 0;

	/**************** Action timing ****************/

	// Ticks (at 120 Hz) per action: 8 = 15 actions per second.
	// actionDelay is how many ticks the previous action still holds after a new one is decided; 0 applies the new one at once.
	// Changing either on an existing build changes what the trained policy sees and does.
	tickSkip = 8;
	actionDelay = 0;

	/**************** Team size ****************/

	// Up to 3v3; keep it in step with weightedTeamSizes and EXAMPLE_COMPAT_INFO.minAgentTeamSize in ExampleTrainingPlan.cpp.
	// The padded obs builder adapts to it, but changing it on an existing build requires a new build.
	maxTeamSize = 3;

	/**************** Networks ****************/

	using namespace RocketForge::Entity;
	using enum Tokens;

	// Both networks read the entity observation: the controlled car, the ball and the other cars as tokens.
	// Each has its own encoder, so there's no shared head.
	obsBuilderName = "EntityObs";
	sharedHead = {};

	// The six big pads share one token, which keeps a 3v3 read of every token within the fused read's eight-token fast path.
	// The small pads are left out, and the controlled car's token drops its pad values.
	const TokenInput input{.bigPadTokens = true};

	// The policy refines the controlled car's query three times against the original embeddings, reading the pads only the first time.
	// Each read is followed by a 1024-wide feed-forward network; widening it costs far less than adding a block.
	policy.encoder = EncoderPlan{
		.input = input,
		.width = 160,
		.layers =
			{
				CrossAttention{Self, InputEntitiesAndPads, 5},
				FeedForward{Self, 1024},
				Repeat(2, {CrossAttention{Self, InputEntities, 5}, FeedForward{Self, 1024}}),
				Normalize{Self},
			},
		.readout = {SelfToken{}},
	};
	policy.layerSizes = {256};

	// The main and goal critics share this encoder and the first dense layer, then train separate heads.
	// Documentation/Internals/CriticArchitectureValidation.md records the held-out fits and training cost.
	critic.encoder = EncoderPlan{
		.input = input,
		.width = 160,
		.layers =
			{
				CrossAttention{Self, InputEntitiesAndPads, 5},
				FeedForward{Self, 1024},
				CrossAttention{Self, InputEntities, 5},
				FeedForward{Self, 1024},
				Normalize{Self},
			},
		.readout = {SelfToken{}},
	};
	critic.layerSizes = {256, 256};

	// The policy and critic can each override this default with activationType.
	modelActivationType = RocketForge::ModelActivationType::SWIGLU;

	addLayerNorm = true;

	/**************** Model files ****************/

#ifdef EXAMPLE_AGENT_MODELS_PATH
	modelPath = std::filesystem::path(EXAMPLE_AGENT_MODELS_PATH).make_preferred();
#endif
}
