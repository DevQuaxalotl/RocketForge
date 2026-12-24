#pragma once

#include <RocketForgeInference/Agents/BehaviorVersion.h>
#include <RocketForgeInference/Networks/CriticValueHeads.h>
#include <RocketForgeInference/Networks/ModelConfig.h>

#include <filesystem>
#include <memory>
#include <string>

namespace c10
{
	struct Device;
}

namespace RocketForge {
	class NetworkSet;
}

namespace RLGC
{
	class ObsBuilder;
	class ActionParser;
}

/**
 * A bot's fixed identity: what it observes, which actions it can take, its network shape, its tick timing and its simulator.
 * Every training stage trains the same Agent, and inference runs it unchanged,
 * so changing these settings on an existing build generally means starting a new build.
 * A bot subclasses Agent, sets these in its constructor and registers it with REGISTER_AGENT.
 * See Documentation/AddingABot.md.
 */
class Agent {
public:
	Agent();

	virtual ~Agent() = default;

	/**************** Settings ****************/

	/** Persisted: it names the bot's Models folder and metrics project, and feeds every segment's setup hash. */
	std::string agentName;

	/**
	 * The registered observation builder the bot chooses; empty leaves the choice to ObsBuilderName().
	 * A restored setup sets it, so a saved model keeps the builder it trained with.
	 */
	std::string obsBuilderName;

	/** The registered action parser, by the name saved with trained models. */
	std::string actionParserName;

	/**
	 * How the stock observation builders, action parsers and learner defaults behave (see BehaviorVersion.h).
	 * Leave it at the latest version: a restored setup sets it, so a saved model keeps the version its lineage started with.
	 */
	int behaviorVersion = RocketForge::LATEST_BEHAVIOR_VERSION;

	/**
	 * Simulator used for new training builds: 2 or 3 for RocketSim, or the id of an engine registered with REGISTER_SIM_ENGINE.
	 * Saved checkpoints retain their original simulator.
	 */
	int trainingEngineVersion = 3;

	/** Ball predictor: 0 follows trainingEngineVersion; an engine's number explicitly selects it. */
	int ballPredictionEngineVersion = 0;

	/**
	 * Ticks (at 120 Hz) between actions.
	 * Higher trains faster; lower reacts and inputs faster.
	 */
	int tickSkip = 8;

	/**
	 * Ticks between observing the state and applying the action inferred from it, from 0 to tickSkip.
	 * At 0, an action applies for the whole step after its observation.
	 * With a tickSkip of 8 and actionDelay of 7, the environment steps 7 ticks with the old actions,
	 * applies the new ones for the remaining tick, then gives rewards and builds the next observation.
	 * In RLBot, an action delay leaves time to make up the game's input delay; at 0, only useShadowArena's look-ahead can.
	 */
	int actionDelay = 0;

	/** The largest team the observation builder pads for. */
	int maxTeamSize = 1;

	/** Whether runtime inference observations need GameState::GetFutureBallState(). */
	bool useBallPrediction = false;

	/**
	 * Whether the RLBot runner reads each car through a simulator kept in step with the game.
	 * It reports jump and flip state as training's simulator does where the game's packets differ,
	 * and gives observations simulator state that packets don't carry.
	 * Only the runner reads it, and saved setups don't record it, so a model that has already trained can turn it on.
	 */
	bool useShadowArena = false;

	/** The networks' layers; the shared head, when it has layers or an encoder, feeds both the policy and the critic. */
	RocketForge::PartialModelConfig sharedHead, policy, critic;

	/** LayerNorm after each hidden layer of every network; networks have no setting of their own. */
	bool addLayerNorm = true;

	/** Default for networks without their own activation selection. */
	RocketForge::ModelActivationType modelActivationType = RocketForge::ModelActivationType::RELU;

	/** The mode the agent trains and plays in; each stage copies it into learnerConfig.gameMode. */
	RocketSim::GameMode gameMode;

	RocketSim::CarConfig carConfig = RocketSim::CAR_CONFIG_OCTANE;

	/** It changes the critic's checkpoint format, so it can't be changed on an existing build. */
	RocketForge::CriticValueHeads criticValueHeads = RocketForge::CriticValueHeads::Combined;

	/**
	 * Replaces sharedHead with the supplied dense layers, gives the policy and critic five 256-wide layers and no encoder,
	 * and prefers the padded dense observation builder unless obsBuilderName chooses another.
	 */
	void ConfigureDenseNetwork(std::vector<int> sharedHeadLayers = {});

	/**
	 * Replaces sharedHead with the supplied dense layers and gives the policy and critic four 256-wide layers.
	 * The plan goes on the shared head when it has layers, otherwise on both the policy and the critic.
	 * A plan for the stock entity layout (no input groups) prefers EntityObs unless obsBuilderName chooses another.
	 * Throws std::invalid_argument when the plan is invalid.
	 */
	void ConfigureEntityEncoder(RocketForge::Entity::EncoderPlan plan, std::vector<int> sharedHeadLayers = {});

	/**
	 * Like ConfigureEntityEncoder, for an encoder the bot registered with REGISTER_ENCODER and the settings that encoder reads.
	 * The encoder reads whatever the bot's observation builder writes, so choose the builder with obsBuilderName.
	 * The settings are a JSON object, and `{}` gives the encoder none.
	 * Throws std::invalid_argument when no encoder is registered under the name, the settings aren't an object, or it rejects them.
	 */
	void ConfigureCustomEncoder(std::string name, nlohmann::json settings, std::vector<int> sharedHeadLayers = {});

	/** The builder MakeObsBuilder creates: obsBuilderName when set, else a network helper's preference, else DefaultObsPadded. */
	std::string ObsBuilderName() const;

	/**************** Overridable ****************/

	/** The caller owns the result. Throws when no builder is registered under ObsBuilderName(). */
	virtual RLGC::ObsBuilder* MakeObsBuilder() const;

	/** The caller owns the result; an empty actionParserName means DefaultAction. Throws when no parser is registered under the name. */
	virtual RLGC::ActionParser* MakeActionParser() const;

	/**
	 * The observation width, measured by building one observation in a temporary arena.
	 * Initializes RocketSim when needed; throws when the arena or the observation builder can't be created.
	 */
	virtual int GetObsSize() const;

	/** Returns the largest symmetric team size eligible for model benchmarking. */
	virtual int GetMaxBenchmarkTeamSize() const;

	/** A subclass overrides this so the copy keeps its type. */
	virtual std::unique_ptr<Agent> Clone() const { return std::make_unique<Agent>(*this); }

	/**
	 * Opt-in hook called when training targets a specific game mode or max team size.
	 * Override to adjust observation builder, action parser, networks, or timing without registering a separate Agent class.
	 * The default does nothing.
	 */
	virtual void ConfigureForMode(RocketSim::GameMode /*targetMode*/, int /*targetMaxTeamSize*/) {}

	/** Constructs the policy models used by inference-only runtimes. */
	virtual std::unique_ptr<RocketForge::NetworkSet> MakeInferenceNetworks(int obsSize, int numActions, const c10::Device& device) const;

	/**************** Models and inference ****************/

	/**
	 * Where the bot's models live: its Models folder, or the folder holding a packaged policy.
	 * It locates the bot's builds and RLBot's default checkpoint.
	 * Code that loads a particular checkpoint passes that folder separately and leaves this unchanged.
	 */
	std::filesystem::path modelPath;

	/** True when the packaged policy can be evaluated but cannot be resumed for training. */
	bool inferenceOnly = false;

	/** Whether frozen-opponent inference should always choose the highest-logit action. */
	bool inferenceDeterministic = false;

	/** Wraps even custom observation builders with this agent's saved prediction settings. Throws when MakeObsBuilder returns null. */
	RLGC::ObsBuilder* MakeConfiguredObsBuilder() const;

	/** Resolves and validates the prediction engine independently of the match simulator. */
	int GetBallPredictionEngineVersion() const;

private:
	/** Leaves the policy and the critic without an encoder of either kind. */
	void ClearHeadEncoders();

	/** The builder a network helper prefers; obsBuilderName overrides it. */
	std::string _presetObsBuilderName;
};
