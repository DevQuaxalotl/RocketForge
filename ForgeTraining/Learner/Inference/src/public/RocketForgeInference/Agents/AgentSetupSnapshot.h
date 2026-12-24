#pragma once

#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeInference/Networks/CriticValueHeads.h>
#include <nlohmann/json.hpp>
#include <RocketSim/Engine.h>

#include <optional>
#include <string>
#include <vector>

namespace RocketSim
{
	void SerializeFields(RocketForge::JsonArchive& ar, Vec& vec);
	void SerializeFields(RocketForge::JsonArchive& ar, WheelPairConfig& config);
}

namespace RocketForge
{
	/** Serializable subset of RocketForge::PartialModelConfig used by Agent setup metadata. */
	struct PartialModelConfigSnapshot
	{
		std::vector<int> layerSizes;

		/**
		 * A head saved without activation_type loads as ReLU, the activation such heads trained with before it was saved;
		 * the save converter writes the key for every head with a network.
		 */
		std::optional<RocketForge::ModelActivationType> activationType = RocketForge::ModelActivationType::RELU;

		/** Agent::addLayerNorm, repeated in every head: setup hashes cover the key, so it stays. */
		bool addLayerNorm = true;

		bool addOutputLayer = true;
		std::optional<RocketForge::Entity::EncoderPlan> encoder;
		std::optional<RocketForge::CustomEncoderConfig> customEncoder;
		bool denseNormAffine = true;

		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** Public Agent configuration that affects training and inference compatibility. */
	struct AgentSetupSnapshot
	{
		std::string agentName;
		std::string obsBuilderName;
		std::string actionParserName;
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;
		RocketSim::CarConfig carConfig = RocketSim::CAR_CONFIG_OCTANE;
		int tickSkip = 8;
		int actionDelay = 7;
		int maxTeamSize = 1;

		/** Agent::behaviorVersion; a setup saved without one predates versions and is version 1. */
		int behaviorVersion = RocketForge::FIRST_BEHAVIOR_VERSION;

		/** Zero means legacy metadata; resolve against the enclosing training snapshot. */
		int trainingEngineVersion = 0;
		int ballPredictionEngineVersion = 0;
		bool useBallPrediction = false;
		bool addLayerNorm = true;
		RocketForge::ModelActivationType activationType = RocketForge::ModelActivationType::SWIGLU;
		PartialModelConfigSnapshot sharedHead;
		PartialModelConfigSnapshot policy;
		PartialModelConfigSnapshot critic;
		RocketForge::CriticValueHeads criticValueHeads = RocketForge::CriticValueHeads::Combined;

		void Serialize(RocketForge::JsonArchive& ar);
	};

	/**
	 * Resolves legacy settings using recorded training provenance (unknown historical runs use v2).
	 * Throws when the setup and `recordedEngine` both name a training engine and they differ.
	 */
	void ResolveAgentSimulation(AgentSetupSnapshot& setup, int recordedEngine = 0);

	/**
	 * Training engine, then the prediction engine when it differs.
	 * Every observation builder steps the predictor, even with useBallPrediction off.
	 */
	std::vector<RocketSim::EngineId> RequiredEngines(const AgentSetupSnapshot& setup);

	/** True when any JSON load error is on a simulator field (a key ending in engine_version). */
	bool HasEngineFieldError(const std::vector<JsonError>& loadErrors);

	/** True for unreadable or unsupported saved network architecture fields. */
	bool HasArchitectureFieldError(const std::vector<JsonError>& loadErrors);

	/** Locates the setup beside inference weights or in the owning RocketForge segment; empty when there is none. */
	std::filesystem::path FindModelSetupFile(const std::filesystem::path& modelFolder);

	/**
	 * Reads a standalone agent setup or the agent_setup inside a training snapshot, with its simulators resolved.
	 * A training snapshot's setup takes the tick skip and action delay the model trained at.
	 * Empty for a training snapshot without an agent setup.
	 * Throws std::runtime_error when the file can't be read or its setup or engine version is invalid.
	 */
	std::optional<AgentSetupSnapshot> LoadModelAgentSetup(const std::filesystem::path& path);

	/**
	 * Copies what a lineage keeps from its first segment, the simulator, the ball predictor and the behaviour version,
	 * preserving the rest of the destination setup.
	 */
	void CopyAgentLineage(AgentSetupSnapshot& destination, const AgentSetupSnapshot& source);

	// The training snapshot's names for the timing a stage trained at.
	inline constexpr const char* TIMING_PARAMETER_GROUP = "Environment";
	inline constexpr const char* TICK_SKIP_PARAMETER = "Tick Skip";
	inline constexpr const char* ACTION_DELAY_PARAMETER = "Action Delay";

	/**
	 * Sets the tick skip or action delay a model trained at from one of its training snapshot's parameters.
	 * Any other parameter changes nothing.
	 * A stage can override its agent's timing, so the snapshot's agent setup may hold the agent's defaults instead.
	 * Throws std::runtime_error when the value isn't a valid tick skip or action delay.
	 */
	void ApplyTrainedTiming(AgentSetupSnapshot& setup, const std::string& group, const std::string& name, const std::string& value);

	/** One saved-vs-current Agent setup change. */
	struct AgentSetupDiff
	{
		std::string field;
		std::string savedValue;
		std::string currentValue;
	};

	/** Captures public Agent configuration, excluding modelPath and the inference flags. */
	AgentSetupSnapshot CaptureAgentSetupSnapshot(const Agent& agent);

	/** Applies a previously captured setup to an Agent instance before stage construction. */
	void ApplyAgentSetupSnapshot(Agent& agent, const AgentSetupSnapshot& snapshot);

	/** Returns display-ready saved -> current Agent setup differences. */
	std::vector<AgentSetupDiff> DiffAgentSetupSnapshots(const AgentSetupSnapshot& saved, const AgentSetupSnapshot& current);

	/** Returns true when two Agent setup snapshots have no tracked differences. */
	bool SameAgentSetupSnapshot(const AgentSetupSnapshot& a, const AgentSetupSnapshot& b);

	/** The JSON saved as agent_setup.json and inside training snapshots. */
	nlohmann::json AgentSetupSnapshotToJson(const AgentSetupSnapshot& snapshot);

	/** The JSON a training setup hash covers: the saved JSON, with no activation on output-only heads. */
	nlohmann::json AgentSetupSnapshotToHashJson(const AgentSetupSnapshot& snapshot);

	/** Empty when j isn't an object or any field fails to load, including a setup in an older save format. */
	std::optional<AgentSetupSnapshot> AgentSetupSnapshotFromJson(const nlohmann::json& j);
}
