#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/EntityObs/EntityObsLayout.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>

using nlohmann::json;

namespace {
	int ParseTimingValue(const std::string& name, const std::string& value, int minimum) {
		int parsed = 0;
		const char* end = value.data() + value.size();
		const auto [parsedEnd, error] = std::from_chars(value.data(), end, parsed);
		if (error != std::errc() || parsedEnd != end || parsed < minimum)
			throw std::runtime_error("The training setup's " + name + " \"" + value + "\" isn't valid");

		return parsed;
	}

	void SerializeActivationOverride(
		RocketForge::JsonArchive& ar,
		const char* key,
		std::optional<RocketForge::ModelActivationType>& value
	) {
		if (ar.IsLoading() && ar.Contains(key)) {
			const auto& raw = ar.RawLoad()->at(key);

			if (!raw.is_null() &&
				(!raw.is_number_integer() || raw < 0 || raw > static_cast<int>(RocketForge::ModelActivationType::SWIGLU))) {
				ar.FieldError(key, "unknown model activation");
				return;
			}
		}

		ar.Field(key, value);
	}
}

namespace RocketSim
{
	void SerializeFields(RocketForge::JsonArchive& ar, Vec& vec) {
		ar.Field("x", vec.x);
		ar.Field("y", vec.y);
		ar.Field("z", vec.z);
		ar.Field("w", vec._w);
	}

	void SerializeFields(RocketForge::JsonArchive& ar, WheelPairConfig& config) {
		ar.Field("wheel_radius", config.wheelRadius);
		ar.Field("suspension_rest_length", config.suspensionRestLength);
		ar.Field("connection_point_offset", config.connectionPointOffset);
	}
}

namespace RocketForge
{
	namespace
	{
		std::string FormatBool(bool value)
		{
			return value ? "true" : "false";
		}

		bool NearlyEqual(float a, float b)
		{
			return std::fabs(a - b) <= 0.0001f;
		}

		bool SameVec(const RocketSim::Vec& a, const RocketSim::Vec& b)
		{
			return NearlyEqual(a.x, b.x)
				&& NearlyEqual(a.y, b.y)
				&& NearlyEqual(a.z, b.z)
				&& NearlyEqual(a._w, b._w);
		}

		bool SameWheelPairConfig(const RocketSim::WheelPairConfig& a, const RocketSim::WheelPairConfig& b)
		{
			return NearlyEqual(a.wheelRadius, b.wheelRadius)
				&& NearlyEqual(a.suspensionRestLength, b.suspensionRestLength)
				&& SameVec(a.connectionPointOffset, b.connectionPointOffset);
		}
		
		bool SameCarConfig(const RocketSim::CarConfig& a, const RocketSim::CarConfig& b)
		{
			return SameVec(a.hitboxSize, b.hitboxSize)
				&& SameVec(a.hitboxPosOffset, b.hitboxPosOffset)
				&& SameWheelPairConfig(a.frontWheels, b.frontWheels)
				&& SameWheelPairConfig(a.backWheels, b.backWheels)
				&& a.threeWheels == b.threeWheels
				&& NearlyEqual(a.dodgeDeadzone, b.dodgeDeadzone);
		}

		std::string FormatLayers(const std::vector<int>& layerSizes)
		{
			if (layerSizes.empty())
				return "[]";

			std::ostringstream out;
			out << "[";
			for (size_t i = 0; i < layerSizes.size(); ++i) {
				if (i > 0)
					out << ", ";
				out << layerSizes[i];
			}
			out << "]";
			return out.str();
		}

		std::string FormatGameMode(RocketSim::GameMode mode)
		{
			switch (mode) {
			case RocketSim::GameMode::SOCCAR: return "soccar";
			case RocketSim::GameMode::HOOPS: return "hoops";
			case RocketSim::GameMode::HEATSEEKER: return "heatseeker";
			case RocketSim::GameMode::SNOWDAY: return "snowday";
			case RocketSim::GameMode::DROPSHOT: return "dropshot";
			case RocketSim::GameMode::THE_VOID: return "void";
			default: return std::to_string(static_cast<int>(mode));
			}
		}

		struct CarPreset {
			const char* name;
			const RocketSim::CarConfig* config;
		};

		// The names are saved in agent setups.
		const CarPreset CAR_PRESETS[] = {
			{"Octane", &RocketSim::CAR_CONFIG_OCTANE},
			{"Dominus", &RocketSim::CAR_CONFIG_DOMINUS},
			{"Plank", &RocketSim::CAR_CONFIG_PLANK},
			{"Breakout", &RocketSim::CAR_CONFIG_BREAKOUT},
			{"Hybrid", &RocketSim::CAR_CONFIG_HYBRID},
			{"Merc", &RocketSim::CAR_CONFIG_MERC},
			{"Psyclops", &RocketSim::CAR_CONFIG_PSYCLOPS},
		};

		// RocketSim's name for the Plank hitbox, read but never written.
		constexpr const char* PLANK_ALIAS = "batmobile";

		constexpr const char* CUSTOM_CAR_NAME = "Custom";

		std::string FormatCarConfig(const RocketSim::CarConfig& config)
		{
			for (const CarPreset& preset : CAR_PRESETS) {
				if (SameCarConfig(config, *preset.config))
					return preset.name;
			}

			return CUSTOM_CAR_NAME;
		}

		template <typename E>
		std::string FormatEnum(E value, const RocketForge::EnumNames<E>& names) {
			if (const auto* name = names.NameOf(value))
				return name;
			return std::to_string(static_cast<int>(value));
		}

		std::string FormatActivationType(std::optional<RocketForge::ModelActivationType> type) {
			return type ? FormatEnum(*type, RocketForge::MODEL_ACTIVATION_NAMES) : "Inherit";
		}

		std::string NormalizePresetName(std::string text)
		{
			text.erase(
				std::remove_if(text.begin(), text.end(), [](unsigned char c) {
					return c == '_' || c == '-' || std::isspace(c);
				}),
				text.end());
			std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
				return static_cast<char>(std::tolower(c));
			});
			return text;
		}

		/** Empty when the name isn't a preset; case, spaces, hyphens and underscores don't matter. */
		std::optional<RocketSim::CarConfig> CarConfigFromPresetName(const std::string& name) {
			const std::string normalized = NormalizePresetName(name);
			if (normalized == PLANK_ALIAS)
				return RocketSim::CAR_CONFIG_PLANK;

			for (const CarPreset& preset : CAR_PRESETS) {
				if (normalized == NormalizePresetName(preset.name))
					return *preset.config;
			}

			return std::nullopt;
		}

		void SerializeCarConfigFields(RocketForge::JsonArchive& ar, RocketSim::CarConfig& config) {
			ar.Field("hitbox_size", config.hitboxSize, RocketSim::Vec{});
			ar.Field("hitbox_pos_offset", config.hitboxPosOffset, RocketSim::Vec{});
			ar.Field("front_wheels", config.frontWheels, RocketSim::WheelPairConfig{});
			ar.Field("back_wheels", config.backWheels, RocketSim::WheelPairConfig{});
			ar.Field("three_wheels", config.threeWheels, false);
			ar.Field("dodge_deadzone", config.dodgeDeadzone, 0.5f);
		}

		PartialModelConfigSnapshot CapturePartialModelConfig(const RocketForge::PartialModelConfig& config, bool addLayerNorm) {
			PartialModelConfigSnapshot snapshot = {};
			snapshot.encoder = config.encoder;
			snapshot.customEncoder = config.customEncoder;
			snapshot.denseNormAffine = config.denseNormAffine;
			snapshot.layerSizes = config.layerSizes;
			snapshot.activationType = config.activationType;
			snapshot.addLayerNorm = addLayerNorm;
			snapshot.addOutputLayer = config.addOutputLayer;
			return snapshot;
		}

		RocketForge::PartialModelConfig ToPartialModelConfig(const PartialModelConfigSnapshot& snapshot) {
			RocketForge::PartialModelConfig config = {};
			config.encoder = snapshot.encoder;
			config.customEncoder = snapshot.customEncoder;
			config.denseNormAffine = snapshot.denseNormAffine;
			config.layerSizes = snapshot.layerSizes;
			config.activationType = snapshot.activationType;
			config.addOutputLayer = snapshot.addOutputLayer;
			return config;
		}

		std::string FormatEncoder(const PartialModelConfigSnapshot& head) {
			if (head.encoder)
				return head.encoder->Identity();
			return head.customEncoder ? head.customEncoder->Identity() : "None";
		}

		void AddDiff(
			std::vector<AgentSetupDiff>& diffs,
			const std::string& field,
			const std::string& savedValue,
			const std::string& currentValue
		) {
			if (savedValue == currentValue)
				return;

			diffs.push_back({ field, savedValue, currentValue });
		}

		/**
		 * The per-head layer norm repeats the agent's, which DiffAgentSetupSnapshots compares once.
		 * Activations are compared as each head trains, so a head that names the agent's default matches one that inherits it;
		 * the save converter names every head's activation.
		 */
		void AddPartialModelConfigDiffs(
			std::vector<AgentSetupDiff>& diffs,
			const std::string& prefix,
			const PartialModelConfigSnapshot& saved,
			RocketForge::ModelActivationType savedDefaultActivation,
			const PartialModelConfigSnapshot& current,
			RocketForge::ModelActivationType currentDefaultActivation
		) {
			AddDiff(diffs, prefix + " Layers", FormatLayers(saved.layerSizes), FormatLayers(current.layerSizes));

			AddDiff(diffs, prefix + " Encoder", FormatEncoder(saved), FormatEncoder(current));

			if (!saved.layerSizes.empty() || !current.layerSizes.empty())
				AddDiff(
					diffs,
					prefix + " Activation",
					FormatActivationType(saved.activationType.value_or(savedDefaultActivation)),
					FormatActivationType(current.activationType.value_or(currentDefaultActivation))
				);

			AddDiff(diffs, prefix + " Dense Norm Affine", FormatBool(saved.denseNormAffine), FormatBool(current.denseNormAffine));
			AddDiff(diffs, prefix + " Output Layer", FormatBool(saved.addOutputLayer), FormatBool(current.addOutputLayer));
		}
	}

	void PartialModelConfigSnapshot::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("layer_sizes", layerSizes);
		SerializeActivationOverride(ar, "activation_type", activationType);
		ar.Field("add_layer_norm", addLayerNorm);
		ar.Field("add_output_layer", addOutputLayer);

		// Setup hashes cover this JSON, so a key added later is written only away from its default to keep existing hashes.
		if (ar.IsLoading() || !denseNormAffine)
			ar.Field("dense_norm_affine", denseNormAffine, true);

		if (ar.IsLoading())
			encoder.reset();

		// Models built with the original fixed-shape attention encoder saved this key. That encoder no longer exists.
		if (ar.IsLoading() && ar.Contains("attention_passes") && ar.RawLoad()->at("attention_passes") != 0)
			ar.FieldError("attention_passes", "this model uses the removed entity attention encoder; rebuild it with an encoder plan");

		if (encoder || ar.Contains("encoder")) {
			if (ar.IsLoading() && !ar.RawLoad()->at("encoder").is_object())
				ar.FieldError("encoder", "expected an encoder object");
			ar.Field("encoder", encoder);
		}

		if (ar.IsLoading())
			customEncoder.reset();

		// Only a network with a custom encoder has the key, so every other setup keeps its hash.
		if (customEncoder || ar.Contains("custom_encoder")) {
			if (ar.IsLoading() && !ar.RawLoad()->at("custom_encoder").is_object())
				ar.FieldError("custom_encoder", "expected a custom encoder object");
			ar.Field("custom_encoder", customEncoder);
		}

		if (ar.IsLoading() && encoder && customEncoder)
			ar.FieldError("custom_encoder", "a network has an encoder plan or a custom encoder, not both");
	}

	void AgentSetupSnapshot::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("agent_name", agentName);
		ar.RequiredField("obs_builder", obsBuilderName);
		ar.RequiredField("action_parser", actionParserName);
		ar.EnumIntField("game_mode", gameMode, RocketSim::GameMode::THE_VOID);

		if (ar.IsSaving()) {
			const std::string preset = FormatCarConfig(carConfig);

			if (preset != CUSTOM_CAR_NAME) {
				(*ar.Raw())["car_config"] = preset;
			} else {
				RocketForge::JsonArchive carScope = ar.Child("car_config");
				SerializeCarConfigFields(carScope, carConfig);
			}
		} else if (ar.Contains("car_config") && ar.RawLoad()->at("car_config").is_string()) {
			const std::string name = ar.RawLoad()->at("car_config").get<std::string>();
			if (const std::optional<RocketSim::CarConfig> preset = CarConfigFromPresetName(name))
				carConfig = *preset;
			else
				ar.FieldError("car_config", "unknown car preset '" + name + "'");
		} else {
			RocketForge::JsonArchive carScope = ar.Child("car_config");
			SerializeCarConfigFields(carScope, carConfig);
		}

		ar.Field("tick_skip", tickSkip);
		ar.Field("action_delay", actionDelay);
		ar.Field("max_team_size", maxTeamSize);
		ar.Field("behavior_version", behaviorVersion);

		const bool knownVersion =
			behaviorVersion >= RocketForge::FIRST_BEHAVIOR_VERSION && behaviorVersion <= RocketForge::LATEST_BEHAVIOR_VERSION;
		if (ar.IsLoading() && !knownVersion)
			ar.FieldError(
				"behavior_version",
				"version " + std::to_string(behaviorVersion) + " is unknown to this build, which knows versions " +
					std::to_string(RocketForge::FIRST_BEHAVIOR_VERSION) + " to " + std::to_string(RocketForge::LATEST_BEHAVIOR_VERSION)
			);

		ar.Field("training_engine_version", trainingEngineVersion);
		ar.Field("ball_prediction_engine_version", ballPredictionEngineVersion);
		ar.Field("use_ball_prediction", useBallPrediction);
		ar.Field("add_layer_norm", addLayerNorm);

		// Without it the setup predates per-model activations, which only the save converter reads.
		if (ar.IsLoading() && !ar.Contains("default_activation"))
			ar.FieldError("default_activation", "missing; the setup is in an older save format");

		ar.EnumField("default_activation", activationType, RocketForge::MODEL_ACTIVATION_NAMES);
		ar.Field("shared_head", sharedHead);
		ar.Field("policy", policy);
		ar.Field("critic", critic);

		// Setup hashes cover this JSON, so the combined critic, which every older setup has, writes nothing.
		if (ar.IsLoading() || criticValueHeads != RocketForge::CriticValueHeads::Combined)
			ar.EnumField("critic_value_heads", criticValueHeads, RocketForge::CRITIC_VALUE_HEADS_NAMES);

		// The save converter rewrites this key as critic_value_heads.
		if (ar.IsLoading() && ar.Contains("decomposed_critic"))
			ar.FieldError("decomposed_critic", "replaced by critic_value_heads; the setup is in an older save format");
	}

	AgentSetupSnapshot CaptureAgentSetupSnapshot(const Agent& agent)
	{
		AgentSetupSnapshot snapshot = {};
		snapshot.agentName = agent.agentName;
		snapshot.obsBuilderName = agent.ObsBuilderName();
		snapshot.actionParserName = agent.actionParserName;
		snapshot.gameMode = agent.gameMode;
		snapshot.carConfig = agent.carConfig;
		snapshot.tickSkip = agent.tickSkip;
		snapshot.actionDelay = agent.actionDelay;
		snapshot.maxTeamSize = agent.maxTeamSize;
		snapshot.behaviorVersion = agent.behaviorVersion;
		snapshot.trainingEngineVersion = agent.trainingEngineVersion;
		snapshot.ballPredictionEngineVersion = agent.GetBallPredictionEngineVersion();
		snapshot.useBallPrediction = agent.useBallPrediction;
		snapshot.addLayerNorm = agent.addLayerNorm;
		snapshot.activationType = agent.modelActivationType;
		snapshot.sharedHead = CapturePartialModelConfig(agent.sharedHead, agent.addLayerNorm);
		snapshot.policy = CapturePartialModelConfig(agent.policy, agent.addLayerNorm);
		snapshot.critic = CapturePartialModelConfig(agent.critic, agent.addLayerNorm);
		snapshot.criticValueHeads = agent.criticValueHeads;
		return snapshot;
	}

	void ResolveAgentSimulation(AgentSetupSnapshot& setup, int recordedEngine)
	{
		if (setup.trainingEngineVersion != 0 && recordedEngine != 0 && setup.trainingEngineVersion != recordedEngine)
			throw std::runtime_error(
				"Saved setup is contradictory: its agent trained on " + RocketSim::EngineDisplayName(setup.trainingEngineVersion) +
				" but the snapshot records " + RocketSim::EngineDisplayName(recordedEngine)
			);

		if (setup.trainingEngineVersion == 0)
			setup.trainingEngineVersion = recordedEngine == 0 ? 2 : recordedEngine;

		if (setup.ballPredictionEngineVersion == 0)
			setup.ballPredictionEngineVersion = setup.trainingEngineVersion;

		if (!RocketSim::IsEngineVersion(setup.trainingEngineVersion) || !RocketSim::IsEngineVersion(setup.ballPredictionEngineVersion))
			throw std::runtime_error(
				"Agent setup requires an unsupported simulator: training " + std::to_string(setup.trainingEngineVersion) +
				", ball prediction " + std::to_string(setup.ballPredictionEngineVersion) +
				" (expected 2 or 3 for RocketSim, or an added engine's number of 100 or more)"
			);
	}

	std::vector<RocketSim::EngineId> RequiredEngines(const AgentSetupSnapshot& setup)
	{
		AgentSetupSnapshot resolved = setup;
		ResolveAgentSimulation(resolved);

		const RocketSim::EngineId training = RocketSim::EngineFromVersion(resolved.trainingEngineVersion);
		const RocketSim::EngineId prediction = RocketSim::EngineFromVersion(resolved.ballPredictionEngineVersion);

		if (prediction == training)
			return { training };

		return { training, prediction };
	}

	bool HasEngineFieldError(const std::vector<JsonError>& loadErrors) {
		return std::any_of(loadErrors.begin(), loadErrors.end(), [](const JsonError& error) {
			return error.path.ends_with("engine_version");
		});
	}

	bool HasArchitectureFieldError(const std::vector<JsonError>& loadErrors) {
		return std::any_of(loadErrors.begin(), loadErrors.end(), [](const JsonError& error) {
			const std::string& path = error.path;
			return path.ends_with("dense_norm_affine") || path.ends_with("encoder") || path.find("encoder.") != std::string::npos ||
				path.ends_with("activation_type") || path.ends_with("default_activation") || path.ends_with("attention_passes");
		});
	}

	std::filesystem::path FindModelSetupFile(const std::filesystem::path& modelFolder)
	{
		if (modelFolder.empty() || !std::filesystem::is_directory(modelFolder))
			return {};

		for (const char* filename : {"agent_setup.json", "training_setup.json"}) {
			const auto path = modelFolder / filename;
			if (std::filesystem::is_regular_file(path))
				return path;
		}

		// A direct launch can name a numbered checkpoint with "." or a trailing separator.
		const auto parent = std::filesystem::canonical(modelFolder).parent_path();
		if (parent.filename() == "checkpoints" || parent.filename() == "temp_checkpoints") {
			const auto path = parent.parent_path() / "training_setup.json";
			if (std::filesystem::is_regular_file(path))
				return path;
		}

		return {};
	}

	std::optional<AgentSetupSnapshot> LoadModelAgentSetup(const std::filesystem::path& path)
	{
		std::ifstream file(path);
		const json root = json::parse(file, nullptr, false);
		if (!root.is_object())
			throw std::runtime_error("Cannot read model setup: " + path.string());

		const bool trainingSnapshot = root.contains("agent_setup") || path.filename() == "training_setup.json";
		if (trainingSnapshot && (!root.contains("agent_setup") || root.at("agent_setup").is_null()))
			return std::nullopt;

		auto setup = AgentSetupSnapshotFromJson(trainingSnapshot ? root.at("agent_setup") : root);
		if (!setup)
			throw std::runtime_error("Invalid agent setup in " + path.string());

		int engine = 0;

		if (trainingSnapshot && root.contains("engine_version")) {
			const auto& value = root.at("engine_version");
			if (value.is_number_integer())
				engine = value.get<int>();

			// Snapshots from before engines were recorded hold 0.
			if (!value.is_number_integer() || (engine != 0 && !RocketSim::IsEngineVersion(engine)))
				throw std::runtime_error("Invalid engine_version in " + path.string());
		}

		ResolveAgentSimulation(*setup, engine);

		if (trainingSnapshot && root.contains("hyperparameters") && root.at("hyperparameters").is_array()) {
			for (const json& parameter : root.at("hyperparameters")) {
				if (parameter.is_object() && parameter.value("group", json()).is_string() && parameter.value("name", json()).is_string() &&
					parameter.value("value", json()).is_string())
					ApplyTrainedTiming(*setup, parameter.at("group"), parameter.at("name"), parameter.at("value"));
			}
		}

		return setup;
	}

	void ApplyTrainedTiming(AgentSetupSnapshot& setup, const std::string& group, const std::string& name, const std::string& value) {
		if (group != TIMING_PARAMETER_GROUP)
			return;

		if (name == TICK_SKIP_PARAMETER)
			setup.tickSkip = ParseTimingValue(name, value, 1);
		else if (name == ACTION_DELAY_PARAMETER)
			setup.actionDelay = ParseTimingValue(name, value, 0);
	}

	void CopyAgentLineage(AgentSetupSnapshot& destination, const AgentSetupSnapshot& source) {
		destination.behaviorVersion = source.behaviorVersion;
		destination.trainingEngineVersion = source.trainingEngineVersion;
		destination.ballPredictionEngineVersion = source.ballPredictionEngineVersion;
		destination.useBallPrediction = source.useBallPrediction;
	}

	void ApplyAgentSetupSnapshot(Agent& agent, const AgentSetupSnapshot& snapshot)
	{
		agent.agentName = snapshot.agentName;
		agent.obsBuilderName = snapshot.obsBuilderName;
		agent.actionParserName = snapshot.actionParserName;
		agent.gameMode = snapshot.gameMode;
		agent.carConfig = snapshot.carConfig;
		agent.tickSkip = snapshot.tickSkip;
		agent.actionDelay = snapshot.actionDelay;
		agent.maxTeamSize = snapshot.maxTeamSize;
		agent.behaviorVersion = snapshot.behaviorVersion;

		AgentSetupSnapshot simulation = snapshot;
		ResolveAgentSimulation(simulation);
		agent.trainingEngineVersion = simulation.trainingEngineVersion;
		agent.ballPredictionEngineVersion = simulation.ballPredictionEngineVersion;

		agent.useBallPrediction = snapshot.useBallPrediction;
		agent.addLayerNorm = snapshot.addLayerNorm;
		agent.modelActivationType = snapshot.activationType;
		agent.sharedHead = ToPartialModelConfig(snapshot.sharedHead);
		agent.policy = ToPartialModelConfig(snapshot.policy);
		agent.critic = ToPartialModelConfig(snapshot.critic);
		agent.criticValueHeads = snapshot.criticValueHeads;
	}

	std::vector<AgentSetupDiff> DiffAgentSetupSnapshots(const AgentSetupSnapshot& saved, const AgentSetupSnapshot& current) {
		std::vector<AgentSetupDiff> diffs;
		AddDiff(diffs, "Agent Name", saved.agentName, current.agentName);
		AddDiff(diffs, "Observation Builder", saved.obsBuilderName, current.obsBuilderName);
		AddDiff(diffs, "Action Parser", saved.actionParserName, current.actionParserName);
		AddDiff(diffs, "Game Mode", FormatGameMode(saved.gameMode), FormatGameMode(current.gameMode));
		AddDiff(diffs, "Car Config", FormatCarConfig(saved.carConfig), FormatCarConfig(current.carConfig));
		AddDiff(diffs, TICK_SKIP_PARAMETER, std::to_string(saved.tickSkip), std::to_string(current.tickSkip));
		AddDiff(diffs, ACTION_DELAY_PARAMETER, std::to_string(saved.actionDelay), std::to_string(current.actionDelay));
		AddDiff(diffs, "Max Team Size", std::to_string(saved.maxTeamSize), std::to_string(current.maxTeamSize));
		AddDiff(diffs, "Behaviour Version", std::to_string(saved.behaviorVersion), std::to_string(current.behaviorVersion));

		AgentSetupSnapshot savedSimulation = saved;
		AgentSetupSnapshot currentSimulation = current;
		ResolveAgentSimulation(savedSimulation);
		ResolveAgentSimulation(currentSimulation);
		AddDiff(diffs, "Training Simulator", std::to_string(savedSimulation.trainingEngineVersion), std::to_string(currentSimulation.trainingEngineVersion));
		AddDiff(diffs, "Ball Prediction Simulator", std::to_string(savedSimulation.ballPredictionEngineVersion), std::to_string(currentSimulation.ballPredictionEngineVersion));
		AddDiff(diffs, "Use Ball Prediction", FormatBool(saved.useBallPrediction), FormatBool(current.useBallPrediction));
		AddDiff(diffs, "Default Layer Norm", FormatBool(saved.addLayerNorm), FormatBool(current.addLayerNorm));
		AddDiff(diffs, "Default Activation", FormatActivationType(saved.activationType), FormatActivationType(current.activationType));
		AddPartialModelConfigDiffs(
			diffs,
			"Shared Head",
			saved.sharedHead,
			saved.activationType,
			current.sharedHead,
			current.activationType
		);
		AddPartialModelConfigDiffs(diffs, "Policy", saved.policy, saved.activationType, current.policy, current.activationType);
		AddPartialModelConfigDiffs(diffs, "Critic", saved.critic, saved.activationType, current.critic, current.activationType);
		AddDiff(
			diffs,
			"Critic Value Heads",
			FormatEnum(saved.criticValueHeads, RocketForge::CRITIC_VALUE_HEADS_NAMES),
			FormatEnum(current.criticValueHeads, RocketForge::CRITIC_VALUE_HEADS_NAMES)
		);
		return diffs;
	}

	bool SameAgentSetupSnapshot(const AgentSetupSnapshot& a, const AgentSetupSnapshot& b)
	{
		return DiffAgentSetupSnapshots(a, b).empty();
	}

	json AgentSetupSnapshotToJson(const AgentSetupSnapshot& snapshot)
	{
		json j;
		RocketForge::JsonSave(snapshot, j);
		return j;
	}

	json AgentSetupSnapshotToHashJson(const AgentSetupSnapshot& snapshot)
	{
		json j = AgentSetupSnapshotToJson(snapshot);

		// Setups saved before versions existed hash without the key, so version 1 keeps their hashes.
		if (snapshot.behaviorVersion == RocketForge::FIRST_BEHAVIOR_VERSION)
			j.erase("behavior_version");

		// An output-only head has no activation parameters.
		for (const char* name : {"shared_head", "policy", "critic"}) {
			json& head = j.at(name);
			if (head.at("layer_sizes").empty() && !head.contains("encoder"))
				head["activation_type"] = nullptr;
		}

		return j;
	}

	std::optional<AgentSetupSnapshot> AgentSetupSnapshotFromJson(const json& j)
	{
		if (!j.is_object())
			return std::nullopt;

		AgentSetupSnapshot snapshot = {};
		if (!RocketForge::JsonLoad(j, snapshot).empty())
			return std::nullopt;

		return snapshot;
	}
}
