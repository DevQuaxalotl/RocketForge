#include "SaveMigrationSteps.h"
#include "SettingsMigrations.h"

#include "TrainingSetup/HyperparameterOverrides.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Networks/CriticValueHeads.h>
#include <RocketForgeInference/Networks/ModelConfig.h>
#include <RocketForgeLearner/Optimizers/ModelOptimizerSettings.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	constexpr const char* AGENT_SETUP_FILE_NAME = "agent_setup.json";
	constexpr const char* TRAINING_SETUP_FILE_NAME = "training_setup.json";
	constexpr const char* RUNNING_STATS_FILE_NAME = "RUNNING_STATS.json";
	constexpr const char* STATIC_OPPONENTS_FILE_NAME = "static_opponents.json";
	constexpr const char* SKILL_REFERENCES_FILE_NAME = "skill_references.json";
	constexpr const char* REGISTRY_LIST_KEYS[] = {"static_opponents", "skill_references"};
	constexpr const char* AGENT_SETUP_KEY = "agent_setup";

	// Saves from before the simulator was recorded all trained on RocketSim v2.
	constexpr int UNRECORDED_ENGINE_VERSION = 2;

	constexpr const char* HEAD_NAMES[] = {"shared_head", "policy", "critic"};

	/** Renames a retired reward in the "name" of each entry: the whole name, or the part after the last '/' of a longer one. */
	void RenameRewards(json& entries) {
		if (!entries.is_array())
			return;

		for (json& entry : entries) {
			if (!entry.is_object() || !entry.contains("name") || !entry.at("name").is_string())
				continue;

			const std::string name = entry.at("name").get<std::string>();
			const size_t slash = name.rfind('/');
			const size_t start = slash == std::string::npos ? 0 : slash + 1;

			entry["name"] = name.substr(0, start) + RocketForge::CurrentRewardName(name.substr(start));
		}
	}

	int ActivationValue(RocketForge::ModelActivationType activation) {
		return static_cast<int>(activation);
	}

	bool HasNetwork(const json& head) {
		const auto layers = head.find("layer_sizes");
		const bool hasLayers = layers != head.end() && layers->is_array() && !layers->empty();
		return hasLayers || (head.contains("encoder") && head.at("encoder").is_object());
	}

	// Dense heads saved before the activation could be chosen per head marked a gated network with use_dense_swiglu.
	void MigrateDenseSwiGlu(json& head) {
		if (head.value("use_dense_swiglu", false))
			head["activation_type"] = ActivationValue(RocketForge::ModelActivationType::SWIGLU);
		head.erase("use_dense_swiglu");
	}

	/**
	 * Before per-model selection, the agent-wide activation (an integer, ReLU when absent)
	 * replaced every head's own one except SwiGLU in training.
	 * Each head with a network gets the activation it trained with, written explicitly, so a later default can't change it.
	 * Returns true when the setup was in that form.
	 */
	bool MigrateAgentWideActivation(json& setup) {
		if (setup.contains("default_activation"))
			return false;

		int agentWide = ActivationValue(RocketForge::ModelActivationType::RELU);

		if (setup.contains("activation_type")) {
			const json& saved = setup.at("activation_type");
			if (!saved.is_number_integer() || saved < 0 || saved > ActivationValue(RocketForge::ModelActivationType::SWIGLU))
				throw std::runtime_error("unknown agent activation " + saved.dump());
			agentWide = saved.get<int>();
		}

		const auto activation = static_cast<RocketForge::ModelActivationType>(agentWide);
		setup.erase("activation_type");
		setup["default_activation"] = RocketForge::MODEL_ACTIVATION_NAMES.NameOf(activation);

		for (const char* name : HEAD_NAMES) {
			const auto head = setup.find(name);
			if (head == setup.end() || !head->is_object() || !HasNetwork(*head))
				continue;

			if (head->value("activation_type", json()) != ActivationValue(RocketForge::ModelActivationType::SWIGLU))
				(*head)["activation_type"] = agentWide;
		}

		return true;
	}

	// Older setups stored the car as a preset name, an object or nothing, and left the action delay to follow the tick skip.
	void MigrateCarAndDelay(json& setup) {
		const RocketForge::AgentSetupSnapshot defaults = {};
		const auto car = setup.find("car_config");
		if (car == setup.end() || (!car->is_string() && !car->is_object()))
			setup["car_config"] = RocketForge::AgentSetupSnapshotToJson(defaults).at("car_config");

		if (!setup.contains("action_delay"))
			setup["action_delay"] = setup.value("tick_skip", defaults.tickSkip) - 1;
	}

	// The decomposed_critic switch became the critic's value-head layout.
	void MigrateCriticValueHeads(json& setup) {
		const auto decomposed = setup.find("decomposed_critic");
		if (decomposed == setup.end())
			return;

		if (!decomposed->is_boolean())
			throw std::runtime_error("decomposed_critic must be true or false, not " + decomposed->dump());

		if (decomposed->get<bool>())
			setup["critic_value_heads"] = RocketForge::CRITIC_VALUE_HEADS_NAMES.NameOf(RocketForge::CriticValueHeads::PerReward);

		setup.erase("decomposed_critic");
	}

	/**
	 * Every network trained with the agent-wide add_layer_norm, whatever its head recorded.
	 * Each head records the agent's value, which is what a captured setup writes now.
	 */
	void MigrateHeadLayerNorm(json& setup) {
		bool addLayerNorm = true;

		if (const auto agentWide = setup.find("add_layer_norm"); agentWide != setup.end()) {
			if (!agentWide->is_boolean())
				throw std::runtime_error("add_layer_norm must be true or false, not " + agentWide->dump());
			addLayerNorm = agentWide->get<bool>();
		}

		for (const char* name : HEAD_NAMES) {
			const auto head = setup.find(name);
			if (head != setup.end() && head->is_object())
				(*head)["add_layer_norm"] = addLayerNorm;
		}
	}

	void MigrateTrainingEngine(json& setup, int recordedEngine) {
		const auto engine = setup.find("training_engine_version");
		if (engine == setup.end() || *engine == 0)
			setup["training_engine_version"] = recordedEngine != 0 ? recordedEngine : UNRECORDED_ENGINE_VERSION;
	}

	/**
	 * The setup the agent's current code describes, which is what training assumed for snapshots saved without one.
	 * Only the first release saved snapshots without one, so the setup is behaviour version 1.
	 * The timing comes from the snapshot's own parameters, because the agent's may have changed since.
	 */
	json CurrentAgentSetup(const json& snapshot, int recordedEngine) {
		const std::string agentName = snapshot.value("agent", std::string());
		std::unique_ptr<Agent> agent;

		try {
			agent = AgentRegistry::Create(agentName);
		} catch (const std::exception& error) {
			throw std::runtime_error(
				"its agent " + agentName + " isn't built into this program (" + error.what() + "), so its setup can't be filled in"
			);
		}

		RocketForge::AgentSetupSnapshot setup = RocketForge::CaptureAgentSetupSnapshot(*agent);
		setup.behaviorVersion = RocketForge::FIRST_BEHAVIOR_VERSION;
		setup.trainingEngineVersion = recordedEngine != 0 ? recordedEngine : UNRECORDED_ENGINE_VERSION;
		setup.ballPredictionEngineVersion = setup.trainingEngineVersion;

		for (const json& parameter : snapshot.value("hyperparameters", json::array())) {
			RocketForge::ApplyTrainedTiming(
				setup,
				parameter.value("group", std::string()),
				parameter.value("name", std::string()),
				parameter.value("value", std::string())
			);
		}

		return RocketForge::AgentSetupSnapshotToJson(setup);
	}

	json* FindParameter(json& parameters, const char* group, const char* name) {
		for (json& parameter : parameters)
			if (parameter.value("group", std::string()) == group && parameter.value("name", std::string()) == name)
				return &parameter;
		return nullptr;
	}

	/**
	 * Agents in the agent-wide form trained their auxiliary networks with LeakyReLU, and their snapshots left that out.
	 * The setting is written after the switch that turns its network on.
	 */
	void AddLegacyAuxiliaryActivation(json& parameters, const char* enabledName, const char* activationName) {
		// Snapshots write switches as "true" and "false".
		const json* parameter = FindParameter(parameters, "Training", enabledName);
		if (!parameter || parameter->value("value", std::string()) != "true")
			return;

		if (FindParameter(parameters, "Training", activationName))
			return;

		const json added = {
			{"group", "Training"},
			{"name", activationName},
			{"value", RocketForge::MODEL_ACTIVATION_NAMES.NameOf(RocketForge::ModelActivationType::LEAKY_RELU)},
		};

		for (auto it = parameters.begin(); it != parameters.end(); ++it) {
			if (&*it == parameter) {
				parameters.insert(it + 1, added);
				return;
			}
		}
	}

	/**
	 * Snapshots from before each network's optimizer was a training setting recorded it as `optim_type` in the agent setup,
	 * an index into ModelOptimType, whose first values haven't moved.
	 * Writing it as the setting keeps a converted segment's setup matching the stage that trained it, so the segment continues.
	 * "Wiener Policy Adam" on wins for the policy, as it did in training.
	 */
	void AddRecordedOptimizers(json& parameters, const json& setup, bool wienerPolicyAdam) {
		const auto add = [&](const char* name, const char* head, bool wiener) {
			if (FindParameter(parameters, "Training", name))
				return;

			const json* headSetup = setup.contains(head) && setup.at(head).is_object() ? &setup.at(head) : nullptr;
			const json* recorded = headSetup && headSetup->contains("optim_type") ? &headSetup->at("optim_type")
				: setup.contains("optim_type")									  ? &setup.at("optim_type")
																				  : nullptr;
			if (!recorded || !recorded->is_number_integer())
				return;

			const int index = recorded->get<int>();
			if (index < 0 || index >= static_cast<int>(RocketForge::ModelOptimType::WIENER_ADAM))
				return;

			const auto type = wiener ? RocketForge::ModelOptimType::WIENER_ADAM : static_cast<RocketForge::ModelOptimType>(index);
			parameters.push_back({{"group", "Training"}, {"name", name}, {"value", RocketForge::MODEL_OPTIM_TYPE_NAMES.NameOf(type)}});
		};

		add("Policy Optimizer", "policy", wienerPolicyAdam);
		add("Critic Optimizer", "critic", false);

		// The snapshot records a shared head's optimizer only when the agent has a shared head.
		const auto sharedHead = setup.find("shared_head");
		const bool hasSharedHead =
			sharedHead != setup.end() && sharedHead->is_object() && !sharedHead->value("layer_sizes", json::array()).empty();
		if (hasSharedHead)
			add("Shared Head Optimizer", "shared_head", false);
	}

	void MigrateTrainingParameters(json& parameters) {
		std::vector<RocketForge::TrainingSetupParameter> upgraded;
		for (const json& parameter : parameters)
			upgraded.push_back(
				{parameter.value("group", std::string()), parameter.value("name", std::string()), parameter.value("value", std::string())}
			);

		RocketForge::MigrateTrainingSetupParameters(upgraded);

		json rewritten = json::array();
		for (const RocketForge::TrainingSetupParameter& parameter : upgraded)
			rewritten.push_back({{"group", parameter.group}, {"name", parameter.name}, {"value", parameter.value}});
		parameters = rewritten;
	}

	// Registries hold setups at any depth, in their entries' agent_setup fields.
	/** Runs migrate on every agent_setup object nested anywhere in value. */
	template <typename Migrate>
	void ForEachNestedAgentSetup(json& value, const Migrate& migrate) {
		if (value.is_array()) {
			for (json& item : value)
				ForEachNestedAgentSetup(item, migrate);
			return;
		}

		if (!value.is_object())
			return;

		for (auto& [key, child] : value.items()) {
			if (key == AGENT_SETUP_KEY && child.is_object())
				migrate(child);
			else
				ForEachNestedAgentSetup(child, migrate);
		}
	}

	void MigrateNestedAgentSetups(json& value) {
		ForEachNestedAgentSetup(value, [](json& setup) { RocketForge::MigrateAgentSetup(setup, 0); });
	}

	/**
	 * The converted setup a registry entry's checkpoint was saved with: the model folder's agent_setup.json,
	 * else the training_setup.json of the segment holding the checkpoint. Empty when neither exists.
	 */
	std::optional<json> CheckpointSetup(const RocketForge::SaveConversion& conversion, const fs::path& registry, const json& entry) {
		const std::string stored = entry.value("checkpoint_path", std::string());
		if (stored.empty())
			return std::nullopt;

		fs::path checkpoint(stored);
		if (checkpoint.is_relative())
			checkpoint = registry.parent_path() / checkpoint;

		if (std::optional<json> setup = conversion.ReadJson(checkpoint / AGENT_SETUP_FILE_NAME); setup && setup->is_object()) {
			RocketForge::MigrateAgentSetup(*setup, 0);
			return setup;
		}

		// A segment checkpoint sits in <segment>/checkpoints/<timesteps>.
		std::optional<json> snapshot = conversion.ReadJson(checkpoint.parent_path().parent_path() / TRAINING_SETUP_FILE_NAME);
		if (!snapshot || !snapshot->is_object())
			return std::nullopt;

		RocketForge::MigrateTrainingSetup(*snapshot);
		return snapshot->at(AGENT_SETUP_KEY);
	}

	/**
	 * Registry entries once ran in the learner's own networks unless they named the source agent's runtime.
	 * Every entry now plays with its source agent, so each gets the setup its checkpoint was saved with when one is found;
	 * one without stays as hand-written entries are, played with the source agent's current setup.
	 */
	void FillRegistrySetups(const RocketForge::SaveConversion& conversion, const fs::path& path, json& registry) {
		for (const char* listKey : REGISTRY_LIST_KEYS) {
			const auto entries = registry.find(listKey);
			if (entries == registry.end() || !entries->is_array())
				continue;

			for (json& entry : *entries) {
				if (!entry.is_object())
					continue;

				entry.erase("runtime");
				if (entry.contains(AGENT_SETUP_KEY) && !entry.at(AGENT_SETUP_KEY).is_null())
					continue;

				if (std::optional<json> setup = CheckpointSetup(conversion, path, entry))
					entry[AGENT_SETUP_KEY] = *setup;
			}
		}
	}
}

bool RocketForge::MigrateAgentSetup(json& setup, int recordedEngine) {
	for (const char* name : HEAD_NAMES) {
		const auto head = setup.find(name);
		if (head == setup.end() || !head->is_object())
			continue;

		MigrateDenseSwiGlu(*head);

		// Fixed-shape encoders used a different parameter layout. Rewriting the setup would misidentify their weights.
		if (head->contains("attention_passes") && head->at("attention_passes") != 0)
			throw std::runtime_error(
				std::string(name) + " uses the removed fixed-shape attention encoder; its weights require the original runtime"
			);
	}

	const bool agentWide = MigrateAgentWideActivation(setup);
	MigrateCarAndDelay(setup);
	MigrateTrainingEngine(setup, recordedEngine);
	return agentWide;
}

void RocketForge::MigrateTrainingSetup(json& snapshot) {
	const auto recorded = snapshot.find("engine_version");
	const int recordedEngine = recorded != snapshot.end() && recorded->is_number_integer() ? recorded->get<int>() : 0;

	auto setup = snapshot.find(AGENT_SETUP_KEY);

	if (setup == snapshot.end() || !setup->is_object()) {
		snapshot[AGENT_SETUP_KEY] = CurrentAgentSetup(snapshot, recordedEngine);
		setup = snapshot.find(AGENT_SETUP_KEY);
	}

	const bool agentWide = MigrateAgentSetup(*setup, recordedEngine);
	if (recordedEngine == 0)
		snapshot["engine_version"] = setup->at("training_engine_version");

	const auto parameters = snapshot.find("hyperparameters");
	if (parameters == snapshot.end() || !parameters->is_array())
		return;

	// The conversion drops "Wiener Policy Adam", so read it first.
	const json* wiener = FindParameter(*parameters, "Training", "Wiener Policy Adam");
	const bool wienerPolicyAdam = wiener && wiener->value("value", std::string()) == "true";

	MigrateTrainingParameters(*parameters);
	AddRecordedOptimizers(*parameters, *setup, wienerPolicyAdam);

	if (agentWide) {
		AddLegacyAuxiliaryActivation(*parameters, "Reachability", "Reach Activation");
		AddLegacyAuxiliaryActivation(*parameters, "Self Imitation", "Self Imitation Return Activation");
	}
}

void RocketForge::MigrateBehaviorVersions(SaveConversion& conversion) {
	// Builds between the first public release and recorded versions already behaved as version 2.
	static constexpr int UNRECORDED_LATER_BEHAVIOR_VERSION = RocketForge::BEHAVIOR_VERSION_2;
	if (conversion.Report().fromVersion == FIRST_RELEASE_SAVE_FORMAT)
		return;

	const auto stamp = [](json& setup) {
		if (!setup.contains("behavior_version"))
			setup["behavior_version"] = UNRECORDED_LATER_BEHAVIOR_VERSION;
	};

	ConvertJsonFiles(conversion, conversion.FilesNamed(AGENT_SETUP_FILE_NAME), stamp);
	ConvertJsonFiles(conversion, conversion.FilesNamed(TRAINING_SETUP_FILE_NAME), [&](json& snapshot) {
		ForEachNestedAgentSetup(snapshot, stamp);
	});

	for (const char* registryName : {STATIC_OPPONENTS_FILE_NAME, SKILL_REFERENCES_FILE_NAME})
		ConvertJsonFiles(conversion, conversion.FilesNamed(registryName), [&](json& registry) {
			ForEachNestedAgentSetup(registry, stamp);
		});
}

void RocketForge::MigrateRewardNames(SaveConversion& conversion) {
	ConvertJsonFiles(conversion, conversion.FilesNamed(TRAINING_SETUP_FILE_NAME), [](json& snapshot) {
		// The hyperparameters list the rewards that reachability gates.
		for (const char* key : {"rewards", "hyperparameters"})
			if (snapshot.contains(key))
				RenameRewards(snapshot.at(key));
	});

	ConvertJsonFiles(conversion, conversion.FilesNamed(RUNNING_STATS_FILE_NAME), [](json& stats) {
		for (const char* key : {"adaptive_reward_weights", "value_heads"})
			if (stats.contains(key))
				RenameRewards(stats.at(key));
	});
}

void RocketForge::MigrateSetups(SaveConversion& conversion) {
	ConvertJsonFiles(conversion, conversion.FilesNamed(AGENT_SETUP_FILE_NAME), [](json& setup) { MigrateAgentSetup(setup, 0); });
	ConvertJsonFiles(conversion, conversion.FilesNamed(TRAINING_SETUP_FILE_NAME), [](json& snapshot) { MigrateTrainingSetup(snapshot); });

	for (const char* registryName : {STATIC_OPPONENTS_FILE_NAME, SKILL_REFERENCES_FILE_NAME}) {
		for (const fs::path& path : conversion.FilesNamed(registryName)) {
			ConvertJsonFiles(conversion, {path}, [&](json& registry) {
				MigrateNestedAgentSetups(registry);
				FillRegistrySetups(conversion, path, registry);
			});
		}
	}
}

void RocketForge::MigrateCriticSetup(json& setup) {
	MigrateCriticValueHeads(setup);
	MigrateHeadLayerNorm(setup);
}

void RocketForge::MigrateCriticSetups(SaveConversion& conversion) {
	ConvertJsonFiles(conversion, conversion.FilesNamed(AGENT_SETUP_FILE_NAME), [](json& setup) { MigrateCriticSetup(setup); });

	ConvertJsonFiles(conversion, conversion.FilesNamed(TRAINING_SETUP_FILE_NAME), [](json& snapshot) {
		const auto setup = snapshot.find(AGENT_SETUP_KEY);
		if (setup != snapshot.end() && setup->is_object())
			MigrateCriticSetup(*setup);
	});

	for (const char* registryName : {STATIC_OPPONENTS_FILE_NAME, SKILL_REFERENCES_FILE_NAME}) {
		ConvertJsonFiles(conversion, conversion.FilesNamed(registryName), [](json& registry) {
			ForEachNestedAgentSetup(registry, MigrateCriticSetup);
		});
	}
}
