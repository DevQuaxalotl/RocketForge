#pragma once

#include "TrainingStage.h"

#include <RocketForgeInference/Core/NamedRegistry.h>

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <typeindex>
#include <typeinfo>
#include <vector>

/**
 * Registers the stage TYPE under NAME, with the agents it supports described by COMPAT.
 * Each TYPE registers once: its constructor sets its name and rewards, so a second name would only train it again under another name.
 * Register stages in .cpp files: bots build as OBJECT libraries, so the registration runs even when nothing references it.
 */
#define REGISTER_STAGE(NAME, TYPE, COMPAT)                                                                                                 \
	ROCKETFORGE_REGISTER_NAMED(                                                                                                            \
		RocketForge::StageRegistry,                                                                                                        \
		NAME,                                                                                                                              \
		(RocketForge::StageEntry{                                                                                                          \
			[](std::unique_ptr<Agent> agent) { return RocketForge::TrainingStage::Create<TYPE>(std::move(agent)); },                       \
			COMPAT                                                                                                                         \
		}),                                                                                                                                \
		std::type_index(typeid(TYPE)),                                                                                                     \
		#TYPE                                                                                                                              \
	)

namespace RocketForge {
	using StageFactory = std::function<std::unique_ptr<TrainingStage>(std::unique_ptr<Agent>)>;

	/** Which agents a stage supports; the stage pickers offer a stage only to agents that meet it. */
	struct StageCompatInfo {
		int minAgentTeamSize = 1;
	};

	/** A registered stage: how to build it, and which agents it supports. */
	struct StageEntry {
		StageFactory factory;
		StageCompatInfo compat;

		std::unique_ptr<TrainingStage> operator()(std::unique_ptr<Agent> agent) const { return factory(std::move(agent)); }
	};

	/** The registered stages, by the name each passed to REGISTER_STAGE. */
	class StageRegistry : public NamedRegistry<StageRegistry, StageEntry> {
	public:
		static constexpr const char* KIND = "stage";

		using NamedRegistry::Register;
		using NamedRegistry::RegisterOrReplace;

		/** Logs and throws std::runtime_error when name is already registered. */
		static void Register(const std::string& name, StageFactory factory, StageCompatInfo compat) {
			Register(name, StageEntry{std::move(factory), compat});
		}

		/**
		 * Registers name as REGISTER_STAGE does, for the stage class stageType (typeName, as written there).
		 * Logs and throws std::runtime_error when the name, or the class under another name, is already registered.
		 */
		static void Register(const std::string& name, StageEntry entry, std::type_index stageType, const char* typeName) {
			const auto [it, inserted] = StageClassNames().try_emplace(stageType, name);
			if (!inserted)
				RG_ERR_CLOSE(
					"Stage class " << typeName << " is registered as both \"" << it->second << "\" and \"" << name
								   << "\"; register each stage under its own class"
				);

			Register(name, std::move(entry));
		}

		/** Registers name, replacing any earlier stage; for tests that register one fixture name several times. */
		static void RegisterOrReplace(const std::string& name, StageFactory factory, StageCompatInfo compat) {
			RegisterOrReplace(name, StageEntry{std::move(factory), compat});
		}

		static std::vector<std::string> GetAvailableStages() { return Names(); }

		/** The names of the stages whose compatibility agent meets, sorted. */
		static std::vector<std::string> GetCompatibleStages(const Agent& agent) {
			std::vector<std::string> names;

			for (const auto& [name, entry] : RegisteredEntries()) {
				if (entry.compat.minAgentTeamSize <= agent.maxTeamSize)
					names.push_back(name);
			}

			return names;
		}

		/** The default compatibility when no stage has this name. */
		static StageCompatInfo GetCompatInfo(const std::string& name) {
			const auto& entries = RegisteredEntries();
			auto it = entries.find(name);

			return it == entries.end() ? StageCompatInfo{} : it->second.compat;
		}

	private:
		/** The name each stage class registered under through REGISTER_STAGE. */
		static std::map<std::type_index, std::string>& StageClassNames() {
			static std::map<std::type_index, std::string> names;
			return names;
		}
	};
}
