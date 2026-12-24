#pragma once

#include <RLGymCPP/Framework.h>

#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define ROCKETFORGE_COMPONENT_CONCAT_INNER(A, B) A##B
#define ROCKETFORGE_COMPONENT_CONCAT(A, B) ROCKETFORGE_COMPONENT_CONCAT_INNER(A, B)

/**
 * Registers the factory, the arguments after NAME, under NAME in REGISTRY through a static variable,
 * which is initialized before main() runs.
 * The factory is variadic so a comma inside it, as in a template argument list, doesn't split it.
 * The registering file must be linked into the executable (bots build as OBJECT libraries for this),
 * so the registration runs even when nothing references it.
 */
#define ROCKETFORGE_REGISTER_NAMED(REGISTRY, NAME, ...)                                                                                    \
	namespace {                                                                                                                            \
		[[maybe_unused]] const bool ROCKETFORGE_COMPONENT_CONCAT(g_rocketForgeRegistered_, __LINE__) = []() {                              \
			REGISTRY::Register(NAME, __VA_ARGS__);                                                                                         \
			return true;                                                                                                                   \
		}();                                                                                                                               \
	}

namespace RocketForge {
	/**
	 * A process-wide table of factories by name.
	 * A registry derives from it as NamedRegistry<itself, its factory type>
	 * and declares a public static KIND, such as "agent", that error messages name its entries by.
	 * Saved setups refer to entries by name, so a name registers once:
	 * a second registration is an error, not a silent replacement of the first.
	 */
	template <typename Registry, typename Factory>
	class NamedRegistry {
	public:
		/** Logs and throws std::runtime_error when name is already registered. */
		static void Register(const std::string& name, Factory factory) {
			const bool inserted = Entries().try_emplace(name, std::move(factory)).second;
			if (!inserted)
				RG_ERR_CLOSE("Two registrations of " << Registry::KIND << " \"" << name << "\"; names must be unique");
		}

		/** Registers name, replacing any earlier factory; for tests that register one fixture name several times. */
		static void RegisterOrReplace(const std::string& name, Factory factory) { Entries()[name] = std::move(factory); }

		/** Swaps in other entries and returns the current ones; for tests of code that visits every entry. */
		static std::map<std::string, Factory> Exchange(std::map<std::string, Factory> entries) {
			return std::exchange(Entries(), std::move(entries));
		}

		/** Returns what the factory registered under name returns for args; throws std::runtime_error when no entry has that name. */
		template <typename... Args>
		static auto Create(const std::string& name, Args&&... args) {
			const std::map<std::string, Factory>& entries = Entries();
			auto it = entries.find(name);
			if (it == entries.end())
				throw std::runtime_error("Unknown " + std::string(Registry::KIND) + ": " + name);

			return it->second(std::forward<Args>(args)...);
		}

		/** True when a factory is registered under name. */
		static bool Has(const std::string& name) { return Entries().find(name) != Entries().end(); }

		/** The registered names, sorted. */
		static std::vector<std::string> Names() {
			std::vector<std::string> names;
			names.reserve(Entries().size());

			for (const auto& [name, _] : Entries())
				names.push_back(name);

			return names;
		}

		/** The factory registered under name; throws std::invalid_argument listing the registered names when there is none. */
		static const Factory& Require(const std::string& name) {
			const auto entry = Entries().find(name);
			if (entry != Entries().end())
				return entry->second;

			std::string message = "No " + std::string(Registry::KIND) + " is registered as \"" + name +
				"\". Its code must be built into this program, which holds ";
			if (Entries().empty())
				message += "none";

			const char* separator = "";

			for (const auto& [registered, _] : Entries()) {
				message += separator + ('"' + registered + '"');
				separator = ", ";
			}

			throw std::invalid_argument(message);
		}

	protected:
		/** Every entry by name, for a registry whose entries hold more than Create and Names read. */
		static const std::map<std::string, Factory>& RegisteredEntries() { return Entries(); }

	private:
		static std::map<std::string, Factory>& Entries() {
			static std::map<std::string, Factory> entries;
			return entries;
		}
	};
}
