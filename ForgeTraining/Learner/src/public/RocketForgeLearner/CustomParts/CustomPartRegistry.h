#pragma once

#include "TunableSetting.h"
#include <RocketForgeInference/Core/NamedRegistry.h>

#include <functional>
#include <memory>

namespace RocketForge {
	template <typename Part, typename PartBuild>
	struct CustomPartFactory {
		/** The class's Settings(), or null when it has none. It isn't called until something asks, so it may read the bot's globals. */
		std::vector<TunableSetting> (*settings)() = nullptr;

		std::function<std::unique_ptr<Part>(const PartBuild& build)> build;
	};

	/**
	 * The classes of one kind that bots register for the learner to build, each constructed from a `const PartBuild&`.
	 * A registry derives from it as CustomPartRegistry<itself, Part, PartBuild> and declares a KIND, as NamedRegistry describes.
	 */
	template <typename Registry, typename Part, typename PartBuild>
	class CustomPartRegistry : public NamedRegistry<Registry, CustomPartFactory<Part, PartBuild>> {
	public:
		/** The factory of a class, with its public static Settings() when it has one. */
		template <typename Type>
		static CustomPartFactory<Part, PartBuild> MakeFactory() {
			CustomPartFactory<Part, PartBuild> factory;
			factory.build = [](const PartBuild& build) -> std::unique_ptr<Part> { return std::make_unique<Type>(build); };

			if constexpr (requires { &Type::Settings; })
				factory.settings = &Type::Settings;

			return factory;
		}

		/** The settings that stage overrides can change; empty when nothing has that name. */
		static std::vector<TunableSetting> Settings(const std::string& name) {
			const bool listsSettings = Registry::Has(name) && Registry::Require(name).settings;
			return listsSettings ? Registry::Require(name).settings() : std::vector<TunableSetting>{};
		}

		/**
		 * Returns a stage's settings for the class registered under name,
		 * with the default of each listed setting that the stage leaves out.
		 * Throws std::invalid_argument when nothing has that name, listing the names this program holds,
		 * when settings isn't an object, and when a listed setting doesn't accept its value.
		 */
		static nlohmann::json ResolveSettings(const std::string& name, const nlohmann::json& settings) {
			Registry::Require(name);
			return ResolveTunableSettings(Label(name), Settings(name), settings);
		}

		/**
		 * Builds the class registered under name.
		 * Throws std::invalid_argument when nothing has that name and when the class reads a setting as a type it isn't;
		 * whatever else its constructor throws, such as for settings it rejects, passes through.
		 */
		static std::unique_ptr<Part> Build(const std::string& name, const PartBuild& build) {
			const CustomPartFactory<Part, PartBuild>& factory = Registry::Require(name);

			try {
				return factory.build(build);
			} catch (const nlohmann::json::exception& error) {
				// A setting of the wrong type is a rejected setting, whichever way the class reads it.
				throw std::invalid_argument("The " + Label(name) + " rejected its settings: " + error.what());
			}
		}

	private:
		static std::string Label(const std::string& name) { return std::string(Registry::KIND) + " \"" + name + "\""; }
	};
}
