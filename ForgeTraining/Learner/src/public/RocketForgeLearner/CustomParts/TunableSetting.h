#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <vector>

namespace RocketForge {
	/**
	 * A setting of a bot's own add-on or optimizer that stage overrides can change,
	 * which also offers it to param tests and the GUI's override list.
	 * The class lists its settings in a public static `std::vector<TunableSetting> Settings()`.
	 * Settings it doesn't list still work in a stage's code.
	 */
	struct TunableSetting {
		/** The key in the part's settings object. */
		std::string name;

		/**
		 * What the part is given when the stage doesn't set it: a bool, an integer, a number or a string.
		 * Every other value must have the same type, except that a number also takes an integer.
		 */
		nlohmann::json defaultValue;

		/** The accepted range of an integer or a number, ends included. */
		std::optional<double> minimum, maximum;

		/** A string's accepted values; empty accepts any. */
		std::vector<std::string> choices;

		/** Empty when the setting accepts value; otherwise why not, as in "must be at least 0". */
		std::string ValueError(const nlohmann::json& value) const;
	};

	/**
	 * Returns settings with the default of each listed setting they leave out.
	 * Throws std::invalid_argument when settings isn't an object and when a listed setting doesn't accept its value;
	 * the message names the settings' owner, as in `optimizer "Example"`.
	 */
	nlohmann::json ResolveTunableSettings(
		const std::string& owner,
		const std::vector<TunableSetting>& listed,
		const nlohmann::json& settings
	);
}
