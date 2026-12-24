#include <RocketForgeLearner/CustomParts/TunableSetting.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

std::string RocketForge::TunableSetting::ValueError(const nlohmann::json& value) const {
	std::ostringstream error;

	if (defaultValue.is_boolean())
		return value.is_boolean() ? "" : "must be true or false";

	if (defaultValue.is_string()) {
		if (!value.is_string())
			return "must be text";
		if (choices.empty() || std::find(choices.begin(), choices.end(), value.get<std::string>()) != choices.end())
			return {};

		error << "must be ";
		for (size_t i = 0; i < choices.size(); ++i)
			error << (i == 0 ? "" : i + 1 == choices.size() ? " or " : ", ") << choices[i];

		return error.str();
	}

	if (defaultValue.is_number_integer() && !value.is_number_integer())
		return "must be an integer";
	if (!value.is_number() || !std::isfinite(value.get<double>()))
		return "must be a number";

	const double number = value.get<double>();
	if (minimum && number < *minimum)
		error << "must be at least " << *minimum;
	else if (maximum && number > *maximum)
		error << "must be at most " << *maximum;

	return error.str();
}

nlohmann::json RocketForge::ResolveTunableSettings(
	const std::string& owner,
	const std::vector<TunableSetting>& listed,
	const nlohmann::json& settings
) {
	if (!settings.is_object())
		throw std::invalid_argument("The settings of " + owner + " must be a JSON object");

	nlohmann::json resolved = settings;

	for (const TunableSetting& setting : listed) {
		const nlohmann::json& value = *resolved.emplace(setting.name, setting.defaultValue).first;
		const std::string error = setting.ValueError(value);

		if (!error.empty())
			throw std::invalid_argument("Setting \"" + setting.name + "\" of " + owner + " " + error + ", got " + value.dump());
	}

	return resolved;
}
