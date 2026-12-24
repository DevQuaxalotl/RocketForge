#pragma once

#include <initializer_list>
#include <sstream>
#include <string>
#include <utility>

namespace RLGC {
	/** Joins names and values into the text a DescribeSettings() returns, such as "team spirit 0.3, opponent scale 1". */
	inline std::string SettingsText(std::initializer_list<std::pair<const char*, float>> settings) {
		std::ostringstream text;
		const char* separator = "";

		for (const auto& [name, value] : settings) {
			text << separator << name << " " << value;
			separator = ", ";
		}

		return text.str();
	}
}
