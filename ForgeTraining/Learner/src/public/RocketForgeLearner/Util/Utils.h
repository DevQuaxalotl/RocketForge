#pragma once

#include <RocketForgeInference/Core/Framework.h>

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace RocketForge {
	namespace Utils {
		/**
		 * Formats a number with thousands commas: whole values in full, and others with four decimals,
		 * or in scientific notation when their magnitude is below 1e-3 or at least 1e11.
		 * Whole values too large for a double to hold exactly also use scientific notation.
		 */
		template <typename T>
		std::string NumToStr(T val) {
			// https://stackoverflow.com/a/7277333
			class CommaNumpunct : public std::numpunct<char> {
			protected:
				char do_thousands_sep() const override { return ','; }

				std::string do_grouping() const override { return "\03"; }
			};

			static std::locale commaLocale(std::locale(), new CommaNumpunct());

			std::stringstream stream;
			stream.imbue(commaLocale);

			// Every whole number up to 2^53 fits a double exactly.
			constexpr double MAX_EXACT_WHOLE = 9007199254740992.0;
			const double magnitude = std::abs(static_cast<double>(val));

			if (!std::isfinite(magnitude)) {
				stream << val;
			} else if (magnitude <= MAX_EXACT_WHOLE && std::trunc(magnitude) == magnitude) {
				stream << static_cast<int64_t>(val);
			} else if (magnitude < 1e-3 || magnitude >= 1e11) {
				stream << std::scientific << val;
			} else {
				stream << std::fixed << std::setprecision(4) << val;
			}

			return stream.str();
		}
	}
}
