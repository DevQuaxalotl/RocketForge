#include "TypeName.h"

#include <cctype>
#include <cstdlib>
#include <optional>
#include <regex>

#ifndef _MSC_VER
#include <cxxabi.h>
#endif

namespace {
	/**
	 * Demangles the Itanium names that typeid gives class types on GCC and Clang (plain or nested source names,
	 * with template arguments of the same kinds), so a name saved on Linux can be read on Windows.
	 * Returns nothing for anything else, which the caller then treats as an already readable name.
	 */
	class ItaniumTypeNameParser {
	public:
		explicit ItaniumTypeNameParser(std::string_view text) : _text(text) {}

		std::optional<std::string> ParseWhole() {
			std::optional<std::string> name = ParseType();
			if (!name || _pos != _text.size())
				return std::nullopt;
			return name;
		}

	private:
		std::string_view _text;
		size_t _pos = 0;

		bool Consume(char expected) {
			if (_pos < _text.size() && _text[_pos] == expected) {
				_pos++;
				return true;
			}
			return false;
		}

		std::optional<std::string> ParseSourceName() {
			size_t length = 0;
			const size_t digitsStart = _pos;
			while (_pos < _text.size() && std::isdigit((unsigned char)_text[_pos]))
				length = length * 10 + (_text[_pos++] - '0');

			if (_pos == digitsStart || length == 0 || _pos + length > _text.size())
				return std::nullopt;

			std::string name(_text.substr(_pos, length));
			_pos += length;
			return name;
		}

		std::optional<std::string> ParseTemplateArgs() {
			std::string args = "<";
			while (!Consume('E')) {
				std::optional<std::string> arg;
				if (Consume('L')) {
					// An integer literal such as "Li3E": its type code, then the digits.
					if (_pos >= _text.size())
						return std::nullopt;
					_pos++;
					const size_t valueStart = _pos;
					while (_pos < _text.size() && _text[_pos] != 'E')
						_pos++;
					arg = std::string(_text.substr(valueStart, _pos - valueStart));
					if (!Consume('E'))
						return std::nullopt;
				} else {
					arg = ParseType();
				}

				if (!arg)
					return std::nullopt;
				args += (args.size() > 1 ? "," : "") + *arg;
			}
			return args + ">";
		}

		/** One name with its template arguments; only the last component of a nested name is kept. */
		std::optional<std::string> ParseType() {
			const bool nested = Consume('N');
			std::string last;

			do {
				std::optional<std::string> component = ParseSourceName();
				if (!component)
					return std::nullopt;
				last = *component;

				if (Consume('I')) {
					std::optional<std::string> args = ParseTemplateArgs();
					if (!args)
						return std::nullopt;
					last += *args;
				}
			} while (nested && !Consume('E'));

			return last;
		}
	};

	std::string NormalizeReadableName(std::string name) {
		static const std::regex keywords(R"(\b(class|struct|enum|union)\s+)");
		static const std::regex anonymousNamespaces(R"((`anonymous namespace'|\(anonymous namespace\))::)");
		static const std::regex qualifiers(R"(\b([A-Za-z_]\w*::)+)");

		name = std::regex_replace(name, keywords, "");
		name = std::regex_replace(name, anonymousNamespaces, "");
		name = std::regex_replace(name, qualifiers, "");
		std::erase_if(name, [](char c) { return std::isspace((unsigned char)c); });
		return name;
	}
}

std::string RLGC::ReadableTypeName(const std::type_info& type) {
#ifdef _MSC_VER
	return type.name();
#else
	int status = 0;
	char* demangled = abi::__cxa_demangle(type.name(), nullptr, nullptr, &status);
	std::string name = (status == 0 && demangled) ? demangled : type.name();
	std::free(demangled);
	return name;
#endif
}

std::string RLGC::StableTypeName(const std::type_info& type) {
	return StableTypeName(ReadableTypeName(type));
}

std::string RLGC::StableTypeName(std::string_view compilerName) {
	if (std::optional<std::string> demangled = ItaniumTypeNameParser(compilerName).ParseWhole())
		return *demangled;

	return NormalizeReadableName(std::string(compilerName));
}
