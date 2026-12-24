#include "SegmentVersioning.h"

#include <charconv>
#include <iomanip>
#include <regex>
#include <sstream>

std::string RocketForge::MakeSegmentVersionId(int major, int minor) {
	std::stringstream stream;
	stream << "v" << major << "." << std::setw(2) << std::setfill('0') << minor;
	return stream.str();
}

bool RocketForge::TryParseSegmentVersionId(const std::string& text, SegmentVersionNumber& out) {
	static const std::regex rx(R"(.*?v(\d+)\.(\d+).*)", std::regex_constants::icase);
	std::smatch match;
	if (!std::regex_match(text, match, rx))
		return false;

	const auto parsePart = [](const std::ssub_match& part, int& value) {
		const std::string digits = part.str();
		const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
		return error == std::errc() && end == digits.data() + digits.size();
	};

	SegmentVersionNumber parsed = {};
	if (!parsePart(match[1], parsed.major) || !parsePart(match[2], parsed.minor))
		return false;

	out = parsed;
	return true;
}
