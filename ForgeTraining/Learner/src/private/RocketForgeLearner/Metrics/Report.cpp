#include <RocketForgeLearner/Metrics/Report.h>

void RocketForge::Report::Display(const std::vector<std::string>& keyRows) const {
	// Blank lines keep the report apart from the training log around it.
	const int leadingBlankLines = 8;
	const int trailingBlankLines = 4;
	const int spacesPerIndent = 3;

	std::stringstream stream;
	stream << std::string(leadingBlankLines, '\n');
	stream << RG_DIVIDER << std::endl;
	stream << "[Training metrics]" << std::endl;
	for (std::string row : keyRows) {
		if (row.empty()) {
			stream << std::endl;
			continue;
		}

		int indentLevel = 0;

		while (row[0] == '-') {
			indentLevel++;
			row.erase(row.begin());
		}

		if (!Has(row))
			continue;

		std::string prefix = {};

		if (indentLevel > 0) {
			prefix += std::string((indentLevel - 1) * spacesPerIndent, ' ');
			prefix += " - ";
		}

		stream << prefix << SingleToString(row) << std::endl;
	}

	stream << "[Training metrics end]" << std::endl;
	stream << std::string(trailingBlankLines, '\n');

	// Readers tailing a redirected stdout apply a report only once its end marker arrives.
	std::cout << stream.str() << std::flush;
}
