#pragma once

#include <functional>
#include <string>
#include <vector>

namespace RocketForge
{
	class TrainingStage;

	enum class OverrideValueKind { Int, Uint, Float, Bool, Choice };

	/** One hyperparameter a StageParameterOverride can replace. */
	struct HyperparameterOverrideSpec {
		std::string group;
		std::string name;
		OverrideValueKind valueKind = OverrideValueKind::Float;

		/** Choice only; matched case-insensitively. */
		std::vector<std::string> choices;

		/** Writes a value that DescribeOverrideValueError accepted. */
		std::function<void(TrainingStage& stage, const std::string& value)> apply;
	};

	/** Empty when value is acceptable for spec; otherwise why it is not, naming the accepted form. */
	std::string DescribeOverrideValueError(const HyperparameterOverrideSpec& spec, const std::string& value);

	/** Returns nullptr when the group/name pair is not overridable. */
	const HyperparameterOverrideSpec* FindHyperparameterOverride(const std::string& group, const std::string& name);

	/** Parses a float override value, ignoring the digit separators comma, apostrophe and underscore. Returns false unless all of the text is a number. */
	bool TryParseOverrideFloat(const std::string& text, float& out);
}
