#pragma once

#include <nlohmann/json.hpp>
#include <torch/version.h>

#include <sstream>
#include <string>
#include <string_view>

namespace RocketForgeTests::Golden {
	enum class CpuRounding { Exact, Archived };

	/**
	 * Only these immutable archives predate version stamps and have a verified 2.9.1 to 2.13.0 replay.
	 * The original Fisher-off recording calls itself "ppg", so identify it by the replay case's label.
	 */
	inline CpuRounding RoundingFor(std::string_view label, const nlohmann::json& metadata, std::string_view replayVersion = TORCH_VERSION) {
		if (label != "ppg-fisher-off" && label != "dense" && label != "decomposed-popart")
			return CpuRounding::Exact;

		if (replayVersion == "2.13.0" && metadata.value("libtorch_version", "2.9.1") == "2.9.1")
			return CpuRounding::Archived;

		return CpuRounding::Exact;
	}

	/** Fixed six-decimal output would display small weight differences as zero. */
	inline std::string TensorMismatch(std::string_view path, double worst) {
		std::ostringstream message;
		message << path << ": values differ (max abs difference " << worst << ")";

		return message.str();
	}
}
