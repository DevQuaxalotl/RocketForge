#pragma once

#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>
#include "ModelBenchmark.h"

#include <nlohmann/json.hpp>

namespace RocketForgeTraining::ModelBenchmarkInternal {
	/** Starting-state ids are mode * stride + index, so each team size has its own id range. */
	constexpr uint64_t BENCHMARK_START_MODE_ID_STRIDE = 100000000ULL;

	/** Portable physical state of the ball and every car, never backend-specific opaque caches. */
	nlohmann::json EncodeStartState(const RocketForge::PolicyMatchSnapshot& snapshot);

	/** Reads what EncodeStartState wrote; throws nlohmann::json errors on missing or mistyped fields. */
	RocketForge::PolicyMatchSnapshot DecodeStartState(const nlohmann::json& json);

	/** Load portable physical state, never backend-specific opaque caches. */
	RocketForge::PolicyMatchSnapshot ReadBenchmarkStartingState(const std::filesystem::path& directory, int mode, uint64_t seed);

	void PrepareBenchmarkStartingStates(const ModelBenchmarkConfig& config);
}
