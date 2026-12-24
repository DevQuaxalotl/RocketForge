#pragma once

#include "Settings/ForgeSettings.h"

#include <filesystem>
#include <string>
#include <vector>

namespace RocketForgeTraining {

	class BuildStorage;
	struct TrainingSegmentMetadata;

	struct ParamTestBenchmarkSetup {
		std::vector<ModelBenchmarkSelectedModelSettings> models;

		/** The game mode every model plays. */
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;

		/** How many entries of models are arms; any remaining entry is the start segment. */
		size_t finishedArms = 0;

		/** "<arm>: <reason>" for every arm left out (skipped, not at the final target, or not playable), or "start: <reason>" for an unusable start segment. */
		std::vector<std::string> excludedArms;
	};

	/** A benchmark model for a segment's newest checkpoint. Throws std::runtime_error when the segment has none. */
	ModelBenchmarkSelectedModelSettings MakeBenchmarkModel(
		const std::string& agentName,
		const std::string& buildName,
		const std::string& displayName,
		const BuildStorage& storage,
		const TrainingSegmentMetadata& segment);

	/**
	 * The models a finished param test compares: the start segment as "start" (segment starts only),
	 * then every finished, non-skipped arm's final segment labeled by arm name. Marks those segments eligibleBenchmark.
	 * One benchmark plays one game mode, so the first finished arm decides it.
	 * Models of another mode, or whose saved setup can't be read, are excluded with the reason.
	 * An arm is finished when its last chain slot is recorded and that segment's newest checkpoint is at or past the last chain target.
	 * Throws std::runtime_error when settings is not a param test.
	 */
	ParamTestBenchmarkSetup BuildParamTestBenchmarkSetup(const ForgeSettings& settings);

	/**
	 * Why the setup must not be written, or empty when it can be:
	 * a setup with no finished arm has nothing to compare, and the benchmark doesn't play every game mode.
	 */
	std::string ParamTestBenchmarkSetupBlocker(const ParamTestBenchmarkSetup& setup);

	/**
	 * Writes the models into benchmarkSettingsPath and selects their game mode, keeping that file's other settings
	 * and the models it held for another game mode.
	 * Returns false and sets error on failure, or without writing when ParamTestBenchmarkSetupBlocker names a reason.
	 */
	bool WriteParamTestBenchmarkSetup(const ParamTestBenchmarkSetup& setup, const std::filesystem::path& benchmarkSettingsPath, std::string* error);
}
