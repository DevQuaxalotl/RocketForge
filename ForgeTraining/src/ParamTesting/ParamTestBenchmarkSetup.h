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

		/** How many entries of models are arms; any remaining entry is the start segment. */
		size_t finishedArms = 0;

		/** "<arm>: <reason>" for every arm left out (skipped, or not at the final target), or "start: <reason>" for an unusable start segment. */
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
	 * An arm is finished when its last chain slot is recorded and that segment's newest checkpoint is at or past the last chain target.
	 * Throws std::runtime_error when settings is not a param test.
	 */
	ParamTestBenchmarkSetup BuildParamTestBenchmarkSetup(const ForgeSettings& settings);

	/** Why the setup must not be written, or empty when it can be: a setup with no finished arm has nothing to compare. */
	std::string ParamTestBenchmarkSetupBlocker(const ParamTestBenchmarkSetup& setup);

	/**
	 * Writes the models into benchmarkSettingsPath, keeping that file's other settings.
	 * Returns false and sets error on failure, or without writing when ParamTestBenchmarkSetupBlocker names a reason.
	 */
	bool WriteParamTestBenchmarkSetup(const ParamTestBenchmarkSetup& setup, const std::filesystem::path& benchmarkSettingsPath, std::string* error);
}
