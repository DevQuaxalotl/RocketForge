#pragma once

#include <RocketForgeLearner/Versions/PolicyVersionManager.h>
#include <RocketForgeLearner/Ratings/SkillBenchmarkRegistry.h>

#include <filesystem>
#include <string>
#include <vector>

namespace RocketForge {

	/** Filesystem location for a saved skill benchmark snapshot. */
	struct BenchmarkStorageLocation {
		std::string id;
		std::string folderName;
		std::filesystem::path folder;
	};

	/**
	 * The id and folder for a new benchmark under benchmarkRoot.
	 * Probes the filesystem and appends `_<n>` to the id while a folder of that name already exists.
	 */
	BenchmarkStorageLocation MakeBenchmarkStorageLocation(
		const std::filesystem::path& benchmarkRoot,
		const std::string& stageName,
		uint64_t timesteps,
		const std::string& versionId
	);

	/** skillBenchmarkFolder when set; otherwise a DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME folder guessed from saveFolder's ancestors. */
	std::filesystem::path ResolveBenchmarkFolder(
		const std::filesystem::path& saveFolder,
		const std::filesystem::path& skillBenchmarkFolder
	);

	/** The registry in benchmarkRoot, read from disk. */
	SkillBenchmarkRegistry OpenBenchmarkRegistry(const std::filesystem::path& benchmarkRoot);

	/** Removes the benchmark at benchmarkIdx from benchmarks, the registry and the disk. */
	void RemoveSkillBenchmark(std::vector<SkillBenchmark>& benchmarks, int benchmarkIdx, SkillBenchmarkRegistry& registry);

	/** The benchmark's mean rating over the modes it has, or initialMu when it has none. */
	float GetBenchmarkSkillPoint(const SkillBenchmark& benchmark, const SkillTrackerConfig& config);

	/** The current policy's win probability against the benchmark in the mode where it is furthest from even. */
	float GetMostOneSidedCurrentWinProbabilityAgainstBenchmark(
		const SkillRating& currentRatings,
		const SkillBenchmark& benchmark,
		const SkillTrackerConfig& config
	);

	/** True when the win probability is lopsided by config.benchmarkPruneMaxExpectedWinProb, so the benchmark measures little. */
	bool IsBenchmarkOutsideExpectedWinWindow(float currentWinProbability, const SkillTrackerConfig& config);

	/** The expected-win window's threshold as a percentage with one decimal, for logs. */
	std::string FormatBenchmarkExpectedWinWindowThreshold(const SkillTrackerConfig& config);

	/** True when the skill test measures anchor MMR: reference games are on and no user skill reference replaces the anchor. */
	bool UsesAutoSkillAnchor(const PolicyVersionManager& manager);

	/** The anchor id pruning must protect; empty while the anchor phase is not in use, so a stale id protects nothing. */
	std::string GetProtectedSkillAnchorId(const PolicyVersionManager& manager);

	/** True when benchmark is the anchor and the current policy is not lopsided against it; a retired anchor is prunable. */
	bool IsProtectedSkillAnchor(
		const SkillBenchmark& benchmark,
		const std::string& anchorBenchmarkId,
		const SkillRating& currentRatings,
		const SkillTrackerConfig& config
	);
}
