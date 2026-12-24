#include "SaveMigrationSteps.h"
#include "Storage/BuildStorage.h"

#include <RocketForgeLearner/Ratings/SkillBenchmarkRegistry.h>
#include <RocketForgeLearner/Versions/PolicyCompatibility.h>
#include <RLGymCPP/TypeName.h>

#include <algorithm>
#include <cctype>
#include <string>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	constexpr const char* STATS_FILE_NAME = RocketForge::SAVED_POLICY_STATS_FILE_NAME;
	constexpr const char* COMPATIBILITY_KEY = RocketForge::POLICY_COMPATIBILITY_JSON_KEY;
	constexpr const char* BUILD_BENCHMARKS_FOLDER_NAME = RocketForgeTraining::BuildStorage::SKILL_BENCHMARKS_FOLDER_NAME;
	constexpr const char* BENCHMARK_REGISTRY_FILE_NAME = RocketForge::SkillBenchmarkRegistry::REGISTRY_FILE_NAME;

	// Before builds, benchmarks sat in "Skill Benchmarks" folders anywhere under the agent's Models folder.
	constexpr const char* STRAY_BENCHMARKS_FOLDER_NAME = RocketForge::DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME;

	bool IsBenchmarkFolder(const fs::path& folder) {
		const fs::path parent = folder.parent_path().filename();
		return parent == BUILD_BENCHMARKS_FOLDER_NAME || parent == STRAY_BENCHMARKS_FOLDER_NAME;
	}

	bool IsDigits(const std::string& text) {
		return !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isdigit(c); });
	}

	// Benchmark folders are named <version id>_<timesteps>_<stage>.
	std::string SourceVersionFromFolderName(const std::string& name) {
		const size_t separator = name.find('_');
		if (separator == std::string::npos || separator == 0)
			return {};

		const size_t timestepEnd = name.find('_', separator + 1);
		if (timestepEnd == std::string::npos || !IsDigits(name.substr(separator + 1, timestepEnd - separator - 1)))
			return {};

		return name.substr(0, separator);
	}

	// Older benchmarks left their ids to their folder name.
	void MigrateBenchmarkIds(json& stats, const std::string& folderName) {
		if (!stats.contains("benchmark_id"))
			stats["benchmark_id"] = folderName;
		if (!stats.contains("benchmark_folder_name"))
			stats["benchmark_folder_name"] = folderName;

		if (stats.value("source_version_id", std::string()).empty()) {
			const std::string sourceVersionId = SourceVersionFromFolderName(folderName);
			if (!sourceVersionId.empty())
				stats["source_version_id"] = sourceVersionId;
		}
	}

	void MigrateBenchmarkRegistry(json& registry) {
		if (!registry.contains("schema_version"))
			registry["schema_version"] = 1;
		if (!registry.contains("agent"))
			registry["agent"] = "";
		if (!registry.contains("benchmarks") || !registry.at("benchmarks").is_array())
			registry["benchmarks"] = json::array();
	}

	/**
	 * Training searched every "Skill Benchmarks" folder under the Models folder; it now reads only its build's.
	 * A stray benchmark moves into the build that holds it, or aside when no build does.
	 */
	void MoveStrayBenchmarks(RocketForge::SaveConversion& conversion) {
		for (const fs::path& stats : conversion.FilesNamed(STATS_FILE_NAME)) {
			const fs::path benchmark = stats.parent_path();
			if (benchmark.parent_path().filename() != STRAY_BENCHMARKS_FOLDER_NAME)
				continue;

			const fs::path build = conversion.EnclosingBuild(benchmark);

			if (build.empty()) {
				conversion.MoveAside(benchmark, "a benchmark outside every build, which training no longer reads");
				continue;
			}

			const fs::path target = build / BUILD_BENCHMARKS_FOLDER_NAME / benchmark.filename();
			if (fs::exists(target))
				conversion.MoveAside(benchmark, "a second copy of a benchmark its build already holds");
			else
				conversion.Rename(benchmark, target);
		}
	}

	// Schema 1 named types as the compiler printed them, which differ between Windows and Linux.
	void MigrateSchema1To2(json& compatibility) {
		const std::string rawParserType = compatibility.value("action_parser_type", std::string());

		for (const char* key : {"obs_builder_type", "action_parser_type"}) {
			if (compatibility.contains(key) && compatibility.at(key).is_string())
				compatibility[key] = RLGC::StableTypeName(compatibility.at(key).get<std::string>());
		}

		// The default policy key was the parser's raw type name; a key a parser chose itself stays as it is.
		const char* policyKey = "action_parser_policy_key";
		if (compatibility.contains(policyKey) && compatibility.at(policyKey) == rawParserType)
			compatibility[policyKey] = compatibility.at("action_parser_type");

		compatibility["schema_version"] = 2;
	}

	// A model's optimizer is a training setting of its group, so it no longer decides whether a saved policy can play.
	void MigrateSchema2To3(json& compatibility) {
		if (compatibility.contains("models") && compatibility.at("models").is_array())
			for (json& model : compatibility.at("models"))
				if (model.is_object())
					model.erase("optimizer_type");

		compatibility["schema_version"] = 3;
	}

	// The parser's policy key says the same, and stays put when a parser's class is renamed.
	void MigrateSchema3To4(json& compatibility) {
		compatibility.erase("action_parser_type");
		compatibility["schema_version"] = 4;
	}
}

bool RocketForge::MigratePolicyCompatibility(json& compatibility) {
	if (compatibility.value("schema_version", 1) > RocketForge::POLICY_COMPATIBILITY_SCHEMA_VERSION)
		return false;

	// One step per schema. A bump meant to retire old saves (changed obs or action meaning with unchanged tensor shapes)
	// adds no step, so older records keep their old schema and stop matching.
	if (compatibility.value("schema_version", 1) == 1)
		MigrateSchema1To2(compatibility);
	if (compatibility.value("schema_version", 1) == 2)
		MigrateSchema2To3(compatibility);
	if (compatibility.value("schema_version", 1) == 3)
		MigrateSchema3To4(compatibility);
	return true;
}

void RocketForge::MigratePolicyVersionStats(SaveConversion& conversion) {
	for (const fs::path& path : conversion.FilesNamed(STATS_FILE_NAME)) {
		json stats = *conversion.ReadJson(path);
		if (!stats.is_object())
			continue;

		const fs::path folder = path.parent_path();
		const auto compatibility = stats.find(COMPATIBILITY_KEY);

		if (compatibility == stats.end() || !compatibility->is_object()) {
			// A version without a record can't be checked, so it goes to the backup.
			conversion.MoveAside(folder, "no policy compatibility record, so no current build can tell whether it still plays");
			continue;
		}

		const json original = *compatibility;
		if (MigratePolicyCompatibility(*compatibility) && *compatibility != original)
			conversion.WriteJson(path, stats);
	}
}

void RocketForge::MigrateBenchmarks(SaveConversion& conversion) {
	MoveStrayBenchmarks(conversion);

	std::vector<fs::path> benchmarkStats;
	for (const fs::path& path : conversion.FilesNamed(STATS_FILE_NAME))
		if (IsBenchmarkFolder(path.parent_path()))
			benchmarkStats.push_back(path);

	for (const fs::path& path : benchmarkStats) {
		const std::string folderName = path.parent_path().filename().string();
		ConvertJsonFiles(conversion, {path}, [&](json& stats) { MigrateBenchmarkIds(stats, folderName); });
	}

	ConvertJsonFiles(conversion, conversion.FilesNamed(BENCHMARK_REGISTRY_FILE_NAME), MigrateBenchmarkRegistry);
}
