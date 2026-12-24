#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <RocketForgeInference/Core/Framework.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace RocketForge {

	/**
	 * The folder the learner keeps benchmarks in when its runtime config names none, guessed from the save folder's ancestors.
	 * Builds name their own, RocketForgeTraining::BuildStorage::SKILL_BENCHMARKS_FOLDER_NAME.
	 */
	inline constexpr const char* DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME = "Skill Benchmarks";

	/** Lightweight index entry for a saved skill benchmark folder. */
	struct SkillBenchmarkSummary {
		std::string id;
		std::string sourceStageName;
		std::string sourceVersionId;
		std::string createdAt;
		std::string path;
		uint64_t timesteps = 0;

		void Serialize(JsonArchive& ar) {
			ar.Field("id", id);
			ar.Field("source_stage_name", sourceStageName);
			ar.Field("source_version_id", sourceVersionId);
			ar.Field("created_at", createdAt);
			ar.Field("timesteps", timesteps);
			ar.Field("path", path);
		}
	};

	/**
	 * Persistent index of shared skill benchmark artifacts.
	 * Benchmarks are stored outside individual versions,
	 * so the registry keeps the source version linkage needed for cleanup and UI display.
	 */
	class SkillBenchmarkRegistry {
	public:
		static constexpr const char* REGISTRY_FILE_NAME = "benchmarks.json";
		static constexpr const char* ANCHOR_BENCHMARK_ID_KEY = "anchor_benchmark_id";

		/** The registry file in a benchmark folder. */
		static std::filesystem::path RegistryPathIn(const std::filesystem::path& benchmarkRoot) {
			std::filesystem::path path = benchmarkRoot / REGISTRY_FILE_NAME;
			path.make_preferred();
			return path;
		}

		SkillBenchmarkRegistry(std::filesystem::path registryPath, std::filesystem::path rootFolder, std::string agentName = {}) :
				_registryPath(std::move(registryPath)),
				_rootFolder(std::move(rootFolder)),
				_agentName(std::move(agentName)) {
			Load();
		}

		/** Reads the registry file; a missing or unreadable file reads as an empty registry. */
		void Load() {
			if (std::filesystem::exists(_registryPath)) {
				std::ifstream fIn(_registryPath);
				if (fIn.good()) {
					_data = nlohmann::json::parse(fIn, nullptr, false);

					if (!_data.is_discarded() && _data.is_object()) {
						EnsureRoot();
						return;
					}
				}
			}

			_data = {};
			EnsureRoot();
		}

		/** Writes the registry through a temp file, so a crash mid-write leaves the old file whole; logs a failed write. */
		void Save() const {
			const int indent = 4;
			std::string error;
			if (!WriteFileAtomically(_registryPath, _data.dump(indent), &error))
				RG_LOG("SkillBenchmarkRegistry::Save(): " << error);
		}

		/** Adds the benchmark, or replaces the entry with its id, and saves the file. */
		void UpsertBenchmark(const SkillBenchmarkSummary& benchmark) {
			EnsureRoot();

			// The registry stores paths relative to rootFolder; swap that in before saving.
			SkillBenchmarkSummary relativeBenchmark = benchmark;
			relativeBenchmark.path = MakeRelativePath(benchmark.path);

			nlohmann::json value;
			JsonSave(relativeBenchmark, value);

			if (nlohmann::json* existing = FindBenchmark(benchmark.id)) {
				*existing = value;
			} else {
				_data["benchmarks"].push_back(value);
			}

			Save();
		}

		/** Removes every entry whose path, relative to the root folder, is folder's, and saves the file. */
		void RemoveByPath(const std::filesystem::path& folder) {
			EnsureRoot();
			const std::string relPath = MakeRelativePath(folder);
			auto& benchmarks = _data["benchmarks"];
			for (auto it = benchmarks.begin(); it != benchmarks.end();) {
				if (it->value("path", "") == relPath)
					it = benchmarks.erase(it);
				else
					++it;
			}
			Save();
		}

		/** Benchmark the skill test measures anchor MMR against; empty when none has been chosen. */
		std::string GetAnchorBenchmarkId() const {
			auto itr = _data.find(ANCHOR_BENCHMARK_ID_KEY);
			return itr != _data.end() && itr->is_string() ? itr->get<std::string>() : std::string();
		}

		/** Records the anchor benchmark id and saves the file. */
		void SetAnchorBenchmarkId(const std::string& id) {
			EnsureRoot();
			_data[ANCHOR_BENCHMARK_ID_KEY] = id;
			Save();
		}

		/** Every benchmark the registry lists, in file order; for tests, which check what a save wrote. */
		std::vector<SkillBenchmarkSummary> ListBenchmarks() const {
			std::vector<SkillBenchmarkSummary> result = {};

			for (const auto& benchmark : _data.value("benchmarks", nlohmann::json::array())) {
				SkillBenchmarkSummary summary = {};
				JsonLoad(benchmark, summary);
				result.push_back(summary);
			}
			return result;
		}

	private:
		nlohmann::json& EnsureRoot() {
			if (!_data.is_object())
				_data = nlohmann::json::object();
			_data["schema_version"] = _data.value("schema_version", 1);
			_data["agent"] = _data.value("agent", _agentName);
			if (!_data.contains("benchmarks") || !_data["benchmarks"].is_array())
				_data["benchmarks"] = nlohmann::json::array();
			return _data;
		}

		std::string MakeRelativePath(const std::filesystem::path& path) const {
			std::error_code ec;
			std::filesystem::path rel = std::filesystem::relative(path, _rootFolder, ec);
			if (ec)
				rel = path;
			return rel.generic_string();
		}

		nlohmann::json* FindBenchmark(const std::string& benchmarkId) {
			for (auto& benchmark : _data["benchmarks"]) {
				if (benchmark.value("id", "") == benchmarkId)
					return &benchmark;
			}
			return nullptr;
		}

		std::filesystem::path _registryPath;
		std::filesystem::path _rootFolder;
		std::string _agentName;
		nlohmann::json _data;
	};
}
