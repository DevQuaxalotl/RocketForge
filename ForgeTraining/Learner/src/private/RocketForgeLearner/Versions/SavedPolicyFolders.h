#pragma once

#include <RocketForgeInference/Networks/NetworkSet.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace RocketForge {

	/** Writes a saved policy's stats file through a temp file. Logs and returns false when the write fails. */
	bool WriteSavedPolicyStats(const std::filesystem::path& folder, const nlohmann::json& stats);

	/**
	 * Saves a policy and its stats to folder, which appears only once every file is written.
	 * Throws when a file can't be written or the folder can't be put in place.
	 */
	void SavePolicyFolder(const std::filesystem::path& folder, const NetworkSet& models, const nlohmann::json& stats);

	/** Appends value unless it is empty or already present. */
	template <typename T>
	void AppendUniqueNonEmpty(std::vector<T>& values, const T& value) {
		if (value.empty())
			return;

		if (std::find(values.begin(), values.end(), value) == values.end())
			values.push_back(value);
	}

	/** The segment ids whose saved policies this run may load: versionId, then each configured source id, without empties or repeats. */
	std::vector<std::string> GetLineageSourceIds(const std::string& versionId, const std::vector<std::string>& configuredSourceIds);

	/** Whether the saved policy is a leftover that a segment of the lineage chose not to use (UNUSED_BY_JSON_KEY). */
	bool IsUnusedByLineage(const nlohmann::json& stats, const std::set<std::string>& lineageSourceIds);

	/** GetLineageSourceIds as a set. */
	std::set<std::string> GetLineageSourceIdSet(const std::string& versionId, const std::vector<std::string>& configuredSourceIds);
}
