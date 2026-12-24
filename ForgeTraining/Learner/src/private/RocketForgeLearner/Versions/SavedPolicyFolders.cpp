#include "SavedPolicyFolders.h"

#include <RocketForgeInference/Core/Framework.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Versions/PolicyCompatibility.h>

using namespace RocketForge;

bool RocketForge::WriteSavedPolicyStats(const std::filesystem::path& folder, const nlohmann::json& stats) {
	const int indent = 4;
	std::string error;
	if (WriteFileAtomically(folder / SAVED_POLICY_STATS_FILE_NAME, stats.dump(indent), &error))
		return true;

	RG_LOG("Warning: " << error);
	return false;
}

void RocketForge::SavePolicyFolder(const std::filesystem::path& folder, const NetworkSet& models, const nlohmann::json& stats) {
	const std::filesystem::path staging = CheckpointFolders::StagingFolderFor(folder);
	std::filesystem::remove_all(staging);
	std::filesystem::create_directories(staging);

	models.Save(staging);
	if (!WriteSavedPolicyStats(staging, stats))
		RG_ERR_CLOSE("Failed to save the policy in " << folder);

	CheckpointFolders::PublishCheckpoint(staging, folder);
}

std::vector<std::string> RocketForge::GetLineageSourceIds(
	const std::string& versionId,
	const std::vector<std::string>& configuredSourceIds
) {
	std::vector<std::string> sourceIds = {};
	AppendUniqueNonEmpty(sourceIds, versionId);
	for (const std::string& sourceId : configuredSourceIds)
		AppendUniqueNonEmpty(sourceIds, sourceId);

	return sourceIds;
}

std::set<std::string> RocketForge::GetLineageSourceIdSet(
	const std::string& versionId,
	const std::vector<std::string>& configuredSourceIds
) {
	const std::vector<std::string> sourceIds = GetLineageSourceIds(versionId, configuredSourceIds);
	return std::set<std::string>(sourceIds.begin(), sourceIds.end());
}

bool RocketForge::IsUnusedByLineage(const nlohmann::json& stats, const std::set<std::string>& lineageSourceIds) {
	const auto unusedBy = stats.find(UNUSED_BY_JSON_KEY);
	if (unusedBy == stats.end() || !unusedBy->is_array())
		return false;

	return std::any_of(unusedBy->begin(), unusedBy->end(), [&](const nlohmann::json& id) {
		return id.is_string() && lineageSourceIds.contains(id.get<std::string>());
	});
}
