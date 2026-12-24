#include "PolicyVersionManager.h"

#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeLearner/Ratings/SkillTestRuntime.h>
#include <RocketForgeLearner/Versions/PolicyCompatibility.h>
#include <RocketForgeLearner/Versions/SavedPolicyFolders.h>

#include <algorithm>
#include <fstream>
#include <optional>
#include <set>

using namespace nlohmann;
using namespace RocketForge;

std::string RocketForge::MakeRecentPolicyVersionFolderName(const std::string& versionId, uint64_t timesteps) {
	if (versionId.empty())
		return std::to_string(timesteps);

	return versionId + "_" + std::to_string(timesteps);
}

namespace {
	std::string ReadOptionalString(const json& j, const char* key) {
		if (!j.contains(key) || j.at(key).is_null())
			return {};
		return j.at(key).get<std::string>();
	}

	struct RecentPolicyVersionFolder {
		std::string sourceVersionId;
		uint64_t timesteps = 0;
		std::filesystem::path path;
		std::optional<json> policyCompatibility;
		bool savedByNewerBuild = false;
		json stats = json::object();
	};

	std::optional<RecentPolicyVersionFolder> TryParseRecentPolicyVersionFolderName(const std::filesystem::path& folder) {
		const std::string folderName = folder.filename().string();

		if (const std::optional<uint64_t> timesteps = CheckpointFolders::TryParseFolderNumber(folderName))
			return RecentPolicyVersionFolder{{}, timesteps.value(), folder};

		const size_t separator = folderName.find_last_of('_');
		if (separator == std::string::npos || separator + 1 >= folderName.size())
			return std::nullopt;

		const std::optional<uint64_t> timesteps = CheckpointFolders::TryParseFolderNumber(folderName.substr(separator + 1));
		if (!timesteps.has_value())
			return std::nullopt;

		return RecentPolicyVersionFolder{folderName.substr(0, separator), timesteps.value(), folder};
	}

	std::optional<RecentPolicyVersionFolder> ReadRecentPolicyVersionFolder(const std::filesystem::path& folder) {
		std::optional<RecentPolicyVersionFolder> parsed = TryParseRecentPolicyVersionFolderName(folder);

		RecentPolicyVersionFolder result = parsed.value_or(RecentPolicyVersionFolder{});
		result.path = folder;

		const std::filesystem::path jsonPath = folder / SAVED_POLICY_STATS_FILE_NAME;
		if (std::filesystem::exists(jsonPath)) {
			std::ifstream fIn(jsonPath);
			if (fIn.good()) {
				const json j = json::parse(fIn, nullptr, false);
				if (!j.is_discarded() && j.is_object()) {
					result.stats = j;
					const std::string sourceVersionId = ReadOptionalString(j, "source_version_id");
					if (!sourceVersionId.empty())
						result.sourceVersionId = sourceVersionId;
					if (j.contains("timesteps") && j.at("timesteps").is_number_unsigned())
						result.timesteps = j.at("timesteps").get<uint64_t>();
					else if (j.contains("timesteps") && j.at("timesteps").is_number_integer()) {
						const int64_t signedTimesteps = j.at("timesteps").get<int64_t>();
						if (signedTimesteps >= 0)
							result.timesteps = static_cast<uint64_t>(signedTimesteps);
					}
					if (j.contains(POLICY_COMPATIBILITY_JSON_KEY) && j.at(POLICY_COMPATIBILITY_JSON_KEY).is_object()) {
						result.policyCompatibility = j.at(POLICY_COMPATIBILITY_JSON_KEY);
						result.savedByNewerBuild =
							result.policyCompatibility->value("schema_version", 0) > POLICY_COMPATIBILITY_SCHEMA_VERSION;
					}
				}
			}
		}

		if (result.timesteps == 0 && !parsed.has_value())
			return std::nullopt;
		if (result.sourceVersionId.empty() && !parsed.has_value())
			return std::nullopt;

		return result;
	}

	std::vector<RecentPolicyVersionFolder> FindRecentPolicyVersionFolders(
		const std::filesystem::path& root,
		const std::vector<std::string>& sourceVersionIds) {

		std::vector<RecentPolicyVersionFolder> folders = {};
		if (root.empty() || !std::filesystem::exists(root) || !std::filesystem::is_directory(root))
			return folders;

		std::set<std::string> allowedSourceIds(sourceVersionIds.begin(), sourceVersionIds.end());
		for (const auto& entry : std::filesystem::directory_iterator(root)) {
			if (!entry.is_directory())
				continue;

			std::optional<RecentPolicyVersionFolder> folder = ReadRecentPolicyVersionFolder(entry.path());
			if (!folder.has_value())
				continue;
			if (!allowedSourceIds.empty() && !allowedSourceIds.contains(folder->sourceVersionId))
				continue;
			if (IsUnusedByLineage(folder->stats, allowedSourceIds))
				continue;

			folders.push_back(folder.value());
		}

		std::sort(folders.begin(), folders.end(), [](const auto& a, const auto& b) {
			if (a.timesteps != b.timesteps)
				return a.timesteps < b.timesteps;
			return a.sourceVersionId < b.sourceVersionId;
		});
		return folders;
	}
}

RocketForge::PolicyVersionManager::PolicyVersionManager(
	std::filesystem::path saveFolder,
	int maxVersions,
	int64_t tsPerVersion,
	const SkillTrackerConfig& skillTrackerConfig,
	const RLGC::EnvSetConfig& envSetConfig,
	bool managePolicyVersions
) :
		saveFolder(saveFolder),
		maxVersions(maxVersions),
		tsPerVersion(tsPerVersion),
		managePolicyVersions(managePolicyVersions),
		baseEnvSetConfig(envSetConfig) {
	if (managePolicyVersions && tsPerVersion < 1)
		RG_ERR_CLOSE("PolicyVersionManager: tsPerVersion must be at least 1 when managing policy versions, not " << tsPerVersion);

	skill.config = skillTrackerConfig;
	skill.curRatings.EnsureDefaultModes(skill.config);

	if (managePolicyVersions && !std::filesystem::exists(saveFolder))
		std::filesystem::create_directories(saveFolder);
}

RocketForge::PolicyVersionManager::~PolicyVersionManager() = default;

void RocketForge::PolicyVersionManager::ClearVersions() {
	versions.clear();
	protectedVersionKeys.clear();
}

RocketForge::PolicyVersion* RocketForge::PolicyVersionManager::FindVersion(const PolicyVersionKey& key) {
	for (auto& version : versions) {
		if (version.timesteps == key.timesteps && version.sourceVersionId == key.sourceVersionId)
			return &version;
	}
	return nullptr;
}

void RocketForge::PolicyVersionManager::SetProtectedVersions(const std::vector<PolicyVersionKey>& keys) {
	protectedVersionKeys = std::set<PolicyVersionKey>(keys.begin(), keys.end());
	PruneInMemoryVersions();
}

void RocketForge::PolicyVersionManager::PruneInMemoryVersions(const std::optional<PolicyVersionKey>& preserveKey) {
	while (maxVersions >= 0 && versions.size() > static_cast<size_t>(maxVersions)) {
		auto removable = std::find_if(versions.begin(), versions.end(), [&](const PolicyVersion& version) {
			const PolicyVersionKey key = { version.sourceVersionId, version.timesteps };
			return !protectedVersionKeys.contains(key)
				&& (!preserveKey.has_value() || key != preserveKey.value());
		});
		if (removable == versions.end())
			break;

		versions.erase(removable);
	}
}

RocketForge::PolicyVersion& RocketForge::PolicyVersionManager::AddVersion(const NetworkSet& modelsToClone, uint64_t timesteps) {
	RG_NO_GRAD;

	auto models = modelsToClone.ClonePolicy();

	// Left unsorted: sorting would move another version into the slot the returned reference points at.
	versions.push_back(PolicyVersion{timesteps, std::move(models)});

	return versions.back();
}

void RocketForge::PolicyVersionManager::PruneSavedVersions(uint64_t curTimesteps, const json& policyCompatibility) {
	if (!managePolicyVersions || maxVersions < 0)
		return;

	// Sorted oldest first.
	std::vector<RecentPolicyVersionFolder> savedFolders =
		FindRecentPolicyVersionFolders(saveFolder, GetLineageSourceIds(versionId, recentPolicyVersionSourceIds));

	std::erase_if(savedFolders, [&](const RecentPolicyVersionFolder& saved) {
		return saved.timesteps > curTimesteps || !saved.policyCompatibility.has_value() ||
			!PolicyCompatibilityMatches(*saved.policyCompatibility, policyCompatibility);
	});

	const size_t limit = static_cast<size_t>(maxVersions);
	for (size_t i = 0; i + limit < savedFolders.size(); ++i)
		std::filesystem::remove_all(savedFolders[i].path);
}

void RocketForge::PolicyVersionManager::SaveVersions(uint64_t curTimesteps) {
	if (!managePolicyVersions)
		return;

	RG_NO_GRAD;

	json policyCompatibility = {};
	bool hasPolicyCompatibility = false;
	for (auto& version : versions) {
		if (!version.saveWithCurrentVersion)
			continue;

		auto versionSaveFolder = saveFolder / MakeRecentPolicyVersionFolderName(versionId, version.timesteps);

		json j = {};
		j["timesteps"] = version.timesteps;
		j["source_version_id"] = versionId;
		if (!hasPolicyCompatibility) {
			policyCompatibility = BuildPolicyCompatibilityJSON(version.models, baseEnvSetConfig);
			hasPolicyCompatibility = true;
		}

		j[POLICY_COMPATIBILITY_JSON_KEY] = policyCompatibility;

		if (version.modelsSaved) {
			WriteSavedPolicyStats(versionSaveFolder, j);
		} else {
			SavePolicyFolder(versionSaveFolder, version.models, j);
			version.modelsSaved = true;
		}
	}

	if (hasPolicyCompatibility)
		PruneSavedVersions(curTimesteps, policyCompatibility);
}

void RocketForge::PolicyVersionManager::LoadVersions(const RocketForge::NetworkSet& modelsTemplate, uint64_t curTimesteps) {
	RG_NO_GRAD;

	RG_LOG("PolicyVersionManager::LoadVersions():");

	ClearVersions();

	if (managePolicyVersions)
		CheckpointFolders::CleanUpInterruptedSaves(saveFolder);

	const json currentCompatibility = BuildPolicyCompatibilityJSON(modelsTemplate, baseEnvSetConfig);
	PruneSavedVersions(curTimesteps, currentCompatibility);

	const std::vector<std::string> sourceIds = GetLineageSourceIds(versionId, recentPolicyVersionSourceIds);
	const std::vector<RecentPolicyVersionFolder> savedFolders = FindRecentPolicyVersionFolders(saveFolder, sourceIds);

	uint64_t skippedFutureVersions = 0;
	uint64_t skippedUnrecordedVersions = 0;
	uint64_t skippedIncompatibleVersions = 0;
	uint64_t skippedBadModelVersions = 0;
	uint64_t skippedNewerVersions = 0;
	for (const auto& saved : savedFolders) {
		uint64_t savedTimesteps = saved.timesteps;
		if (savedTimesteps > curTimesteps) {
			skippedFutureVersions++;
			continue;
		}

		if (saved.savedByNewerBuild) {
			skippedNewerVersions++;
			continue;
		}

		// The save converter moves these aside; one copied in by hand is left for its owner.
		if (!saved.policyCompatibility.has_value()) {
			skippedUnrecordedVersions++;
			continue;
		}

		if (!PolicyCompatibilityMatches(saved.policyCompatibility.value(), currentCompatibility)) {
			skippedIncompatibleVersions++;
			continue;
		}

		NetworkSet loadedModels = modelsTemplate.ClonePolicy();
		const bool includeCritic = false;
		std::optional<std::string> loadError;
		try {
			loadedModels.Load(saved.path, includeCritic);
		} catch (const std::exception& e) {
			loadError = e.what();
		} catch (...) {
			loadError = "unknown load error";
		}

		if (loadError.has_value()) {
			RG_LOG(" > Skipping bad recent policy version " << saved.path.filename() << ": " << loadError.value());

			skippedBadModelVersions++;
			continue;
		}

		PolicyVersion version = {};
		version.timesteps = savedTimesteps;
		version.models = std::move(loadedModels);
		version.sourceVersionId = saved.sourceVersionId;
		version.rootFolder = saved.path;
		versions.push_back(std::move(version));
		PruneInMemoryVersions();
	}

	SortVersions();

	if (skippedFutureVersions > 0)
		RG_LOG(" > Skipped " << skippedFutureVersions << " recent policy version(s) newer than the loaded checkpoint");
	if (skippedUnrecordedVersions > 0)
		RG_LOG(" > Skipped " << skippedUnrecordedVersions << " recent policy version(s) without compatibility metadata");
	if (skippedIncompatibleVersions > 0)
		RG_LOG(" > Skipped " << skippedIncompatibleVersions << " recent policy version(s) with incompatible policy metadata");
	if (skippedBadModelVersions > 0)
		RG_LOG(" > Skipped " << skippedBadModelVersions << " unreadable recent policy version(s)");
	if (skippedNewerVersions > 0)
		RG_LOG(" > Skipped " << skippedNewerVersions << " recent policy version(s) saved by a newer build");
	RG_LOG(" > Loaded " << versions.size() << " version(s)");
}

void RocketForge::PolicyVersionManager::SortVersions() {
	auto fnCompareVersions = [](const PolicyVersion& a, const PolicyVersion& b) { return a.timesteps < b.timesteps; };

	std::stable_sort(versions.begin(), versions.end(), fnCompareVersions);
}

void RocketForge::PolicyVersionManager::OnIteration(PPOLearner* ppo, Report& report, int64_t totalTimesteps, int64_t prevTotalTimesteps) {
	if (managePolicyVersions && ((totalTimesteps / tsPerVersion > prevTotalTimesteps / tsPerVersion) || (prevTotalTimesteps == 0))) {
		PolicyVersion& version = AddVersion(ppo->Networks(), totalTimesteps);
		version.sourceStageName = sourceStageName;
		version.sourceVersionId = versionId;
		version.saveWithCurrentVersion = true;
		PruneInMemoryVersions(PolicyVersionKey{ version.sourceVersionId, version.timesteps });
	}

	if (skill.config.enabled) {
		if ((uint64_t)totalTimesteps >= skill.nextRunTimestep) {
			RunSkillMatches(ppo, report, totalTimesteps);
		}

		report["Skill/Next Run Timestep"] = skill.nextRunTimestep;
	}
}

void RocketForge::PolicyVersionManager::AddRunningStatsToJSON(nlohmann::json& json) {
	if (skill.config.enabled) {
		skill.curRatings.WriteToJSON(json);
		json["skill_next_run_timestep"] = skill.nextRunTimestep;
		json["skill_last_run_timestep"] = skill.lastRunTimestep;
	}
}

void RocketForge::PolicyVersionManager::LoadRunningStatsFromJSON(const nlohmann::json& json) {
	if (skill.config.enabled) {
		// A resume must not continue without its ratings, or write them back over a newer build's.
		if (json.contains("skill_ratings")) {
			RequireCurrentMmrScale(json, "the resumed checkpoint's running stats");
			skill.curRatings.ReadFromJSON(json, skill.config);
		}

		skill.nextRunTimestep = json.value("skill_next_run_timestep", (uint64_t)0);
		skill.lastRunTimestep = json.value("skill_last_run_timestep", (uint64_t)0);

		// A test scheduled under a longer interval than the one configured now runs at the new interval's end instead.
		// Without a last test, which older stats don't record, the interval counts from the start of training.
		skill.nextRunTimestep = std::min(skill.nextRunTimestep, skill.lastRunTimestep + GetSkillMaxRunIntervalTimesteps(skill.config));

		skill.curRatings.EnsureDefaultModes(skill.config);
	}
}
