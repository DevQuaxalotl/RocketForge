#pragma once

#include "AgentModelPaths.h"
#include "SaveConverter/SaveConverter.h"
#include "SaveConverter/SaveMigrationSteps.h"
#include "Storage/BuildStorage.h"
#include "Storage/StagedPath.h"

#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Core/SaveFormat.h>
#include <RocketForgeInference/Networks/ModelNames.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace RocketForgeTraining
{
	inline constexpr const char* IMPORTED_MODEL_METADATA_FILE_NAME = "imported_model.json";

	/** File-presence summary for an imported model's resolved loadable checkpoint folder. */
	struct ImportedModelTrainingFileStatus
	{
		bool hasPolicy = false;
		bool hasSharedHead = false;
		bool hasCritic = false;
		bool usesGoalCritic = false;
		bool hasGoalCritic = false;
		bool usesCriticTrunk = false;
		bool hasCriticTrunk = false;
		bool hasGoalCriticOptim = false;
		bool hasCriticTrunkOptim = false;

		/** The saved critic network count, and how many networks from the first have their weights and optimizer files. */
		int criticNetworks = 1;
		int criticNetworkFiles = 0;
		int criticNetworkOptimFiles = 0;

		bool usesHlGauss = false;
		bool hasHlGaussOptim = false;

		/** Why the histogram critic's saved state can't be read; reported as a missing training file. */
		std::string hlGaussError;

		std::vector<std::string> missingReachabilityFiles;
		bool hasAuxCritic = false;
		bool hasTransferOptim = false;
		bool hasPolicyOptim = false;
		bool hasSharedHeadOptim = false;
		bool hasCriticOptim = false;
		bool hasAuxCriticOptim = false;
		bool hasRunningStats = false;
		bool hasInferencePolicy = false;

		std::vector<std::string> MissingTrainingFiles() const;
		bool CanResumeTraining() const { return hasPolicy && MissingTrainingFiles().empty(); }

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("policy", hasPolicy);
			ar.Field("shared_head", hasSharedHead);
			ar.Field("critic", hasCritic);
			ar.Field("uses_goal_critic", usesGoalCritic);
			ar.Field("goal_critic", hasGoalCritic);
			ar.Field("requires_critic_trunk", usesCriticTrunk);
			ar.Field("critic_trunk", hasCriticTrunk);
			ar.Field("goal_critic_optim", hasGoalCriticOptim);
			ar.Field("critic_trunk_optim", hasCriticTrunkOptim);
			ar.Field("critic_networks", criticNetworks);
			ar.Field("critic_network_files", criticNetworkFiles);
			ar.Field("critic_network_optim_files", criticNetworkOptimFiles);
			ar.Field("hl_gauss", usesHlGauss);
			ar.Field("hl_gauss_optim", hasHlGaussOptim);
			ar.Field("hl_gauss_error", hlGaussError);
			ar.Field("missing_reachability_files", missingReachabilityFiles);
			ar.Field("aux_critic", hasAuxCritic);
			ar.Field("policy_optim", hasPolicyOptim);
			ar.Field("transfer_optim", hasTransferOptim);
			ar.Field("shared_head_optim", hasSharedHeadOptim);
			ar.Field("critic_optim", hasCriticOptim);
			ar.Field("aux_critic_optim", hasAuxCriticOptim);
			ar.Field("running_stats", hasRunningStats);
		}
	};

	/** Persistent metadata for a frozen model under an agent's Imported Models folder. */
	struct ImportedModelMetadata
	{
		int schemaVersion = 1;
		std::string folderName;
		std::string displayName;
		std::string targetAgentName;
		std::string sourceType = "external";
		std::string sourceBuildName;
		std::string sourceStageName;
		std::string sourceVersionId;
		std::string sourcePath;
		std::string importedAt;
		std::string notes;
		uint64_t latestTimesteps = 0;
		bool canUseForInference = false;
		bool canUseForTrainingResume = false;
		bool canUseForTrainingWarmStart = false;
		ImportedModelTrainingFileStatus files;

		/**
		 * MMR per mode ("1v1", "2v2", "3v3") to suggest when this model is picked as a skill reference.
		 * Empty for a model whose strength isn't known.
		 */
		std::map<std::string, float> defaultReferenceMmr;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("schema_version", schemaVersion, 1);
			ar.Field("folder_name", folderName);
			ar.Field("display_name", displayName);
			ar.Field("target_agent", targetAgentName);
			ar.Field("source_type", sourceType);
			ar.FieldNullIfEmpty("source_build", sourceBuildName);
			ar.FieldNullIfEmpty("source_stage", sourceStageName);
			ar.FieldNullIfEmpty("source_version_id", sourceVersionId);

			ar.Field("source_path", sourcePath);
			ar.Field("imported_at", importedAt);

			ar.Field("latest_timesteps", latestTimesteps);
			ar.Field("can_use_for_inference", canUseForInference);
			ar.Field("can_use_for_training_resume", canUseForTrainingResume);
			ar.Field("can_use_for_training_warm_start", canUseForTrainingWarmStart);

			// missing_training_files is derived on save and ignored on load.
			if (ar.IsSaving()) {
				nlohmann::json missing = nlohmann::json::array();
				for (const std::string& fileName : files.MissingTrainingFiles())
					missing.push_back(fileName);
				(*ar.Raw())["missing_training_files"] = missing;
			}

			ar.Field("files", files);
			ar.FieldNullIfEmpty("notes", notes);

			// Most models have none, so the key is written only when there is something to store.
			if (ar.IsLoading() || !defaultReferenceMmr.empty())
				ar.Field("default_reference_mmr", defaultReferenceMmr);
		}
	};

	/** Input options for importing a model into Imported Models. */
	struct ImportedModelImportConfig
	{
		std::string targetAgentName;
		std::filesystem::path sourceFolder;
		std::string folderName;
		std::string displayName;
		std::string sourceType = "external";
		std::string sourceBuildName;
		std::string sourceStageName;
		std::string sourceVersionId;
		std::string notes;
		bool overwrite = false;
	};

	/** Result of a completed imported model copy. */
	struct ImportedModelImportResult
	{
		std::filesystem::path importedModelRoot;
		std::filesystem::path resolvedModelFolder;
		ImportedModelMetadata metadata;
	};

	/** What a folder offered for import contains, read before anything is copied. */
	struct ImportSourceInspection
	{
		/** Folder the model files come from: the picked folder, or its newest numbered checkpoint. Empty when none loads. */
		std::filesystem::path modelFolder;

		/** Names of the model files inside modelFolder that an import copies. */
		std::vector<std::string> filesToCopy;
		uint64_t bytesToCopy = 0;
		uint64_t timesteps = 0;
		ImportedModelTrainingFileStatus files;

		/** The checkpoint's segment metadata when the source is a checkpoint inside a RocketForge build. */
		std::optional<TrainingSegmentMetadata> segment;

		bool IsLoadable() const { return !modelFolder.empty(); }
	};

	/**
	 * The files an import copies when they are present.
	 * A scripted policy's INFERENCE_POLICY.json also brings the artifacts it names.
	 */
	inline constexpr const char* IMPORTABLE_MODEL_FILE_NAMES[] = {
		RocketForge::POLICY_FILE_NAME,
		"SHARED_HEAD.lt",
		"CRITIC.lt",
		"GOAL_CRITIC.lt",
		"CRITIC_TRUNK.lt",
		"GOAL_CRITIC_OPTIM.lt",
		"CRITIC_TRUNK_OPTIM.lt",
		"HLG.lt",
		"HLG_OPTIM.lt",
		"HLG_STATE.json",
		"REACH_STATE.json",
		"REACH_PHI.lt",
		"REACH_PHI_OPTIM.lt",
		"REACH_PHI_POLICY.lt",
		"REACH_PHI_POLICY_OPTIM.lt",
		"REACH_PHI_CRITIC.lt",
		"REACH_PHI_CRITIC_OPTIM.lt",
		"REACH_PSI_CAR.lt",
		"REACH_PSI_CAR_OPTIM.lt",
		"REACH_PSI_BALL.lt",
		"REACH_PSI_BALL_OPTIM.lt",
		"REACH_PSI_CARSTATE.lt",
		"REACH_PSI_CARSTATE_OPTIM.lt",
		"AUX_CRITIC.lt",
		RocketForge::PPG_AUX_BUFFER_FILE_NAME,
		RocketForge::TRANSFER_OPTIMIZER_FILE_NAME,
		"POLICY_OPTIM.lt",
		"SHARED_HEAD_OPTIM.lt",
		"CRITIC_OPTIM.lt",
		"AUX_CRITIC_OPTIM.lt",
		"SIL_RETURN.lt",
		"SIL_RETURN_OPTIM.lt",
		"SIL_SCORING_MEAN.lt",
		"SIL_SCORING_MEAN_OPTIM.lt",
		"SIL_SCORING_UPPER1.lt",
		"SIL_SCORING_UPPER1_OPTIM.lt",
		"SIL_SCORING_UPPER2.lt",
		"SIL_SCORING_UPPER2_OPTIM.lt",
		"SIL_UPDATES.lt",
		RocketForge::RUNNING_STATS_FILE_NAME,
		"INFERENCE_POLICY.json",
		"agent_setup.json",
	};

	/**
	 * Reads a candidate import folder without copying anything.
	 * Accepts a folder holding model files, a folder of numbered checkpoints (the newest wins),
	 * or a RocketForge segment folder (its newest checkpoint).
	 */
	ImportSourceInspection InspectImportSource(const std::filesystem::path& sourceFolder);

	std::string SanitizeImportedModelFolderName(const std::string& text);
	std::filesystem::path GetAgentImportedModelsFolder(const std::string& agentName);
	std::vector<std::filesystem::path> GetAgentImportedModelSearchFolders(const std::string& agentName);
	std::filesystem::path ResolveImportedModelRoot(const std::string& agentName, const std::string& folderName);
	ImportedModelTrainingFileStatus InspectImportedModelTrainingFiles(const std::filesystem::path& modelFolder);
	std::optional<ImportedModelMetadata> LoadImportedModelMetadata(const std::filesystem::path& importedModelRoot);
	void SaveImportedModelMetadata(const std::filesystem::path& importedModelRoot, const ImportedModelMetadata& metadata);
	ImportedModelImportResult ImportExternalModel(const ImportedModelImportConfig& config);

	/** One discovered imported model under an agent's Imported Models folder(s). */
	struct DiscoveredImportedModel
	{
		std::string folderName;
		std::filesystem::path importedRoot;
		std::filesystem::path resolvedModelFolder;  
		ImportedModelMetadata metadata;             
		bool canUseForInference = false;
	};

	/**
	 * Enumerates imported models directly under the given search roots, skipping non-directories,
	 * "__"-prefixed and duplicate folder names, and folders that don't resolve.
	 */
	std::vector<DiscoveredImportedModel> EnumerateImportedModelsInRoots(const std::vector<std::filesystem::path>& searchRoots);

	/** Enumerates the agent's imported models across its configured search folders. */
	std::vector<DiscoveredImportedModel> EnumerateImportedModels(const std::string& agentName);
}

namespace RocketForgeTraining::ImportedModelStorageInternal
{
	/** Critic network index's saved file name: CRITIC.lt, CRITIC2.lt, CRITIC3.lt and so on, with an optional suffix before ".lt". */
	inline std::string CriticNetworkFileName(int index, const char* suffix)
	{
		return (index == 0 ? std::string("CRITIC") : "CRITIC" + std::to_string(index + 1)) + suffix + ".lt";
	}

	/**
	 * Reads a checkpoint's running stats as converting it to the current save format leaves them, or nothing without valid stats.
	 * An import converts its copy, so a source from an older RocketForge is inspected as it will be once copied.
	 */
	inline std::optional<nlohmann::json> ReadConvertedRunningStats(const std::filesystem::path& modelFolder) {
		std::ifstream file(modelFolder / RocketForge::RUNNING_STATS_FILE_NAME);
		if (!file)
			return std::nullopt;

		nlohmann::json stats = nlohmann::json::parse(file, nullptr, false);
		if (!stats.is_object())
			return std::nullopt;

		if (RocketForge::SaveFormatOf(modelFolder) < RocketForge::SAVE_FORMAT_VERSION) {
			RocketForge::MigrateRunningStats(stats, modelFolder);
			RocketForge::MigrateControllerCalibrations(stats);
		}

		return stats;
	}

	inline std::filesystem::path MakePreferredCopy(std::filesystem::path path)
	{
		path.make_preferred();
		return path;
	}

	inline std::optional<nlohmann::json> ReadJsonObject(const std::filesystem::path& path)
	{
		std::ifstream fIn(path);
		if (!fIn.good())
			return std::nullopt;

		nlohmann::json j = nlohmann::json::parse(fIn, nullptr, false);
		if (!j.is_object())
			return std::nullopt;
		return j;
	}

	/**
	 * Lists the reachability files a resume needs but lacks; REACH_STATE.json declares which heads and optimizer files exist.
	 * A coupled state has an action encoder on each trunk in place of the one that reads the observation.
	 * A malformed state, or head files without a readable state, report REACH_STATE.json itself.
	 */
	inline std::vector<std::string> MissingReachabilityFiles(const std::filesystem::path& folder, bool transfer) {
		const auto state = ReadJsonObject(folder / "REACH_STATE.json");
		if (state &&
			(state->value("schema_version", nlohmann::json()) != 1 || !state->value("enabled", nlohmann::json()).is_boolean() ||
			 !state->value("car_state_head", nlohmann::json()).is_boolean()))
			return {"REACH_STATE.json"};

		if (state && !state->at("enabled").get<bool>())
			return {};

		// States saved before coupling existed don't record it, and were never coupled.
		const nlohmann::json savedCoupling = state ? state->value("encoder_coupling", nlohmann::json(false)) : nlohmann::json(false);
		const bool coupled = savedCoupling.is_boolean() && savedCoupling.get<bool>();
		const auto expected = [coupled](std::string_view name) {
			const bool coupledEncoder = name.starts_with("REACH_PHI_POLICY") || name.starts_with("REACH_PHI_CRITIC");
			const bool observationEncoder = name == "REACH_PHI.lt" || name == "REACH_PHI_OPTIM.lt";
			return coupled ? !observationEncoder : !coupledEncoder;
		};

		std::vector<std::string> missing;

		for (const std::string_view name : IMPORTABLE_MODEL_FILE_NAMES) {
			if (!name.starts_with("REACH_") || !name.ends_with(".lt"))
				continue;

			const auto file = folder / name;

			if (!state) {
				if (std::filesystem::is_regular_file(file))
					return {"REACH_STATE.json"};
				continue;
			}

			if ((transfer && name.ends_with("_OPTIM.lt")) || !expected(name) ||
				(name.starts_with("REACH_PSI_CARSTATE") && !state->at("car_state_head").get<bool>()))
				continue;
			if (!std::filesystem::is_regular_file(file) || !std::filesystem::file_size(file))
				missing.emplace_back(name);
		}

		if (!state && std::filesystem::exists(folder / "REACH_STATE.json"))
			return {"REACH_STATE.json"};

		return missing;
	}

	inline std::filesystem::path ResolveImportSourceModelFolder(const std::filesystem::path& sourceFolder)
	{
		const std::filesystem::path modelFolder = RocketForge::CheckpointFolders::ResolveModelFolder(sourceFolder);
		if (!modelFolder.empty())
			return modelFolder;

		return RocketForge::CheckpointFolders::ResolveModelFolder(sourceFolder / BuildStorage::CHECKPOINTS_FOLDER_NAME);
	}

	/** The owning segment of a <segment>/checkpoints/<timesteps> folder, or nullopt for any other layout. */
	inline std::optional<TrainingSegmentMetadata> LoadCheckpointSegment(const std::filesystem::path& modelFolder)
	{
		const std::filesystem::path checkpointsFolder = modelFolder.parent_path();
		if (checkpointsFolder.filename() != BuildStorage::CHECKPOINTS_FOLDER_NAME)
			return std::nullopt;

		const std::optional<nlohmann::json> j = ReadJsonObject(checkpointsFolder.parent_path() / BuildStorage::SEGMENT_FILE_NAME);
		if (!j.has_value())
			return std::nullopt;

		TrainingSegmentMetadata segment = {};
		if (!RocketForge::JsonLoad(*j, segment).empty())
			return std::nullopt;
		return segment;
	}

	/** Adds the weight artifacts a scripted INFERENCE_POLICY.json names, when they sit beside it. */
	inline void AppendInferencePolicyArtifacts(const std::filesystem::path& modelFolder, std::vector<std::string>& fileNames)
	{
		const std::optional<nlohmann::json> policy = ReadJsonObject(modelFolder / "INFERENCE_POLICY.json");
		if (!policy.has_value())
			return;

		for (const char* key : { "artifact", "original_artifact" }) {
			if (!policy->contains(key) || !(*policy)[key].is_string())
				continue;

			// Only plain file names: an artifact path that leaves the folder is never copied.
			const std::string artifactName = (*policy)[key].get<std::string>();
			const std::filesystem::path artifactPath(artifactName);
			if (artifactName.empty() || artifactPath != artifactPath.filename())
				continue;

			const bool alreadyListed = std::find(fileNames.begin(), fileNames.end(), artifactName) != fileNames.end();
			if (!alreadyListed && std::filesystem::is_regular_file(modelFolder / artifactPath))
				fileNames.push_back(artifactName);
		}
	}

	inline std::filesystem::path WeaklyCanonicalOrAbsolute(const std::filesystem::path& path)
	{
		std::error_code error = {};
		std::filesystem::path result = std::filesystem::weakly_canonical(path, error);
		if (!error)
			return result;

		error = {};
		result = std::filesystem::absolute(path, error);
		return error ? path : result;
	}

	inline bool IsPathWithinOrEqual(const std::filesystem::path& parent, const std::filesystem::path& child)
	{
		const std::filesystem::path parentPath = WeaklyCanonicalOrAbsolute(parent);
		const std::filesystem::path childPath = WeaklyCanonicalOrAbsolute(child);
		if (parentPath == childPath)
			return true;

		std::error_code error = {};
		const std::filesystem::path relative = std::filesystem::relative(childPath, parentPath, error);
		if (error || relative.empty() || relative.is_absolute())
			return false;

		for (const std::filesystem::path& part : relative) {
			if (part == "..")
				return false;
		}
		return true;
	}

	inline uint64_t ReadRunningStatsTimesteps(const std::filesystem::path& modelFolder)
	{
		using nlohmann::json;

		const std::filesystem::path statsPath = modelFolder / RocketForge::RUNNING_STATS_FILE_NAME;
		if (!std::filesystem::exists(statsPath))
			return 0;

		std::ifstream fIn(statsPath);
		if (!fIn.good())
			return 0;

		const json j = json::parse(fIn, nullptr, false);
		if (!j.is_object())
			return 0;

		return j.value("total_timesteps", static_cast<uint64_t>(0));
	}

}

inline std::vector<std::string> RocketForgeTraining::ImportedModelTrainingFileStatus::MissingTrainingFiles() const
{
	std::vector<std::string> missing = missingReachabilityFiles;
	if (criticNetworks > 0 && !hasCritic)
		missing.push_back("CRITIC.lt");
	for (int index = std::max(1, criticNetworkFiles); index < criticNetworks; index++)
		missing.push_back(ImportedModelStorageInternal::CriticNetworkFileName(index, ""));
	if (usesGoalCritic && !hasGoalCritic)
		missing.push_back("GOAL_CRITIC.lt");
	if (usesCriticTrunk && !hasCriticTrunk)
		missing.push_back("CRITIC_TRUNK.lt");
	if (!hasRunningStats)
		missing.push_back(RocketForge::RUNNING_STATS_FILE_NAME);
	if (!hlGaussError.empty())
		missing.push_back(hlGaussError);
	if (hasTransferOptim)
		return missing;
	if (usesHlGauss && !hasHlGaussOptim)
		missing.push_back("HLG_OPTIM.lt");
	if (usesGoalCritic && !hasGoalCriticOptim)
		missing.push_back("GOAL_CRITIC_OPTIM.lt");
	if (usesCriticTrunk && !hasCriticTrunkOptim)
		missing.push_back("CRITIC_TRUNK_OPTIM.lt");
	if (!hasPolicyOptim)
		missing.push_back("POLICY_OPTIM.lt");
	if (criticNetworks > 0 && !hasCriticOptim)
		missing.push_back("CRITIC_OPTIM.lt");
	for (int index = std::max(1, criticNetworkOptimFiles); index < criticNetworks; index++)
		missing.push_back(ImportedModelStorageInternal::CriticNetworkFileName(index, "_OPTIM"));
	if (hasSharedHead && !hasSharedHeadOptim)
		missing.push_back("SHARED_HEAD_OPTIM.lt");
	if (hasAuxCritic && !hasAuxCriticOptim)
		missing.push_back("AUX_CRITIC_OPTIM.lt");
	return missing;
}

inline RocketForgeTraining::ImportSourceInspection RocketForgeTraining::InspectImportSource(const std::filesystem::path& sourceFolder)
{
	using namespace ImportedModelStorageInternal;

	ImportSourceInspection inspection = {};
	if (sourceFolder.empty() || !std::filesystem::is_directory(sourceFolder))
		return inspection;

	inspection.modelFolder = ResolveImportSourceModelFolder(MakePreferredCopy(sourceFolder));
	if (inspection.modelFolder.empty())
		return inspection;

	// HLG_WRITING marks a histogram critic save that never finished, so the folder isn't a usable source.
	if (std::filesystem::exists(inspection.modelFolder / "HLG_WRITING"))
		return {};

	inspection.files = InspectImportedModelTrainingFiles(inspection.modelFolder);
	for (std::string_view fileName : IMPORTABLE_MODEL_FILE_NAMES) {
		if (std::filesystem::is_regular_file(inspection.modelFolder / fileName))
			inspection.filesToCopy.emplace_back(fileName);
	}

	for (int index = 1; index < inspection.files.criticNetworks; index++) {
		for (const char* suffix : { "", "_OPTIM" }) {
			const std::string fileName = CriticNetworkFileName(index, suffix);
			if (std::filesystem::is_regular_file(inspection.modelFolder / fileName))
				inspection.filesToCopy.push_back(fileName);
		}
	}

	AppendInferencePolicyArtifacts(inspection.modelFolder, inspection.filesToCopy);

	for (const std::string& fileName : inspection.filesToCopy) {
		std::error_code error = {};
		const uintmax_t size = std::filesystem::file_size(inspection.modelFolder / fileName, error);
		if (!error)
			inspection.bytesToCopy += size;
	}

	inspection.timesteps = ReadRunningStatsTimesteps(inspection.modelFolder);
	if (inspection.timesteps == 0 && RocketForge::CheckpointFolders::IsAllDigits(inspection.modelFolder.filename().string()))
		inspection.timesteps = static_cast<uint64_t>(std::stoull(inspection.modelFolder.filename().string()));

	inspection.segment = LoadCheckpointSegment(inspection.modelFolder);
	return inspection;
}

inline std::string RocketForgeTraining::SanitizeImportedModelFolderName(const std::string& text)
{
	std::string result = {};
	bool lastWasSeparator = false;

	for (unsigned char c : text) {
		if (std::isalnum(c)) {
			result.push_back((char)c);
			lastWasSeparator = false;
		} else if ((c == '-' || c == '_' || c == '.') && !result.empty() && !lastWasSeparator) {
			result.push_back((char)c);
			lastWasSeparator = false;
		} else if (!lastWasSeparator) {
			result.push_back('-');
			lastWasSeparator = true;
		}
	}

	while (!result.empty() && (result.front() == '-' || result.front() == '_' || result.front() == '.'))
		result.erase(result.begin());
	while (!result.empty() && (result.back() == '-' || result.back() == '_' || result.back() == '.'))
		result.pop_back();

	return result.empty() ? "imported-model" : result;
}

inline std::filesystem::path RocketForgeTraining::GetAgentImportedModelsFolder(const std::string& agentName)
{
	using namespace ImportedModelStorageInternal;

	const std::filesystem::path modelsRoot = ResolveAgentModelsFolder(agentName);
	if (modelsRoot.empty())
		return {};

	return MakePreferredCopy(modelsRoot / BuildStorage::IMPORTED_MODELS_FOLDER_NAME);
}

inline std::vector<std::filesystem::path> RocketForgeTraining::GetAgentImportedModelSearchFolders(const std::string& agentName)
{
	using namespace ImportedModelStorageInternal;

	const std::filesystem::path importedRoot = GetAgentImportedModelsFolder(agentName);
	if (importedRoot.empty())
		return {};

	return { importedRoot };
}

inline std::filesystem::path RocketForgeTraining::ResolveImportedModelRoot(
	const std::string& agentName,
	const std::string& folderName)
{
	using namespace ImportedModelStorageInternal;

	if (folderName.empty())
		return {};

	for (const std::filesystem::path& root : GetAgentImportedModelSearchFolders(agentName)) {
		const std::filesystem::path candidate = root / folderName;
		if (!root.empty() && std::filesystem::exists(candidate))
			return MakePreferredCopy(candidate);
	}

	return {};
}

inline RocketForgeTraining::ImportedModelTrainingFileStatus RocketForgeTraining::InspectImportedModelTrainingFiles(
	const std::filesystem::path& modelFolder)
{
	ImportedModelTrainingFileStatus files = {};
	if (modelFolder.empty())
		return files;

	files.hasPolicy = std::filesystem::is_regular_file(modelFolder / RocketForge::POLICY_FILE_NAME);
	files.hasSharedHead = std::filesystem::is_regular_file(modelFolder / "SHARED_HEAD.lt");
	files.hasCritic = std::filesystem::is_regular_file(modelFolder / "CRITIC.lt");
	const std::optional<nlohmann::json> stats = ImportedModelStorageInternal::ReadConvertedRunningStats(modelFolder);

	if (stats) {
		files.usesGoalCritic = stats->value("goal_critic", false);
		files.usesCriticTrunk = RocketForge::CheckpointFolders::StatsUseCriticTrunk(*stats);
	} else {
		files.usesGoalCritic = RocketForge::CheckpointFolders::CheckpointUsesGoalCritic(modelFolder);
		files.usesCriticTrunk = RocketForge::CheckpointFolders::CheckpointUsesCriticTrunk(modelFolder);
	}

	files.hasGoalCritic = std::filesystem::is_regular_file(modelFolder / "GOAL_CRITIC.lt");
	files.hasCriticTrunk = std::filesystem::is_regular_file(modelFolder / "CRITIC_TRUNK.lt");
	files.hasGoalCriticOptim = std::filesystem::is_regular_file(modelFolder / "GOAL_CRITIC_OPTIM.lt");
	files.hasCriticTrunkOptim = std::filesystem::is_regular_file(modelFolder / "CRITIC_TRUNK_OPTIM.lt");

	try {
		files.usesHlGauss = RocketForge::HlGaussCheckpoint::Read(modelFolder).has_value();
	} catch (const std::exception& error) {
		files.hlGaussError = error.what();
	}

	const auto histogramOptimizer = modelFolder / "HLG_OPTIM.lt";
	files.hasHlGaussOptim = std::filesystem::is_regular_file(histogramOptimizer) && std::filesystem::file_size(histogramOptimizer) > 0;
	files.criticNetworks = RocketForge::CheckpointFolders::CheckpointCriticNetworks(modelFolder);

	if (stats) {
		const auto savedNetworks = stats->find("critic_networks");
		const bool recorded = savedNetworks != stats->end() && savedNetworks->is_number_integer() && *savedNetworks >= 0;
		files.criticNetworks = recorded ? savedNetworks->get<int>() : 1;
	}
	const auto countPresent = [&](const char* suffix) {
		int present = 0;
		while (present < files.criticNetworks
			&& std::filesystem::is_regular_file(modelFolder / ImportedModelStorageInternal::CriticNetworkFileName(present, suffix)))
			present++;
		return present;
	};
	files.criticNetworkFiles = countPresent("");
	files.criticNetworkOptimFiles = countPresent("_OPTIM");
	files.hasAuxCritic = std::filesystem::is_regular_file(modelFolder / "AUX_CRITIC.lt");
	files.hasTransferOptim = std::filesystem::is_regular_file(modelFolder / RocketForge::TRANSFER_OPTIMIZER_FILE_NAME);
	files.missingReachabilityFiles = ImportedModelStorageInternal::MissingReachabilityFiles(modelFolder, files.hasTransferOptim);
	files.hasPolicyOptim = std::filesystem::is_regular_file(modelFolder / "POLICY_OPTIM.lt");
	files.hasSharedHeadOptim = std::filesystem::is_regular_file(modelFolder / "SHARED_HEAD_OPTIM.lt");
	files.hasCriticOptim = std::filesystem::is_regular_file(modelFolder / "CRITIC_OPTIM.lt");
	files.hasAuxCriticOptim = std::filesystem::is_regular_file(modelFolder / "AUX_CRITIC_OPTIM.lt");
	files.hasRunningStats = std::filesystem::is_regular_file(modelFolder / RocketForge::RUNNING_STATS_FILE_NAME);
	files.hasInferencePolicy = files.hasPolicy || std::filesystem::is_regular_file(modelFolder / "INFERENCE_POLICY.json");
	return files;
}

inline std::optional<RocketForgeTraining::ImportedModelMetadata> RocketForgeTraining::LoadImportedModelMetadata(
	const std::filesystem::path& importedModelRoot)
{
	using nlohmann::json;
	using namespace ImportedModelStorageInternal;

	const std::filesystem::path metadataPath = importedModelRoot / IMPORTED_MODEL_METADATA_FILE_NAME;
	if (!std::filesystem::exists(metadataPath))
		return std::nullopt;

	std::ifstream fIn(metadataPath);
	if (!fIn.good())
		return std::nullopt;

	json j = json::parse(fIn, nullptr, false);
	if (!j.is_object())
		return std::nullopt;

	ImportedModelMetadata metadata = {};
	const std::vector<RocketForge::JsonError> loadErrors = RocketForge::JsonLoad(j, metadata);
	if (!loadErrors.empty())
		throw std::runtime_error("Malformed " + metadataPath.string() + ": " + loadErrors.front().ToString());

	// folder_name and display_name default to values from context that the struct's own Serialize can't see.
	// Apply them only when the key was absent; display_name falls back to folder_name.
	if (!j.contains("folder_name"))
		metadata.folderName = importedModelRoot.filename().string();
	if (!j.contains("display_name"))
		metadata.displayName = metadata.folderName;

	const std::filesystem::path modelFolder = RocketForge::CheckpointFolders::ResolveModelFolder(importedModelRoot);
	if (!modelFolder.empty()) {
		metadata.files = InspectImportedModelTrainingFiles(modelFolder);
		metadata.canUseForInference = metadata.files.hasInferencePolicy;
		metadata.canUseForTrainingWarmStart = metadata.files.hasPolicy;
		metadata.canUseForTrainingResume = metadata.files.CanResumeTraining();
		if (metadata.latestTimesteps == 0 && RocketForge::CheckpointFolders::IsAllDigits(modelFolder.filename().string()))
			metadata.latestTimesteps = static_cast<uint64_t>(std::stoull(modelFolder.filename().string()));
	}
	return metadata;
}

inline void RocketForgeTraining::SaveImportedModelMetadata(
	const std::filesystem::path& importedModelRoot,
	const ImportedModelMetadata& metadata)
{
	using namespace ImportedModelStorageInternal;

	nlohmann::json j;
	RocketForge::JsonSave(metadata, j);

	const int indent = 4;
	if (const std::error_code error = ReplaceFileContents(importedModelRoot / IMPORTED_MODEL_METADATA_FILE_NAME, j.dump(indent)))
		throw std::runtime_error("Failed to write imported model metadata: " + error.message());
}

inline RocketForgeTraining::ImportedModelImportResult RocketForgeTraining::ImportExternalModel(
	const ImportedModelImportConfig& config)
{
	using namespace ImportedModelStorageInternal;

	if (config.targetAgentName.empty())
		throw std::runtime_error("Target agent is required.");
	if (config.sourceFolder.empty() || !std::filesystem::is_directory(config.sourceFolder))
		throw std::runtime_error("Source model folder does not exist.");

	const std::filesystem::path sourceRoot = MakePreferredCopy(config.sourceFolder);
	const ImportSourceInspection inspection = InspectImportSource(sourceRoot);
	if (!inspection.IsLoadable()) {
		throw std::runtime_error(
			"No model found in " + sourceRoot.string() + ".\n"
			"Pick a folder that contains POLICY.lt or INFERENCE_POLICY.json, a folder of numbered checkpoints, or a segment folder.");
	}

	const std::string folderName = SanitizeImportedModelFolderName(
		config.folderName.empty() ? sourceRoot.filename().string() : config.folderName);
	const std::filesystem::path targetRoot = GetAgentImportedModelsFolder(config.targetAgentName);
	if (targetRoot.empty())
		throw std::runtime_error("Agent " + config.targetAgentName + " has no Models folder.");

	const std::filesystem::path importedModelRoot = MakePreferredCopy(targetRoot / folderName);

	if (IsPathWithinOrEqual(inspection.modelFolder, importedModelRoot) || IsPathWithinOrEqual(importedModelRoot, inspection.modelFolder))
		throw std::runtime_error("Cannot import a model into itself.");

	if (std::filesystem::exists(importedModelRoot) && !config.overwrite)
		throw std::runtime_error("Imported model folder already exists: " + importedModelRoot.string());

	RocketForge::EnsureSaveFormatMarker(targetRoot.parent_path());

	// Copy into a "__"-prefixed staging folder, which discovery skips,
	// so a failed copy never leaves a partial model or loses the one being replaced.
	const std::filesystem::path stagingRoot = MakePreferredCopy(targetRoot / ("__importing_" + folderName));
	try {
		std::filesystem::remove_all(stagingRoot);
		std::filesystem::create_directories(stagingRoot);
		for (const std::string& fileName : inspection.filesToCopy)
			std::filesystem::copy_file(inspection.modelFolder / fileName, stagingRoot / fileName);

		// Numbered checkpoints keep their setup at the segment root. Carry the file with the weights as it is,
		// since only the conversion below can read one from an older RocketForge.
		std::filesystem::path carriedSetup;
		if (!std::filesystem::exists(stagingRoot / "agent_setup.json")) {
			const auto setupPath = RocketForge::FindModelSetupFile(inspection.modelFolder);
			if (!setupPath.empty()) {
				carriedSetup = stagingRoot / setupPath.filename();
				std::filesystem::copy_file(setupPath, carriedSetup, std::filesystem::copy_options::overwrite_existing);
			}
		}

		// A source from an older RocketForge, or from outside one, is converted as it arrives.
		RocketForge::ConvertCopiedSaves(stagingRoot, RocketForge::SaveFormatOf(inspection.modelFolder));

		// The import keeps only the agent part of a carried training setup.
		if (!carriedSetup.empty() && carriedSetup.filename() != "agent_setup.json") {
			const auto setup = RocketForge::LoadModelAgentSetup(carriedSetup);
			std::filesystem::remove(carriedSetup);
			if (setup && !RocketForge::JsonSaveToFile(*setup, stagingRoot / "agent_setup.json"))
				throw std::runtime_error("Failed to save imported agent setup from " + carriedSetup.string());
		}

		std::filesystem::remove_all(importedModelRoot);
		std::filesystem::rename(stagingRoot, importedModelRoot);
	} catch (...) {
		std::error_code error = {};
		std::filesystem::remove_all(stagingRoot, error);
		throw;
	}

	const std::filesystem::path resolvedModelFolder = RocketForge::CheckpointFolders::ResolveModelFolder(importedModelRoot);
	if (resolvedModelFolder.empty())
		throw std::runtime_error("Imported model has no loadable model folder after copy.");

	const std::optional<TrainingSegmentMetadata>& segment = inspection.segment;
	const std::string defaultVersionId = segment ? segment->segmentId : sourceRoot.filename().string();

	ImportedModelMetadata metadata = {};
	metadata.folderName = folderName;
	metadata.displayName = config.displayName.empty() ? folderName : config.displayName;
	metadata.targetAgentName = config.targetAgentName;
	metadata.sourceType = config.sourceType.empty() ? "external" : config.sourceType;
	metadata.sourceBuildName = config.sourceBuildName.empty() && segment ? segment->buildName : config.sourceBuildName;
	metadata.sourceStageName = config.sourceStageName.empty() && segment ? segment->stageName : config.sourceStageName;
	metadata.sourceVersionId = config.sourceVersionId.empty() ? defaultVersionId : config.sourceVersionId;
	metadata.sourcePath = inspection.modelFolder.string();
	metadata.importedAt = BuildStorage::MakeTimestamp();
	metadata.notes = config.notes;
	metadata.latestTimesteps = inspection.timesteps;
	metadata.files = InspectImportedModelTrainingFiles(resolvedModelFolder);
	metadata.canUseForInference = metadata.files.hasInferencePolicy;
	metadata.canUseForTrainingWarmStart = metadata.files.hasPolicy;
	metadata.canUseForTrainingResume = metadata.files.CanResumeTraining();

	SaveImportedModelMetadata(importedModelRoot, metadata);

	return {
		importedModelRoot,
		resolvedModelFolder,
		metadata
	};
}

inline std::vector<RocketForgeTraining::DiscoveredImportedModel>
RocketForgeTraining::EnumerateImportedModelsInRoots(
	const std::vector<std::filesystem::path>& searchRoots)
{
	std::vector<DiscoveredImportedModel> discovered = {};
	std::set<std::string> seenFolderNames = {};

	for (const std::filesystem::path& importedRoot : searchRoots) {
		if (importedRoot.empty() || !std::filesystem::exists(importedRoot))
			continue;

		std::error_code error = {};
		for (const auto& entry : std::filesystem::directory_iterator(importedRoot, error)) {
			if (!entry.is_directory())
				continue;

			const std::string folderName = entry.path().filename().string();
			if (folderName.empty() || folderName.rfind("__", 0) == 0 || seenFolderNames.contains(folderName))
				continue;

			const std::filesystem::path modelFolder = RocketForge::CheckpointFolders::ResolveModelFolder(entry.path());
			if (modelFolder.empty())
				continue;

			seenFolderNames.insert(folderName);

			try {
				DiscoveredImportedModel model = {};
				model.folderName = folderName;
				model.importedRoot = entry.path();
				model.resolvedModelFolder = modelFolder;
				if (std::optional<ImportedModelMetadata> metadata = LoadImportedModelMetadata(entry.path()))
					model.metadata = std::move(*metadata);
				model.canUseForInference = InspectImportedModelTrainingFiles(modelFolder).hasInferencePolicy;
				discovered.push_back(std::move(model));
			} catch (const std::exception&) {
				// A single malformed imported_model.json must not abort discovery of the rest.
				continue;
			}
		}
	}

	return discovered;
}

inline std::vector<RocketForgeTraining::DiscoveredImportedModel>
RocketForgeTraining::EnumerateImportedModels(const std::string& agentName)
{
	return EnumerateImportedModelsInRoots(GetAgentImportedModelSearchFolders(agentName));
}
