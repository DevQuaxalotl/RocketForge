#pragma once

#include <cstdint>
#include <filesystem>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <set>
#include <string>
#include <vector>

/**
 * Folders of numbered checkpoints, each named after its timestep count, and what a checkpoint folder holds.
 * Where those folders sit in a Build belongs to RocketForgeTraining::BuildStorage.
 */
namespace RocketForge::CheckpointFolders {

	/** A copy of path with the platform's preferred separators. */
	std::filesystem::path MakePreferredCopy(std::filesystem::path path);

	bool IsAllDigits(const std::string& text);

	/** The number a numbered folder's name spells; empty when the name isn't all digits or overflows 64 bits. */
	std::optional<uint64_t> TryParseFolderNumber(const std::string& folderName);

	/** The numbers of basePath's numbered subfolders; empty when basePath is missing or isn't a folder. */
	std::set<int64_t> FindNumberedDirs(const std::filesystem::path& basePath);

	bool HasNumberedDirs(const std::filesystem::path& basePath);

	/** The goal critic flag from RUNNING_STATS.json, or from the component files of a folder without one. */
	bool CheckpointUsesGoalCritic(const std::filesystem::path& folder);

	/** Reads the critic layout from the running statistics of a checkpoint or an import. */
	bool StatsUseCriticTrunk(const nlohmann::json& stats);

	/**
	 * Whether the saved critic is split into a shared trunk and heads:
	 * from RUNNING_STATS.json, or from the trunk's files in a folder without one.
	 */
	bool CheckpointUsesCriticTrunk(const std::filesystem::path& folder);

	/** The critic count from RUNNING_STATS.json, or from the numbered component files of a folder without one. */
	int CheckpointCriticNetworks(const std::filesystem::path& folder);

	bool HasDirectModelFiles(const std::filesystem::path& folder);

	/** Resolves a loadable model folder from direct files or nested checkpoints. */
	std::filesystem::path ResolveModelFolder(const std::filesystem::path& rootFolder);

	/** The folder a run resumes from: loadFolder, or saveFolder when loadFolder is empty. */
	std::filesystem::path CheckpointLoadRoot(const std::filesystem::path& loadFolder, const std::filesystem::path& saveFolder);

	/**
	 * Whether folder holds a saved checkpoint: its running statistics or model files.
	 * An empty folder, such as one left by an interrupted save, doesn't count.
	 */
	bool HoldsCheckpoint(const std::filesystem::path& folder);

	/** The numbers of rootFolder's numbered subfolders that hold a checkpoint. */
	std::set<int64_t> FindCheckpointDirs(const std::filesystem::path& rootFolder);

	/** The highest-numbered folder in rootFolder that holds a checkpoint; empty when it has none. */
	std::filesystem::path GetMostRecentCheckpointIn(const std::filesystem::path& rootFolder);

	/** Where a checkpoint is written before PublishCheckpoint makes it visible: a sibling that numbered-folder scans skip. */
	std::filesystem::path StagingFolderFor(const std::filesystem::path& checkpointFolder);

	/**
	 * Moves a finished checkpoint from stagingFolder to checkpointFolder, replacing any checkpoint already there.
	 * A scan sees the old checkpoint or the new one, never a partly written folder.
	 * Throws std::filesystem::filesystem_error when a rename still fails after retries.
	 */
	void PublishCheckpoint(const std::filesystem::path& stagingFolder, const std::filesystem::path& checkpointFolder);

	/**
	 * Tidies what interrupted saves left in rootFolder:
	 * deletes unfinished staging folders, and puts back a checkpoint a publish had moved aside.
	 */
	void CleanUpInterruptedSaves(const std::filesystem::path& rootFolder);

	/** The oldest checkpoint folders beyond the newest `checkpointsToKeep`; a count below one keeps one. */
	std::vector<std::filesystem::path> GetCheckpointFoldersToPrune(const std::filesystem::path& rootFolder, size_t checkpointsToKeep = 1);
}
