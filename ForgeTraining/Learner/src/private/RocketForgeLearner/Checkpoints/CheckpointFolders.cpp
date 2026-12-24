#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>

#include <RocketForgeInference/Networks/ModelNames.h>

#include <nlohmann/json.hpp>
#include <charconv>
#include <fstream>
#include <cctype>
#include <chrono>
#include <limits>
#include <optional>
#include <system_error>
#include <thread>

namespace {
	constexpr const char* STAGING_SUFFIX = ".saving";
	constexpr const char* REPLACED_SUFFIX = ".replaced";
}

std::filesystem::path RocketForge::CheckpointFolders::MakePreferredCopy(std::filesystem::path path) {
	path.make_preferred();
	return path;
}

bool RocketForge::CheckpointFolders::IsAllDigits(const std::string& text) {
	if (text.empty())
		return false;

	for (char c : text) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
	}

	return true;
}

std::optional<uint64_t> RocketForge::CheckpointFolders::TryParseFolderNumber(const std::string& folderName) {
	if (!IsAllDigits(folderName))
		return std::nullopt;

	uint64_t number = 0;
	const char* end = folderName.data() + folderName.size();
	const auto [parsedEnd, error] = std::from_chars(folderName.data(), end, number);
	if (error != std::errc() || parsedEnd != end)
		return std::nullopt;

	return number;
}

std::set<int64_t> RocketForge::CheckpointFolders::FindNumberedDirs(const std::filesystem::path& basePath) {
	std::set<int64_t> results = {};
	if (!std::filesystem::exists(basePath) || !std::filesystem::is_directory(basePath))
		return results;

	for (const auto& entry : std::filesystem::directory_iterator(basePath)) {
		if (!entry.is_directory())
			continue;

		const std::optional<uint64_t> number = TryParseFolderNumber(entry.path().filename().string());
		if (!number.has_value() || number.value() > (uint64_t)std::numeric_limits<int64_t>::max())
			continue;

		results.insert((int64_t)number.value());
	}

	return results;
}

bool RocketForge::CheckpointFolders::HasNumberedDirs(const std::filesystem::path& basePath) {
	return !FindNumberedDirs(basePath).empty();
}

bool RocketForge::CheckpointFolders::CheckpointUsesGoalCritic(const std::filesystem::path& folder) {
	// A checkpoint records its layout in RUNNING_STATS.json; a folder of bare model files is read from its files.
	std::ifstream file(folder / RUNNING_STATS_FILE_NAME);

	if (file) {
		const auto stats = nlohmann::json::parse(file, nullptr, false);
		return stats.is_object() && stats.value("goal_critic", false);
	}

	return std::filesystem::exists(folder / "GOAL_CRITIC.lt") || std::filesystem::exists(folder / "GOAL_CRITIC_OPTIM.lt");
}

bool RocketForge::CheckpointFolders::StatsUseCriticTrunk(const nlohmann::json& stats) {
	if (!stats.is_object())
		return false;

	// Before the trunk had its own flag, only the goal critic split the critic.
	const auto trunk = stats.find("critic_trunk");

	return trunk != stats.end() && trunk->is_boolean() ? trunk->get<bool>() : stats.value("goal_critic", false);
}

bool RocketForge::CheckpointFolders::CheckpointUsesCriticTrunk(const std::filesystem::path& folder) {
	std::ifstream file(folder / RUNNING_STATS_FILE_NAME);

	if (file)
		return StatsUseCriticTrunk(nlohmann::json::parse(file, nullptr, false));

	return std::filesystem::exists(folder / "CRITIC_TRUNK.lt") || std::filesystem::exists(folder / "CRITIC_TRUNK_OPTIM.lt");
}

int RocketForge::CheckpointFolders::CheckpointCriticNetworks(const std::filesystem::path& folder) {
	std::ifstream file(folder / RUNNING_STATS_FILE_NAME);

	if (file) {
		const auto stats = nlohmann::json::parse(file, nullptr, false);
		const auto networks = stats.is_object() ? stats.find("critic_networks") : stats.end();
		return networks != stats.end() && networks->is_number_integer() && *networks >= 0 ? networks->get<int>() : 1;
	}

	const auto savedNetwork = [&](int index) {
		const std::string name = "CRITIC" + std::to_string(index + 1);
		return std::filesystem::is_regular_file(folder / (name + ".lt")) || std::filesystem::is_regular_file(folder / (name + "_OPTIM.lt"));
	};

	int networks = 1;
	while (savedNetwork(networks))
		networks++;

	return networks;
}

bool RocketForge::CheckpointFolders::HasDirectModelFiles(const std::filesystem::path& folder) {
	return std::filesystem::exists(folder / POLICY_FILE_NAME) || std::filesystem::exists(folder / "SHARED_HEAD.lt") ||
		std::filesystem::exists(folder / "CRITIC.lt") || std::filesystem::exists(folder / "INFERENCE_POLICY.json");
}

std::filesystem::path RocketForge::CheckpointFolders::ResolveModelFolder(const std::filesystem::path& rootFolder) {
	if (rootFolder.empty() || !std::filesystem::exists(rootFolder))
		return {};

	// External exports can include stale or empty numbered folders beside the loadable root model files,
	// so direct files take precedence.
	if (HasDirectModelFiles(rootFolder))
		return rootFolder;

	if (HasNumberedDirs(rootFolder))
		return GetMostRecentCheckpointIn(rootFolder);

	return {};
}

std::filesystem::path RocketForge::CheckpointFolders::CheckpointLoadRoot(
	const std::filesystem::path& loadFolder,
	const std::filesystem::path& saveFolder
) {
	return loadFolder.empty() ? saveFolder : loadFolder;
}

bool RocketForge::CheckpointFolders::HoldsCheckpoint(const std::filesystem::path& folder) {
	return std::filesystem::exists(folder / RUNNING_STATS_FILE_NAME) || HasDirectModelFiles(folder);
}

std::set<int64_t> RocketForge::CheckpointFolders::FindCheckpointDirs(const std::filesystem::path& rootFolder) {
	std::set<int64_t> numbers = FindNumberedDirs(rootFolder);
	std::erase_if(numbers, [&](int64_t timesteps) { return !HoldsCheckpoint(rootFolder / std::to_string(timesteps)); });
	return numbers;
}

std::filesystem::path RocketForge::CheckpointFolders::GetMostRecentCheckpointIn(const std::filesystem::path& rootFolder) {
	const std::set<int64_t> numbers = FindCheckpointDirs(rootFolder);
	if (numbers.empty())
		return {};

	return MakePreferredCopy(rootFolder / std::to_string(*numbers.rbegin()));
}

std::filesystem::path RocketForge::CheckpointFolders::StagingFolderFor(const std::filesystem::path& checkpointFolder) {
	std::filesystem::path staging = checkpointFolder;
	staging += STAGING_SUFFIX;
	return staging;
}

namespace {
	constexpr int PUBLISH_RENAME_ATTEMPTS = 8;
	constexpr std::chrono::milliseconds FIRST_RENAME_RETRY_DELAY{50};

	// Windows refuses to rename a folder while another process, such as a virus scanner or an indexer,
	// has a file in it open, and those holds are brief.
	void RenameWithRetries(const std::filesystem::path& from, const std::filesystem::path& to) {
		std::chrono::milliseconds delay = FIRST_RENAME_RETRY_DELAY;

		for (int attempt = 1;; attempt++) {
			std::error_code error;
			std::filesystem::rename(from, to, error);
			if (!error)
				return;

			if (attempt == PUBLISH_RENAME_ATTEMPTS)
				throw std::filesystem::filesystem_error("Couldn't publish a checkpoint", from, to, error);

			std::this_thread::sleep_for(delay);
			delay *= 2;
		}
	}

	std::filesystem::path ReplacedFolderFor(const std::filesystem::path& checkpointFolder) {
		std::filesystem::path replaced = checkpointFolder;
		replaced += REPLACED_SUFFIX;
		return replaced;
	}

	// A publish interrupted between its two renames leaves only the copy it moved aside, so that copy goes back.
	void RestoreReplacedCheckpoint(const std::filesystem::path& checkpointFolder) {
		const std::filesystem::path replaced = ReplacedFolderFor(checkpointFolder);
		if (std::filesystem::exists(replaced) && !std::filesystem::exists(checkpointFolder))
			RenameWithRetries(replaced, checkpointFolder);
	}
}

void RocketForge::CheckpointFolders::PublishCheckpoint(
	const std::filesystem::path& stagingFolder,
	const std::filesystem::path& checkpointFolder
) {
	// A rename can't replace a folder, so an existing checkpoint steps aside first and goes only once the new one is in place.
	RestoreReplacedCheckpoint(checkpointFolder);
	const std::filesystem::path replaced = ReplacedFolderFor(checkpointFolder);
	std::filesystem::remove_all(replaced);

	const bool replacing = std::filesystem::exists(checkpointFolder);
	if (replacing)
		RenameWithRetries(checkpointFolder, replaced);

	RenameWithRetries(stagingFolder, checkpointFolder);

	if (replacing)
		std::filesystem::remove_all(replaced);
}

void RocketForge::CheckpointFolders::CleanUpInterruptedSaves(const std::filesystem::path& rootFolder) {
	std::error_code error;
	if (!std::filesystem::is_directory(rootFolder, error))
		return;

	std::vector<std::filesystem::path> leftovers = {};

	for (const auto& entry : std::filesystem::directory_iterator(rootFolder, error)) {
		const std::string suffix = entry.path().extension().string();
		if (entry.is_directory() && (suffix == STAGING_SUFFIX || suffix == REPLACED_SUFFIX))
			leftovers.push_back(entry.path());
	}

	for (const std::filesystem::path& folder : leftovers) {
		std::filesystem::path checkpointFolder = folder;
		checkpointFolder.replace_extension();

		if (folder.extension() == REPLACED_SUFFIX) {
			// A copy that can't be put back yet stays for a later save to restore.
			try {
				RestoreReplacedCheckpoint(checkpointFolder);
			} catch (const std::filesystem::filesystem_error&) {
				continue;
			}
		}

		std::error_code removeError;
		std::filesystem::remove_all(folder, removeError);
	}
}

std::vector<std::filesystem::path> RocketForge::CheckpointFolders::GetCheckpointFoldersToPrune(
	const std::filesystem::path& rootFolder,
	size_t checkpointsToKeep
) {
	std::vector<std::filesystem::path> toPrune = {};
	if (checkpointsToKeep < 1)
		checkpointsToKeep = 1;

	std::set<int64_t> allTimesteps = FindCheckpointDirs(rootFolder);
	if (allTimesteps.size() <= checkpointsToKeep)
		return toPrune;

	const size_t pruneCount = allTimesteps.size() - checkpointsToKeep;
	size_t pruned = 0;

	for (int64_t timesteps : allTimesteps) {
		if (pruned >= pruneCount)
			break;

		toPrune.push_back(MakePreferredCopy(rootFolder / std::to_string(timesteps)));
		pruned++;
	}

	return toPrune;
}
