#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace RocketForgeTraining {
	/** A build whose folder has moved to its new name. */
	struct RenamedBuild {
		std::string agentName;
		std::string oldName;
		std::string newName;
		std::filesystem::path oldRoot;
		std::filesystem::path newRoot;
	};

	/** What renaming one of agentName's builds to newBuildName would change; nothing is touched. */
	RenamedBuild PlanBuildRename(const std::string& agentName, const std::string& buildName, const std::string& newBuildName);

	/**
	 * Renames one of agentName's builds and updates every file that names it:
	 * the agent's presets and debug settings, its multi-mode exports, the Model Benchmark setup,
	 * and the static opponents and skill references of every agent's builds.
	 *
	 * Returns why each file that still names the old build couldn't be updated, such as a preset another run is using.
	 * Throws std::runtime_error, with nothing changed, when a trainer is using the build or the new name can't be used.
	 */
	std::vector<std::string> RenameAgentBuild(const std::string& agentName, const std::string& buildName, const std::string& newBuildName);

	/**
	 * Updates what a settings or selection file says about the build: entries that name it together with its agent,
	 * and paths into its folder.
	 * Returns whether anything changed.
	 */
	bool RenameBuildReferences(nlohmann::json& document, const RenamedBuild& renamed);
}
