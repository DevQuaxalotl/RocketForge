#pragma once

#include <RocketForgeInference/Agents/Agent.h>

#include <filesystem>
#include <string>

namespace RocketForgeTraining
{
	/** Resolves the stable Models root for a named agent. */
	std::filesystem::path ResolveAgentModelsFolder(const std::string& agentName);
	/** Resolves the stable Models root for agent runtime metadata. */
	std::filesystem::path ResolveAgentModelsFolder(const Agent* agent);
	/**
	 * Returns the agent's canonical Models directory as a path relative to the repo root (PROJECT_ROOT),
	 * using forward slashes — suitable for rclone remote paths on the training pod.
	 * Resolves through the agent's real modelPath, so the agent's registration must be linked in.
	 */
	std::string ResolveAgentModelsRelativePath(const std::string& agentName);

	/** The path relative to the repo root (PROJECT_ROOT) with forward slashes, or the path itself when it has no relative form (another drive). */
	std::string MakeRepoRelativePath(const std::filesystem::path& path);

	/**
	 * Finds a path that settings saved, possibly on another machine or OS.
	 * A path that doesn't exist here but has a Bots folder resolves to the same place under this repo root.
	 * Any other path is returned as saved.
	 */
	std::filesystem::path ResolveSavedRepoPath(const std::string& savedPath);
}
