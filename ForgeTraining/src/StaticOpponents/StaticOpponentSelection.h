#pragma once

#include <RocketForgeInference/Core/Framework.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace RocketForgeTraining
{
	/** Identifies a saved training segment or imported model selected as a static opponent. */
	struct StaticOpponentSelectionEntry
	{
		std::string sourceAgentName;
		std::string sourceBuildName;
		std::string sourceStageName;
		std::string sourceVersionId;
		std::string displayName;
		std::filesystem::path checkpointPath;

		/** Exact source runtime configuration resolved from the selected model. */
		std::optional<RocketForge::AgentSetupSnapshot> agentSetup;

		/** Serializes this entry to/from the "static_opponents" array of a selection file. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/**
	 * Candidate shown in the static opponent picker.
	 * This may be a saved stage version with a loadable checkpoint,
	 * or an imported model folder already present under an agent's Models/Imported Models root.
	 */
	struct StaticOpponentCandidate
	{
		StaticOpponentSelectionEntry selection;
		std::string notes;
		uint64_t latestTimesteps = 0;
		double skillRating = 0.0;
		bool hasSkillRating = false;
		bool selected = false;

		/**
		 * MMR per mode to start from when the source becomes a skill reference; a mode without one is calibrated.
		 * It's an imported model's default_reference_mmr, or else the ratings that the source's checkpoint was measured at.
		 */
		std::map<std::string, float> defaultReferenceMmr;
	};

	/** Returns the stable identity persisted by debug and selection UIs for one entry. */
	std::string MakeStaticOpponentSelectionKey(const StaticOpponentSelectionEntry& entry);

	/** Returns all eligible versions that can be selected as static opponents for the target agent. */
	std::vector<StaticOpponentCandidate> ListStaticOpponentCandidates(const std::string& targetAgentName);

	/** Returns all eligible versions that can be selected as static opponents for the target Build. */
	std::vector<StaticOpponentCandidate> ListStaticOpponentCandidates(
		const std::string& targetAgentName,
		const std::string& targetBuildName);

	/** Loads the persisted per-agent static opponent allowlist. */
	std::vector<StaticOpponentSelectionEntry> LoadStaticOpponentSelection(const std::string& targetAgentName);

	/** Loads the persisted per-Build static opponent allowlist. */
	std::vector<StaticOpponentSelectionEntry> LoadStaticOpponentSelection(
		const std::string& targetAgentName,
		const std::string& targetBuildName);

	/** Saves the per-agent static opponent allowlist. */
	void SaveStaticOpponentSelection(const std::string& targetAgentName, const std::vector<StaticOpponentSelectionEntry>& entries);

	/** Saves the per-Build static opponent allowlist without copying source model folders. */
	void SaveStaticOpponentSelection(
		const std::string& targetAgentName,
		const std::string& targetBuildName,
		const std::vector<StaticOpponentSelectionEntry>& entries);

	/**
	 * Writes entries to a selection file at path, each resolved to its source's setup and latest checkpoint as a Build's own list is.
	 * For a run that trains against static opponents without changing the Build's list.
	 */
	void SaveStaticOpponentSelectionToPath(
		const std::filesystem::path& path,
		const std::string& targetAgentName,
		const std::string& targetBuildName,
		const std::vector<StaticOpponentSelectionEntry>& entries
	);

	/** Validates the per-agent static opponent registry. No model folders are copied. */
	void SyncStaticOpponentSelection(const std::string& targetAgentName);

	/**
	 * Rewrites the per-Build static opponent registry with each entry resolved to its source's latest checkpoint.
	 * An entry that can't be resolved on this machine is skipped by training and written back exactly as stored.
	 * No model folders are copied.
	 */
	void SyncStaticOpponentSelection(const std::string& targetAgentName, const std::string& targetBuildName);

	/** Every engine the Build's selected static opponents need, resolved from their sources as training will. */
	std::vector<RocketSim::EngineId> ResolveStaticOpponentEngines(const std::string& targetAgentName, const std::string& targetBuildName);
}
