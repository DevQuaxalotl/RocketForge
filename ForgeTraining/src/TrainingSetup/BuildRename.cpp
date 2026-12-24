#include "BuildRename.h"

#include "AgentModelPaths.h"
#include "Settings/ForgeDebugSettings.h"
#include "Settings/ForgePresets.h"
#include "Settings/ForgeSettings.h"
#include "StaticOpponents/StaticOpponentSelectionInternal.h"
#include "Storage/BuildStorage.h"
#include "Storage/SettingsFileLock.h"
#include "Storage/TrainingBuildLock.h"
#include "TrainingSetup/MultiModeExportConfig.h"

#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using nlohmann::json;

namespace RocketForgeTraining {
	namespace {
		enum class FileOwner {
			/** The file can name builds of any agent, so each entry says whose it means. */
			AnyAgent,

			/** The file belongs to the renamed build's agent and names builds without saying whose they are. */
			RenamedAgent,
		};

		std::string WithForwardSlashes(std::string path) {
			std::replace(path.begin(), path.end(), '\\', '/');
			return path;
		}

		/** Rewrites a path at or below the build's old folder, whichever way its slashes go; returns false for any other text. */
		bool MovePath(std::string& saved, const std::string& oldRoot, const std::string& newRoot) {
			const std::string portable = WithForwardSlashes(saved);
			const bool inside =
				!oldRoot.empty() && portable.starts_with(oldRoot) && (portable.size() == oldRoot.size() || portable[oldRoot.size()] == '/');
			if (!inside)
				return false;

			std::string moved = newRoot + portable.substr(oldRoot.size());
			if (saved.find('\\') != std::string::npos)
				std::replace(moved.begin(), moved.end(), '/', '\\');

			const bool changed = moved != saved;
			saved = std::move(moved);
			return changed;
		}

		std::string TextOr(const json& object, const char* key, const std::string& missing) {
			const auto value = object.find(key);
			return value != object.end() && value->is_string() ? value->get<std::string>() : missing;
		}

		/** A static opponent or skill reference entry. */
		bool RenameSelectionEntry(json& entry, const RenamedBuild& renamed) {
			// An imported model isn't in any build, though its entry records the default one.
			const bool imported = TextOr(entry, "source_stage", {}) == StaticOpponentSelectionInternal::IMPORTED_MODEL_STAGE_KEY;
			if (imported || TextOr(entry, "source_agent", {}) != renamed.agentName ||
				TextOr(entry, "source_build", RocketForge::DEFAULT_BUILD_NAME) != renamed.oldName)
				return false;

			entry["source_build"] = renamed.newName;

			const std::string oldLabel = renamed.agentName + " / " + renamed.oldName + " / ";
			const std::string displayName = TextOr(entry, "display_name", {});
			if (displayName.starts_with(oldLabel))
				entry["display_name"] = renamed.agentName + " / " + renamed.newName + " / " + displayName.substr(oldLabel.size());

			return true;
		}

		bool RenameNode(json& node, const RenamedBuild& renamed, FileOwner owner) {
			if (node.is_string()) {
				std::string text = node.get<std::string>();
				const bool moved = MovePath(text, renamed.oldRoot.generic_string(), renamed.newRoot.generic_string()) ||
					MovePath(text, MakeRepoRelativePath(renamed.oldRoot), MakeRepoRelativePath(renamed.newRoot));
				if (moved)
					node = text;

				return moved;
			}

			bool changed = false;

			if (node.is_object()) {
				changed = RenameSelectionEntry(node, renamed);

				// A Model Benchmark model.
				if (TextOr(node, "agentName", {}) == renamed.agentName && TextOr(node, "buildName", {}) == renamed.oldName) {
					node["buildName"] = renamed.newName;
					changed = true;
				}

				// A segment of a multi-mode export.
				if (owner == FileOwner::RenamedAgent && node.contains("segment") && TextOr(node, "build", {}) == renamed.oldName) {
					node["build"] = renamed.newName;
					changed = true;
				}
			}

			if (node.is_structured()) {
				for (json& child : node)
					changed = RenameNode(child, renamed, owner) || changed;
			}

			return changed;
		}

		/** The debug tab's opponent, saved as MakeStaticSelectionKey made it. */
		bool RenameSelectionKey(json& debugSettings, const RenamedBuild& renamed) {
			const auto debug = debugSettings.find("debug");
			if (debug == debugSettings.end() || !debug->is_object())
				return false;

			const std::string key = TextOr(*debug, "staticOpponentSelectionKey", {});
			const auto keyStart = [&renamed](const std::string& buildName) {
				// Without a stage and version the key ends in both of their separators; the stage follows the first.
				const std::string noStageKey = RocketForge::MakeStaticSelectionKey(renamed.agentName, buildName, {}, {});
				return noStageKey.substr(0, noStageKey.size() - 1);
			};

			const std::string oldStart = keyStart(renamed.oldName);
			if (!key.starts_with(oldStart) || key.starts_with(oldStart + StaticOpponentSelectionInternal::IMPORTED_MODEL_STAGE_KEY))
				return false;

			(*debug)["staticOpponentSelectionKey"] = keyStart(renamed.newName) + key.substr(oldStart.size());
			return true;
		}

		enum class FileKind {
			/** A run locks its preset, and a preset that names no build means the default one. */
			Preset,

			Other,
		};

		/** The file with the build renamed in it, or empty when it doesn't name the build. Throws when it can't be read. */
		std::optional<json> RenamedDocument(const fs::path& path, FileKind kind, const RenamedBuild& renamed, FileOwner owner) {
			std::ifstream file(path);
			if (!file.good())
				return std::nullopt;

			std::stringstream text;
			text << file.rdbuf();

			const bool allowExceptions = false;
			json document = json::parse(text.str(), nullptr, allowExceptions);

			if (!document.is_object()) {
				if (text.str().find(renamed.oldName) == std::string::npos)
					return std::nullopt;

				throw std::runtime_error(path.string() + " can't be read");
			}

			bool changed = RenameNode(document, renamed, owner);

			if (owner == FileOwner::RenamedAgent) {
				const std::string unnamed = kind == FileKind::Preset ? RocketForge::DEFAULT_BUILD_NAME : "";

				if (TextOr(document, "buildName", unnamed) == renamed.oldName) {
					document["buildName"] = renamed.newName;
					changed = true;
				}

				changed = RenameSelectionKey(document, renamed) || changed;
			}

			return changed ? std::optional<json>(std::move(document)) : std::nullopt;
		}

		/** Rewrites one file in place and adds the reason to problems when it can't. */
		void RenameInFile(
			const fs::path& path,
			FileKind kind,
			const RenamedBuild& renamed,
			FileOwner owner,
			std::vector<std::string>& problems
		) {
			try {
				if (!RenamedDocument(path, kind, renamed, owner))
					return;

				// Locked only now, so a preset that another run is using matters only when it names the build.
				std::optional<SettingsFileLock> lock;
				if (kind == FileKind::Preset)
					lock.emplace(path);

				const std::optional<json> document = RenamedDocument(path, kind, renamed, owner);
				std::string error;
				if (document && !RocketForge::WriteFileAtomically(path, document->dump(RocketForge::DetectJsonIndent(path)), &error))
					problems.push_back(path.string() + ": " + error);
			} catch (const std::exception& error) {
				problems.push_back(error.what());
			}
		}

		void RenameInPresets(const std::string& agentName, const RenamedBuild& renamed, std::vector<std::string>& problems) {
			// Another agent's preset can still name the build's folder, as the teacher of a transfer stage.
			const FileOwner owner = agentName == renamed.agentName ? FileOwner::RenamedAgent : FileOwner::AnyAgent;

			for (const std::string& preset : ListPresetNames(agentName))
				RenameInFile(GetPresetSettingsPath(agentName, preset), FileKind::Preset, renamed, owner, problems);
		}

		void RenameInModels(const std::string& agentName, const RenamedBuild& renamed, std::vector<std::string>& problems) {
			const fs::path models = ResolveAgentModelsFolder(agentName);
			std::error_code error;

			for (const fs::directory_entry& build : fs::directory_iterator(models, error)) {
				RenameInFile(
					build.path() / BuildStorage::STATIC_OPPONENTS_FILE_NAME,
					FileKind::Other,
					renamed,
					FileOwner::AnyAgent,
					problems
				);
				RenameInFile(
					build.path() / BuildStorage::SKILL_REFERENCES_FILE_NAME,
					FileKind::Other,
					renamed,
					FileOwner::AnyAgent,
					problems
				);
			}

			if (agentName != renamed.agentName)
				return;

			for (const fs::directory_entry& exported : fs::directory_iterator(models / RLBOT_MULTI_MODE_FOLDER_NAME, error))
				RenameInFile(
					exported.path() / RLBOT_MULTI_MODE_META_FILE_NAME,
					FileKind::Other,
					renamed,
					FileOwner::RenamedAgent,
					problems
				);
		}
	}
}

bool RocketForgeTraining::RenameBuildReferences(json& document, const RenamedBuild& renamed) {
	return RenameNode(document, renamed, FileOwner::AnyAgent);
}

RocketForgeTraining::RenamedBuild RocketForgeTraining::PlanBuildRename(
	const std::string& agentName,
	const std::string& buildName,
	const std::string& newBuildName
) {
	const fs::path models = ResolveAgentModelsFolder(agentName);

	return {
		agentName,
		buildName,
		newBuildName,
		BuildStorage(models, buildName).BuildRoot(),
		BuildStorage(models, newBuildName).BuildRoot()
	};
}

std::vector<std::string> RocketForgeTraining::RenameAgentBuild(
	const std::string& agentName,
	const std::string& buildName,
	const std::string& newBuildName
) {
	const BuildStorage storage(ResolveAgentModelsFolder(agentName), buildName);
	const RenamedBuild renamed = PlanBuildRename(agentName, buildName, newBuildName);

	// Only a check: Windows can't move a folder that holds an open lock file, so the lock is let go before the rename.
	std::make_unique<TrainingBuildLock>(renamed.oldRoot).reset();

	std::string error;
	if (!storage.RenameBuild(newBuildName, &error))
		throw std::runtime_error(error.empty() ? "The build could not be renamed." : error);

	std::vector<std::string> problems;
	std::vector<std::string> agents = AgentRegistry::GetAvailableAgents();
	if (std::find(agents.begin(), agents.end(), agentName) == agents.end())
		agents.push_back(agentName);

	for (const std::string& agent : agents) {
		try {
			RenameInPresets(agent, renamed, problems);
			RenameInModels(agent, renamed, problems);
		} catch (const std::exception& failure) {
			problems.push_back(agent + ": " + failure.what());
		}
	}

	RenameInFile(GetDefaultForgeDebugSettingsPath(agentName), FileKind::Other, renamed, FileOwner::RenamedAgent, problems);
	RenameInFile(GetDefaultModelBenchmarkSettingsPath(), FileKind::Other, renamed, FileOwner::AnyAgent, problems);

	return problems;
}
