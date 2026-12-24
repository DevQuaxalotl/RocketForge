#pragma once

#include <compare>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

namespace RocketForge {
	/**
	 * A save format. release counts the formats that public releases have used.
	 * While the next one is in development, each change to it raises devRevision instead, so "2-dev.3" leads up to "2".
	 */
	struct SaveFormatVersion {
		int release = 0;

		/** 0 once the format is released. */
		int devRevision = 0;

		bool operator==(const SaveFormatVersion&) const = default;

		/** Orders by age: a release is newer than every dev revision that led to it. */
		constexpr std::strong_ordering operator<=>(const SaveFormatVersion& other) const {
			if (release != other.release)
				return release <=> other.release;

			const bool released = devRevision == 0;
			const bool otherReleased = other.devRevision == 0;
			if (released != otherReleased)
				return released <=> otherReleased;

			return devRevision <=> other.devRevision;
		}

		/** "2", or "2-dev.3" for a dev revision. */
		std::string ToString() const;
	};

	/** The first public release's saves, which carry no marker. */
	inline constexpr SaveFormatVersion FIRST_RELEASE_SAVE_FORMAT = {.release = 1};

	/**
	 * The save format this build reads and writes; ForgeGUI and `ForgeConsoleTrainer upgrade-saves` convert any older one to it.
	 * CodeStandards.md (DESIGN-8) says when to raise it, and how to release it.
	 *
	 * Format 2: segments are named by version, checkpoints record their critic layout,
	 * settings are in their current fields, and every agent setup records its behaviour version (see BehaviorVersion.h).
	 * Development builds saved these revisions of it, which the converter still reads:
	 * 2: the learner refactor's saves.
	 * 3: agent setups record critic_value_heads, and each head records the agent-wide add_layer_norm.
	 * 4: entropy and Fisher calibrations are keyed by the policy architecture alone, so they carry across stages and segments.
	 * 5: every agent setup records its behaviour version.
	 * 6: saved policies record their action parser's policy key without its class name,
	 *    and TouchBallRewardV2 and VelocityPlayerToBallRewardV2 are saved under the originals' names.
	 */
	inline constexpr SaveFormatVersion SAVE_FORMAT_VERSION = {.release = 2};

	/** The marker file at the root of a converted folder: an agent's Models folder, or a model folder outside one. */
	inline constexpr const char* SAVE_FORMAT_FILE_NAME = "save_format.json";

	/** A folder holds saves in an older format; the message names the conversion command. */
	class OldSaveFormatError : public std::runtime_error {
	public:
		using std::runtime_error::runtime_error;
	};

	/** The version in folder's marker, or empty when the folder has no readable marker. */
	std::optional<SaveFormatVersion> ReadSaveFormatVersion(const std::filesystem::path& folder);

	/** Writes the current version into folder's marker, creating the folder. Throws if the write fails. */
	void WriteSaveFormatMarker(const std::filesystem::path& folder);

	/**
	 * The folder whose marker decides path's format: the nearest folder from path upward that holds a marker,
	 * else the nearest agent Models folder (named Models, or holding builds.json), else path's own folder.
	 */
	std::filesystem::path SaveFormatRoot(const std::filesystem::path& path);

	/**
	 * The format of the saves that decide path's format, from its root's marker.
	 * An unmarked root has the first release's, even with nothing saved there yet.
	 */
	SaveFormatVersion SaveFormatOf(const std::filesystem::path& path);

	/**
	 * True when a file other than a hidden one sits anywhere under folder.
	 * Hidden entries, such as the catalog cache and a build's writer lock, and empty folders aren't saves.
	 */
	bool HoldsSaves(const std::filesystem::path& folder);

	/**
	 * Throws OldSaveFormatError when the saves that decide path's format are older than this build's,
	 * and std::runtime_error when a newer build wrote them.
	 * A root with no saves yet, or an empty path, passes.
	 */
	void RequireCurrentSaveFormat(const std::filesystem::path& path);

	/**
	 * Marks root as the current format when nothing is saved there yet; a root a new save is about to create calls it first.
	 * Throws as RequireCurrentSaveFormat does when root already holds saves in another format.
	 */
	void EnsureSaveFormatMarker(const std::filesystem::path& root);

	/** The command that converts the saves at root, as the error messages and the upgrade guide give it. */
	std::string UpgradeSavesCommand(const std::filesystem::path& root);
}
