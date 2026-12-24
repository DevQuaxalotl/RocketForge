#pragma once

#include "Settings/ForgeSettings.h"
#include "StageQueue/StageQueueRunner.h"

#include <string>
#include <vector>

namespace RocketForgeTraining {
	class BuildStorage;

	/**
	 * The files and folders one queue run reads or writes, as repo-relative forward-slash paths
	 * in rclone glob syntax (literal names already escaped).
	 */
	struct SyncManifest {
		/** Exact files, or file globs such as "<build>/segments/*\/segment.json". */
		std::vector<std::string> metadataPaths;
		/** Folder globs ending in "/**". */
		std::vector<std::string> folderGlobs;
		/**
		 * The queue segments' temp_checkpoints folders, as "/**" globs.
		 * Kept apart from folderGlobs so the default filter keeps excluding them:
		 * consumers push these autosaves as a crash backup and pull them only on request or to seed a pod.
		 */
		std::vector<std::string> tempCheckpointGlobs;

		/** Each queue segment's newest autosave folder, where it is ahead of the segment's last saved checkpoint, as "/**" globs. */
		std::vector<std::string> unsavedAutosaveGlobs;
	};

	/** Which part of the manifest a rendered filter list covers. */
	enum class SyncManifestScope {
		/** Metadata files, the segment folders, the pools, and the static opponents and skill references; never temp checkpoints. */
		Full,

		/** Only the metadata files — the small set a consumer needs before it can compute the full manifest. */
		MetadataOnly,

		/** Only the queue segments' temp_checkpoints folders. */
		TempCheckpoints,

		/** Only the newest autosave of each queue segment whose last saved checkpoint is older. */
		UnsavedAutosaves,
	};

	/** Inputs BuildSyncManifest cannot derive from settings and storage alone. */
	struct SyncManifestContext {
		/** The agent's Models directory relative to the repo root (see ResolveAgentModelsRelativePath). */
		std::string modelsRel;
		/** The run's preset settings file relative to the repo root, with forward slashes; empty leaves it out of the manifest. */
		std::string settingsRel;
		/** Static-opponent and skill-reference folder globs relative to the repo root (see ListOpponentModelSyncPaths). */
		std::vector<std::string> staticOpponentGlobs;
	};

	/** Escapes the characters rclone reads as pattern syntax, so text matches only itself. */
	std::string RcloneGlobLiteral(const std::string& text);

	/**
	 * Metadata files for the whole build, the full folders of every segment the queue touches,
	 * the lineage-filtered recent-policy and skill-benchmark pools, the static opponents and skill references,
	 * and each transfer stage's teacher checkpoint. Throws when a teacher lies outside Bots/.
	 */
	SyncManifest BuildSyncManifest(
		const ForgeSettings& settings,
		const BuildStorage& storage,
		const SegmentInspector& inspect,
		const SyncManifestContext& context);

	/**
	 * Renders one scope of the manifest as an rclone filter list with rules relative to the Bots/ directory,
	 * ending in "- **" so anything unlisted is excluded.
	 */
	std::string FormatRcloneFilter(const SyncManifest& manifest, SyncManifestScope scope);

	/** What MergeRecordedSegmentIds took over from a remote copy, and what it could not place. */
	struct RecordedProgressMerge {
		/** The number of entries, slots, skip flags and targets updated, plus one when the finished run's list changed. */
		int updated = 0;

		/** Segments the local file names since this merge. */
		std::vector<std::string> adoptedSegmentIds;

		/** Segments the remote recorded since the last sync that the local file still doesn't name. */
		std::vector<std::string> unplacedSegmentIds;
	};

	/**
	 * Adopts the progress a remote run recorded in its copy of a preset's settings, keeping every other local edit.
	 * lastSynced is the remote copy as it was at the previous sync, or null when there was none.
	 * Only what changed since then is the remote run's doing: progress that still stands as it did, but is gone locally, was reset here.
	 * Without it, everything the remote recorded is adopted.
	 *
	 * Queue entries are matched by their settings, so a reordered queue keeps its records;
	 * an entry edited since is matched by its stage, unless several entries of that stage could be meant.
	 * A matched entry is pointed at the recorded segment the way the queue runner records one,
	 * unless both sides recorded a different segment since the last sync, when the local one stays.
	 * It also takes the target the runner lowered when the stage was skipped, unless the user changed that target.
	 * An entry recorded with a segment that the remote's finished run trained goes back to "never run", as finishing here would do.
	 *
	 * Param tests adopt each arm's ids and skipped flag by arm name (AdoptRecordedParamTestProgress); then the local queue is re-expanded.
	 * A queue and a param test adopt nothing from each other, nor do copies that name different builds.
	 */
	RecordedProgressMerge MergeRecordedSegmentIds(ForgeSettings& local, const ForgeSettings& remote, const ForgeSettings* lastSynced);
}
