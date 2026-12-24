#pragma once

#include "Settings/ForgeSettings.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace RocketForgeTraining {
	class BuildStorage;

	/** The folder of one saved opponent or skill benchmark. */
	struct SavedPolicyFolder {
		std::filesystem::path path;
		bool isBenchmark = false;

		/** Saved after the checkpoint that the entry goes back to; otherwise it's an opponent that no longer fits. */
		bool newer = false;

		uint64_t bytes = 0;
	};

	/** What later training left in the build that one queue entry won't use. */
	struct UnusedPolicies {
		size_t stageIndex = 0;

		/** The segment whose checkpoint the entry loads. */
		std::string startSegmentId;

		std::vector<SavedPolicyFolder> folders;
	};

	/**
	 * Lists, for each queue entry that goes back to an older checkpoint, the saved opponents and skill benchmarks from later training:
	 * the start segment's own, and those of the segments trained from it.
	 * When the entry also changes the timing, game mode or action parser, it adds the lineage's saved opponents that no longer fit.
	 *
	 * Leaves out what another entry of this queue or another of the agent's presets still loads, for itself or through its lineage,
	 * and later segments that the start segment has already trained on past.
	 * Lists nothing while one of the agent's presets can't be read, since it could need any of the files.
	 * A folder that several entries leave unused is listed for the first, so a later one never deletes what the first has saved since.
	 * settingsPath is the queue's own preset, or empty for a run without one.
	 * Entries with nothing to list are left out, and a param test, whose arms share a start, lists nothing.
	 */
	std::vector<UnusedPolicies> FindUnusedPolicies(
		const ForgeSettings& settings,
		const BuildStorage& storage,
		const std::filesystem::path& settingsPath
	);

	/** Counts and size for messages, such as "6 skill benchmarks and 4 saved opponents (310 MB)". */
	std::string DescribeUnusedPolicies(const std::vector<UnusedPolicies>& unused);

	/** Deletes the entry's folders and their registry entries. Logs a folder that can't be deleted and goes on. */
	void DeleteUnusedPolicies(const BuildStorage& storage, const UnusedPolicies& unused);

	/**
	 * Deletes the saved opponents and skill benchmarks of a segment that was just deleted, and of ancestors deleted before it,
	 * so a new segment that reuses one of their ids doesn't load them.
	 * Keeps those of a segment that a remaining one was trained from, which still loads them.
	 * lineage is the deleted segment's RecentPolicyVersionSourceIds, read before it was deleted.
	 */
	void DeletePoliciesOfDeletedSegment(const BuildStorage& storage, const std::vector<std::string>& lineage);

	/**
	 * Keeps the entry's folders and records in the start segment's own newer ones that segmentId doesn't use them,
	 * so its later restarts don't load them either.
	 * Those of segments trained from the start segment need no record, since segmentId never loads them.
	 * One would hide them from the segments they come from, whose lineage can include segmentId.
	 */
	void KeepUnusedPolicies(const UnusedPolicies& unused, const std::string& segmentId);
}
