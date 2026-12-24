#pragma once

#include <RocketForgeInference/Core/JsonArchive.h>

#include <cstdint>
#include <string>

namespace RocketForge {

	/** Parsed semantic segment version identifier used by the segment versioning helpers. */
	struct SegmentVersionNumber {
		int major = 1;
		int minor = 0;

		void Serialize(JsonArchive& ar) {
			// A versionOverride object missing a part reads it as 0, not as the struct's own default of (1, 0).
			ar.Field("major", major, 0);
			ar.Field("minor", minor, 0);
		}
	};

	/**
	 * Read-only summary used by the GUI and CLI when presenting saved Training Segments.
	 * Fields are derived from segment metadata and then enriched with checkpoint info.
	 */
	struct SegmentVersionSummary {
		std::string id;
		std::string type;
		int major = 1;
		int minor = 0;
		std::string notes;
		std::string createdAt;
		std::string updatedAt;
		std::string lastTrainedAt;
		std::string runName;
		std::string rootPath;
		std::string buildName;
		std::string sourceVersionId;
		std::string branchName = "main";
		std::string stageName;
		bool available = true;
		bool pinned = false;
		bool eligibleBenchmark = false;
		bool eligibleRLBot = false;
		uint64_t latestTimesteps = 0;

		/** True when latestTimesteps comes from an autosave under temp_checkpoints/ rather than a durable checkpoint. */
		bool latestIsAutosave = false;
		size_t modelCount = 0;
		double totalTrainingSeconds = 0.0;
		double skillRating = 0.0;
		bool hasSkillRating = false;
	};

	/** Formats a semantic segment id using the RocketForge `v<major>.<minor>` convention. */
	std::string MakeSegmentVersionId(int major, int minor);

	/**
	 * Parses the first `v<major>.<minor>` in text, such as UI text, a file name or stored metadata, ignoring case.
	 * Returns false when there is none or a part doesn't fit in an int.
	 */
	bool TryParseSegmentVersionId(const std::string& text, SegmentVersionNumber& out);
}
