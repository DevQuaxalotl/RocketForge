#include "SaveMigrationSteps.h"

#include "TrainingSetup/SegmentVersioning.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <optional>
#include <regex>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	constexpr const char* SEGMENT_FILE_NAME = "segment.json";
	constexpr const char* BUILD_FILE_NAME = "build.json";
	constexpr const char* RLBOT_EXPORTS_FILE_NAME = "rlbot_exports.json";
	constexpr const char* SEGMENTS_FOLDER_NAME = "segments";
	constexpr const char* JSON_EXTENSION = ".json";

	// The conversion's record of the renames it planned, by build.
	constexpr const char* RECORDED_RENAMES_KEY = "segment_renames";

	// Fields that hold a segment id, in segments, builds, training setups and the registries that name a source segment.
	constexpr const char* SEGMENT_ID_KEYS[] = {"segment_id", "parent_segment_id", "active_segment_id", "version_id", "source_version_id"};

	// Training setups also list their version id among their settings.
	constexpr const char* VERSION_ID_GROUP = "Versioning";
	constexpr const char* VERSION_ID_NAME = "Version ID";

	uint64_t TimestepsFromPath(const std::string& text) {
		const std::string name = fs::path(text).filename().string();
		const bool digits = !name.empty() && std::all_of(name.begin(), name.end(), [](unsigned char c) { return std::isdigit(c); });
		return digits ? std::stoull(name) : 0;
	}

	/**
	 * Older segments named their id segment_revision, could lack last_trained_at, saved an empty branch,
	 * and left the start timestep to be read from the source checkpoint's folder name.
	 */
	void MigrateSegmentFields(json& segment) {
		if (segment.value("segment_id", std::string()).empty() && segment.contains("segment_revision"))
			segment["segment_id"] = segment.at("segment_revision");
		segment.erase("segment_revision");

		if (!segment.contains("last_trained_at"))
			segment["last_trained_at"] = segment.value("updated_at", std::string());

		if (segment.contains("branch_name") && segment.at("branch_name") == "")
			segment["branch_name"] = "main";

		const auto source = segment.find("source_checkpoint_path");

		if (segment.value("start_timestep", uint64_t(0)) == 0 && source != segment.end() && source->is_string()) {
			if (const uint64_t start = TimestepsFromPath(source->get<std::string>()))
				segment["start_timestep"] = start;
		}
	}

	void MigrateExports(json& registry) {
		const auto exports = registry.find("exports");
		if (exports == registry.end() || !exports->is_array())
			return;

		for (json& entry : *exports) {
			if (!entry.is_object())
				continue;

			if (!entry.contains("segment_id") && entry.contains("segment_revision"))
				entry["segment_id"] = entry.at("segment_revision");
			entry.erase("segment_revision");
		}
	}

	bool IsNumberedSegmentId(const std::string& id) {
		static const std::regex numbered("S[0-9]+");
		return std::regex_match(id, numbered);
	}

	/** A segment folder's build: the folder above "segments", or the segment folder's parent in the flat layout. */
	fs::path BuildRootOf(const fs::path& segmentFolder) {
		const fs::path parent = segmentFolder.parent_path();
		return parent.filename() == SEGMENTS_FOLDER_NAME ? parent.parent_path() : parent;
	}

	/** Old to new names in one build: segment ids, and the segment folders named after them. */
	struct SegmentRenames {
		std::map<std::string, std::string> ids;
		std::map<std::string, std::string> folders;
		std::vector<std::pair<fs::path, fs::path>> folderMoves;
	};

	json RenamesToJson(const SegmentRenames& renames, const RocketForge::SaveConversion& conversion) {
		json moves = json::object();
		for (const auto& [from, to] : renames.folderMoves)
			moves[conversion.RecordKey(from)] = conversion.RecordKey(to);
		return {{"ids", renames.ids}, {"folder_moves", moves}};
	}

	SegmentRenames RenamesFromJson(const json& recorded, const RocketForge::SaveConversion& conversion) {
		SegmentRenames renames;
		renames.ids = recorded.at("ids").get<std::map<std::string, std::string>>();

		for (const auto& [fromKey, toKey] : recorded.at("folder_moves").get<std::map<std::string, std::string>>()) {
			const fs::path from = conversion.PathFromRecordKey(fromKey);
			const fs::path to = conversion.PathFromRecordKey(toKey);
			renames.folderMoves.push_back({from, to});
			renames.folders[from.filename().string()] = to.filename().string();
		}

		return renames;
	}

	/**
	 * Adds a rename for every numbered id that renames doesn't cover yet.
	 * They continue after the build's newest version id, in their old order.
	 */
	void PlanRenames(const std::vector<std::pair<fs::path, std::string>>& segments, SegmentRenames& renames) {
		RocketForge::SegmentVersionNumber next = {1, 0};
		bool hasVersions = false;
		std::vector<std::pair<int, std::pair<fs::path, std::string>>> numbered;

		const auto continueAfter = [&](const std::string& id) {
			RocketForge::SegmentVersionNumber parsed = {};
			if (!RocketForge::TryParseSegmentVersionId(id, parsed))
				return false;

			if (!hasVersions || parsed.major > next.major || (parsed.major == next.major && parsed.minor >= next.minor))
				next = {parsed.major, parsed.minor + 1};
			hasVersions = true;
			return true;
		};

		for (const auto& [from, to] : renames.ids)
			continueAfter(to);

		for (const auto& [folder, id] : segments) {
			if (!continueAfter(id) && IsNumberedSegmentId(id) && !renames.ids.contains(id))
				numbered.push_back({std::stoi(id.substr(1)), {folder, id}});
		}

		std::sort(numbered.begin(), numbered.end());

		for (const auto& [number, segment] : numbered) {
			const auto& [folder, id] = segment;
			const std::string renamed = RocketForge::MakeSegmentVersionId(next.major, next.minor++);
			renames.ids[id] = renamed;

			const std::string folderName = folder.filename().string();

			if (folderName == id || folderName.starts_with(id + "_")) {
				const std::string renamedFolder = renamed + folderName.substr(id.size());
				renames.folders[folderName] = renamedFolder;
				renames.folderMoves.push_back({folder, folder.parent_path() / renamedFolder});
			}
		}
	}

	/**
	 * Renames a segment folder wherever it is a whole component of a path, written with either separator.
	 * prefix is the part of the path that must come right before it, such as "Main/segments/".
	 */
	bool RenameInPath(std::string& text, const std::map<std::string, std::string>& folders, const std::string& prefix) {
		bool changed = false;

		for (const auto& [from, to] : folders) {
			const std::string wanted = prefix + from;
			std::string normalized = text;
			std::replace(normalized.begin(), normalized.end(), '\\', '/');

			for (size_t at = normalized.find(wanted); at != std::string::npos;) {
				const size_t end = at + wanted.size();
				const bool whole = (at == 0 || normalized[at - 1] == '/') && (end == normalized.size() || normalized[end] == '/');

				if (!whole) {
					at = normalized.find(wanted, at + 1);
					continue;
				}

				text.replace(at + prefix.size(), from.size(), to);
				normalized.replace(at + prefix.size(), from.size(), to);
				changed = true;
				at = normalized.find(wanted, at + prefix.size() + to.size());
			}
		}

		return changed;
	}

	/**
	 * Where a file sits relative to the renamed build.
	 * Files outside it, such as opponent registries, can hold the same ids for other builds,
	 * so they rename an id only in an entry whose source_build names this build, and a folder only below the build's own folder.
	 */
	struct RenameScope {
		bool insideBuild = true;
		std::string buildName;
		std::string pathPrefix;
	};

	/** Renames ids in id fields, and folders in any path that names them. */
	void RenameReferences(json& value, const SegmentRenames& renames, const RenameScope& scope) {
		if (value.is_array()) {
			for (json& item : value)
				RenameReferences(item, renames, scope);
			return;
		}

		if (!value.is_object())
			return;

		const bool idsApply = scope.insideBuild || value.value("source_build", std::string()) == scope.buildName;
		const bool versionSetting =
			value.value("group", std::string()) == VERSION_ID_GROUP && value.value("name", std::string()) == VERSION_ID_NAME;

		for (auto& [key, child] : value.items()) {
			if (child.is_string()) {
				const std::string text = child.get<std::string>();
				const bool idField = std::find(std::begin(SEGMENT_ID_KEYS), std::end(SEGMENT_ID_KEYS), key) != std::end(SEGMENT_ID_KEYS) ||
					(versionSetting && key == "value");

				const auto renamed = renames.ids.find(text);

				if (idField && idsApply && renamed != renames.ids.end()) {
					child = renamed->second;
					continue;
				}

				std::string path = text;
				if (RenameInPath(path, renames.folders, scope.pathPrefix))
					child = path;
			} else {
				RenameReferences(child, renames, scope);
			}
		}
	}

	bool IsInside(const fs::path& path, const fs::path& folder) {
		const fs::path relative = path.lexically_relative(folder);
		return !relative.empty() && *relative.begin() != "..";
	}

	// Segment ids were once numbered S1, S2, ...; they become version ids after the build's newest one.
	void RenameNumberedSegments(RocketForge::SaveConversion& conversion) {
		std::map<fs::path, std::vector<std::pair<fs::path, std::string>>> builds;

		for (const fs::path& path : conversion.FilesNamed(SEGMENT_FILE_NAME)) {
			const json segment = *conversion.ReadJson(path);
			if (segment.is_object())
				builds[BuildRootOf(path.parent_path())].push_back({path.parent_path(), segment.value("segment_id", std::string())});
		}

		json recorded = conversion.Recorded(RECORDED_RENAMES_KEY).value_or(json::object());

		for (const auto& [buildRoot, segments] : builds) {
			const std::string buildKey = conversion.RecordKey(buildRoot);
			SegmentRenames renames;
			if (recorded.contains(buildKey))
				renames = RenamesFromJson(recorded.at(buildKey), conversion);

			// An older build can have added segments since an unfinished conversion made its plan.
			PlanRenames(segments, renames);
			if (renames.ids.empty())
				continue;

			const std::optional<json> build = conversion.ReadJson(buildRoot / BUILD_FILE_NAME);
			RenameScope outside = {};
			outside.insideBuild = false;
			const std::string folderName = buildRoot.filename().string();
			outside.buildName = build && build->is_object() ? build->value("build_name", folderName) : folderName;
			outside.pathPrefix = buildRoot.filename().string() + "/" + SEGMENTS_FOLDER_NAME + "/";

			// A taken name has to stop the conversion before any reference changes.
			// A resumed conversion can have moved some folders already.
			for (const auto& [from, to] : renames.folderMoves)
				if (fs::exists(from) && fs::exists(to))
					throw std::runtime_error(
						"Cannot rename " + conversion.Relative(from) + " to " + conversion.Relative(to) + ": the new name is taken"
					);

			// References are rewritten before the folders move, and once the ids are versions a rerun couldn't plan the same renames.
			recorded[buildKey] = RenamesToJson(renames, conversion);
			conversion.Record(RECORDED_RENAMES_KEY, recorded);

			for (const fs::path& path : conversion.FilesWithExtension(JSON_EXTENSION)) {
				const RenameScope scope = IsInside(path, buildRoot) ? RenameScope() : outside;
				ConvertJsonFiles(conversion, {path}, [&](json& saved) { RenameReferences(saved, renames, scope); });
			}

			for (const auto& [from, to] : renames.folderMoves)
				if (fs::exists(from))
					conversion.Rename(from, to);
		}
	}
}

std::string RocketForge::RenamedSegmentId(const SaveConversion& conversion, const fs::path& build, const std::string& id) {
	const json recorded = conversion.Recorded(RECORDED_RENAMES_KEY).value_or(json::object());
	const auto renames = recorded.find(conversion.RecordKey(build));
	return renames == recorded.end() ? id : renames->at("ids").value(id, id);
}

fs::path RocketForge::RenamedSegmentPath(const SaveConversion& conversion, const fs::path& path) {
	const json recorded = conversion.Recorded(RECORDED_RENAMES_KEY).value_or(json::object());

	for (const json& build : recorded) {
		for (const auto& [from, to] : RenamesFromJson(build, conversion).folderMoves) {
			if (IsInside(path, from))
				return to / path.lexically_relative(from);
		}
	}

	return path;
}

void RocketForge::MigrateSegments(SaveConversion& conversion) {
	// The oldest segments hold their id only in segment_revision, so the fields move to segment_id before the renames read it.
	ConvertJsonFiles(conversion, conversion.FilesNamed(SEGMENT_FILE_NAME), MigrateSegmentFields);
	ConvertJsonFiles(conversion, conversion.FilesNamed(RLBOT_EXPORTS_FILE_NAME), MigrateExports);
	RenameNumberedSegments(conversion);
}
