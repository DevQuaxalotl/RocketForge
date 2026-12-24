#include "SaveMigrationSteps.h"

#include "Inference/InferenceModelSource.h"
#include "ModelBenchmark/CheckpointFingerprint.h"

#include <RocketForgeInference/Networks/ModelNames.h>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	constexpr const char* TEACHER_KEY = "transfer_teacher";
	constexpr const char* RECORDED_FINGERPRINTS_KEY = "teacher_fingerprints";
	constexpr const char* IMPORTED_MANIFEST_FILE_NAME = "INFERENCE_POLICY.json";

	// The same setup file a transfer stage fingerprints with the teacher's weights.
	std::string TeacherFingerprint(const fs::path& folder) {
		const auto source = folder.parent_path().filename() == "checkpoints"
			? RocketForge::FromSegmentCheckpoint({}, folder)
			: RocketForge::FromImportedModel({}, folder);
		const bool allowCached = false;

		return RocketForgeTraining::FingerprintCheckpoint(folder, source.setupSnapshotPath, allowCached);
	}

	bool HasSavedTransfer(const RocketForge::SaveConversion& conversion) {
		for (const fs::path& path : conversion.FilesNamed(RocketForge::RUNNING_STATS_FILE_NAME)) {
			const std::optional<json> stats = conversion.ReadJson(path);
			if (stats && stats->is_object() && stats->contains(TEACHER_KEY))
				return true;
		}

		return false;
	}
}

RocketForge::TeacherFingerprints RocketForge::RecordTeacherFingerprints(SaveConversion& conversion) {
	TeacherFingerprints fingerprints;
	if (!HasSavedTransfer(conversion))
		return fingerprints;

	json recorded = conversion.Recorded(RECORDED_FINGERPRINTS_KEY).value_or(json::object());
	for (const auto& [folder, fingerprint] : recorded.items())
		fingerprints.emplace(conversion.PathFromRecordKey(folder), fingerprint.get<std::string>());

	for (const char* weightsName : {POLICY_FILE_NAME, IMPORTED_MANIFEST_FILE_NAME}) {
		for (const fs::path& folder : conversion.FoldersHolding(weightsName)) {
			if (fingerprints.contains(folder))
				continue;

			std::string fingerprint = TeacherFingerprint(folder);
			if (!fingerprint.empty())
				fingerprints.emplace(folder, std::move(fingerprint));
		}
	}

	for (const auto& [folder, fingerprint] : fingerprints)
		recorded[conversion.RecordKey(folder)] = fingerprint;
	conversion.Record(RECORDED_FINGERPRINTS_KEY, recorded);

	return fingerprints;
}

void RocketForge::MigrateTeacherFingerprints(SaveConversion& conversion, const TeacherFingerprints& before) {
	std::map<std::string, std::string> changed;

	for (const auto& [originalFolder, oldFingerprint] : before) {
		const fs::path folder = RenamedSegmentPath(conversion, originalFolder);
		if (!fs::is_directory(folder))
			continue;

		const std::string newFingerprint = TeacherFingerprint(folder);
		if (!newFingerprint.empty() && newFingerprint != oldFingerprint)
			changed.emplace(oldFingerprint, newFingerprint);
	}

	if (changed.empty())
		return;

	ConvertJsonFiles(conversion, conversion.FilesNamed(RUNNING_STATS_FILE_NAME), [&](json& stats) {
		if (!stats.contains(TEACHER_KEY))
			return;

		// "<agent>/<fingerprint>", then "/<statistics hash>" for a teacher with observation statistics.
		std::string identity = stats.at(TEACHER_KEY).get<std::string>();
		for (const auto& [oldFingerprint, newFingerprint] : changed) {
			const size_t found = identity.find("/" + oldFingerprint);
			if (found != std::string::npos)
				identity.replace(found + 1, oldFingerprint.size(), newFingerprint);
		}

		stats[TEACHER_KEY] = identity;
	});
}
