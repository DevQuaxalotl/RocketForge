#include "SaveConverter.h"

#include "SaveConversion.h"
#include "SaveMigrationSteps.h"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace fs = std::filesystem;

namespace {
	// A local timestamp keeps backups of repeated conversions apart and sorts them by age.
	std::string Timestamp() {
		const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
		std::tm local = {};
#ifdef _WIN32
		localtime_s(&local, &now);
#else
		localtime_r(&now, &local);
#endif
		std::ostringstream text;
		text << std::put_time(&local, "%Y%m%d-%H%M%S");
		return text.str();
	}

	fs::path NewBackupFolder(const fs::path& root) {
		const fs::path base = root.parent_path() / (root.filename().string() + ".backup-" + Timestamp());
		fs::path folder = base;
		for (int attempt = 2; fs::exists(folder); ++attempt)
			folder = base.string() + "-" + std::to_string(attempt);
		return folder;
	}

	void RunMigrations(RocketForge::SaveConversion& conversion, const RocketForge::SaveFormatVersion& fromVersion) {
		const RocketForge::TeacherFingerprints teachers = RocketForge::RecordTeacherFingerprints(conversion);

		for (const RocketForge::SaveMigration& migration : RocketForge::SaveMigrations()) {
			if (migration.fromVersion < fromVersion)
				continue;

			try {
				migration.run(conversion);
			} catch (const std::exception& error) {
				throw std::runtime_error(std::string("Save conversion step \"") + migration.name + "\" failed: " + error.what());
			}
		}

		RocketForge::MigrateTeacherFingerprints(conversion, teachers);
	}
}

void RocketForge::ConvertCopiedSaves(const fs::path& folder, const SaveFormatVersion& fromVersion) {
	if (fromVersion >= SAVE_FORMAT_VERSION)
		return;

	SaveConversion conversion(fs::canonical(folder), {});
	conversion.Report().fromVersion = fromVersion;
	conversion.Report().toVersion = SAVE_FORMAT_VERSION;
	RunMigrations(conversion, fromVersion);
}

RocketForge::SaveConversionReport RocketForge::ConvertSaves(const fs::path& requestedRoot) {
	if (!fs::is_directory(requestedRoot))
		throw std::runtime_error("No folder to convert at " + requestedRoot.string());

	const fs::path root = fs::canonical(requestedRoot);

	// A build or segment folder shares its Models folder's marker, so converting it alone would leave a marker
	// the Models folder's readers never see and a backup among the saves.
	const fs::path formatRoot = fs::canonical(SaveFormatRoot(root));
	if (formatRoot != root)
		throw std::invalid_argument(root.string() + " is inside " + formatRoot.string() + "; convert that folder instead");

	const SaveFormatVersion version = SaveFormatOf(root);
	if (version > SAVE_FORMAT_VERSION)
		throw std::runtime_error(
			"The saves in " + root.string() + " use save format " + version.ToString() +
			", written by a newer build (this build converts up to " + SAVE_FORMAT_VERSION.ToString() + ")"
		);

	SaveConversion conversion(root, NewBackupFolder(root));
	SaveConversionReport& report = conversion.Report();
	report.fromVersion = version;
	report.toVersion = SAVE_FORMAT_VERSION;

	if (report.AlreadyCurrent()) {
		report.backupFolder.clear();
		return report;
	}

	conversion.BeginOrResume(version);
	RunMigrations(conversion, version);
	conversion.BackUp(root / SAVE_FORMAT_FILE_NAME);
	WriteSaveFormatMarker(root);
	conversion.Finish();
	if (!fs::exists(report.backupFolder))
		report.backupFolder.clear();
	return report;
}
