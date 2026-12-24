#include "SaveMigrationSteps.h"

#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

void RocketForge::MigrateSegmentSetupHashes(SaveConversion& conversion) {
	using RocketForgeTraining::BuildStorage;

	// Runs after every setup conversion,
	// so each segment's recorded hash is the one its converted setup hashes to and the segment keeps matching.
	for (const fs::path& path : conversion.FilesNamed(BuildStorage::SEGMENT_FILE_NAME)) {
		const fs::path setupPath = path.parent_path() / TrainingSetupSnapshot::FILE_NAME;
		if (!fs::is_regular_file(setupPath))
			continue;

		json segment = *conversion.ReadJson(path);
		if (!segment.is_object() || !segment.contains("setup_hash"))
			continue;

		TrainingSetupSnapshot snapshot;
		const std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(*conversion.ReadJson(setupPath), snapshot);
		if (!errors.empty())
			throw std::runtime_error(conversion.Relative(setupPath) + ": " + errors.front().ToString());

		const std::string hash = BuildStorage::MakeSetupHash(snapshot);
		if (segment.at("setup_hash") == hash)
			continue;

		segment["setup_hash"] = hash;
		conversion.WriteJson(path, segment);
	}
}
