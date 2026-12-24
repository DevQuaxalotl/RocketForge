#include "SaveMigrationSteps.h"

#include <stdexcept>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
	constexpr const char* MANIFEST_FILE_NAME = "imported_model.json";

	void MigrateCriticFlag(json& files) {
		const auto twin = files.find("twin_critics");
		if (twin == files.end())
			return;

		const auto count = files.find("critic_networks");
		if (twin->is_boolean() && (count == files.end() || !count->is_number_integer() || *count < 1))
			files["critic_networks"] = twin->get<bool>() ? 2 : 1;
		files.erase("twin_critics");
	}

	// Twin-critic manifests flagged the first and second network files; the current manifest counts consecutive files.
	void MigrateCriticFiles(json& files, const char* first, const char* second, const char* count) {
		if (!files.contains(count) && (files.contains(first) || files.contains(second))) {
			const bool hasFirst = files.value(first, false);
			const bool hasSecond = files.value(second, false);
			files[count] = hasFirst ? 1 + static_cast<int>(hasSecond) : 0;
		}

		files.erase(second);
	}
}

void RocketForge::MigrateImportedModelManifest(json& manifest) {
	// Early manifests wrote null for an unknown source path or import time.
	for (const char* key : {"source_path", "imported_at"})
		if (manifest.contains(key) && manifest.at(key).is_null())
			manifest[key] = "";

	auto files = manifest.find("files");
	if (files == manifest.end() || !files->is_object())
		return;

	MigrateCriticFlag(*files);
	MigrateCriticFiles(*files, "critic", "critic2", "critic_network_files");
	MigrateCriticFiles(*files, "critic_optim", "critic2_optim", "critic_network_optim_files");
}

void RocketForge::MigrateImportedModels(SaveConversion& conversion) {
	for (const fs::path& path : conversion.FilesNamed(MANIFEST_FILE_NAME)) {
		json manifest = *conversion.ReadJson(path);
		if (!manifest.is_object())
			continue;

		const json original = manifest;

		try {
			MigrateImportedModelManifest(manifest);
		} catch (const std::exception& error) {
			throw std::runtime_error(conversion.Relative(path) + ": " + error.what());
		}

		if (manifest != original)
			conversion.WriteJson(path, manifest);
	}
}
