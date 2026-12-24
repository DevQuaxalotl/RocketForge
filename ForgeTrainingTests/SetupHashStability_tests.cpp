#include <gtest/gtest.h>

#include "TestSupport.h"

#include "SaveConverter/SaveMigrationSteps.h"
#include "Storage/BuildStorage.h"
#include "TrainingSetup/TrainingSetupSnapshot.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace RocketForge;
using namespace RocketForgeTraining;

namespace
{
	namespace fs = std::filesystem;

	// Golden values pin the hashes these setups carry after conversion. Never regenerate them to make this pass;
	// change them only when the conversion deliberately adds a setting to, or removes one from, what a setup hashes.
	// The converter re-records each segment's hash, so a deliberate change doesn't split converted segments.
	const std::vector<std::pair<std::string, std::string>> kGoldenHashes = {
		{"legacy_ball_chase.json", "da204ffa4dee7707"},
		{"legacy_basic_score.json", "52a18b96fe1f379f"},
		{"perf_basic_score.json", "f5ceccf572c722b3"},
	};

	fs::path SourceRoot() { return fs::path(FORGE_SOURCE_DIR); }
	fs::path LocalGoldenPath() { return SourceRoot() / "ForgeTrainingTests" / "fixtures" / "local" / "setup_hash_golden.json"; }

	/** Loads a saved setup as the save converter leaves it, since these files predate the current save format. */
	TrainingSetupSnapshot LoadSnapshotFile(const fs::path& path)
	{
		std::ifstream stream(path);
		if (!stream)
			throw std::runtime_error("Could not open " + path.string());

		nlohmann::json saved = nlohmann::json::parse(stream);
		MigrateTrainingSetup(saved);
		MigrateCriticSetup(saved.at("agent_setup"));

		TrainingSetupSnapshot snapshot;
		const std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(saved, snapshot);
		if (!errors.empty())
			throw std::runtime_error("Could not load " + path.string() + ": " + errors.front().ToString());
		return snapshot;
	}

	/** Every <Models>/<build>/segments/<segment>/training_setup.json under Bots/ whose hash is meant to be unchanged. */
	std::vector<fs::path> FindLocalSetupFiles()
	{
		std::vector<fs::path> found;
		const fs::path botsRoot = SourceRoot() / "Bots";
		for (fs::recursive_directory_iterator it(botsRoot), end; it != end; ++it) {
			if (!it->is_regular_file() || it->path().filename() != TrainingSetupSnapshot::FILE_NAME)
				continue;

			const fs::path segmentFolder = it->path().parent_path();
			if (segmentFolder.parent_path().filename() != BuildStorage::SEGMENTS_FOLDER_NAME)
				continue;
			if (!fs::is_regular_file(segmentFolder / BuildStorage::SEGMENT_FILE_NAME))
				continue;
			found.push_back(it->path());
		}
		std::sort(found.begin(), found.end());
		return found;
	}

	std::string RelativeKey(const fs::path& path)
	{
		return fs::relative(path, SourceRoot()).generic_string();
	}

	std::map<std::string, std::string> LoadLocalGolden()
	{
		std::map<std::string, std::string> golden;
		std::ifstream stream(LocalGoldenPath());
		if (!stream)
			return golden;
		const nlohmann::json parsed = nlohmann::json::parse(stream);
		for (const auto& [path, hash] : parsed.items())
			golden[path] = hash.get<std::string>();
		return golden;
	}

	void WriteLocalGolden()
	{
		nlohmann::json golden = nlohmann::json::object();
		for (const fs::path& setupFile : FindLocalSetupFiles())
			golden[RelativeKey(setupFile)] = BuildStorage::MakeSetupHash(LoadSnapshotFile(setupFile));

		fs::create_directories(LocalGoldenPath().parent_path());
		std::ofstream(LocalGoldenPath()) << golden.dump(1) << "\n";
	}
}

TEST(SetupHashStability, TrackedFixturesKeepTheirHashes)
{
	for (const auto& [file, golden] : kGoldenHashes) {
		const TrainingSetupSnapshot snapshot =
			LoadSnapshotFile(SourceRoot() / "ForgeTrainingTests" / "fixtures" / "setup_hash" / file);
		EXPECT_EQ(BuildStorage::MakeSetupHash(snapshot), golden) << file;
	}
}

TEST(SetupHashStability, LocalSegmentsKeepTheirHashes)
{
	if (std::getenv("ROCKETFORGE_WRITE_SETUP_HASH_GOLDEN") != nullptr)
		WriteLocalGolden();

	const std::map<std::string, std::string> localGolden = LoadLocalGolden();
	if (localGolden.empty())
		GTEST_SKIP() << "No local golden at " << LocalGoldenPath().string();

	for (const auto& [relativePath, golden] : localGolden) {
		const fs::path setupFile = SourceRoot() / relativePath;
		const TrainingSetupSnapshot snapshot = LoadSnapshotFile(setupFile);
		const std::string hash = BuildStorage::MakeSetupHash(snapshot);
		EXPECT_EQ(hash, golden) << relativePath;
	}
}
