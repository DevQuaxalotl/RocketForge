#include <gtest/gtest.h>

#include "Settings/MachineSettings.h"
#include "TestSupport.h"

#include <fstream>
#include <optional>

using namespace RocketForgeTraining;

namespace {
	StageParameterOverride ExecutionOverride(const char* name, const char* value) {
		StageParameterOverride override;
		override.group = "Training";
		override.name = name;
		override.value = value;
		return override;
	}

	void WriteText(const std::filesystem::path& path, const std::string& text) {
		std::ofstream(path) << text;
	}
}

TEST(MachineSettings, MissingFileLoadsEmpty) {
	const MachineSettingsLoadResult result = LoadMachineSettings(RocketForgeTests::TestTempDir() / "forge_machine_settings.json");

	EXPECT_TRUE(result.ok);
	EXPECT_TRUE(result.errors.empty());
	EXPECT_TRUE(result.value.executionOverrides.empty());
}

TEST(MachineSettings, RoundTripsExecutionOverrides) {
	const std::filesystem::path path = RocketForgeTests::TestTempDir() / "forge_machine_settings.json";
	MachineSettings saved;
	saved.executionOverrides = {ExecutionOverride("Micro Batch Size", "50000"), ExecutionOverride("Training CUDA Graphs", "false")};

	std::string error;
	ASSERT_TRUE(SaveMachineSettings(path, saved, &error)) << error;
	const MachineSettingsLoadResult loaded = LoadMachineSettings(path);

	ASSERT_TRUE(loaded.ok);
	ASSERT_EQ(loaded.value.executionOverrides.size(), size_t(2));
	EXPECT_EQ(loaded.value.executionOverrides[0].name, "Micro Batch Size");
	EXPECT_EQ(loaded.value.executionOverrides[0].value, "50000");
	EXPECT_EQ(loaded.value.executionOverrides[1].name, "Training CUDA Graphs");
	EXPECT_EQ(loaded.value.executionOverrides[1].value, "false");
}

TEST(MachineSettings, RejectsAnIdentitySettingAndNamesIt) {
	const std::filesystem::path path = RocketForgeTests::TestTempDir() / "forge_machine_settings.json";
	MachineSettings saved;
	saved.executionOverrides = {ExecutionOverride("Batch Size", "100000")};
	ASSERT_TRUE(SaveMachineSettings(path, saved, nullptr));

	const MachineSettingsLoadResult loaded = LoadMachineSettings(path);

	EXPECT_FALSE(loaded.ok);
	ASSERT_EQ(loaded.errors.size(), size_t(1));
	EXPECT_NE(loaded.errors.front().find("Batch Size"), std::string::npos);
}

TEST(MachineSettings, ReadsTheProcessSettingsOfAFileThatLoads) {
	const std::filesystem::path path = RocketForgeTests::TestTempDir() / "forge_machine_settings.json";
	MachineSettings saved;
	saved.executionOverrides = {ExecutionOverride("Micro Batch Size", "50000")};
	saved.executionOverrides.push_back({.group = "Environment", .name = "Collection Threads", .value = "6"});
	saved.executionOverrides.push_back({.group = "Environment", .name = "Idle Spin Microseconds", .value = "50"});
	ASSERT_TRUE(SaveMachineSettings(path, saved, nullptr));

	const std::optional<RocketForge::ProcessSettings> settings = ReadMachineProcessSettings(path);

	ASSERT_TRUE(settings.has_value());
	EXPECT_FALSE(settings->performanceCoresOnly);
	EXPECT_EQ(settings->collectionThreads, 6);
	EXPECT_EQ(settings->idleSpinMicroseconds, 50);

	// Nothing from a file that doesn't load, so a broken file never applies part of itself.
	WriteText(path, "{ \"executionOverrides\": [");
	EXPECT_FALSE(ReadMachineProcessSettings(path).has_value());
}

TEST(MachineSettings, RejectsMalformedJson) {
	const std::filesystem::path path = RocketForgeTests::TestTempDir() / "forge_machine_settings.json";
	WriteText(path, "{ \"executionOverrides\": [");

	const MachineSettingsLoadResult loaded = LoadMachineSettings(path);

	EXPECT_FALSE(loaded.ok);
	EXPECT_EQ(loaded.errors.size(), size_t(1));
}
