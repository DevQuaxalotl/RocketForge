#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RocketForgeLearner/Util/WelfordStat.h>
#include <RocketForgeInference/Core/JsonArchive.h>
#include "RewardAnalysis/RewardAnalysisJson.h"

#include <nlohmann/json.hpp>

#include <fstream>

using nlohmann::json;

namespace {

	struct SimpleConfig {
		std::string name = "default";
		int count = 7;
		float ratio = 0.5f;
		bool enabled = true;
		uint64_t timesteps = 0;
		std::filesystem::path outputPath;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("name", name);
			ar.Field("count", count);
			ar.Field("ratio", ratio);
			ar.Field("enabled", enabled);
			ar.Field("timesteps", timesteps);
			ar.Field("outputPath", outputPath);
		}
	};
}

TEST(JsonArchive, SavesPrimitiveFields) {
	SimpleConfig config;
	config.name = "stage-one";
	config.count = 42;
	config.ratio = 1.25f;
	config.enabled = false;
	config.timesteps = 9000000000ull;
	config.outputPath = "Models/V1";

	json j;
	RocketForge::JsonSave(config, j);

	ASSERT_EQ(j["name"].get<std::string>(), "stage-one");
	ASSERT_EQ(j["count"].get<int>(), 42);
	ASSERT_EQ(j["ratio"].get<float>(), 1.25f);
	ASSERT_EQ(j["enabled"].get<bool>(), false);
	ASSERT_EQ(j["timesteps"].get<uint64_t>(), 9000000000ull);
	ASSERT_EQ(j["outputPath"].get<std::string>(), "Models/V1");
}

TEST(JsonArchive, LoadsPrimitiveFields) {
	const json j = {
		{ "name", "loaded" }, { "count", 3 }, { "ratio", 2.5f },
		{ "enabled", false }, { "timesteps", 123ull }, { "outputPath", "a/b" },
	};

	SimpleConfig config;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, config);

	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(config.name, "loaded");
	ASSERT_EQ(config.count, 3);
	ASSERT_EQ(config.ratio, 2.5f);
	ASSERT_EQ(config.enabled, false);
	ASSERT_EQ(config.timesteps, 123ull);
	ASSERT_EQ(config.outputPath.string(), "a/b");
}

TEST(JsonArchive, MissingKeyKeepsInClassDefault) {
	const json j = { { "name", "only-name" } };

	SimpleConfig config;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, config);

	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(config.name, "only-name");
	ASSERT_EQ(config.count, 7);           // untouched in-class default
	ASSERT_EQ(config.enabled, true);
}

TEST(JsonArchive, ExplicitDefaultAppliedWhenMissing) {
	struct WithDefault {
		std::string branch;

		void Serialize(RocketForge::JsonArchive& ar) { ar.Field("branch", branch, std::string("main")); }
	};

	WithDefault value;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(json::object(), value);

	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(value.branch, "main");
}

TEST(JsonArchive, WrongTypeRecordsErrorAndKeepsDefault) {
	const json j = { { "count", "not-a-number" } };

	SimpleConfig config;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, config);

	ASSERT_EQ(errors.size(), size_t(1));
	ASSERT_EQ(errors[0].path, "count");
	ASSERT_EQ(config.count, 7);
}

TEST(JsonArchive, SaveModeNeverMutatesMembers) {
	SimpleConfig config;
	config.name = "untouched";

	json j;
	RocketForge::JsonSave(config, j);

	ASSERT_EQ(config.name, "untouched");
	ASSERT_EQ(config.count, 7);
}

namespace {

	struct InnerConfig {
		int depth = 1;
		std::string label = "inner";

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("depth", depth);
			ar.Field("label", label);
		}
	};

	struct OuterConfig {
		InnerConfig inner;
		std::vector<InnerConfig> children;
		std::optional<InnerConfig> maybeInner;
		std::vector<int> numbers;
		std::map<std::string, float> weights;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("inner", inner);
			ar.Field("children", children);
			ar.Field("maybeInner", maybeInner);
			ar.Field("numbers", numbers);
			ar.Field("weights", weights);
		}
	};

	// Stand-in for a third-party type we cannot modify (RocketSim::Vec pattern).
	struct ForeignPoint {
		float x = 0.f, y = 0.f;
	};

	void SerializeFields(RocketForge::JsonArchive& ar, ForeignPoint& point) {
		ar.Field("x", point.x);
		ar.Field("y", point.y);
	}

	struct HolderOfForeign {
		ForeignPoint point;

		void Serialize(RocketForge::JsonArchive& ar) { ar.Field("point", point); }
	};
}

TEST(JsonArchive, RoundTripsNestedAndContainers) {
	OuterConfig outer;
	outer.inner.depth = 5;
	outer.children = { InnerConfig{ 2, "a" }, InnerConfig{ 3, "b" } };
	outer.maybeInner = InnerConfig{ 9, "opt" };
	outer.numbers = { 1, 2, 3 };
	outer.weights = { { "speed", 0.5f }, { "goal", 2.f } };

	json j;
	RocketForge::JsonSave(outer, j);

	OuterConfig loaded;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, loaded);

	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(loaded.inner.depth, 5);
	ASSERT_EQ(loaded.children.size(), size_t(2));
	ASSERT_EQ(loaded.children[1].label, "b");
	ASSERT_TRUE(loaded.maybeInner.has_value());
	ASSERT_EQ(loaded.maybeInner->depth, 9);
	ASSERT_EQ(loaded.numbers.size(), size_t(3));
	ASSERT_EQ(loaded.numbers, outer.numbers);
	ASSERT_EQ(loaded.weights.size(), size_t(2));
	ASSERT_EQ(loaded.weights.at("speed"), 0.5f);
	ASSERT_EQ(loaded.weights.at("goal"), 2.f);
}

TEST(JsonArchive, NulloptSavesAsNullAndLoadsBack) {
	OuterConfig outer;
	outer.maybeInner.reset();

	json j;
	RocketForge::JsonSave(outer, j);
	ASSERT_TRUE(j["maybeInner"].is_null());

	OuterConfig loaded;
	loaded.maybeInner = InnerConfig{};   // pre-set to prove null clears it
	RocketForge::JsonLoad(j, loaded);
	ASSERT_FALSE(loaded.maybeInner.has_value());
}

TEST(JsonArchive, AdlSerializeFieldsRoundTrips) {
	HolderOfForeign holder;
	holder.point = { 3.f, 4.f };

	json j;
	RocketForge::JsonSave(holder, j);
	ASSERT_EQ(j["point"]["x"].get<float>(), 3.f);

	HolderOfForeign loaded;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, loaded);
	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(loaded.point.y, 4.f);
}

TEST(JsonArchive, ErrorShowsAsPathThenMessage) {
	ASSERT_EQ((RocketForge::JsonError{"inner.depth", "expected an integer"}).ToString(), "inner.depth: expected an integer");
	ASSERT_EQ((RocketForge::JsonError{"", "File does not exist: a.json"}).ToString(), "File does not exist: a.json");
}

TEST(JsonArchive, VectorElementErrorHasIndexedPath) {
	const json j = { { "children", json::array({ json{ { "depth", "bad" } } }) } };

	OuterConfig loaded;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, loaded);

	ASSERT_EQ(errors.size(), size_t(1));
	ASSERT_EQ(errors[0].path, "children[0].depth");
}

namespace {
	/** Custom checks that record their errors through FieldError and ObjectError. */
	struct CheckedLeaf {
		void Serialize(RocketForge::JsonArchive& ar) {
			if (ar.Contains("forbidden"))
				ar.FieldError("forbidden", "cannot appear here");

			if (!ar.Contains("required"))
				ar.ObjectError("needs a required key");
		}
	};

	struct CheckedRoot {
		std::vector<CheckedLeaf> leaves;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.Field("leaves", leaves);
			ar.FieldError("top", "checked at the root");
		}
	};
}

TEST(JsonArchive, CustomErrorsRecordTheFullPath) {
	const json j = {{"leaves", json::array({json{{"required", 1}}, json{{"forbidden", 1}}})}};

	CheckedRoot loaded;
	const std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, loaded);

	const std::vector<RocketForge::JsonError> expected = {
		{"leaves[1].forbidden", "cannot appear here"},
		{"leaves[1]", "needs a required key"},
		{"top", "checked at the root"},
	};
	ASSERT_EQ(errors, expected);
}

TEST(JsonArchive, ChildScopeGroupsFlatMembers) {
	struct WithScope {
		std::string project, runId;

		void Serialize(RocketForge::JsonArchive& ar) {
			RocketForge::JsonArchive wandb = ar.Child("wandb");
			wandb.Field("project", project);
			wandb.Field("run_id", runId);
		}
	};

	WithScope value;
	value.project = "rocket";
	value.runId = "abc123";

	json j;
	RocketForge::JsonSave(value, j);
	ASSERT_EQ(j["wandb"]["project"].get<std::string>(), "rocket");

	WithScope loaded;
	RocketForge::JsonLoad(j, loaded);
	ASSERT_EQ(loaded.runId, "abc123");
}

namespace {

	enum class TestMode { Alpha, Beta, Gamma };

	const RocketForge::EnumNames<TestMode> TEST_MODE_NAMES = {{
		{TestMode::Alpha, "alpha"},
		{TestMode::Beta, "beta"},
		{TestMode::Gamma, "gamma"},
	}};

	struct EnumHolder {
		TestMode mode = TestMode::Alpha;
		TestMode intMode = TestMode::Beta;
		std::string renamed;
		std::string nullable;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.EnumField("mode", mode, TEST_MODE_NAMES);
			ar.EnumIntField("intMode", intMode, TestMode::Gamma);
			ar.Field("newKey", renamed);
			ar.FieldNullIfEmpty("nullable", nullable);
		}
	};
}

TEST(JsonArchive, EnumFieldSavesString) {
	EnumHolder holder;
	holder.mode = TestMode::Gamma;

	json j;
	RocketForge::JsonSave(holder, j);
	ASSERT_EQ(j["mode"].get<std::string>(), "gamma");
	ASSERT_EQ(j["intMode"].get<int>(), 1);
}

TEST(JsonArchive, EnumFieldLoadsStringAndInt) {
	const json j = { { "mode", "beta" }, { "intMode", 2 } };

	EnumHolder holder;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, holder);

	ASSERT_TRUE(errors.empty());
	ASSERT_TRUE(holder.mode == TestMode::Beta);
	ASSERT_TRUE(holder.intMode == TestMode::Gamma);
}

TEST(JsonArchive, OutOfRangeEnumIntRecordsErrorKeepsDefault) {
	for (const int value : {-1, 3}) {
		SCOPED_TRACE(value);
		EnumHolder holder;
		std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(json{{"intMode", value}}, holder);

		ASSERT_EQ(errors.size(), size_t(1));
		ASSERT_EQ(errors.front().path, "intMode");
		ASSERT_NE(errors.front().message.find("out of range"), std::string::npos) << errors.front();
		ASSERT_TRUE(holder.intMode == TestMode::Beta);
	}
}

TEST(JsonArchive, NonObjectForANestedTypeRecordsError) {
	OuterConfig loaded;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(json{{"inner", 5}}, loaded);

	ASSERT_EQ(errors.size(), size_t(1));
	ASSERT_EQ(errors.front(), (RocketForge::JsonError{"inner", "expected an object"}));
}

TEST(JsonArchive, UnknownEnumStringRecordsErrorKeepsDefault) {
	const json j = { { "mode", "delta" } };

	EnumHolder holder;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, holder);

	ASSERT_EQ(errors.size(), size_t(1));
	ASSERT_EQ(errors[0].ToString(), "mode: unknown enum value 'delta'");
	ASSERT_TRUE(holder.mode == TestMode::Alpha);
}

TEST(JsonArchive, NullIfEmptyRoundTrips) {
	EnumHolder holder;
	holder.nullable = "";

	json j;
	RocketForge::JsonSave(holder, j);
	ASSERT_TRUE(j["nullable"].is_null());

	holder.nullable = "set";
	RocketForge::JsonSave(holder, j);
	ASSERT_EQ(j["nullable"].get<std::string>(), "set");

	EnumHolder loaded;
	loaded.nullable = "junk";
	RocketForge::JsonLoad(json{{"nullable", nullptr}}, loaded);
	ASSERT_EQ(loaded.nullable, "");
}

TEST(JsonArchive, FileHelpersRoundTrip) {
	namespace fs = std::filesystem;
	const fs::path tempPath = RocketForgeTests::TestTempDir() / "jsonarchive.json";

	EnumHolder holder;
	holder.renamed = "persisted";

	std::string saveError;
	ASSERT_TRUE(RocketForge::JsonSaveToFile(holder, tempPath, 2, &saveError));

	EnumHolder loaded;
	std::vector<RocketForge::JsonError> errors;
	ASSERT_TRUE(RocketForge::JsonLoadFromFile(tempPath, loaded, errors));
	ASSERT_TRUE(errors.empty());
	ASSERT_EQ(loaded.renamed, "persisted");

	fs::remove(tempPath);

	// Missing file reports failure with a whole-file error, and does not throw.
	ASSERT_FALSE(RocketForge::JsonLoadFromFile(tempPath, loaded, errors));
	ASSERT_EQ(errors.size(), size_t(1));
	ASSERT_EQ(errors[0].ToString(), "File does not exist: " + tempPath.string());
}

TEST(JsonArchive, SaveToFilePreservesExistingIndent) {
	namespace fs = std::filesystem;
	const fs::path tempPath = RocketForgeTests::TestTempDir() / "indent.json";

	// No file yet: detection falls back to the default indent.
	ASSERT_EQ(RocketForge::DetectJsonIndent(tempPath), RocketForge::DEFAULT_JSON_INDENT);

	EnumHolder holder;
	holder.renamed = "indented";

	// Seed the file at a non-default 4-space indent, then confirm detection reads it back.
	ASSERT_TRUE(RocketForge::JsonSaveToFile(holder, tempPath, 4));
	ASSERT_EQ(RocketForge::DetectJsonIndent(tempPath), 4);

	// The indent-less overload re-saves while keeping the file's existing 4-space indent.
	ASSERT_TRUE(RocketForge::JsonSaveToFile(holder, tempPath));
	ASSERT_EQ(RocketForge::DetectJsonIndent(tempPath), 4);

	fs::remove(tempPath);

	// A brand-new file written by the indent-less overload uses the default indent.
	ASSERT_TRUE(RocketForge::JsonSaveToFile(holder, tempPath));
	ASSERT_EQ(RocketForge::DetectJsonIndent(tempPath), RocketForge::DEFAULT_JSON_INDENT);

	fs::remove(tempPath);
}

TEST(JsonArchive, SchemaGatedLoadRejectsWrongVersion) {
	namespace fs = std::filesystem;
	const fs::path tempPath = RocketForgeTests::TestTempDir() / "schema.json";

	{
		std::ofstream fOut(tempPath);
		fOut << R"({ "schemaVersion": 2, "newKey": "x" })";
	}

	RocketForge::JsonFileLoadResult<EnumHolder> result = RocketForge::JsonLoadFromFileWithSchema<EnumHolder>(tempPath, "schemaVersion", 1);
	ASSERT_FALSE(result.ok);
	ASSERT_EQ(result.errors.size(), size_t(1));
	ASSERT_TRUE(result.errors[0].message.find("schemaVersion") != std::string::npos);

	{
		std::ofstream fOut(tempPath);
		fOut << R"({ "schemaVersion": 1, "newKey": "loaded" })";
	}

	result = RocketForge::JsonLoadFromFileWithSchema<EnumHolder>(tempPath, "schemaVersion", 1);
	ASSERT_TRUE(result.ok);
	ASSERT_EQ(result.value.renamed, "loaded");

	fs::remove(tempPath);

	// Missing file fails with ok = false and a descriptive error.
	result = RocketForge::JsonLoadFromFileWithSchema<EnumHolder>(tempPath, "schemaVersion", 1);
	ASSERT_FALSE(result.ok);
	ASSERT_FALSE(result.errors.empty());
}

TEST(JsonArchive, SchemaGatedLoadRejectsNonIntegerSchemaKeyWithoutThrowing) {
	namespace fs = std::filesystem;
	const fs::path tempPath = RocketForgeTests::TestTempDir() / "schema_badtype.json";

	{
		std::ofstream fOut(tempPath);
		fOut << R"({ "schemaVersion": "2", "newKey": "x" })";
	}

	// Must return a failure result rather than throwing when the schema key is present
	// but not an integer (e.g. a hand-edited file).
	RocketForge::JsonFileLoadResult<EnumHolder> result = RocketForge::JsonLoadFromFileWithSchema<EnumHolder>(tempPath, "schemaVersion", 1);
	ASSERT_FALSE(result.ok);
	ASSERT_FALSE(result.errors.empty());
	ASSERT_TRUE(result.errors[0].message.find("schemaVersion") != std::string::npos);

	fs::remove(tempPath);
}

TEST(JsonArchive, EnumFieldSaveRecordsErrorForOutOfTableValue) {
	EnumHolder holder;
	holder.mode = static_cast<TestMode>(99);

	json j;
	RocketForge::JsonArchive ar = RocketForge::JsonArchive::MakeSaver(j);
	holder.Serialize(ar);

	ASSERT_EQ(j["mode"].get<std::string>(), "");
	ASSERT_EQ(ar.GetErrors().size(), size_t(1));
	ASSERT_EQ(ar.GetErrors()[0].path, "mode");
}

namespace {

	struct RequiredFieldHolder {
		std::string requiredName;
		std::string optionalName;

		void Serialize(RocketForge::JsonArchive& ar) {
			ar.RequiredField("requiredName", requiredName);
			ar.Field("optionalName", optionalName);
		}
	};
}

TEST(JsonArchive, RequiredFieldRecordsPathInMissingRequiredFields) {
	const json j = { { "optionalName", "set" } };

	RequiredFieldHolder holder;
	std::vector<std::string> missingRequired;
	std::vector<RocketForge::JsonError> errors = RocketForge::JsonLoad(j, holder, &missingRequired);

	ASSERT_EQ(missingRequired.size(), size_t(1));
	ASSERT_EQ(missingRequired[0], "requiredName");

	// Each missing required field is also one of the errors.
	ASSERT_EQ(errors.size(), size_t(1));
	ASSERT_EQ(errors[0].path, "requiredName");
}

TEST(JsonArchive, RequiredFieldPresentLeavesMissingRequiredFieldsEmpty) {
	const json j = { { "requiredName", "value" }, { "optionalName", "set" } };

	RequiredFieldHolder holder;
	std::vector<std::string> missingRequired;
	RocketForge::JsonLoad(j, holder, &missingRequired);

	ASSERT_TRUE(missingRequired.empty());
	ASSERT_EQ(holder.requiredName, "value");
}

TEST(JsonArchive, SaveToFileSurfacesFieldErrorsButStillSucceeds) {
	namespace fs = std::filesystem;
	const fs::path tempPath = RocketForgeTests::TestTempDir() / "jsonarchive_saveerr.json";

	EnumHolder holder;
	holder.mode = static_cast<TestMode>(99);

	std::string saveError;
	// The write itself still succeeds (the file is valid JSON) -- existing callers branch on
	// this return value for IO failure, not for field-level data-modeling issues.
	ASSERT_TRUE(RocketForge::JsonSaveToFile(holder, tempPath, 2, &saveError));
	ASSERT_TRUE(saveError.find("mode") != std::string::npos);
	ASSERT_TRUE(saveError.find("no entry in the name table") != std::string::npos);

	json written;
	{
		std::ifstream fIn(tempPath);
		written = json::parse(fIn);
	}
	ASSERT_EQ(written["mode"].get<std::string>(), "");

	fs::remove(tempPath);
}

TEST(WelfordStat, SerializeRoundTrip) {
	RocketForge::WelfordStat stat;
	stat.runningMean = 1.5;
	stat.runningVariance = 0.25;
	stat.count = 10;

	nlohmann::json j;
	RocketForge::JsonSave(stat, j);
	ASSERT_EQ(j["mean"].get<double>(), 1.5);

	RocketForge::WelfordStat loaded;
	ASSERT_TRUE(RocketForge::JsonLoad(j, loaded).empty());
	ASSERT_EQ(loaded.count, stat.count);
}

TEST(BatchedWelfordStat, ReadsItsOwnOutput) {
	RocketForge::BatchedWelfordStat stat(2);
	stat.runningMeans = { 1.0, 2.0 };
	stat.runningVariances = { 0.1, 0.2 };
	stat.count = 5;

	nlohmann::json j;
	RocketForge::JsonSave(stat, j);

	RocketForge::BatchedWelfordStat loaded(2);
	ASSERT_TRUE(RocketForge::JsonLoad(j, loaded).empty());

	// Saving and loading must use the same keys ("means"/"vars"), or the loaded stats silently stay empty.
	ASSERT_EQ(loaded.runningMeans.size(), size_t(2));
	ASSERT_EQ(loaded.runningMeans[1], 2.0);
	ASSERT_EQ(loaded.count, 5);
}

TEST(BatchedWelfordStat, LoadReportsAWidthMismatch) {
	RocketForge::BatchedWelfordStat saved(2);
	nlohmann::json j;
	RocketForge::JsonSave(saved, j);

	RocketForge::BatchedWelfordStat loaded(3);
	ASSERT_FALSE(RocketForge::JsonLoad(j, loaded).empty());
}

TEST(RewardAnalysis, JsonRoundTripViaSerialize) {
	RocketForge::RewardAnalysisResult result = {};
	result.agentName = "a";
	result.gaeGamma = 0.95f;

	RocketForge::TeamSizeImpactResult teamResult = {};
	teamResult.label = "1v1";
	teamResult.teamSizeA = 1;

	RocketForge::RewardImpactEntry entry = {};
	entry.name = "TouchBall";
	entry.category = RLGC::RewardCategory::EVENT;
	teamResult.rewards.push_back(entry);
	result.teamSizes.push_back(teamResult);

	nlohmann::json j = result;   // ADL to_json

	ASSERT_EQ(j["team_sizes"][0]["rewards"][0]["category"].get<std::string>(), "EVENT");

	RocketForge::RewardAnalysisResult loaded = j.get<RocketForge::RewardAnalysisResult>();
	ASSERT_EQ(loaded.teamSizes[0].rewards[0].name, "TouchBall");
	ASSERT_TRUE(loaded.teamSizes[0].rewards[0].category == RLGC::RewardCategory::EVENT);
}

TEST(JsonArchive, SchemaRangeAcceptsEveryVersionInsideIt) {
	namespace fs = std::filesystem;
	const fs::path tempPath = RocketForgeTests::TestTempDir() / "schema_range.json";

	for (int version = 0; version <= 3; version++) {
		SCOPED_TRACE(version);
		{
			std::ofstream fOut(tempPath);
			fOut << R"({ "schemaVersion": )" << version << R"(, "newKey": "loaded" })";
		}

		RocketForge::JsonFileLoadResult<EnumHolder> result =
			RocketForge::JsonLoadFromFileWithSchema<EnumHolder>(tempPath, "schemaVersion", 1, 2);
		if (version == 1 || version == 2) {
			ASSERT_TRUE(result.ok);
			ASSERT_EQ(result.value.renamed, "loaded");
		} else {
			ASSERT_FALSE(result.ok);
			ASSERT_EQ(result.errors.size(), size_t(1));
			ASSERT_TRUE(result.errors[0].message.find("1 to 2") != std::string::npos);
		}
	}

	fs::remove(tempPath);
}
