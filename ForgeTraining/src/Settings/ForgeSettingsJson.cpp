#include "ForgeSettings.h"
#include "AgentModelPaths.h"
#include "AppStateFile.h"
#include "ParamTesting/ParamTestExpansion.h"
#include "SaveConverter/SettingsMigrations.h"

#include <RocketForgeInference/Agents/RLBotModelRouting.h>
#include <nlohmann/json.hpp>
#include <ForgeDebugger.h>
#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>

#include <filesystem>
#include <algorithm>
#include <fstream>

namespace fs = std::filesystem;
using nlohmann::json;

// Unknown JSON fields are not preserved on a round trip.
// An older binary refuses a newer schema version outright rather than loading the file and dropping its fields.

namespace RocketForgeTraining {

	static const RocketForge::EnumNames<BootstrapConfig::Mode> BOOTSTRAP_MODE_NAMES = {{
		{BootstrapConfig::Mode::New, "new"},
		{BootstrapConfig::Mode::ContinueLatest, "continueLatest"},
		{BootstrapConfig::Mode::ContinueExisting, "continueExisting"},
		{BootstrapConfig::Mode::LoadFromOtherStage, "loadFromOtherStage"},
	}};

	static const RocketForge::EnumNames<BootstrapConfig::BranchMode> BOOTSTRAP_BRANCH_MODE_NAMES = {{
		{BootstrapConfig::BranchMode::ContinueExisting, "continueExisting"},
		{BootstrapConfig::BranchMode::ContinueSelected, "continueSelected"},
		{BootstrapConfig::BranchMode::CreateNew, "createNew"},
	}};

	static const RocketForge::EnumNames<VersionIncrement> VERSION_INCREMENT_NAMES = {{
		{VersionIncrement::None, "none"},
		{VersionIncrement::Minor, "minor"},
		{VersionIncrement::Major, "major"},
	}};

	static const RocketForge::EnumNames<StageParameterOverrideKind> PARAMETER_OVERRIDE_KIND_NAMES = {{
		{StageParameterOverrideKind::RewardWeight, "rewardWeight"},
		{StageParameterOverrideKind::Hyperparameter, "hyperparameter"},
	}};

	static const RocketForge::EnumNames<ModelBenchmarkAgentSetupSource> AGENT_SETUP_SOURCE_NAMES = {{
		{ModelBenchmarkAgentSetupSource::SavedSegment, "savedSegment"},
		{ModelBenchmarkAgentSetupSource::CurrentAgent, "currentAgent"},
	}};

	void BootstrapConfig::Serialize(RocketForge::JsonArchive& ar) {
		ar.EnumField("mode", mode, BOOTSTRAP_MODE_NAMES);
		ar.EnumField("branchMode", branchMode, BOOTSTRAP_BRANCH_MODE_NAMES);
		ar.FieldNullIfEmpty("sourceStage", sourceStage);
		ar.FieldNullIfEmpty("sourceVersionId", sourceVersionId);
		ar.FieldNullIfEmpty("selectedExistingVersionId", selectedExistingVersionId);
	}

	void StageParameterOverride::Serialize(RocketForge::JsonArchive& ar) {
		ar.EnumField("kind", kind, PARAMETER_OVERRIDE_KIND_NAMES);
		ar.Field("group", group);
		ar.Field("name", name);
		ar.Field("value", value);
	}

	void RequestedStageSetup::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("targetTotalTimesteps", targetTotalTimesteps);
		ar.Field("branchName", branchName, std::string("main"));
		ar.EnumField("versionIncrement", versionIncrement, VERSION_INCREMENT_NAMES);
		ar.Field("versionOverride", versionOverride);
		ar.Field("bootstrap", bootstrap);
	}

	void TransferSettings::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("teacherAgent", teacherAgent);
		ar.Field("teacherCheckpoint", teacherCheckpoint);
		ar.Field("actionMap", actionMap);
		ar.Field("reverseKlFraction", reverseKlFraction);
		ar.Field("batchSize", batchSize);
		ar.Field("microBatchSize", microBatchSize);
		const RocketForge::TransferEvaluationConfig defaults;
		if (ar.IsLoading() || evaluationIntervalSteps != defaults.evaluationIntervalSteps)
			ar.Field("evaluationIntervalSteps", evaluationIntervalSteps, defaults.evaluationIntervalSteps);
		if (ar.IsLoading() || evaluationGamesPerMode != defaults.evaluationGamesPerMode)
			ar.Field("evaluationGamesPerMode", evaluationGamesPerMode, defaults.evaluationGamesPerMode);
		if (ar.IsLoading() || evaluationSeconds != defaults.evaluationSeconds)
			ar.Field("evaluationSeconds", evaluationSeconds, defaults.evaluationSeconds);
	}

	void StageSettings::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("stageName", stageName);
		ar.Field("targetTotalTimesteps", targetTotalTimesteps);
		ar.Field("branchName", branchName, std::string("main"));
		if (ar.IsLoading() || transfer)
			ar.Field("transfer", transfer);
		ar.Field("warmStartPolicy", warmStartPolicy);
		ar.Field("warmStartIterations", warmStartIterations);
		ar.Field("keepRunId", keepRunId);
		ar.Field("allowSegmentSetupMismatch", allowSegmentSetupMismatch);
		ar.EnumField("versionIncrement", versionIncrement, VERSION_INCREMENT_NAMES);
		ar.Field("versionOverride", versionOverride);
		ar.Field("versionNotes", versionNotes);
		ar.Field("staticOpponentsEnabled", staticOpponentsEnabled);
		ar.Field("bootstrap", bootstrap);
		ar.Field("parameterOverrides", parameterOverrides);
		ar.Field("createdSegmentId", createdSegmentId);

		if (ar.IsLoading() || requestedSetup.has_value())
			ar.Field("requestedSetup", requestedSetup);

		if (ar.IsLoading() || startsNewChain)
			ar.Field("startsNewChain", startsNewChain);

		// NOTE: agentSetupOverride and paramTestOrigin are transient and intentionally not serialized.
	}

	void GlobalSettings::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("metricsEnabled", metricsEnabled);
		ar.Field("debugMetrics", debugMetrics);
		ar.Field("skillTestingEnabled", skillTestingEnabled);
		ar.Field("persistSegmentSnapshotsDuringTraining", persistSegmentSnapshotsDuringTraining);
		ar.Field("metricsProject", metricsProject);
		ar.Field("render", render);
		ar.Field("debug", debug);
	}

	void ModelBenchmarkSelectedModelSettings::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("agentName", agentName);
		ar.Field("buildName", buildName, std::string(RocketForge::DEFAULT_BUILD_NAME));
		ar.Field("stageName", stageName);
		ar.Field("sourceLabel", sourceLabel);
		ar.Field("versionId", versionId);
		ar.Field("checkpointPath", checkpointPath);
		ar.Field("trainingSetupPath", trainingSetupPath);
		ar.EnumField("agentSetupSource", agentSetupSource, AGENT_SETUP_SOURCE_NAMES);
		ar.Field("primary", primary);
		ar.Field("included", included, true);
		ar.Field("resultsOnly", resultsOnly, false);
		ar.Field("libraryModelId", libraryModelId, int64_t{-1});
		ar.Field("fingerprint", fingerprint);
		ar.Field("agentSetupJson", agentSetupJson);
		ar.Field("lastTrainedAt", lastTrainedAt);
		ar.Field("colorIndex", colorIndex);
		ar.Field("latestTimesteps", latestTimesteps);
		ar.Field("notes", notes);

		ar.Field("skillMmr", skillRating);
		ar.Field("hasSkillRating", hasSkillRating);
	}

	static void SerializeBenchmarkGameMode(RocketForge::JsonArchive& ar, RocketSim::GameMode& gameMode) {
		ar.EnumField("gameMode", gameMode, RocketForge::GAME_MODE_NAMES);

		if (ar.IsLoading() && !IsModelBenchmarkGameMode(gameMode)) {
			ar.FieldError("gameMode", "the benchmark doesn't play " + RocketForge::FormatGameModeName(gameMode));
			gameMode = RocketSim::GameMode::SOCCAR;
		}
	}

	// JSON keys are text, so each engine version is written as one.
	static void SerializeEnvironmentKeys(RocketForge::JsonArchive& ar, std::map<int, std::vector<std::string>>& keysByEngine) {
		std::map<std::string, std::vector<std::string>> environments;
		if (ar.IsSaving())
			for (const auto& [engine, keys] : keysByEngine)
				environments[std::to_string(engine)] = keys;

		ar.Field("reuseEnvironmentKeys", environments);

		if (ar.IsLoading()) {
			keysByEngine.clear();
			for (const auto& [engine, keys] : environments) {
				try {
					keysByEngine.emplace(std::stoi(engine), keys);
				} catch (...) {
				}
			}
		}
	}

	void ModelBenchmarkSettings::SwitchGameMode(RocketSim::GameMode newMode) {
		if (newMode == gameMode)
			return;

		std::vector<ModelBenchmarkSettings> others;
		others.swap(otherGameModes);

		ModelBenchmarkSettings next = *this;
		next.gameMode = newMode;
		next.presetName.clear();
		next.reuseSelectedEngine = true;
		next.reuseEngineVersions.clear();
		next.reuseEnvironmentKeys.clear();
		next.selectedModels.clear();

		const auto stored = std::find_if(others.begin(), others.end(), [newMode](const ModelBenchmarkSettings& setup) {
			return setup.gameMode == newMode;
		});

		if (stored != others.end()) {
			next = std::move(*stored);
			others.erase(stored);
		}

		next.stageFilter = stageFilter;
		next.hideImportedModels = hideImportedModels;
		next.libraryPath = libraryPath;

		others.push_back(std::move(*this));
		next.otherGameModes = std::move(others);
		*this = std::move(next);
	}

	/** Each setup is saved under its mode's name, so a hand-edited file can't hold two for one mode. */
	static void SerializeOtherGameModes(RocketForge::JsonArchive& ar, ModelBenchmarkSettings& settings) {
		std::map<std::string, ModelBenchmarkSettings> setups;

		if (ar.IsSaving())
			for (const ModelBenchmarkSettings& setup : settings.otherGameModes)
				setups[RocketForge::FormatGameModeName(setup.gameMode)] = setup;

		if (ar.IsLoading() || !setups.empty())
			ar.Field("otherGameModes", setups);

		if (!ar.IsLoading())
			return;

		settings.otherGameModes.clear();

		for (auto& [name, setup] : setups) {
			RocketSim::GameMode mode;
			if (!RocketForge::TryParseGameMode(name, mode) || !IsModelBenchmarkGameMode(mode) || mode == settings.gameMode)
				continue;

			setup.gameMode = mode;
			setup.otherGameModes.clear();
			settings.otherGameModes.push_back(std::move(setup));
		}
	}

	void ModelBenchmarkSettings::Serialize(RocketForge::JsonArchive& ar) {
		SerializeBenchmarkGameMode(ar, gameMode);
		ar.Field("engineVersion", engineVersion);
		ar.Field("fillMissingGames", fillMissingGames, true);
		ar.Field("reuseSelectedEngine", reuseSelectedEngine, true);
		ar.Field("reuseEngineVersions", reuseEngineVersions);
		SerializeEnvironmentKeys(ar, reuseEnvironmentKeys);
		ar.Field("presetName", presetName);
		ar.Field("stageFilter", stageFilter);
		ar.Field("hideImportedModels", hideImportedModels);
		ar.Field("libraryPath", libraryPath);
		ar.Field("numArenas", numArenas);
		ar.Field("maxGamesPerMode", maxGamesPerMode);
		ar.Field("run1v1", run1v1);
		ar.Field("run2v2", run2v2);
		ar.Field("run3v3", run3v3);
		ar.Field("stochasticKickoff", stochasticKickoff, false);
		ar.Field("kickoffTemperature", kickoffTemperature, 0.70f);
		ar.Field("betterConfidence", betterConfidence);
		ar.Field("stopWhenRankingKnown", stopWhenRankingKnown);
		ar.Field("mmrRangeConfidence", mmrRangeConfidence);

		ar.Field("maxMmrUncertaintyRange", maxMmrUncertaintyRange);

		ar.Field("runUntilMaxGames", runUntilMaxGames);
		ar.Field("collectOptionalStats", collectOptionalStats);
		ar.Field("seed", seed);
		ar.Field("selectedModels", selectedModels);

		SerializeOtherGameModes(ar, *this);
	}

	std::string SerializeModelBenchmarkSettings(const ModelBenchmarkSettings& settings) {
		json value;
		RocketForge::JsonSave(settings, value);

		return value.dump();
	}

	ModelBenchmarkSettingsLoadResult DeserializeModelBenchmarkSettings(const std::string& text) {
		ModelBenchmarkSettingsLoadResult result;
		try {
			json value = json::parse(text);
			RocketForge::MigrateModelBenchmarkSettings(value);
			result.errors = RocketForge::JsonLoad(value, result.value);
			result.ok = result.errors.empty();
		} catch (const std::exception& error) {
			result.errors.push_back({.message = error.what()});
		}

		return result;
	}

	void ForgeSettings::Serialize(RocketForge::JsonArchive& ar) {
		if (ar.IsSaving()) {
			int currentVersion = kForgeSettingsSchemaVersion;
			ar.Field("schemaVersion", currentVersion);
		} else {
			ar.Field("schemaVersion", schemaVersion);
		}

		ar.Field("agentName", agentName);
		ar.Field("buildName", buildName, std::string(RocketForge::DEFAULT_BUILD_NAME));
		ar.Field("globals", globals);

		// A param-test file is a different document from a queue: it never carries stages.
		if (ar.IsLoading() || !paramTest.has_value())
			ar.Field("stages", stages);

		if (ar.IsLoading() || !finishedRunSegmentIds.empty())
			ar.Field("finishedRunSegmentIds", finishedRunSegmentIds);

		if (paramTest.has_value() || ar.Contains("paramTest"))
			ar.Field("paramTest", paramTest);
	}

	ForgeSettingsLoadResult LoadForgeSettings(const fs::path& path) {
		ForgeSettingsLoadResult result = RocketForge::JsonLoadFromFileWithSchema<ForgeSettings>(
			path,
			"schemaVersion",
			kForgeSettingsMinSchemaVersion,
			kForgeSettingsSchemaVersion,
			RocketForge::MigrateForgeSettings
		);

		if (!result.ok)
			return result;

		if (!result.value.stages.empty() && result.value.paramTest.has_value()) {
			result.ok = false;
			result.errors.push_back({.message = "a preset holds either stages or paramTest, not both"});
			return result;
		}

		ExpandParamTest(result.value);
		return result;
	}

	fs::path GetDefaultModelBenchmarkSettingsPath() {
		return fs::path(PROJECT_ROOT) / "forge_model_benchmark_settings.json";
	}

	ModelBenchmarkSettingsLoadResult LoadModelBenchmarkSettings(const fs::path& path) {
		// No schema key in this file; field-level errors were always ignored here, so a
		// successfully parsed file loads ok (errors are carried for diagnostics only).
		ModelBenchmarkSettingsLoadResult result;
		result.ok = RocketForge::JsonLoadFromFile(path, result.value, result.errors, RocketForge::MigrateModelBenchmarkSettings);
		return result;
	}

	fs::path GetDefaultForgeSettingsPath(const std::string& agentName) {
		fs::path modelsRoot = ResolveAgentModelsFolder(agentName);
		// modelsRoot is .../Bots/Agents/<agent>/Models — the settings file lives one level above.
		return modelsRoot.parent_path() / "forge_settings.json";
	}

	fs::path GetExampleForgeSettingsPath(const std::string& agentName) {
		fs::path modelsRoot = ResolveAgentModelsFolder(agentName);
		return modelsRoot.parent_path() / "forge_settings.example.json";
	}

	fs::path GetAppStatePath() {
		return fs::path(PROJECT_ROOT) / "forge_app_state.json";
	}

	json LoadAppStateJson(const fs::path& appStatePath) {
		std::ifstream fIn(appStatePath);
		if (!fIn.good())
			return json::object();

		json state = json::parse(fIn, nullptr, false);
		return state.is_object() ? state : json::object();
	}

	void SaveAppStateJson(const fs::path& appStatePath, const json& state) {
		try {
			fs::create_directories(appStatePath.parent_path());
			std::ofstream fOut(appStatePath);
			if (fOut.good())
				fOut << state.dump(2);
		} catch (...) {}
	}

	std::string LoadLastSelectedAgent(const fs::path& appStatePath) {
		const json state = LoadAppStateJson(appStatePath);
		const auto agent = state.find("lastSelectedAgent");

		return agent != state.end() && agent->is_string() ? agent->get<std::string>() : std::string();
	}

	std::string LoadLastSelectedAgent() {
		return LoadLastSelectedAgent(GetAppStatePath());
	}

	void SaveLastSelectedAgent(const std::string& agentName, const fs::path& appStatePath) {
		json state = LoadAppStateJson(appStatePath);
		state["lastSelectedAgent"] = agentName;
		SaveAppStateJson(appStatePath, state);
	}

	void SaveLastSelectedAgent(const std::string& agentName) {
		SaveLastSelectedAgent(agentName, GetAppStatePath());
	}

	ForgeSettings MakeDefaultForgeSettings(const std::string& agentName, const std::string& stageName) {
		ForgeSettings s;
		s.schemaVersion = kForgeSettingsSchemaVersion;
		s.agentName     = agentName;
		s.buildName = RocketForge::DEFAULT_BUILD_NAME;
		StageSettings st;
		st.stageName            = stageName;
		st.targetTotalTimesteps = UINT64_MAX;  // "run until stopped" sentinel — no timestep cap.
		st.bootstrap.mode       = BootstrapConfig::Mode::New;
		s.stages.push_back(st);
		return s;
	}
}
