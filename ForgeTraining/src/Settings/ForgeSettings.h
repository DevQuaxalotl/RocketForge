#pragma once
#include <RocketForgeLearner/Transfer/TransferEvaluationConfig.h>

#include "ModelBenchmark/ModelBenchmark.h"
#include "ParamTesting/ParamTestSettings.h"
#include "TrainingSetup/SegmentVersioning.h"
#include "TrainingSetup/TrainingParameterOverride.h"
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <RocketForgeLearner/Opponents/StaticSelectionKey.h>
#include <DebugSettings.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <map>
#include <string>
#include <vector>

namespace RocketForgeTraining {

	/** Session-wide settings shared across all stages in a training run. */
	struct GlobalSettings {
		bool metricsEnabled         = true;

		/** Also sends the "Debug/" metrics to W&B: each subsystem's internals, for tracking down a problem. */
		bool debugMetrics = false;

		bool skillTestingEnabled    = true;
		bool render                 = false;
		bool persistSegmentSnapshotsDuringTraining = false;

		/** The W&B project every run of this file logs to; empty uses the agent's name. */
		std::string metricsProject;

		/**
		 * Execution overrides for this run, filled from forge_machine_settings.json and train --exec.
		 * Never serialized, so a preset never saves one machine's values.
		 */
		std::vector<StageParameterOverride> executionOverrides;

		/**
		 * True when executionOverrides' Games is the machine file's, which is one number for every stage:
		 * a queue entry's own Games then wins, and a stage it would leave with too few steps per player gets fewer games.
		 * Never serialized.
		 */
		bool fitGamesToStages = false;

		/**
		 * For this run only, never serialized: delete the files FindUnusedPolicies lists once each entry's checkpoint has loaded.
		 * False keeps them unused.
		 */
		bool deleteUnusedPolicies = false;

		ForgeDebug::DebugSettings debug;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** First-stage-only bootstrap configuration. Ignored for stages 1..N. */
	struct BootstrapConfig {
		enum class Mode {
			New,
			ContinueLatest,
			ContinueExisting,
			LoadFromOtherStage,
		};

		enum class BranchMode {
			ContinueExisting,
			ContinueSelected,
			CreateNew,
		};

		Mode mode = Mode::New;
		BranchMode branchMode = BranchMode::ContinueExisting;

		// ContinueExisting:
		std::string selectedExistingVersionId;

		// LoadFromOtherStage:
		std::string sourceStage;
		std::string sourceVersionId;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	enum class VersionIncrement {
		None,
		Minor,
		Major,
	};

	/** The newest schema version this binary reads. */
	constexpr int kForgeSettingsSchemaVersion = 3;

	/** The oldest schema version this binary still reads. */
	constexpr int kForgeSettingsMinSchemaVersion = 1;

	/** The fields of a queue entry that the runner rewrites while it records progress, as the user set them. */
	struct RequestedStageSetup {
		uint64_t targetTotalTimesteps = 0;
		std::string branchName = "main";
		VersionIncrement versionIncrement = VersionIncrement::None;
		std::optional<RocketForge::SegmentVersionNumber> versionOverride;
		BootstrapConfig bootstrap;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	struct TransferSettings : RocketForge::TransferEvaluationConfig {
		std::string teacherAgent;
		std::string teacherCheckpoint;
		std::vector<int> actionMap;
		float reverseKlFraction = .15f;
		int batchSize = 50'000;
		int microBatchSize = 0;
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** All settings for a single stage in the queue. */
	struct StageSettings {
		std::string stageName;
		uint64_t    targetTotalTimesteps = 0;
		std::string branchName = "main";

		std::optional<TransferSettings> transfer;
		/** A transfer entry with no step target runs until stopped or skipped. */
		uint64_t EffectiveTarget() const { return transfer && targetTotalTimesteps == 0 ? UINT64_MAX : targetTotalTimesteps; }

		/** Unset warm-starts as the stage itself says; set, each overrides the stage. */
		std::optional<bool> warmStartPolicy;
		std::optional<int> warmStartIterations;

		bool keepRunId           = false;
		bool allowSegmentSetupMismatch = false;

		VersionIncrement                 versionIncrement = VersionIncrement::None;
		std::optional<RocketForge::SegmentVersionNumber> versionOverride;
		std::string                       versionNotes;

		/** Unset trains against static opponents as the stage itself says; set, it overrides the stage. */
		std::optional<bool>               staticOpponentsEnabled;

		/** Only honored for stages[0]; stages 1..N bootstrap from the previous segment. */
		BootstrapConfig bootstrap;

		/** Named reward/hyperparameter overrides applied after this stage builds defaults. */
		std::vector<StageParameterOverride> parameterOverrides;

		/** Empty until the runner first creates a Training Segment for this queue entry. */
		std::string     createdSegmentId;

		/** Runner bookkeeping: the entry's own setup, saved before a run first rewrote it, so a progress reset can put it back. */
		std::optional<RequestedStageSetup> requestedSetup;

		/**
		 * Starts a new chain: this entry bootstraps on its own instead of continuing the previous segment.
		 * A chain is a run of queue entries that each continue the segment the entry before them trained.
		 */
		bool startsNewChain = false;

		/** Transient only: set on entries produced by expanding a param test, never serialized. */
		std::optional<ParamTestOrigin> paramTestOrigin;

		/** Transient only: restored per-segment Agent setup selected by the GUI preflight. */
		std::optional<RocketForge::AgentSetupSnapshot> agentSetupOverride;

		/** Transient only: true when agentSetupOverride holds a historical segment's saved architecture to keep unchanged. */
		bool preserveRestoredAgentSetup = false;

		/**
		 * Transient only: the user saw how this entry's setup differs from its segment's, and chose to train with it.
		 * The critic heads that the stage's code turned on then train too, in this segment or the new one it branches into.
		 */
		bool setupChangesConfirmed = false;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** One selected model in the persisted Model Benchmarking setup. */
	struct ModelBenchmarkSelectedModelSettings {
		std::string agentName;
		std::string buildName;
		std::string stageName;
		std::string sourceLabel;
		std::string versionId;
		std::filesystem::path checkpointPath;
		std::filesystem::path trainingSetupPath;
		ModelBenchmarkAgentSetupSource agentSetupSource = ModelBenchmarkAgentSetupSource::SavedSegment;
		/** Primary models play every selected model; non-primary models only play primary models. */
		bool primary = true;
		bool included = true;
		bool resultsOnly = false;

		/** Exact saved snapshot, scoped to the selected library; empty for untested models. */
		int64_t libraryModelId = -1;
		std::string fingerprint;
		std::string agentSetupJson;

		/** Stable ForgeGUI palette index used to identify this model across benchmark tables. */
		int colorIndex = -1;
		uint64_t latestTimesteps = 0;
		std::string lastTrainedAt;
		std::string notes;
		double skillRating = 0.0;
		bool hasSkillRating = false;
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** Persisted GUI setup for Model Benchmarking. */
	struct ModelBenchmarkSettings {
		/** The game mode every selected model plays. */
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;

		/** Simulator the games run on. */
		int engineVersion = 3;

		std::string stageFilter;
		bool hideImportedModels = false;

		/** Last SQLite benchmark library selected by the GUI. */
		std::filesystem::path libraryPath;

		int numArenas = 500;
		int maxGamesPerMode = 500;
		bool fillMissingGames = true;

		/** Follow the selected engine unless the user explicitly chooses reusable simulators. */
		bool reuseSelectedEngine = true;
		std::vector<int> reuseEngineVersions;

		/** Missing engine entry accepts all environments, including future ones; an empty list accepts none. */
		std::map<int, std::vector<std::string>> reuseEnvironmentKeys;
		std::string presetName;
		bool run1v1 = true;
		bool run2v2 = true;
		bool run3v3 = true;

		/** Sample actions until the first car-ball touch, then use deterministic inference. */
		bool stochasticKickoff = false;
		float kickoffTemperature = 0.70f;

		float betterConfidence = 0.95f;
		bool stopWhenRankingKnown = false;
		float mmrRangeConfidence = 0.95f;
		float maxMmrUncertaintyRange = ModelBenchmarkConfig::DEFAULT_MAX_MMR_RANGE;
		bool runUntilMaxGames = true;
		bool collectOptionalStats = true;
		/** Reproducible benchmark seed. Zero selects a new seed automatically. */
		uint64_t seed = 0;

		std::vector<ModelBenchmarkSelectedModelSettings> selectedModels;

		/**
		 * The setups of the game modes that aren't selected, one per mode, each with this list empty.
		 * Named presets and saved runs leave it empty.
		 */
		std::vector<ModelBenchmarkSettings> otherGameModes;

		void Serialize(RocketForge::JsonArchive& ar);

		/**
		 * Selects a game mode, putting the current one's setup aside and restoring the one put aside for the new mode.
		 * A mode used for the first time keeps the current test settings, but starts without models, a preset or chosen environments.
		 * The library and the model filters stay as they are.
		 */
		void SwitchGameMode(RocketSim::GameMode newMode);
	};

	/** Top-level settings file content. */
	struct ForgeSettings {
		int                        schemaVersion = kForgeSettingsSchemaVersion;
		std::string                agentName;
		std::string buildName = RocketForge::DEFAULT_BUILD_NAME;
		GlobalSettings             globals;
		std::vector<StageSettings> stages;

		/**
		 * Runner bookkeeping: the segments the queue's last finished run trained, since finishing clears every createdSegmentId.
		 * A sync reads them to carry the end of that run; the next run and a progress reset clear them.
		 */
		std::vector<std::string> finishedRunSegmentIds;

		/** A param-test file holds this instead of a stage queue. */
		std::optional<ParamTestSettings> paramTest;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** Result of loading a settings file: ok with 'value' populated, or 'errors'. */
	using ForgeSettingsLoadResult = RocketForge::JsonFileLoadResult<ForgeSettings>;

	/** Result of loading the shared Model Benchmarking setup file: ok with 'value' populated, or 'errors'. */
	using ModelBenchmarkSettingsLoadResult = RocketForge::JsonFileLoadResult<ModelBenchmarkSettings>;

	/**
	 * True for the first entry and for every entry marked startsNewChain.
	 * A chain start honors its own bootstrap and never inherits a segment or simulator setup from the entry before it.
	 */
	bool IsChainStart(const ForgeSettings& settings, size_t stageIndex);

	/** The build a run uses: the settings' buildName, or the default build when it is empty. */
	inline std::string BuildNameOrDefault(const ForgeSettings& settings)
	{
		return settings.buildName.empty() ? std::string(RocketForge::DEFAULT_BUILD_NAME) : settings.buildName;
	}

	/** Loads ForgeSettings from a JSON file. Missing file returns ok=false with a single descriptive error. */
	ForgeSettingsLoadResult LoadForgeSettings(const std::filesystem::path& path);

	/** Returns the shared Model Benchmarking setup path at the project root. */
	std::filesystem::path GetDefaultModelBenchmarkSettingsPath();

	/** Loads the shared Model Benchmarking setup. Missing file returns ok=false with a descriptive error. */
	ModelBenchmarkSettingsLoadResult LoadModelBenchmarkSettings(const std::filesystem::path& path);
	std::string SerializeModelBenchmarkSettings(const ModelBenchmarkSettings& settings);
	ModelBenchmarkSettingsLoadResult DeserializeModelBenchmarkSettings(const std::string& text);

	/** Returns the canonical default file path for the given agent: <agentRoot>/forge_settings.json. */
	std::filesystem::path GetDefaultForgeSettingsPath(const std::string& agentName);

	/** Returns the canonical example file path for the given agent: <agentRoot>/forge_settings.example.json. */
	std::filesystem::path GetExampleForgeSettingsPath(const std::string& agentName);

	/** Returns a default ForgeSettings populated with one new-from-scratch stage. */
	ForgeSettings MakeDefaultForgeSettings(const std::string& agentName, const std::string& stageName);

	/**
	 * Validates the ForgeSettings against the agent/stage registries, the queue or param-test structure rules,
	 * and every entry's parameter overrides (each reward-weight override is checked against its stage's reward table).
	 * Expanded param-test entries are named by arm and chain stage.
	 * Returns an empty vector when valid; otherwise a list of human-readable error strings.
	 * Needs no build on disk: ValidateParamTestAgainstBuild checks a param test against saved segments.
	 */
	std::vector<std::string> ValidateForgeSettings(const ForgeSettings& settings);

	/**
	 * As above, with the build's metrics support given explicitly.
	 * A stage with metrics on is an error when metricsAvailable is false, so a queue fails before anything runs.
	 */
	std::vector<std::string> ValidateForgeSettings(const ForgeSettings& settings, bool metricsAvailable);

	/** The repo's forge_app_state.json, shared by the GUI and the console. */
	std::filesystem::path GetAppStatePath();

	/** Returns the last selected agent name persisted in the app state file, or empty if none. */
	std::string LoadLastSelectedAgent(const std::filesystem::path& appStatePath);
	std::string LoadLastSelectedAgent();

	/** Persists the selected agent name to the app state file, keeping every other key in it. */
	void SaveLastSelectedAgent(const std::string& agentName, const std::filesystem::path& appStatePath);
	void SaveLastSelectedAgent(const std::string& agentName);
}
