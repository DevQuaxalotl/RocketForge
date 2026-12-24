#pragma once

#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeLearner/Ratings/SkillRating.h>
#include <RocketForgeLearner/Matches/PolicyMatchRunner.h>
#include <RocketForgeLearner/Metrics/Report.h>

#include <RLGymCPP/EnvSet/EnvSet.h>

#include <RocketForgeLearner/Ratings/SkillFixedSeries.h>

#include <nlohmann/json.hpp>

#include <cmath>
#include <functional>
#include <optional>
#include <set>

namespace RocketForge {
	class PPOLearner;

	/** The recent-version folder under a checkpoint folder, used when the runtime config names no recent-version folder. */
	inline constexpr const char* DEFAULT_RECENT_POLICY_VERSIONS_FOLDER_NAME = "Recent Policy Versions";

	/** A saved recent version's folder name: its timesteps, prefixed with the owning segment id when there is one. */
	std::string MakeRecentPolicyVersionFolderName(const std::string& versionId, uint64_t timesteps);

	struct PolicyVersion {
		uint64_t timesteps = 0;
		RocketForge::NetworkSet models;
		SkillRating ratings;
		std::string label;
		std::string sourceAgentName;
		std::string sourceStageName;
		std::string sourceVersionId;
		std::string staticSelectionKey;
		std::filesystem::path rootFolder;

		/** True only for policies produced by this manager and saved under versionId. */
		bool saveWithCurrentVersion = false;

		/** SaveVersions has written the models; until then a folder already there is a leftover of abandoned training. */
		bool modelsSaved = false;

		/** Source runtime for a frozen policy whose obs/actions differ from the learner. */
		std::unique_ptr<Agent> inferenceAgent;
		int inferenceObsSize = 0;
		int inferenceNumActions = 0;
		bool inferenceDeterministic = false;
		int inferenceCadenceRatio = 1;
		int inferenceActionApplyStep = 0;
		int inferenceActionApplyTick = 0;
		bool inferenceRequiresEarlyAction = false;

		/** The native action lands after the learner's, so its car holds its previous action until inferenceActionApplyTick. */
		bool inferenceAppliesLate = false;
	};

	/** Stable identity used by episode-sticky opponents while the version vector changes. */
	struct PolicyVersionKey {
		std::string sourceVersionId;
		uint64_t timesteps = 0;

		bool operator==(const PolicyVersionKey&) const = default;
		bool operator<(const PolicyVersionKey& other) const {
			return sourceVersionId != other.sourceVersionId
				? sourceVersionId < other.sourceVersionId
				: timesteps < other.timesteps;
		}
	};

	/**
	 * Saved benchmark model used by the skill tracker.
	 * folderName is kept separate from the logical id,
	 * so benchmark storage can move between roots without losing identity.
	 */
	struct SkillBenchmark {
		std::string id;
		std::string folderName;
		std::string createdAt;
		std::string sourceStageName;
		std::string sourceVersionId;
		uint64_t timesteps = 0;
		std::filesystem::path folder;
		RocketForge::NetworkSet models;
		SkillRating ratings;
		bool modelsSaved = false;
	};

	/** Opponent runtime for a fixed series; label is used only for logs. */
	struct FixedSeriesOpponent {
		std::string label;
		PolicyMatchRuntime runtime;

		/**
		 * Plays through the obs builder and action parser each slot's learner environment comes with,
		 * instead of components from runtime.makeRuntimeComponents.
		 * Set only for runtimes whose components match the learner's, as the skill runtimes for benchmarks do.
		 */
		bool sharesLearnerComponents = false;
	};

	struct PolicyVersionManager {
		std::vector<PolicyVersion> versions;

		/** Versions currently assigned to live arenas and therefore not eligible for pruning. */
		std::set<PolicyVersionKey> protectedVersionKeys;

		/** The folder recent versions are saved to and loaded from; registry managers use the registry's folder. */
		std::filesystem::path saveFolder;

		/** Where skill benchmarks are saved; empty to use a DEFAULT_SKILL_BENCHMARKS_FOLDER_NAME folder guessed from saveFolder. */
		std::filesystem::path skillBenchmarkFolder;

		/** Build-level registry LoadStaticOpponents reads static opponents or skill references from, without copying models. */
		std::filesystem::path registryPath;

		/** Entry array LoadStaticOpponents reads from that registry; SKILL_REFERENCES_LIST_KEY loads skill references. */
		std::string registryListKey = "static_opponents";

		/** Loaded skill references the skill test plays; null or empty when the Build has none. Not owned. */
		std::vector<PolicyVersion>* skillReferences = nullptr;

		/** Registry the skill references were loaded from, where measured reference ratings are written back. */
		std::filesystem::path skillReferencesRegistryPath;

		/** When set, loaded static opponents predict the ball with this engine instead of their saved one. */
		std::optional<RocketSim::EngineId> staticOpponentBallPredictionEngine;

		std::string versionId;

		/** Segment ids whose shared policy artifacts are eligible for lineage-aware loading. */
		std::vector<std::string> recentPolicyVersionSourceIds;
		std::string sourceStageName;

		/** In-memory and saved recent-version cap; -1 means unlimited. */
		int maxVersions;

		/** Timesteps between the versions OnIteration adds; at least 1 when managePolicyVersions is set. */
		int64_t tsPerVersion;

		/** Whether this manager adds, saves and deletes recent versions; registry-only managers leave it off. */
		bool managePolicyVersions;
		RLGC::EnvSetConfig baseEnvSetConfig;

		//////////////////

		struct {
			SkillTrackerConfig config;

			std::vector<SkillBenchmark> benchmarks;

			uint64_t nextRunTimestep = 0;

			/** Timestep of the last completed skill test; 0 when none has run (or legacy stats). */
			uint64_t lastRunTimestep = 0;

			SkillRating curRatings = {};

			/** Benchmark the anchor MMR is measured against; PruneBenchmarks keeps it until it is retired. Empty when none. */
			std::string anchorBenchmarkId;

			/**
			 * Match timing summed over every fixed series and match phase since the current skill test began.
			 * RunSkillMatches clears it at the start of a test and reports it at the end.
			 */
			PolicyMatchTiming testTiming = {};
		} skill;

		PolicyVersionManager(
			std::filesystem::path saveFolder,
			int maxVersions,
			int64_t tsPerVersion,
			const SkillTrackerConfig& skillTrackerConfig,
			const RLGC::EnvSetConfig& envSetConfig,
			bool managePolicyVersions
		);

		~PolicyVersionManager();

		/**
		 * Adds a version when totalTimesteps crosses a multiple of tsPerVersion (and on the first iteration) while managing versions,
		 * and runs a skill test when one is due.
		 */
		void OnIteration(PPOLearner* ppo, Report& report, int64_t totalTimesteps, int64_t prevTotalTimesteps);

		/** Writes the skill state (current ratings and test schedule) into the running stats; nothing while skill tracking is off. */
		void AddRunningStatsToJSON(nlohmann::json& json);

		/** Reads the skill state AddRunningStatsToJSON wrote; throws when its ratings are on another MMR scale. */
		void LoadRunningStatsFromJSON(const nlohmann::json& json);

		/**************** Recent versions (PolicyVersionManager.cpp) ****************/

		/**
		 * Clones the policy into a new version at the back of versions, left unsorted while the caller fills in its metadata.
		 * Doesn't prune; call PruneInMemoryVersions once the version has its key.
		 */
		PolicyVersion& AddVersion(const RocketForge::NetworkSet& modelsToClone, uint64_t timesteps);

		void ClearVersions();

		/** The version with this key; nullptr when there is none. */
		PolicyVersion* FindVersion(const PolicyVersionKey& key);

		/** Replaces the protected keys, then prunes the in-memory versions down to maxVersions. */
		void SetProtectedVersions(const std::vector<PolicyVersionKey>& keys);

		void PruneInMemoryVersions(const std::optional<PolicyVersionKey>& preserveKey = std::nullopt);

		/** Orders versions by timesteps, keeping the existing order of equal ones. */
		void SortVersions();

		/** Writes this segment's new versions to saveFolder, then prunes the lineage's saved versions. */
		void SaveVersions(uint64_t curTimesteps);

		/**
		 * Replaces the in-memory versions with the lineage's saved ones up to curTimesteps that are compatible with modelsTemplate.
		 * The others stay on disk unused: deleting them is the user's choice (RocketForgeTraining::FindUnusedPolicies).
		 */
		void LoadVersions(const RocketForge::NetworkSet& modelsTemplate, uint64_t curTimesteps);

		/**
		 * Deletes the oldest saved versions this run can play until maxVersions are left.
		 * Versions it can't play (newer than curTimesteps, outside its lineage, or with another compatibility record) neither count nor go.
		 */
		void PruneSavedVersions(uint64_t curTimesteps, const nlohmann::json& policyCompatibility);

		/**************** Registry opponents (Opponents/RegistryOpponents.cpp) ****************/

		/**
		 * Replaces versions with every registryListKey entry of registryPath that resolves on this machine.
		 * Throws std::runtime_error, with versions cleared, when the registry or any of those entries fails to load.
		 */
		void LoadStaticOpponents(
			const RocketForge::NetworkSet& modelsTemplate,
			const std::function<std::unique_ptr<Agent>(const std::string&)>& agentFactory = {}
		);

		/**
		 * Stores one mode's MMR on the skill reference whose PolicyVersion::staticSelectionKey is selectionKey,
		 * leaving every other field of the registry as it was.
		 * Logs and changes nothing when no reference matches.
		 */
		static void WriteSkillReferenceRating(
			const std::filesystem::path& registryPath,
			const std::string& selectionKey,
			const std::string& mode,
			float rating
		);

		/**************** Skill benchmarks (Ratings/SkillBenchmarks.cpp) ****************/

		/** Clones the policy into a new benchmark with the current ratings. It isn't written to disk until SaveBenchmarks. */
		SkillBenchmark& AddBenchmark(const RocketForge::NetworkSet& modelsToClone, uint64_t timesteps);

		/**
		 * Writes each in-memory benchmark that isn't on disk yet, and records every one in the registry.
		 * Leaves the other folders in the benchmark root alone; pruning deletes its own.
		 */
		void SaveBenchmarks();

		/**
		 * Replaces the benchmarks with the saved ones in this run's lineage, up to curTimesteps, that are compatible with modelsTemplate.
		 * The others stay on disk unused.
		 * Does nothing when skill tracking is disabled.
		 */
		void LoadBenchmarks(const RocketForge::NetworkSet& modelsTemplate, uint64_t curTimesteps);

		/**
		 * Removes benchmarks outside the expected-win window, then the least useful ones above the cap, keeping the protected anchor.
		 * Deletes each removed benchmark's folder and registry entry.
		 */
		void PruneBenchmarks();

		/** Index of the benchmark with this id; -1 when it is no longer present. */
		static int FindBenchmarkById(const std::vector<SkillBenchmark>& benchmarks, const std::string& id);

		/**************** Skill test (Ratings/SkillTest.cpp) ****************/

		/**
		 * Prunes the benchmarks, then saves the policy as the first one when none remain and schedules the next skill test.
		 * Returns true when it added one.
		 */
		bool EnsureInitialSkillBenchmark(const RocketForge::NetworkSet& modelsToClone, uint64_t curTimesteps);

		/**
		 * Runs one skill test: rates the current policy against the benchmarks, then the anchor or skill references,
		 * saves the policy as a new benchmark unless the test was inconclusive, and schedules the next test.
		 */
		void RunSkillMatches(PPOLearner* ppo, Report& report, uint64_t totalTimesteps);

		/**
		 * Plays every opponent from the subject's side; subject defaults to the current policy.
		 * Records are from the subject's perspective.
		 * Games follow BuildFixedSeriesGames seeded by skill.config.fixedMatchSeed, and every scheduled game runs.
		 */
		std::vector<FixedSeriesRecord> RunFixedSkillSeries(
			PPOLearner* ppo,
			const std::vector<FixedSeriesOpponent>& opponents,
			int teamSize,
			int gamesPerOpponent,
			const FixedSeriesOpponent* subject = nullptr
		);

		/**
		 * Fixed-series runtime for a skill reference:
		 * its source agent's obs, actions and timing when it has one, otherwise the learner's.
		 * The runtime borrows the reference's models and agent, so it must not outlive the reference.
		 */
		FixedSeriesOpponent MakeSkillReferenceOpponent(PPOLearner* ppo, PolicyVersion& reference, int teamSize) const;

		/** Selects fixed benchmark anchors for a skill mode. */
		static std::vector<int> BuildSkillBenchmarkPool(
			const SkillRating& currentRatings,
			const std::string& mode,
			const std::vector<SkillBenchmark>& benchmarks,
			const SkillTrackerConfig& config,
			int targetCount
		);

		/**
		 * Index of the benchmark to measure anchor MMR against, or -1 when none qualifies.
		 * Keeps the current anchor while the current policy is not lopsided against it by config.anchorRetireExpectedWinProb;
		 * otherwise picks the highest-rated benchmark that is not.
		 */
		static int SelectAnchorBenchmark(
			const std::vector<SkillBenchmark>& benchmarks,
			const std::string& currentAnchorId,
			const SkillRating& currentRatings,
			const SkillTrackerConfig& config
		);

		/** Timesteps since the last skill test; 0 when none has run or when resuming from an earlier checkpoint. */
		static uint64_t GetTimestepsSinceLastSkillTest(uint64_t totalTimesteps, uint64_t lastRunTimestep);

		/**
		 * Report-key labels for skill references' display names, in order: each name's first part, such as "Nexto",
		 * or, where references share that part, the whole name with each run of '/' and whitespace as one '-'.
		 */
		static std::vector<std::string> MakeReferenceMetricLabels(const std::vector<std::string>& displayNames);

		/**
		 * Reports the current policy's share of the scored games against a fixed opponent under winShareKey.
		 * Returns false, reporting nothing, when no game was scored.
		 */
		static bool ReportFixedOpponentWinShare(Report& report, const std::string& winShareKey, const FixedSeriesRecord& record);

		/**
		 * Reports MMR = baseRating + the current policy's rating gap from its record against a fixed opponent,
		 * under ratingKey and sigmaKey, and logs the record beside it.
		 * Returns false, reporting nothing, when no game was scored.
		 */
		static bool ReportFixedOpponentMMR(
			Report& report,
			const std::string& ratingKey,
			const std::string& sigmaKey,
			const std::string& opponentName,
			const std::string& modeName,
			float baseRating,
			const FixedSeriesRecord& record,
			const SkillTrackerConfig& config
		);
	};
}
