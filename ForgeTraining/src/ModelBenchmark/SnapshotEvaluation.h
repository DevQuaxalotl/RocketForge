#pragma once

#include "ModelBenchmark.h"
#include "Settings/ForgeSettings.h"
#include "StartLibrary.h"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace RocketForgeTraining {
	/** Games per pair stay one below the int range, so rounding up to an even count can't overflow. */
	constexpr int MAX_GAMES_PER_PAIR = std::numeric_limits<int>::max() - 1;

	/** A folder whose subfolders are policy snapshots of one run, such as a segment's checkpoints or a build's skill benchmarks. */
	struct SnapshotFolderSettings {
		std::string agentName;
		std::string buildName;
		std::filesystem::path folder;

		/** Agent setup every snapshot in the folder was trained with. */
		std::filesystem::path trainingSetupPath;

		/**
		 * Snapshots saved outside this range of timesteps are left out.
		 * Once either bound is set, so are snapshots whose timesteps aren't known.
		 */
		uint64_t minTimesteps = 0;
		uint64_t maxTimesteps = std::numeric_limits<uint64_t>::max();

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/** Where evaluation games start. */
	enum class SnapshotStarts { Library, Kickoffs };

	inline const RocketForge::EnumNames<SnapshotStarts> SNAPSHOT_STARTS_NAMES = {{
		{SnapshotStarts::Library, "library"},
		{SnapshotStarts::Kickoffs, "kickoffs"},
	}};

	/** What evaluate-snapshots reads: the subjects to score, the anchors every subject plays, and how the games run. */
	struct SnapshotEvaluationSettings {
		/**
		 * Kickoffs are symmetric, so no start can hand the game to one side.
		 * Library starts are mid-game states, where an unbalanced state can decide both games of its pair whoever plays it.
		 */
		SnapshotStarts starts = SnapshotStarts::Library;

		/** Every game pair starts from this library; with kickoff starts it only calibrates matchedEntropy. */
		std::filesystem::path startLibrary;

		/** Cars per team; when unset, the start library's, or 1 without one. Must match the library's when both are set. */
		std::optional<int> teamSize;

		bool sampleActions = true;

		/** Entropy share every model samples at, each at its own temperature; 0 samples at temperature 1. */
		float matchedEntropy = 0.0f;

		/** Games each subject plays against each anchor; pairs share a start, so odd counts round up. */
		int gamesPerPair = 1000;

		int numArenas = 500;

		/** Zero picks a random seed. */
		uint64_t seed = 1;

		/** Simulator the games run on; unset runs them on the library's. */
		std::optional<int> engineVersion;

		std::vector<ModelBenchmarkSelectedModelSettings> anchors;
		std::vector<ModelBenchmarkSelectedModelSettings> subjects;
		std::vector<SnapshotFolderSettings> snapshotFolders;

		/** Serializes all fields to/from JSON via the shared JsonArchive. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	/**
	 * Loads the settings file.
	 * Throws std::runtime_error naming the file and field when it can't be read,
	 * or when gamesPerPair, numArenas or engineVersion is out of range.
	 */
	SnapshotEvaluationSettings LoadSnapshotEvaluationSettings(const std::filesystem::path& path);

	/**
	 * The timesteps a snapshot was saved at.
	 * Reads STATS.json's timesteps, then RUNNING_STATS.json's total_timesteps, then the folder name's last number;
	 * nullopt when none of them gives one.
	 */
	std::optional<uint64_t> SnapshotTimesteps(const std::filesystem::path& snapshotFolder);

	/** A subject's place in a run, for sorting and reporting. */
	struct SnapshotSubject {
		ModelBenchmarkSelectedModelSettings model;

		/** Nullopt for subjects whose folder doesn't say. */
		std::optional<uint64_t> timesteps;
	};

	/**
	 * The snapshots in a folder, oldest first: every subfolder holding POLICY.lt inside the timestep range.
	 * Snapshots whose timesteps aren't known come last, and only when the range is unset.
	 * Version ids are the folder's label and the snapshot's folder name, so snapshots from different segments don't collide.
	 * Throws std::runtime_error when the folder doesn't exist.
	 */
	std::vector<SnapshotSubject> ExpandSnapshotFolder(const SnapshotFolderSettings& folder);

	/**
	 * The team size the evaluation plays: the start library's, or teamSize or 1 without a library.
	 * Throws std::runtime_error when teamSize disagrees with the library.
	 */
	int SnapshotEvaluationTeamSize(const SnapshotEvaluationSettings& evaluation, const StartLibrary* library);

	/** One subject's games against one anchor. */
	struct AnchorScore {
		int wins = 0;
		int losses = 0;
		int noResults = 0;

		/** Wins over scored games; a game that ends without a goal doesn't count. */
		double winShare = 0.0;

		/**
		 * Standard error with each start pair as one sample, because both games of a pair share their start.
		 * NaN when only one start has a scored game, since one sample shows no spread.
		 */
		double standardError = 0.0;
	};

	/**
	 * Scores games between the two models; with no scored games, the win share and error are zero.
	 * With a timing, only games whose goal came at that time count, which separates kickoff goals from open play;
	 * the no-result count then stays zero.
	 */
	AnchorScore ScoreAgainstAnchor(
		const std::vector<ModelBenchmarkGameMetadata>& games,
		int subjectIdx,
		int anchorIdx,
		std::optional<ModelBenchmarkGoalTiming> timing = std::nullopt
	);

	/** Several anchors' scores combined with equal weight, so no anchor dominates because it played more scored games. */
	struct PooledScore {
		double winShare = 0.0;

		/**
		 * Standard error with each start as one sample across every anchor,
		 * because a subject plays each anchor from the same starts.
		 * NaN when only one start has a scored game.
		 */
		double standardError = 0.0;
	};

	/**
	 * Averages the subject's win share over the anchors it has scored games against; zero when there are none.
	 * A timing counts only games whose goal came at that time, as ScoreAgainstAnchor does.
	 */
	PooledScore PoolAnchorScores(
		const std::vector<ModelBenchmarkGameMetadata>& games,
		int subjectIdx,
		const std::vector<int>& anchorIndices,
		std::optional<ModelBenchmarkGoalTiming> timing = std::nullopt
	);

	/**
	 * Model Benchmark settings that play the evaluation: the anchors as primary models, then the subjects,
	 * on the team size SnapshotEvaluationTeamSize gives.
	 * Every entry plays, whatever its included and resultsOnly flags say.
	 * The games run on the settings' engineVersion, or the library's when that is unset, or Model Benchmark's default without either;
	 * throws std::runtime_error when a library doesn't fit that engine and team size.
	 */
	ModelBenchmarkSettings MakeSnapshotEvaluationBenchmark(
		const SnapshotEvaluationSettings& evaluation,
		const std::vector<SnapshotSubject>& subjects,
		const StartLibrary* library
	);

	/**
	 * Gives every subject-anchor pair gamesPerPair games of the team size, and no other pair any.
	 * The config's models must be the anchors, then the subjects, as MakeSnapshotEvaluationBenchmark lists them;
	 * throws std::runtime_error when their count says otherwise.
	 */
	void AddSnapshotEvaluationPairs(ModelBenchmarkConfig& config, int anchorCount, int subjectCount, int teamSize, int gamesPerPair);
}
