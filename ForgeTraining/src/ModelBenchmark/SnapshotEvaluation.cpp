#include "SnapshotEvaluation.h"

#include <RocketForgeInference/Core/JsonArchive.h>
#include <RocketSim/Engine.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

using namespace RocketForgeTraining;
using Json = nlohmann::json;
namespace fs = std::filesystem;

namespace {
	std::optional<uint64_t> ReadTimestepsField(const fs::path& file, const char* field) {
		std::ifstream input(file);
		if (!input)
			return std::nullopt;

		const Json::parser_callback_t noCallback = nullptr;
		const bool allowExceptions = false;
		const Json json = Json::parse(input, noCallback, allowExceptions);
		if (!json.is_object() || !json.contains(field) || !json.at(field).is_number_unsigned())
			return std::nullopt;

		return json.at(field).get<uint64_t>();
	}

	std::optional<uint64_t> LastNumberInName(const std::string& name) {
		const auto lastDigit = std::find_if(name.rbegin(), name.rend(), [](unsigned char c) { return std::isdigit(c); });
		if (lastDigit == name.rend())
			return std::nullopt;

		const auto firstDigit = std::find_if(lastDigit, name.rend(), [](unsigned char c) { return !std::isdigit(c); });
		const std::string digits(firstDigit.base(), lastDigit.base());

		// More digits than any timestep count means the name holds something else, such as a hash.
		constexpr size_t MAX_TIMESTEP_DIGITS = 19;
		if (digits.size() > MAX_TIMESTEP_DIGITS)
			return std::nullopt;

		return std::stoull(digits);
	}

	// A segment's checkpoints are named by their segment; any other folder by its own name.
	std::string SnapshotFolderLabel(const fs::path& folder) {
		const fs::path normalized = folder.has_filename() ? folder : folder.parent_path();
		return normalized.filename() == "checkpoints" ? normalized.parent_path().filename().string() : normalized.filename().string();
	}

	constexpr int DEFAULT_TEAM_SIZE = 1;
	constexpr int MAX_TEAM_SIZE = 3;

	void CheckSettingsRanges(const SnapshotEvaluationSettings& settings, std::vector<std::string>& errors) {
		if (settings.gamesPerPair < 1 || settings.gamesPerPair > MAX_GAMES_PER_PAIR)
			errors.push_back("gamesPerPair must be between 1 and " + std::to_string(MAX_GAMES_PER_PAIR));

		if (settings.numArenas < 1)
			errors.push_back("numArenas must be at least 1");

		if (settings.teamSize.has_value() && (*settings.teamSize < 1 || *settings.teamSize > MAX_TEAM_SIZE))
			errors.push_back("teamSize must be 1, 2 or 3");

		if (settings.starts == SnapshotStarts::Library && settings.startLibrary.empty())
			errors.push_back("library starts need a startLibrary; build one with start-library, or set starts to kickoffs");

		if (settings.starts == SnapshotStarts::Kickoffs && settings.matchedEntropy > 0.0f && settings.startLibrary.empty())
			errors.push_back("matchedEntropy needs a startLibrary to calibrate on, even with kickoff starts");

		if (!std::isfinite(settings.matchedEntropy) || settings.matchedEntropy < 0.0f || settings.matchedEntropy >= 1.0f)
			errors.push_back("matchedEntropy must be 0 (off) or above 0 and below 1");
		else if (settings.matchedEntropy > 0.0f && !settings.sampleActions)
			errors.push_back("matchedEntropy needs sampleActions, since most-likely actions ignore temperature");

		if (settings.engineVersion.has_value()) {
			try {
				RocketSim::EngineFromVersion(*settings.engineVersion);
			} catch (const std::exception& error) {
				errors.push_back(std::string("engineVersion: ") + error.what());
			}
		}
	}

	struct StartResult {
		int wins = 0;
		int scored = 0;
	};

	// Counts the subject's games against the anchor, and its wins and scored games from each start.
	// With a timing, only games whose goal came at that time count, and games without a goal aren't counted as no-results.
	AnchorScore CountAnchorGames(
		const std::vector<ModelBenchmarkGameMetadata>& games,
		int subjectIdx,
		int anchorIdx,
		std::optional<ModelBenchmarkGoalTiming> timing,
		std::map<uint64_t, StartResult>& resultsByStart
	) {
		AnchorScore score;

		for (const ModelBenchmarkGameMetadata& game : games) {
			const bool betweenThem =
				(game.modelA == subjectIdx && game.modelB == anchorIdx) || (game.modelA == anchorIdx && game.modelB == subjectIdx);
			if (!betweenThem)
				continue;

			if (timing.has_value() && game.goalTiming != *timing)
				continue;

			if (!game.goalScored) {
				score.noResults++;
				continue;
			}

			StartResult& start = resultsByStart[game.snapshotId];
			start.scored++;

			if (game.winner == subjectIdx) {
				start.wins++;
				score.wins++;
			} else {
				score.losses++;
			}
		}

		const int scoredGames = score.wins + score.losses;
		if (scoredGames > 0)
			score.winShare = (double)score.wins / scoredGames;

		return score;
	}

	// A win share is a ratio of two sums over starts, so its error comes from each start's wins minus the share times its scored games.
	// Adds that deviation, over the anchor's scored games and times the anchor's weight, to each start's total.
	void AddStartDeviations(
		const AnchorScore& score,
		const std::map<uint64_t, StartResult>& resultsByStart,
		double anchorWeight,
		std::map<uint64_t, double>& deviationByStart
	) {
		const int scoredGames = score.wins + score.losses;

		for (const auto& [startId, start] : resultsByStart)
			deviationByStart[startId] += anchorWeight * (start.wins - score.winShare * start.scored) / scoredGames;
	}

	// Cluster standard error sqrt(n / (n - 1) * sum of z_s^2), with z_s start s's deviation and n the number of starts.
	double ClusterStandardError(const std::map<uint64_t, double>& deviationByStart) {
		const size_t startCount = deviationByStart.size();
		if (startCount < 2)
			return std::numeric_limits<double>::quiet_NaN();

		double squaredDeviations = 0.0;
		for (const auto& [startId, deviation] : deviationByStart)
			squaredDeviations += deviation * deviation;

		const double besselCorrection = static_cast<double>(startCount) / static_cast<double>(startCount - 1);
		return std::sqrt(besselCorrection * squaredDeviations);
	}
}

void SnapshotFolderSettings::Serialize(RocketForge::JsonArchive& ar) {
	ar.RequiredField("agentName", agentName);
	ar.Field("buildName", buildName, std::string(RocketForge::DEFAULT_BUILD_NAME));

	std::string folderText = folder.string();
	ar.RequiredField("folder", folderText);
	folder = folderText;

	ar.Field("trainingSetupPath", trainingSetupPath);
	ar.Field("minTimesteps", minTimesteps, uint64_t{0});
	ar.Field("maxTimesteps", maxTimesteps, std::numeric_limits<uint64_t>::max());
}

void SnapshotEvaluationSettings::Serialize(RocketForge::JsonArchive& ar) {
	ar.EnumField("starts", starts, SNAPSHOT_STARTS_NAMES);
	ar.Field("startLibrary", startLibrary);
	ar.Field("teamSize", teamSize);
	ar.Field("sampleActions", sampleActions, true);
	ar.Field("matchedEntropy", matchedEntropy, 0.0f);
	ar.Field("gamesPerPair", gamesPerPair, 1000);
	ar.Field("numArenas", numArenas, 500);
	ar.Field("seed", seed, uint64_t{1});
	ar.Field("engineVersion", engineVersion);
	ar.Field("anchors", anchors);
	ar.Field("subjects", subjects);
	ar.Field("snapshotFolders", snapshotFolders);
}

SnapshotEvaluationSettings RocketForgeTraining::LoadSnapshotEvaluationSettings(const fs::path& path) {
	SnapshotEvaluationSettings settings;
	std::vector<RocketForge::JsonError> loadErrors;
	const bool parsed = RocketForge::JsonLoadFromFile(path, settings, loadErrors);
	std::vector<std::string> errors = RocketForge::FormatJsonErrors(loadErrors);
	if (parsed)
		CheckSettingsRanges(settings, errors);

	if (!parsed || !errors.empty()) {
		std::string message = "Can't read evaluation settings " + path.string();
		for (const std::string& error : errors)
			message += "\n  " + error;

		throw std::runtime_error(message);
	}

	return settings;
}

std::optional<uint64_t> RocketForgeTraining::SnapshotTimesteps(const fs::path& snapshotFolder) {
	if (const std::optional<uint64_t> fromStats = ReadTimestepsField(snapshotFolder / "STATS.json", "timesteps"))
		return fromStats;

	if (const std::optional<uint64_t> fromRunningStats = ReadTimestepsField(snapshotFolder / "RUNNING_STATS.json", "total_timesteps"))
		return fromRunningStats;

	return LastNumberInName(snapshotFolder.filename().string());
}

std::vector<SnapshotSubject> RocketForgeTraining::ExpandSnapshotFolder(const SnapshotFolderSettings& folder) {
	std::error_code folderError;
	if (!fs::is_directory(folder.folder, folderError))
		throw std::runtime_error("Snapshot folder not found: " + folder.folder.string());

	const std::string label = SnapshotFolderLabel(folder.folder);
	const bool rangeSet = folder.minTimesteps > 0 || folder.maxTimesteps < std::numeric_limits<uint64_t>::max();
	std::vector<SnapshotSubject> subjects;

	for (const fs::directory_entry& entry : fs::directory_iterator(folder.folder)) {
		if (!entry.is_directory() || !fs::exists(entry.path() / "POLICY.lt"))
			continue;

		const std::optional<uint64_t> timesteps = SnapshotTimesteps(entry.path());
		const bool insideRange = timesteps ? (*timesteps >= folder.minTimesteps && *timesteps <= folder.maxTimesteps) : !rangeSet;
		if (!insideRange)
			continue;

		SnapshotSubject subject;
		subject.timesteps = timesteps;
		subject.model.agentName = folder.agentName;
		subject.model.buildName = folder.buildName;
		subject.model.versionId = label + "/" + entry.path().filename().string();
		subject.model.checkpointPath = entry.path();
		subject.model.trainingSetupPath = folder.trainingSetupPath;
		subject.model.primary = false;
		subjects.push_back(std::move(subject));
	}

	// Snapshots without a step count go last, in name order, so the listing is stable.
	std::sort(subjects.begin(), subjects.end(), [](const SnapshotSubject& a, const SnapshotSubject& b) {
		if (a.timesteps.has_value() != b.timesteps.has_value())
			return a.timesteps.has_value();

		if (a.timesteps != b.timesteps)
			return *a.timesteps < *b.timesteps;

		return a.model.versionId < b.model.versionId;
	});

	return subjects;
}

int RocketForgeTraining::SnapshotEvaluationTeamSize(const SnapshotEvaluationSettings& evaluation, const StartLibrary* library) {
	if (!library)
		return evaluation.teamSize.value_or(DEFAULT_TEAM_SIZE);

	if (evaluation.teamSize.has_value() && *evaluation.teamSize != library->teamSize) {
		throw std::runtime_error(
			"teamSize is " + std::to_string(*evaluation.teamSize) + " but the start library holds " + std::to_string(library->teamSize) +
			"v" + std::to_string(library->teamSize) + " states"
		);
	}

	return library->teamSize;
}

AnchorScore RocketForgeTraining::ScoreAgainstAnchor(
	const std::vector<ModelBenchmarkGameMetadata>& games,
	int subjectIdx,
	int anchorIdx,
	std::optional<ModelBenchmarkGoalTiming> timing
) {
	std::map<uint64_t, StartResult> resultsByStart;
	AnchorScore score = CountAnchorGames(games, subjectIdx, anchorIdx, timing, resultsByStart);
	if (score.wins + score.losses == 0)
		return score;

	const double onlyAnchor = 1.0;
	std::map<uint64_t, double> deviationByStart;
	AddStartDeviations(score, resultsByStart, onlyAnchor, deviationByStart);
	score.standardError = ClusterStandardError(deviationByStart);

	return score;
}

PooledScore RocketForgeTraining::PoolAnchorScores(
	const std::vector<ModelBenchmarkGameMetadata>& games,
	int subjectIdx,
	const std::vector<int>& anchorIndices,
	std::optional<ModelBenchmarkGoalTiming> timing
) {
	struct AnchorResults {
		AnchorScore score;
		std::map<uint64_t, StartResult> resultsByStart;
	};

	PooledScore pooled;
	std::vector<AnchorResults> scoredAnchors;

	for (int anchorIdx : anchorIndices) {
		AnchorResults anchor;
		anchor.score = CountAnchorGames(games, subjectIdx, anchorIdx, timing, anchor.resultsByStart);
		if (anchor.score.wins + anchor.score.losses == 0)
			continue;

		pooled.winShare += anchor.score.winShare;
		scoredAnchors.push_back(std::move(anchor));
	}

	if (scoredAnchors.empty())
		return pooled;

	const double anchorWeight = 1.0 / scoredAnchors.size();
	pooled.winShare *= anchorWeight;

	// Every anchor plays the subject from the same starts, so one start's deviations against different anchors add up before squaring.
	// A start that one anchor has no scored game from adds nothing for that anchor.
	std::map<uint64_t, double> deviationByStart;
	for (const AnchorResults& anchor : scoredAnchors)
		AddStartDeviations(anchor.score, anchor.resultsByStart, anchorWeight, deviationByStart);

	pooled.standardError = ClusterStandardError(deviationByStart);
	return pooled;
}

ModelBenchmarkSettings RocketForgeTraining::MakeSnapshotEvaluationBenchmark(
	const SnapshotEvaluationSettings& evaluation,
	const std::vector<SnapshotSubject>& subjects,
	const StartLibrary* library
) {
	const int teamSize = SnapshotEvaluationTeamSize(evaluation, library);

	ModelBenchmarkSettings settings;
	if (evaluation.engineVersion.has_value())
		settings.engineVersion = *evaluation.engineVersion;
	else if (library)
		settings.engineVersion = library->engineVersion;

	// A library that only calibrates matched entropy must still hold states of the size and engine the games play.
	if (library)
		RequireStartLibraryFits(*library, RocketSim::EngineFromVersion(settings.engineVersion), teamSize);

	settings.numArenas = evaluation.numArenas;
	settings.seed = evaluation.seed;
	settings.runUntilMaxGames = true;
	settings.collectOptionalStats = false;
	settings.run1v1 = teamSize == 1;
	settings.run2v2 = teamSize == 2;
	settings.run3v3 = teamSize == 3;

	// The roster skips excluded and results-only entries, which would shift every later model's index.
	for (ModelBenchmarkSelectedModelSettings anchor : evaluation.anchors) {
		anchor.primary = true;
		anchor.included = true;
		anchor.resultsOnly = false;
		settings.selectedModels.push_back(anchor);
	}

	for (const SnapshotSubject& subject : subjects) {
		ModelBenchmarkSelectedModelSettings model = subject.model;
		model.primary = false;
		model.included = true;
		model.resultsOnly = false;
		settings.selectedModels.push_back(model);
	}

	return settings;
}

void RocketForgeTraining::AddSnapshotEvaluationPairs(
	ModelBenchmarkConfig& config,
	int anchorCount,
	int subjectCount,
	int teamSize,
	int gamesPerPair
) {
	if ((int)config.models.size() != anchorCount + subjectCount) {
		throw std::runtime_error(
			"the benchmark resolved " + std::to_string(config.models.size()) + " models for " + std::to_string(anchorCount) +
			" anchors and " + std::to_string(subjectCount) + " subjects"
		);
	}

	// Only subject-anchor pairs play; anchors playing each other would tell nothing about the subjects.
	config.usePairBudgets = true;

	for (int subjectIdx = 0; subjectIdx < subjectCount; subjectIdx++) {
		for (int anchorIdx = 0; anchorIdx < anchorCount; anchorIdx++)
			config.pairBudgets.push_back({anchorIdx, anchorCount + subjectIdx, teamSize, gamesPerPair});
	}
}
