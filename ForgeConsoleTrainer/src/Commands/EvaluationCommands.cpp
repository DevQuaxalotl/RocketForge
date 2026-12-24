#include "Commands.h"

#include "Cli/CliErrors.h"
#include "Cli/CliResolve.h"
#include "Cli/TextTable.h"

#include "ModelBenchmark/ModelBenchmarkRoster.h"
#include "ModelBenchmark/SnapshotEvaluation.h"
#include "ModelBenchmark/StartLibrary.h"
#include "Settings/ForgeSettings.h"

#include <RocketForgeInference/Core/JsonArchive.h>

#include <RocketSim/Engine.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>

using namespace std;
using namespace RocketForge;
using namespace RocketForge::Cli;
using namespace RocketForgeTraining;

namespace fs = std::filesystem;

namespace {

	const char* const START_LIBRARY_USAGE =
		"Usage: ForgeConsoleTrainer start-library --out <path> --states <n> [options]\n"
		"\n"
		"Builds a start library: mid-game states that evaluate-snapshots games start from.\n"
		"It plays sampled games between the models of a Model Benchmark settings file, every model against every other,\n"
		"and keeps one state from each game, taken at a time drawn from the capture window.\n"
		"A game that ends before its capture time adds nothing.\n"
		"Start libraries are Soccar only, so the settings file and its models must be too.\n"
		"Sampled games differ from run to run, so keep the library file: games only compare when they start from the same one.\n"
		"\n"
		"Options:\n"
		"  --out <path>                Library file to write (required)\n"
		"  --states <n>                States to keep (required)\n"
		"  --settings <path>           Model Benchmark settings file whose models play\n"
		"                              (default: forge_model_benchmark_settings.json at the repo root)\n"
		"  --team-size <n>             Cars per team: 1, 2 or 3 (default: 1)\n"
		"  --min-seconds <s>           Start of the capture window, in seconds of game time (default: 1)\n"
		"  --max-seconds <s>           End of the capture window (default: 9)\n"
		"  --arenas <n>                Games run in parallel (default: the settings file's)\n"
		"  --seed <n>                  Seed for the capture times and the action sampling; 0 picks a random one (default: 1)\n";

	const char* const EVALUATE_SNAPSHOTS_USAGE =
		"Usage: ForgeConsoleTrainer evaluate-snapshots --settings <path> [options]\n"
		"\n"
		"Scores policy snapshots by their win share against fixed anchor models.\n"
		"Every subject plays every anchor from the settings file's start library, or from fuzzed kickoffs with starts set to kickoffs,\n"
		"each start twice with the models swapping cars, and by default every action is sampled from the policy.\n"
		"Win share counts scored games only.\n"
		"Standard errors treat all games from one start as one sample, since they aren't independent;\n"
		"they show n/a until scored games come from at least two starts.\n"
		"The pooled column averages the anchors with equal weight.\n"
		"With kickoff starts, the pooled score also splits into games decided by a kickoff goal and games decided in open play.\n"
		"With matchedEntropy set, each model samples at its own temperature,\n"
		"the one that gives it that entropy over the library's states, so models trained to different entropies play equally randomly.\n"
		"The temperatures print before the scores.\n"
		"\n"
		"Options:\n"
		"  --settings <path>           Evaluation settings file (required)\n"
		"  --out <path>                Write a CSV of every subject's score against each anchor and pooled\n"
		"  --arenas <n>                Override the number of parallel games\n"
		"  --games <n>                 Override the games each subject plays against each anchor\n"
		"  --seed <n>                  Override the seed; 0 picks a random one\n";

	constexpr int DEFAULT_TEAM_SIZE = 1;
	constexpr uint64_t DEFAULT_LIBRARY_SEED = 1;
	constexpr double DEFAULT_MIN_CAPTURE_SECONDS = 1.0;
	constexpr double DEFAULT_MAX_CAPTURE_SECONDS = 9.0;

	// Some games end before their capture time, so the library plays this many more games than it keeps states.
	constexpr double LIBRARY_GAMES_PER_STATE = 1.25;

	int GetPositiveInt(const CliArgs& args, const string& option, int fallback, int maxValue = INT_MAX) {
		const optional<uint64_t> value = args.GetUint64(option);
		if (!value.has_value())
			return fallback;

		if (*value == 0 || *value > (uint64_t)maxValue)
			throw CliUsageError(option + " must be a positive whole number up to " + to_string(maxValue));

		return (int)*value;
	}

	// Games are played in pairs that share a start, so budgets round up to an even count.
	// Callers keep games at or below MAX_GAMES_PER_PAIR, so this can't overflow.
	int RoundUpToEven(int games) {
		return games + (games % 2);
	}

	string FormatShare(double value) {
		char text[16] = {};
		snprintf(text, sizeof(text), "%.3f", value);
		return text;
	}

	// A standard error is NaN until scored games come from two starts.
	string FormatError(double value) {
		return std::isnan(value) ? "n/a" : FormatShare(value);
	}

	string CsvError(double value) {
		if (std::isnan(value))
			return "";

		ostringstream text;
		text << value;
		return text.str();
	}

	void SelectTeamSize(ModelBenchmarkSettings& settings, int teamSize) {
		settings.run1v1 = teamSize == 1;
		settings.run2v2 = teamSize == 2;
		settings.run3v3 = teamSize == 3;
	}

	void RequireRoster(const ModelBenchmarkRoster& roster, const string& commandName) {
		for (const string& warning : roster.warnings)
			cerr << commandName << ": warning: " << warning << "\n";

		if (roster.errors.empty())
			return;

		string message;
		for (const string& error : roster.errors)
			message += (message.empty() ? "" : "\n  ") + error;

		throw CliUsageError(message);
	}

	int RunStartLibraryCommand(const CliArgs& args) {
		const optional<string> outOption = args.Get("--out");
		if (!outOption.has_value())
			throw CliUsageError("--out is required");

		const optional<uint64_t> statesOption = args.GetUint64("--states");
		if (!statesOption.has_value() || *statesOption == 0 || *statesOption > (uint64_t)INT_MAX)
			throw CliUsageError("--states is required and must be a positive whole number");

		const int stateCount = (int)*statesOption;
		const int teamSize = GetPositiveInt(args, "--team-size", DEFAULT_TEAM_SIZE);
		if (teamSize > 3)
			throw CliUsageError("--team-size must be 1, 2 or 3");

		const double minSeconds = args.GetDouble("--min-seconds").value_or(DEFAULT_MIN_CAPTURE_SECONDS);
		const double maxSeconds = args.GetDouble("--max-seconds").value_or(DEFAULT_MAX_CAPTURE_SECONDS);

		// A capture fires when a step crosses its time, and the first step starts at 0, so a window ending at 0 never fires.
		if (!std::isfinite(minSeconds) || !std::isfinite(maxSeconds) || minSeconds < 0.0 || maxSeconds < minSeconds || maxSeconds <= 0.0)
			throw CliUsageError("the capture window needs 0 <= --min-seconds <= --max-seconds, and --max-seconds above 0");

		const optional<string> settingsOption = args.Get("--settings");
		const fs::path settingsPath = settingsOption.has_value() ? fs::absolute(*settingsOption) : GetDefaultModelBenchmarkSettingsPath();
		ModelBenchmarkSettings settings = ReadModelBenchmarkSettings(settingsPath);
		if (settings.gameMode != RocketSim::GameMode::SOCCAR)
			throw CliUsageError("start-library builds Soccar libraries only; " + settingsPath.string() + " is set to another game mode");

		SelectTeamSize(settings, teamSize);
		settings.numArenas = GetPositiveInt(args, "--arenas", settings.numArenas);
		settings.seed = args.GetUint64("--seed").value_or(DEFAULT_LIBRARY_SEED);
		settings.stochasticKickoff = false;
		settings.runUntilMaxGames = true;
		settings.collectOptionalStats = false;

		const bool allPrimary = true;
		ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, allPrimary);
		RequireRoster(roster, "start-library");

		const int modelCount = (int)roster.config.models.size();
		if (modelCount < 2)
			throw CliUsageError("start-library plays games between models, so the roster needs at least two");

		const int pairCount = modelCount * (modelCount - 1) / 2;
		const double gamesPerPairNeeded = std::ceil(stateCount * LIBRARY_GAMES_PER_STATE / pairCount);
		if (gamesPerPairNeeded > MAX_GAMES_PER_PAIR)
			throw CliUsageError("--states needs more than " + to_string(MAX_GAMES_PER_PAIR) + " games per pair; ask for fewer states");

		const int gamesPerPair = RoundUpToEven((int)gamesPerPairNeeded);

		map<uint64_t, PolicyMatchSnapshot> capturedByGame;
		roster.config.maxGamesPerMode = gamesPerPair;
		roster.config.sampleActions = true;
		roster.config.startCapture.minSeconds = (float)minSeconds;
		roster.config.startCapture.maxSeconds = (float)maxSeconds;
		roster.config.startCapture.onCapture = [&capturedByGame](uint64_t gameId, const PolicyMatchSnapshot& state) {
			capturedByGame[gameId] = state;
		};

		const fs::path outPath = fs::absolute(*outOption);
		const vector<pair<string, string>> resolvedFields = {
			{"settings", settingsPath.string()},
			{"models", to_string(modelCount)},
			{"games per pair", to_string(gamesPerPair)},
			{"capture window", FormatShare(minSeconds) + "s to " + FormatShare(maxSeconds) + "s"},
			{"seed", to_string(settings.seed)},
			{"out", outPath.string()},
		};
		PrintResolved(cout, resolvedFields);
		PrepareOutputFile(outPath);

		const ModelBenchmarkResult result = RunModelBenchmark(roster.config);

		StartLibrary library;
		library.teamSize = teamSize;
		library.engineVersion = settings.engineVersion;
		library.minCaptureSeconds = (float)minSeconds;
		library.maxCaptureSeconds = (float)maxSeconds;
		library.seed = result.seed;
		for (const ModelBenchmarkModel& model : roster.config.models)
			library.sourceModels.push_back(model.displayName);

		try {
			library.states = TakeCapturedStates(capturedByGame, stateCount, result.scoredGames + result.noResultGames);
			WriteStartLibrary(outPath, library);
		} catch (const std::exception& error) {
			throw CliRuntimeError(error.what());
		}

		cout << "\nSaved " << library.states.size() << " states (hash " << StartLibraryHash(library) << ") to " << outPath.string() << "\n";
		return 0;
	}

	int RunEvaluateSnapshotsCommand(const CliArgs& args) {
		const optional<string> settingsOption = args.Get("--settings");
		if (!settingsOption.has_value())
			throw CliUsageError("--settings is required");

		const fs::path settingsPath = fs::absolute(*settingsOption);
		if (!fs::exists(settingsPath))
			throw CliUsageError("settings file not found: " + settingsPath.string());

		SnapshotEvaluationSettings evaluation;

		try {
			evaluation = LoadSnapshotEvaluationSettings(settingsPath);
		} catch (const std::exception& error) {
			throw CliUsageError(error.what());
		}

		evaluation.numArenas = GetPositiveInt(args, "--arenas", evaluation.numArenas);
		evaluation.gamesPerPair = GetPositiveInt(args, "--games", evaluation.gamesPerPair, MAX_GAMES_PER_PAIR);
		evaluation.seed = args.GetUint64("--seed").value_or(evaluation.seed);

		if (evaluation.anchors.empty())
			throw CliUsageError("the settings file needs at least one anchor");

		// With kickoff starts, a library is optional and only calibrates matched entropy.
		optional<StartLibrary> library;

		if (!evaluation.startLibrary.empty()) {
			try {
				library = ReadStartLibrary(evaluation.startLibrary);
			} catch (const std::exception& error) {
				throw CliUsageError(error.what());
			}
		}

		const StartLibrary* const libraryOrNull = library ? &*library : nullptr;
		const bool kickoffStarts = evaluation.starts == SnapshotStarts::Kickoffs;

		vector<SnapshotSubject> subjects;
		for (const ModelBenchmarkSelectedModelSettings& subject : evaluation.subjects)
			subjects.push_back({subject, nullopt});

		for (const SnapshotFolderSettings& folder : evaluation.snapshotFolders) {
			try {
				for (SnapshotSubject& subject : ExpandSnapshotFolder(folder))
					subjects.push_back(std::move(subject));
			} catch (const std::exception& error) {
				throw CliUsageError(error.what());
			}
		}

		if (subjects.empty())
			throw CliUsageError("the settings file names no subjects and its snapshot folders hold no snapshots");

		ModelBenchmarkSettings settings;
		int teamSize = 0;

		try {
			settings = MakeSnapshotEvaluationBenchmark(evaluation, subjects, libraryOrNull);
			teamSize = SnapshotEvaluationTeamSize(evaluation, libraryOrNull);
		} catch (const std::exception& error) {
			throw CliUsageError(error.what());
		}

		const bool allPrimary = false;
		ModelBenchmarkRoster roster = ResolveModelBenchmarkRoster(settings, allPrimary);
		RequireRoster(roster, "evaluate-snapshots");

		const int anchorCount = (int)evaluation.anchors.size();
		const int gamesPerPair = RoundUpToEven(evaluation.gamesPerPair);

		try {
			AddSnapshotEvaluationPairs(roster.config, anchorCount, (int)subjects.size(), teamSize, gamesPerPair);
		} catch (const std::exception& error) {
			throw CliRuntimeError(error.what());
		}

		roster.config.startLibraryPath = evaluation.startLibrary;
		roster.config.kickoffStarts = kickoffStarts;
		roster.config.sampleActions = evaluation.sampleActions;
		roster.config.matchedEntropy = evaluation.matchedEntropy;

		// Explicit subjects may name a model by version alone, so their timesteps come from the checkpoint the roster found.
		for (int subjectIdx = 0; subjectIdx < (int)subjects.size(); subjectIdx++) {
			SnapshotSubject& subject = subjects[subjectIdx];
			if (!subject.timesteps)
				subject.timesteps = SnapshotTimesteps(roster.config.models[anchorCount + subjectIdx].checkpointPath);
		}

		const vector<pair<string, string>> resolvedFields = {
			{"settings", settingsPath.string()},
			{"anchors", to_string(anchorCount)},
			{"subjects", to_string(subjects.size())},
			{"games per pair", to_string(gamesPerPair)},
			{"team size", to_string(teamSize)},
			{"starts", kickoffStarts ? "kickoffs" : "start library"},
			{"start library", library ? evaluation.startLibrary.string() + " (" + to_string(library->states.size()) + " states)" : "none"},
			{"engine", RocketSim::EngineDisplayName(settings.engineVersion)},
			{"actions", evaluation.sampleActions ? "sampled" : "most likely"},
			{"matched entropy", evaluation.matchedEntropy > 0.0f ? FormatShare(evaluation.matchedEntropy) : "off"},
			{"seed", to_string(evaluation.seed)},
		};
		PrintResolved(cout, resolvedFields);

		const size_t startsPerPair = gamesPerPair / 2;

		if (!kickoffStarts && startsPerPair > library->states.size()) {
			cerr << "evaluate-snapshots: warning: each pair plays " << startsPerPair << " starts but the library holds "
				 << library->states.size() << ", so starts repeat and the standard errors come out too small\n";
		}

		const optional<string> outOption = args.Get("--out");
		const fs::path csvPath = outOption.has_value() ? fs::absolute(*outOption) : fs::path();
		if (!csvPath.empty())
			PrepareOutputFile(csvPath);

		// Progress arrives about once a second, so it prints only as each tenth of the games is scored.
		const int progressSteps = 10;
		int printedStep = -1;
		const ModelBenchmarkResult result = RunModelBenchmark(roster.config, [&printedStep](const ModelBenchmarkProgress& progress) {
			if (progress.maxGames <= 0)
				return;

			const int step = (int)((int64_t)progress.scoredGames * progressSteps / progress.maxGames);
			if (step == printedStep)
				return;

			printedStep = step;
			cout << "[evaluate] scored " << progress.scoredGames << "/" << progress.maxGames << endl;
		});

		vector<int> anchorIndices;
		vector<string> headers = {"Agent", "Subject", "Steps"};

		for (int anchorIdx = 0; anchorIdx < anchorCount; anchorIdx++) {
			anchorIndices.push_back(anchorIdx);
			headers.push_back("vs " + roster.config.models[anchorIdx].displayName);
		}

		headers.push_back("Pooled");
		headers.push_back("SE");

		// Goals in a game's first seconds came off the kickoff; the split shows whether a subject wins kickoffs or play after them.
		// After a mid-game start those seconds aren't a kickoff, so library starts leave the split out.
		const ModelBenchmarkGoalTiming kickoffGoal = ModelBenchmarkGoalTiming::Kickoff;
		const ModelBenchmarkGoalTiming openPlayGoal = ModelBenchmarkGoalTiming::PostKickoff;

		if (kickoffStarts) {
			headers.push_back("Kickoff");
			headers.push_back("Kickoff SE");
			headers.push_back("Open play");
			headers.push_back("Open play SE");
		}

		ofstream csv;

		if (!csvPath.empty()) {
			csv.open(csvPath);
			if (!csv)
				throw CliRuntimeError("can't write " + csvPath.string());

			csv << "agent,subject,timesteps,anchor,wins,losses,noResults,winShare,standardError,"
				   "kickoffWins,kickoffLosses,kickoffWinShare,kickoffStandardError,"
				   "openPlayWins,openPlayLosses,openPlayWinShare,openPlayStandardError\n";
		}

		if (!result.modelTemperatures.empty()) {
			vector<vector<string>> temperatureRows;

			for (int modelIdx = 0; modelIdx < (int)result.modelTemperatures.size(); modelIdx++) {
				temperatureRows.push_back({
					roster.config.models[modelIdx].displayName,
					FormatShare(result.modelNaturalEntropies[modelIdx]),
					FormatShare(result.modelTemperatures[modelIdx]),
				});
			}

			cout << "\n" << FormatTable({"Model", "Entropy at temperature 1", "Temperature"}, temperatureRows);
		}

		vector<vector<string>> rows;

		for (int subjectIdx = 0; subjectIdx < (int)subjects.size(); subjectIdx++) {
			const SnapshotSubject& subject = subjects[subjectIdx];
			const int modelIdx = anchorCount + subjectIdx;
			const string& versionId = subject.model.versionId;
			const string subjectName = versionId.empty() ? roster.config.models[modelIdx].displayName : versionId;
			const string& agentName = subject.model.agentName;
			const string timesteps = subject.timesteps ? to_string(*subject.timesteps) : "";
			vector<string> row = {agentName, subjectName, timesteps};

			for (int anchorIdx : anchorIndices) {
				const AnchorScore score = ScoreAgainstAnchor(result.games, modelIdx, anchorIdx);
				row.push_back(FormatShare(score.winShare));

				if (csv.is_open()) {
					csv << agentName << ',' << subjectName << ',' << timesteps << ',' << roster.config.models[anchorIdx].displayName << ','
						<< score.wins << ',' << score.losses << ',' << score.noResults << ',' << score.winShare << ','
						<< CsvError(score.standardError);

					if (kickoffStarts) {
						for (const ModelBenchmarkGoalTiming timing : {kickoffGoal, openPlayGoal}) {
							const AnchorScore split = ScoreAgainstAnchor(result.games, modelIdx, anchorIdx, timing);
							csv << ',' << split.wins << ',' << split.losses << ',' << split.winShare << ','
								<< CsvError(split.standardError);
						}
					} else {
						csv << ",,,,,,,,";
					}

					csv << '\n';
				}
			}

			const PooledScore pooled = PoolAnchorScores(result.games, modelIdx, anchorIndices);
			row.push_back(FormatShare(pooled.winShare));
			row.push_back(FormatError(pooled.standardError));

			if (csv.is_open())
				csv << agentName << ',' << subjectName << ',' << timesteps << ",pooled,,,," << pooled.winShare << ','
					<< CsvError(pooled.standardError);

			if (kickoffStarts) {
				for (const ModelBenchmarkGoalTiming timing : {kickoffGoal, openPlayGoal}) {
					const PooledScore split = PoolAnchorScores(result.games, modelIdx, anchorIndices, timing);
					row.push_back(FormatShare(split.winShare));
					row.push_back(FormatError(split.standardError));

					if (csv.is_open())
						csv << ",,," << split.winShare << ',' << CsvError(split.standardError);
				}
			} else if (csv.is_open()) {
				csv << ",,,,,,,,";
			}

			if (csv.is_open())
				csv << '\n';

			rows.push_back(row);
		}

		cout << "\n" << FormatTable(headers, rows);
		cout << "seed: " << result.seed << "\n";
		return 0;
	}
}

vector<CliCommand> RocketForge::Cli::EvaluationCommands() {
	CliCommand startLibrary;
	startLibrary.name = "start-library";
	startLibrary.group = "Benchmarking";
	startLibrary.summary = "Builds a start library of mid-game states from sampled games between models";
	startLibrary.usage = START_LIBRARY_USAGE;
	startLibrary.options
		.valueOptions = {"--out", "--states", "--settings", "--team-size", "--min-seconds", "--max-seconds", "--arenas", "--seed"};
	startLibrary.run = RunStartLibraryCommand;

	CliCommand evaluateSnapshots;
	evaluateSnapshots.name = "evaluate-snapshots";
	evaluateSnapshots.group = "Benchmarking";
	evaluateSnapshots.summary = "Scores policy snapshots by their win share against fixed anchor models";
	evaluateSnapshots.usage = EVALUATE_SNAPSHOTS_USAGE;
	evaluateSnapshots.options.valueOptions = {"--settings", "--out", "--arenas", "--games", "--seed"};
	evaluateSnapshots.run = RunEvaluateSnapshotsCommand;

	return {startLibrary, evaluateSnapshots};
}
