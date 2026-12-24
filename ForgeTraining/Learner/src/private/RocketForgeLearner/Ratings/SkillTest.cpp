#include <RocketForgeLearner/Versions/PolicyVersionManager.h>

#include "SkillMatchRun.h"

#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Ratings/DropshotSkillFloors.h>
#include <RocketForgeLearner/Ratings/SkillBenchmarks.h>
#include <RocketForgeLearner/Ratings/SkillEstimation.h>
#include <RocketForgeLearner/Ratings/SkillTestRuntime.h>
#include <RocketForgeLearner/Util/Timer.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <utility>

using namespace RocketForge;

namespace {
	constexpr const char* SKILL_TEST_TIME_METRIC = "Timing/Skill Test Time";

	float Clamp01(float v) {
		return RS_CLAMP(v, 0.0f, 1.0f);
	}

	float GetConfidence(const SkillEstimate& estimate, const SkillTrackerConfig& config) {
		float denom = config.initialSigma - config.minSigma;
		if (denom <= 0)
			return 1.0f;

		return Clamp01(1.0f - ((estimate.sigma - config.minSigma) / denom));
	}

	uint64_t GetSkillRunIntervalTimesteps(const SkillTrackerConfig& config, int completedGames) {
		int minGames = RS_MAX(1, config.minGames);
		int maxGames = RS_MAX(minGames, config.maxGames);
		uint64_t minTimeSteps = RS_MAX((uint64_t)1, config.minTimeSteps);
		uint64_t maxTimeSteps = GetSkillMaxRunIntervalTimesteps(config);

		if (maxGames == minGames)
			return minTimeSteps;

		float t = (completedGames - minGames) / (float)(maxGames - minGames);
		t = Clamp01(t);
		return minTimeSteps + (uint64_t)roundf((maxTimeSteps - minTimeSteps) * t);
	}

	std::string FormatProbabilityPercent(float probability) {
		std::stringstream stream;
		stream << std::fixed << std::setprecision(1) << (probability * 100.0f) << "%";
		return stream.str();
	}

	struct SkillBenchmarkCandidate {
		int index = -1;
		float distanceFromEven = 0.0f;
		float ratingDelta = 0.0f;
		uint64_t timesteps = 0;
	};

	bool AddSkillBenchmarkCandidate(
		std::vector<int>& selected,
		std::set<int>& selectedIndices,
		const SkillBenchmarkCandidate& candidate,
		int targetCount
	) {
		if ((int)selected.size() >= targetCount)
			return false;
		if (selectedIndices.contains(candidate.index))
			return false;

		selected.push_back(candidate.index);
		selectedIndices.insert(candidate.index);
		return true;
	}

	void AddClosestSkillBenchmarkCandidates(
		std::vector<int>& selected,
		std::set<int>& selectedIndices,
		std::vector<SkillBenchmarkCandidate> candidates,
		int count,
		int targetCount
	) {
		std::sort(candidates.begin(), candidates.end(), [](const SkillBenchmarkCandidate& a, const SkillBenchmarkCandidate& b) {
			if (a.distanceFromEven != b.distanceFromEven)
				return a.distanceFromEven < b.distanceFromEven;
			return a.timesteps > b.timesteps;
		});

		for (const SkillBenchmarkCandidate& candidate : candidates) {
			if (count <= 0 || (int)selected.size() >= targetCount)
				break;
			if (AddSkillBenchmarkCandidate(selected, selectedIndices, candidate, targetCount))
				count--;
		}
	}

	void AddRatingCoverageSkillBenchmarkCandidates(
		std::vector<int>& selected,
		std::set<int>& selectedIndices,
		const std::vector<SkillBenchmarkCandidate>& candidates,
		int count,
		int targetCount
	) {
		std::vector<SkillBenchmarkCandidate> remaining = {};
		for (const SkillBenchmarkCandidate& candidate : candidates)
			if (!selectedIndices.contains(candidate.index))
				remaining.push_back(candidate);

		if (remaining.empty() || count <= 0)
			return;

		if ((int)remaining.size() <= count) {
			for (const SkillBenchmarkCandidate& candidate : remaining)
				AddSkillBenchmarkCandidate(selected, selectedIndices, candidate, targetCount);
			return;
		}

		for (int i = 0; i < count && (int)selected.size() < targetCount; i++) {
			const int idx = count == 1 ? 0 : (int)roundf(i * (remaining.size() - 1) / (float)(count - 1));
			AddSkillBenchmarkCandidate(selected, selectedIndices, remaining[idx], targetCount);
		}
	}

	void AddRandomSkillBenchmarkCandidate(
		std::vector<int>& selected,
		std::set<int>& selectedIndices,
		const std::vector<SkillBenchmarkCandidate>& candidates,
		int targetCount
	) {
		std::vector<SkillBenchmarkCandidate> remaining = {};
		for (const SkillBenchmarkCandidate& candidate : candidates)
			if (!selectedIndices.contains(candidate.index))
				remaining.push_back(candidate);

		if (remaining.empty() || (int)selected.size() >= targetCount)
			return;

		AddSkillBenchmarkCandidate(selected, selectedIndices, remaining[Math::RandInt(0, (int)remaining.size())], targetCount);
	}

	std::string FormatTimesteps(uint64_t timesteps) {
		std::stringstream stream;

		if (timesteps >= 1'000'000'000ull) {
			stream << std::fixed << std::setprecision(3);
			stream << (timesteps / 1'000'000'000.0) << "B";
		} else if (timesteps >= 1'000'000ull) {
			stream << std::fixed << std::setprecision(1);
			stream << (timesteps / 1'000'000.0) << "M";
		} else if (timesteps >= 1'000ull) {
			stream << std::fixed << std::setprecision(1);
			stream << (timesteps / 1'000.0) << "K";
		} else {
			stream << timesteps;
		}

		return stream.str();
	}

	std::string FormatSeconds(double seconds) {
		std::stringstream stream;
		stream << std::fixed << std::setprecision(2) << seconds << "s";
		return stream.str();
	}

	struct SkillBenchmarkRecord {
		int games = 0;
		int wins = 0;
		int losses = 0;
		int noScoreGames = 0;
	};

	struct SkillMode {
		std::string name;
		int teamSize;
		int games = 0;
		int wins = 0;
		int losses = 0;
		int noScoreGames = 0;
		std::map<std::string, SkillBenchmarkRecord> benchmarkRecords = {};
	};

	struct SkillMatchResult {
		int benchmarkIdx = -1;
		int modeIdx = -1;
		bool scored = false;
		bool currentWon = false;
	};

	/** What a skill test's rating games have shown so far. */
	struct SkillTestResults {
		std::vector<SkillMode> modes;

		/** Every counted game, in the order it was counted. */
		std::vector<SkillMatchResult> matches;

		int scoredGames = 0;
		int noScoreGames = 0;

		/** Unlike the counts above, keeps games that finished after the test proved inconclusive and games the replay later discards. */
		int gamesPlayed = 0;

		/** The games counted when judging whether too many time out: those of the groups that are played. */
		int judgedScoredGames = 0;
		int judgedNoScoreGames = 0;

		/** Why the test can't rate the policy; empty unless it is inconclusive. */
		std::string inconclusiveReason;

		bool Inconclusive() const { return !inconclusiveReason.empty(); }
	};

	using SkillBenchmarkModeKey = std::pair<int, int>;

	std::vector<SkillMode> GetSupportedSkillModes(const RLGC::EnvSetConfig& envSetConfig) {
		int maxTeamSize = envSetConfig.envCreateCfg.maxTeamSize > 0 ? envSetConfig.envCreateCfg.maxTeamSize : 1;
		maxTeamSize = RS_CLAMP(maxTeamSize, 1, MAX_SKILL_TEAM_SIZE);

		std::vector<SkillMode> modes = {};
		for (int teamSize = 1; teamSize <= maxTeamSize; teamSize++)
			modes.push_back({RS_STR(teamSize << "v" << teamSize), teamSize});
		return modes;
	}

	bool IsSkillTestInconclusive(const SkillTrackerConfig& config, int scoredGames, int noScoreGames) {
		int threshold = RS_MAX(1, config.minGames);
		if (noScoreGames < threshold)
			return false;

		int totalGames = scoredGames + noScoreGames;
		if (totalGames <= 0)
			return false;

		float noScoreRatio = noScoreGames / (float)totalGames;
		return noScoreRatio >= Clamp01(config.inconclusiveNoScoreRatio);
	}

	/** Adds one match run's timing buckets to a skill test's total. */
	void AddSkillMatchTiming(PolicyMatchTiming& total, const PolicyMatchTiming& timing) {
		total.physicsSeconds += timing.physicsSeconds;
		total.obsMaskSeconds += timing.obsMaskSeconds;
		total.gpuTransferSeconds += timing.gpuTransferSeconds;
		total.inferenceSeconds += timing.inferenceSeconds;
		total.actionParseSeconds += timing.actionParseSeconds;
		total.actionStepSeconds += timing.actionStepSeconds;
		total.finishSeconds += timing.finishSeconds;
		total.schedulerSeconds += timing.schedulerSeconds;
		total.slotAssignSeconds += timing.slotAssignSeconds;
		total.batchPrepSeconds += timing.batchPrepSeconds;
	}

	/** Time spent finishing games, scheduling them, assigning slots and preparing batches. */
	double SkillMatchSchedulingSeconds(const PolicyMatchTiming& timing) {
		return timing.finishSeconds + timing.schedulerSeconds + timing.slotAssignSeconds + timing.batchPrepSeconds;
	}

	/** Reports a skill test's summed match timing, one Timing/Skill Test metric per bucket. */
	void ReportSkillMatchTiming(Report& report, const PolicyMatchTiming& timing) {
		report["Timing/Skill Test Physics Time"] = timing.physicsSeconds;
		report["Timing/Skill Test Observation Time"] = timing.obsMaskSeconds;
		report["Timing/Skill Test Upload Time"] = timing.gpuTransferSeconds;
		report["Timing/Skill Test Inference Time"] = timing.inferenceSeconds;
		report["Timing/Skill Test Action Time"] = timing.actionParseSeconds + timing.actionStepSeconds;
		report["Timing/Skill Test Scheduling Time"] = SkillMatchSchedulingSeconds(timing);
	}

	std::vector<PolicyMatchSnapshot> SampleSkillKickoffs(const SkillRuntimeFactory& factory, const std::vector<uint64_t>& seeds) {
		const auto& config = factory.envSetConfig.envCreateCfg;
		auto starts = SamplePolicyMatchStartStates(
			PolicyMatchStartType::Kickoff,
			factory.teamSize,
			factory.runtimeInfo.blueCarConfig,
			seeds,
			config.engine,
			config.mode
		);

		if (config.mode == GameMode::DROPSHOT)
			DropshotSkillFloors::Prepare(starts, seeds);

		return starts;
	}

	/** Every scheduled game of a fixed series, for the team size runtimeFactory was built for. */
	class FixedSeriesGames : public SkillGameSet {
	public:
		/**
		 * Adds the subject and opponents to run.
		 * With a report, records the games' Dropshot floors there; subjectIsLearner also records the learner's win share on them.
		 */
		FixedSeriesGames(
			SkillMatchRun& run,
			const SkillRuntimeFactory& runtimeFactory,
			const SkillTrackerConfig& config,
			const FixedSeriesOpponent& subject,
			const std::vector<FixedSeriesOpponent>& opponents,
			int gamesPerOpponent,
			bool subjectIsLearner,
			Report* report
		) :
				_games(BuildFixedSeriesGames((int)opponents.size(), gamesPerOpponent, config.fixedMatchSeed, runtimeFactory.teamSize)),
				_records(opponents.size()),
				_teamSize(runtimeFactory.teamSize),
				_subjectModel(run.AddPlayer(subject)),
				_subjectIsLearner(subjectIsLearner),
				_report(report) {
			for (const FixedSeriesOpponent& opponent : opponents)
				_opponentModels.push_back(run.AddPlayer(opponent));

			std::vector<uint64_t> kickoffSeeds = {};
			for (const FixedSeriesGame& game : _games)
				if (std::find(kickoffSeeds.begin(), kickoffSeeds.end(), game.kickoffSeed) == kickoffSeeds.end())
					kickoffSeeds.push_back(game.kickoffSeed);

			const std::vector<PolicyMatchSnapshot> starts = SampleSkillKickoffs(runtimeFactory, kickoffSeeds);
			for (size_t seedIdx = 0; seedIdx < kickoffSeeds.size(); seedIdx++)
				_startsBySeed[kickoffSeeds[seedIdx]] = starts[seedIdx];
		}

		/** Each opponent's record, from the subject's side. */
		const std::vector<FixedSeriesRecord>& Records() const { return _records; }

		void AddGames(std::vector<PolicyMatchTask>& tasks, int inFlight, int target) override {
			while (HasMoreGames() && (int)tasks.size() + inFlight < target) {
				const FixedSeriesGame& game = _games[_nextGame];
				const int opponentModel = _opponentModels[game.opponentIdx];

				PolicyMatchTask task = {};
				task.blueModel = game.subjectTeam == Team::BLUE ? _subjectModel : opponentModel;
				task.orangeModel = game.subjectTeam == Team::BLUE ? opponentModel : _subjectModel;
				task.blueArenaKey = 0;
				task.orangeArenaKey = 0;
				task.teamSize = _teamSize;
				task.snapshot = _startsBySeed.at(game.kickoffSeed);
				task.userValues = {game.opponentIdx, (int)game.subjectTeam, 0, 0};
				task.gameId = _nextGame;
				tasks.push_back(std::move(task));
				_nextGame++;
			}
		}

		bool HasMoreGames() const override { return _nextGame < _games.size(); }

		void OnFinished(const PolicyMatchFinish& finish) override {
			const Team subjectTeam = (Team)finish.task.userValues[1];
			if (_report)
				DropshotSkillFloors::Record(*_report, finish, _subjectIsLearner ? std::optional{subjectTeam} : std::nullopt);

			TallyFixedSeriesGame(_records[finish.task.userValues[0]], subjectTeam, finish.goalScored, finish.scoringTeam);
			_finishedGames++;
		}

		bool IsComplete() const override { return _finishedGames == _games.size(); }

	private:
		const std::vector<FixedSeriesGame> _games;
		std::vector<FixedSeriesRecord> _records;
		const int _teamSize;
		const int _subjectModel;
		const bool _subjectIsLearner;
		Report* const _report;

		std::vector<int> _opponentModels;
		std::map<uint64_t, PolicyMatchSnapshot> _startsBySeed;
		size_t _nextGame = 0;
		size_t _finishedGames = 0;
	};

	/** Plays one fixed series by itself; subject defaults to the current policy. */
	std::vector<FixedSeriesRecord> RunFixedSeriesWithFactory(
		PolicyVersionManager& manager,
		PPOLearner* ppo,
		const SkillRuntimeFactory& runtimeFactory,
		const std::vector<FixedSeriesOpponent>& opponents,
		int gamesPerOpponent,
		const FixedSeriesOpponent* subject,
		Report* report = nullptr
	) {
		RG_NO_GRAD;

		const SkillTrackerConfig& config = manager.skill.config;
		const FixedSeriesOpponent currentPolicy = runtimeFactory.MakeOpponent("current", &ppo->Networks());
		const bool subjectIsLearner = !subject;

		SkillMatchRun run(manager.baseEnvSetConfig, config, ppo->device);
		FixedSeriesGames
			games(run, runtimeFactory, config, subject ? *subject : currentPolicy, opponents, gamesPerOpponent, subjectIsLearner, report);

		if (!games.IsComplete()) {
			run.AddGameSet(games);
			AddSkillMatchTiming(manager.skill.testTiming, run.Play());
		}

		return games.Records();
	}

	/** PolicyVersionManager::MakeSkillReferenceOpponent for the team size runtimeFactory was built for. */
	FixedSeriesOpponent MakeSkillReferenceOpponentWithFactory(const SkillRuntimeFactory& runtimeFactory, PolicyVersion& reference) {
		FixedSeriesOpponent opponent = runtimeFactory.MakeOpponent(reference.label, &reference.models);
		if (!reference.inferenceAgent)
			return opponent;

		const Agent* agent = reference.inferenceAgent.get();
		const std::unique_ptr<RLGC::ActionParser> actionParser(agent->MakeActionParser());

		opponent.sharesLearnerComponents = false;
		PolicyMatchRuntime& runtime = opponent.runtime;
		runtime.obsSize = reference.inferenceObsSize;
		runtime.numActions = reference.inferenceNumActions;
		runtime.usesActionMask = actionParser->UsesActionMask();
		runtime.deterministic = reference.inferenceDeterministic || runtimeFactory.deterministic;
		runtime.tickSkip = agent->tickSkip;
		runtime.actionDelay = agent->actionDelay;
		runtime.makeRuntimeComponents = [agent]() {
			return PolicyMatchRuntimeComponents{
				std::unique_ptr<RLGC::ObsBuilder>(agent->MakeConfiguredObsBuilder()),
				std::unique_ptr<RLGC::ActionParser>(agent->MakeActionParser())
			};
		};
		return opponent;
	}

	/** Lowest, median and highest benchmark by the mode's rating, without repeats. */
	std::vector<int> SelectCalibrationBenchmarks(
		const std::vector<SkillBenchmark>& benchmarks,
		const std::string& mode,
		const SkillTrackerConfig& config
	) {
		std::vector<int> byRating(benchmarks.size());
		std::iota(byRating.begin(), byRating.end(), 0);
		std::sort(byRating.begin(), byRating.end(), [&](int a, int b) {
			return GetEstimateOrDefault(benchmarks[a].ratings, mode, config).mu <
				GetEstimateOrDefault(benchmarks[b].ratings, mode, config).mu;
		});

		std::vector<int> selected = {};
		if (byRating.empty())
			return selected;

		for (int position : {(int)byRating.size() - 1, (int)byRating.size() / 2, 0}) {
			if (std::find(selected.begin(), selected.end(), byRating[position]) == selected.end())
				selected.push_back(byRating[position]);
		}

		return selected;
	}

	/**
	 * Rates a skill reference in one mode from its games against the calibration benchmarks and stores the result.
	 * Returns nullopt, after logging why, while calibration is pending.
	 */
	std::optional<float> CalibrateSkillReference(
		PolicyVersionManager& manager,
		PPOLearner* ppo,
		const SkillRuntimeFactory& runtimeFactory,
		PolicyVersion& reference,
		const SkillMode& mode,
		Report& report,
		int& gamesPlayed
	) {
		const SkillTrackerConfig& config = manager.skill.config;
		const std::vector<int> benchmarkIndices = SelectCalibrationBenchmarks(manager.skill.benchmarks, mode.name, config);

		std::vector<FixedSeriesOpponent> opponents = {};

		for (int benchmarkIdx : benchmarkIndices) {
			SkillBenchmark& benchmark = manager.skill.benchmarks[benchmarkIdx];
			opponents.push_back(runtimeFactory.MakeOpponent(benchmark.id, &benchmark.models));
		}

		const size_t scheduledGames =
			BuildFixedSeriesGames((int)opponents.size(), config.referenceCalibrationGames, config.fixedMatchSeed, mode.teamSize).size();
		RG_LOG(
			"Calibrating " << reference.label << " " << mode.name << " against " << opponents.size() << " benchmark(s) (" << scheduledGames
						   << " games)..."
		);

		const FixedSeriesOpponent subject = MakeSkillReferenceOpponentWithFactory(runtimeFactory, reference);
		const std::vector<FixedSeriesRecord> records =
			RunFixedSeriesWithFactory(manager, ppo, runtimeFactory, opponents, config.referenceCalibrationGames, &subject, &report);

		std::vector<CalibrationSample> samples = {};

		for (int opponentIdx = 0; opponentIdx < (int)records.size(); opponentIdx++) {
			const FixedSeriesRecord& record = records[opponentIdx];
			gamesPlayed += record.wins + record.losses + record.noScoreGames;
			RG_LOG(
				"  vs " << opponents[opponentIdx].label << ": Record=" << record.wins << "-" << record.losses
						<< " | No-score=" << record.noScoreGames
			);

			const SkillBenchmark& benchmark = manager.skill.benchmarks[benchmarkIndices[opponentIdx]];
			const float benchmarkRating = GetEstimateOrDefault(benchmark.ratings, mode.name, config).mu;
			if (const std::optional<CalibrationSample> sample = MakeCalibrationSample(benchmarkRating, record, config))
				samples.push_back(*sample);
		}

		if (samples.empty()) {
			RG_LOG(
				reference.label << " " << mode.name << ": calibration pending — no calibration game was scored; retrying next skill test."
			);
			return std::nullopt;
		}

		const std::optional<float> rating = CombineCalibrationSamples(samples, config);

		if (!rating.has_value()) {
			RG_LOG(
				reference.label << " " << mode.name
								<< ": calibration pending — every benchmark is lopsided against it; retrying next skill test."
			);
			return std::nullopt;
		}

		const std::filesystem::path& registryPath = manager.skillReferencesRegistryPath;
		PolicyVersionManager::WriteSkillReferenceRating(registryPath, reference.staticSelectionKey, mode.name, *rating);
		reference.ratings.data[mode.name] = SkillEstimate{*rating, 0.0f};
		RG_LOG(
			"SkillTest " << mode.name << " calibrated reference " << reference.label << " at " << std::fixed << std::setprecision(1)
						 << *rating << " MMR from " << samples.size() << " benchmark(s)"
		);
		return rating;
	}

	/** Whether the reference's source agent can play this team size. */
	bool SupportsTeamSize(const PolicyVersion& reference, int teamSize) {
		return !reference.inferenceAgent || reference.inferenceAgent->maxTeamSize >= teamSize;
	}

	/** The opponents of one mode's reference series, in registry order. */
	std::vector<FixedSeriesOpponent> MakeSkillReferenceOpponents(
		std::vector<PolicyVersion>& references,
		const SkillRuntimeFactory& runtimeFactory
	) {
		std::vector<FixedSeriesOpponent> opponents = {};
		for (PolicyVersion& reference : references)
			if (SupportsTeamSize(reference, runtimeFactory.teamSize))
				opponents.push_back(MakeSkillReferenceOpponentWithFactory(runtimeFactory, reference));

		return opponents;
	}

	/** Each opponent's record against the current policy, by team size. */
	using SeriesRecords = std::map<int, std::vector<FixedSeriesRecord>>;

	/** Reference or anchor series that were played alongside the rating games. */
	struct SeriesPlayedAhead {
		/** The benchmark played as the anchor; empty when the series are the user's skill references. */
		std::string anchorId;

		SeriesRecords records;
	};

	/** Adds the current policy's reference or anchor series for one team size to run. */
	std::unique_ptr<FixedSeriesGames> AddCurrentPolicySeries(
		PolicyVersionManager& manager,
		PPOLearner* ppo,
		Report& report,
		const SkillRuntimeFactory& runtimeFactory,
		const std::vector<FixedSeriesOpponent>& opponents,
		SkillMatchRun& run
	) {
		const SkillTrackerConfig& config = manager.skill.config;
		const bool subjectIsLearner = true;
		auto games = std::make_unique<FixedSeriesGames>(
			run,
			runtimeFactory,
			config,
			runtimeFactory.MakeOpponent("current", &ppo->Networks()),
			opponents,
			config.referenceGamesPerOpponent,
			subjectIsLearner,
			&report
		);
		run.AddGameSet(*games);

		return games;
	}

	/**
	 * Plays the current policy's reference or anchor series for every team size in one run, adding their records to records.
	 * makeOpponents returns a team size's opponents.
	 * Leaves out team sizes that have records already or have no opponents.
	 */
	void PlayMissingSeries(
		PolicyVersionManager& manager,
		PPOLearner* ppo,
		Report& report,
		const std::vector<SkillRuntimeFactory>& runtimeFactories,
		const std::function<std::vector<FixedSeriesOpponent>(const SkillRuntimeFactory&)>& makeOpponents,
		SeriesRecords& records
	) {
		RG_NO_GRAD;

		SkillMatchRun run(manager.baseEnvSetConfig, manager.skill.config, ppo->device);
		std::map<int, std::unique_ptr<FixedSeriesGames>> series;

		for (const SkillRuntimeFactory& runtimeFactory : runtimeFactories) {
			if (records.contains(runtimeFactory.teamSize))
				continue;

			const std::vector<FixedSeriesOpponent> opponents = makeOpponents(runtimeFactory);
			if (opponents.empty())
				continue;

			series.emplace(runtimeFactory.teamSize, AddCurrentPolicySeries(manager, ppo, report, runtimeFactory, opponents, run));
		}

		if (!series.empty())
			AddSkillMatchTiming(manager.skill.testTiming, run.Play());

		for (const auto& [teamSize, games] : series)
			records[teamSize] = games->Records();
	}

	/**
	 * Measures the current policy against each user skill reference per mode, calibrating references with no rating yet.
	 * Plays the series that playedAhead has no records of.
	 * Every reference that fits the mode reports a win share; those with a rating also report MMR.
	 * runtimeFactories holds one factory per mode, in mode order. Returns the games played, including those played ahead.
	 */
	int RunSkillReferenceSeries(
		PolicyVersionManager& manager,
		PPOLearner* ppo,
		Report& report,
		const std::vector<SkillMode>& modes,
		const std::vector<SkillRuntimeFactory>& runtimeFactories,
		const SeriesPlayedAhead& playedAhead
	) {
		const SkillTrackerConfig& config = manager.skill.config;
		int gamesPlayed = 0;

		const auto makeOpponents = [&](const SkillRuntimeFactory& runtimeFactory) {
			return MakeSkillReferenceOpponents(*manager.skillReferences, runtimeFactory);
		};
		SeriesRecords records = playedAhead.records;
		PlayMissingSeries(manager, ppo, report, runtimeFactories, makeOpponents, records);

		for (int modeIdx = 0; modeIdx < (int)modes.size(); modeIdx++) {
			const SkillMode& mode = modes[modeIdx];
			const SkillRuntimeFactory& runtimeFactory = runtimeFactories[modeIdx];

			std::vector<PolicyVersion*> selectedReferences = {};

			for (PolicyVersion& reference : *manager.skillReferences) {
				if (!SupportsTeamSize(reference, mode.teamSize)) {
					RG_LOG(
						"Skipping SkillTest " << mode.name << " reference " << reference.label << ": it supports team sizes up to "
											  << reference.inferenceAgent->maxTeamSize
					);
					continue;
				}

				// A reference whose calibration is still pending has no MMR yet, but its games against the current policy still
				// give a win share.
				if (!reference.ratings.data.contains(mode.name))
					CalibrateSkillReference(manager, ppo, runtimeFactory, reference, mode, report, gamesPlayed);

				selectedReferences.push_back(&reference);
			}

			if (selectedReferences.empty())
				continue;

			std::vector<std::string> displayNames = {};
			for (const PolicyVersion* reference : selectedReferences)
				displayNames.push_back(reference->label);

			const std::vector<std::string> labels = PolicyVersionManager::MakeReferenceMetricLabels(displayNames);
			std::set<std::string> reportedLabels = {};

			for (int referenceIdx = 0; referenceIdx < (int)selectedReferences.size(); referenceIdx++) {
				const PolicyVersion& reference = *selectedReferences[referenceIdx];
				const FixedSeriesRecord& record = records.at(mode.teamSize)[referenceIdx];
				gamesPlayed += record.wins + record.losses + record.noScoreGames;

				const std::string& label = labels[referenceIdx];

				if (!reportedLabels.insert(label).second) {
					RG_LOG(
						"Warning: SkillTest "
						<< mode.name << " reference " << reference.label << " shares the metric label " << label
						<< " with another reference; its metrics overwrite theirs. Give the references distinct display names."
					);
				}

				PolicyVersionManager::ReportFixedOpponentWinShare(report, "Skill References/" + label + " Win Share " + mode.name, record);

				if (!reference.ratings.data.contains(mode.name)) {
					RG_LOG(
						"SkillTest " << mode.name << " vs reference " << reference.label << ": Record=" << record.wins << "-"
									 << record.losses << " | No-score=" << record.noScoreGames << " | MMR=n/a (calibration pending)"
					);
					continue;
				}

				PolicyVersionManager::ReportFixedOpponentMMR(
					report,
					"Skill References/" + label + " MMR " + mode.name,
					"Debug/Skill Reference " + label + " MMR Sigma " + mode.name,
					"reference " + reference.label,
					mode.name,
					reference.ratings.data.at(mode.name).mu,
					record,
					config
				);
			}
		}

		return gamesPlayed;
	}

	/**
	 * Selects and persists the anchor benchmark, then measures the current policy against it per mode.
	 * Plays the series unless playedAhead has them for this anchor.
	 * runtimeFactories holds one factory per mode. Returns the games played, including those played ahead.
	 */
	int RunSkillAnchorSeries(
		PolicyVersionManager& manager,
		PPOLearner* ppo,
		Report& report,
		const std::vector<SkillMode>& modes,
		const std::vector<SkillRuntimeFactory>& runtimeFactories,
		const SeriesPlayedAhead& playedAhead
	) {
		const SkillTrackerConfig& config = manager.skill.config;
		const int anchorIdx = PolicyVersionManager::SelectAnchorBenchmark(
			manager.skill.benchmarks,
			manager.skill.anchorBenchmarkId,
			manager.skill.curRatings,
			config
		);

		const std::string anchorId = anchorIdx >= 0 ? manager.skill.benchmarks[anchorIdx].id : std::string();

		if (anchorId != manager.skill.anchorBenchmarkId) {
			manager.skill.anchorBenchmarkId = anchorId;

			OpenBenchmarkRegistry(ResolveBenchmarkFolder(manager.saveFolder, manager.skillBenchmarkFolder)).SetAnchorBenchmarkId(anchorId);
		}

		int gamesPlayed = 0;
		const bool anchorPlayedAhead = !anchorId.empty() && anchorId == playedAhead.anchorId;

		// The rating games retired the anchor that was played, so its games only count as played.
		if (!anchorPlayedAhead)
			for (const auto& [teamSize, records] : playedAhead.records)
				gamesPlayed += records[0].wins + records[0].losses + records[0].noScoreGames;

		if (anchorIdx < 0)
			return gamesPlayed;

		SkillBenchmark& anchor = manager.skill.benchmarks[anchorIdx];

		const auto makeOpponents = [&](const SkillRuntimeFactory& runtimeFactory) {
			return std::vector<FixedSeriesOpponent>{runtimeFactory.MakeOpponent(anchor.id, &anchor.models)};
		};
		SeriesRecords records = anchorPlayedAhead ? playedAhead.records : SeriesRecords{};
		PlayMissingSeries(manager, ppo, report, runtimeFactories, makeOpponents, records);

		for (const SkillMode& mode : modes) {
			const FixedSeriesRecord record = records.at(mode.teamSize)[0];
			gamesPlayed += record.wins + record.losses + record.noScoreGames;

			const bool reported = PolicyVersionManager::ReportFixedOpponentMMR(
				report,
				"Skill References/Anchor MMR " + mode.name,
				"Debug/Skill Anchor MMR Sigma " + mode.name,
				"anchor " + anchor.id,
				mode.name,
				GetEstimateOrDefault(anchor.ratings, mode.name, config).mu,
				record,
				config
			);
			if (reported)
				report["Debug/Skill Anchor Timesteps " + mode.name] = anchor.timesteps;
		}

		return gamesPlayed;
	}

	/**
	 * Adds each mode's series against the skill references, or against the current anchor, to a run of rating games.
	 * Returns them by team size and notes in playedAhead which anchor they play.
	 * Leaves out a series with a player on its own timing, which would slow the whole run, and an anchor that isn't chosen yet.
	 */
	std::map<int, std::unique_ptr<FixedSeriesGames>> AddSeriesAhead(
		PolicyVersionManager& manager,
		PPOLearner* ppo,
		Report& report,
		const std::vector<SkillRuntimeFactory>& runtimeFactories,
		SkillMatchRun& run,
		SeriesPlayedAhead& playedAhead
	) {
		std::map<int, std::unique_ptr<FixedSeriesGames>> series;
		if (manager.skill.config.referenceGamesPerOpponent <= 0)
			return series;

		const bool usesAnchor = UsesAutoSkillAnchor(manager);
		const int anchorIdx =
			usesAnchor ? PolicyVersionManager::FindBenchmarkById(manager.skill.benchmarks, manager.skill.anchorBenchmarkId) : -1;
		if (usesAnchor && anchorIdx < 0)
			return series;
		if (usesAnchor)
			playedAhead.anchorId = manager.skill.anchorBenchmarkId;

		for (const SkillRuntimeFactory& runtimeFactory : runtimeFactories) {
			std::vector<FixedSeriesOpponent> opponents;

			if (usesAnchor) {
				SkillBenchmark& anchor = manager.skill.benchmarks[anchorIdx];
				opponents.push_back(runtimeFactory.MakeOpponent(anchor.id, &anchor.models));
			} else {
				opponents = MakeSkillReferenceOpponents(*manager.skillReferences, runtimeFactory);
			}

			const bool sharesTiming = std::all_of(opponents.begin(), opponents.end(), [&](const FixedSeriesOpponent& opponent) {
				return SkillMatchRun::SharesLearnerTiming(opponent, manager.baseEnvSetConfig);
			});
			if (opponents.empty() || !sharesTiming)
				continue;

			series.emplace(runtimeFactory.teamSize, AddCurrentPolicySeries(manager, ppo, report, runtimeFactory, opponents, run));
		}

		return series;
	}

	// Seeds the current ratings for a skill test from prevCurRatings,
	// growing sigma by the drift since the last test when there was one.
	// A mode the test can't measure keeps its seeded estimate, since the policy drifted whether or not a test could rate it.
	void SeedSkillTestRatings(PolicyVersionManager& manager, const SkillRating& prevCurRatings, uint64_t elapsedTimesteps) {
		if (manager.skill.lastRunTimestep == 0)
			manager.skill.curRatings.SeedForSkillTest(prevCurRatings, manager.skill.config);
		else
			manager.skill.curRatings.SeedForSkillTestWithDrift(prevCurRatings, elapsedTimesteps, manager.skill.config);
	}

	/** Counts one rating game and, when it was scored, updates its mode's rating. */
	void ApplySkillMatchResult(PolicyVersionManager& manager, SkillTestResults& results, const SkillMatchResult& result) {
		auto& skill = manager.skill;
		SkillMode& mode = results.modes[result.modeIdx];
		const SkillBenchmark& benchmark = skill.benchmarks[result.benchmarkIdx];
		SkillBenchmarkRecord& record = mode.benchmarkRecords[benchmark.id];

		if (!result.scored) {
			record.noScoreGames++;
			mode.noScoreGames++;
			results.noScoreGames++;
			return;
		}

		SkillEstimate& currentEstimate = skill.curRatings.GetEstimate(mode.name, skill.config);
		const SkillEstimate benchmarkEstimate = GetEstimateOrDefault(benchmark.ratings, mode.name, skill.config);
		UpdateSkillEstimateAgainstFixedOpponent(currentEstimate, benchmarkEstimate, result.currentWon, skill.config);

		record.games++;
		mode.games++;
		results.scoredGames++;

		if (result.currentWon) {
			record.wins++;
			mode.wins++;
		} else {
			record.losses++;
			mode.losses++;
		}
	}

	void LogSkillProgress(PolicyVersionManager& manager, const SkillTestResults& results) {
		RG_LOG("----- SkillTest Progress (Scored Games=" << results.scoredGames << ") -----");

		for (const SkillMode& mode : results.modes) {
			const SkillEstimate& estimate = manager.skill.curRatings.GetEstimate(mode.name, manager.skill.config);
			std::stringstream line;
			line << std::left << std::setw(3) << mode.name << ": Games=" << std::setw(5) << mode.games << " | Record: " << mode.wins << "-"
				 << mode.losses << " | Skill rating=" << std::fixed << std::setprecision(1) << estimate.mu << " | Confidence=" << std::fixed
				 << std::setprecision(1) << (GetConfidence(estimate, manager.skill.config) * 100.0f);
			RG_LOG(line.str());
		}
	}

	/** One mode's games against its benchmark pool, updating the current rating after every scored game until it is certain enough. */
	class RatingGames : public SkillGameSet {
	public:
		/** Adds the current policy and the pool's benchmarks to run. */
		RatingGames(
			SkillMatchRun& run,
			PolicyVersionManager& manager,
			PPOLearner* ppo,
			const SkillRuntimeFactory& runtimeFactory,
			const std::vector<int>& benchmarkPool,
			int modeIdx,
			SkillTestResults& results,
			Report& report
		) :
				_manager(manager),
				_config(manager.skill.config),
				_runtimeFactory(runtimeFactory),
				_modeIdx(modeIdx),
				_results(results),
				_report(report),
				_dropshot(manager.baseEnvSetConfig.envCreateCfg.mode == GameMode::DROPSHOT),
				_minGames(RS_MAX(1, _config.minGames)),
				_maxGames(RS_MAX(_minGames, _config.maxGames)),
				_pool(benchmarkPool) {
			_currentModel = run.AddPlayer(runtimeFactory.MakeOpponent("current", &ppo->Networks()));

			for (int benchmarkIdx : _pool) {
				SkillBenchmark& benchmark = manager.skill.benchmarks[benchmarkIdx];
				_benchmarkModels[benchmarkIdx] = run.AddPlayer(runtimeFactory.MakeOpponent(benchmark.id, &benchmark.models));
			}

			// Dropshot repeats its floors in every test, so its results by floor compare from one test to the next.
			// The other modes draw new kickoffs each time.
			std::default_random_engine& randEngine = RocketSim::Math::GetRandEngine();
			const uint64_t testSeed = _dropshot ? _config.fixedMatchSeed : ((uint64_t)randEngine() << 32) | randEngine();
			_groupSeeds.seed(testSeed + (static_cast<uint64_t>(runtimeFactory.teamSize) << 32));

			_poolCursor = Math::RandInt(0, (int)_pool.size());
		}

		void AddGames(std::vector<PolicyMatchTask>& tasks, int inFlight, int target) override {
			while (HasMoreGames() && (int)tasks.size() + inFlight < target) {
				if (_assignedGames == _groupEnd)
					StartGroup();

				const bool swapSides = _assignedGames % 2 != 0;
				const int benchmarkIdx = swapSides ? _pairedBenchmark : SelectBenchmark();
				_pairedBenchmark = benchmarkIdx;
				const Team currentTeam = _assignedByBenchmark[benchmarkIdx]++ % 2 == 0 ? Team::BLUE : Team::ORANGE;
				const int benchmarkModel = _benchmarkModels.at(benchmarkIdx);

				PolicyMatchTask task = {};
				task.gameId = _assignedGames;
				task.blueModel = currentTeam == Team::BLUE ? _currentModel : benchmarkModel;
				task.orangeModel = currentTeam == Team::BLUE ? benchmarkModel : _currentModel;
				task.blueArenaKey = 0;
				task.orangeArenaKey = 0;
				task.teamSize = _runtimeFactory.teamSize;
				task.snapshot = _starts[(_assignedGames - _groupStart) / 2];
				task.userValues = {benchmarkIdx, (int)currentTeam, 0, 0};
				tasks.push_back(std::move(task));
				_assignedGames++;
			}
		}

		bool HasMoreGames() const override { return !IsComplete() && (GroupIsPlayed() || _assignedGames < _groupEnd); }

		void OnFinished(const PolicyMatchFinish& finish) override {
			_results.gamesPlayed++;

			if (_results.Inconclusive())
				return;

			const Team currentTeam = (Team)finish.task.userValues[1];
			DropshotSkillFloors::Record(_report, finish, currentTeam);

			const bool currentWon = finish.goalScored && finish.scoringTeam == currentTeam;
			const SkillMatchResult result = {finish.task.userValues[0], _modeIdx, finish.goalScored, currentWon};
			_results.matches.push_back(result);
			ApplySkillMatchResult(_manager, _results, result);

			(finish.goalScored ? _unjudgedScoredGames : _unjudgedNoScoreGames)++;
			if (GroupIsPlayed())
				JudgeTimeouts();

			if (_config.progressPrintInterval > 0 && _results.matches.size() % _config.progressPrintInterval == 0)
				LogSkillProgress(_manager, _results);
		}

		// Confidence and timeouts are judged on whole groups:
		// stopping at the first confident result would keep the quickest games and drop the rest.
		bool IsComplete() const override {
			if (_results.Inconclusive())
				return true;
			if (!GroupIsPlayed())
				return false;

			const bool isConfident = Mode().games >= _minGames && Confidence() >= _config.targetConfidence;

			return isConfident || _groupEnd >= _maxGames;
		}

	private:
		const SkillMode& Mode() const { return _results.modes[_modeIdx]; }

		int FinishedGames() const { return Mode().games + Mode().noScoreGames; }

		/** Whether every game of the current group has finished; true before the first group. */
		bool GroupIsPlayed() const { return FinishedGames() == _groupEnd; }

		float Confidence() const { return GetConfidence(_manager.skill.curRatings.GetEstimate(Mode().name, _config), _config); }

		/** Adds this mode's finished games to the test's timeout check, and marks the test inconclusive when too many timed out. */
		void JudgeTimeouts() {
			_results.judgedScoredGames += std::exchange(_unjudgedScoredGames, 0);
			_results.judgedNoScoreGames += std::exchange(_unjudgedNoScoreGames, 0);

			if (!IsSkillTestInconclusive(_config, _results.judgedScoredGames, _results.judgedNoScoreGames))
				return;

			std::stringstream reason;
			reason << "too many games reached the " << (int)_config.maxNoScoreGameSeconds << "s no-score limit ("
				   << _results.judgedNoScoreGames << " no-score, " << _results.judgedScoredGames << " scored)";
			_results.inconclusiveReason = reason.str();
		}

		/** Opens the next group of games, whose starts come in side-swapped pairs. */
		void StartGroup() {
			// A rating rarely settles within the minimum, so a group holds twice that.
			// Playing both halves at once takes no longer than the slowest game of either.
			const int minimumsPerGroup = 2;
			const int largestMinimum = 64;
			const int block = _dropshot ? DropshotSkillFloors::GAMES_PER_GROUP : 2;
			const int blocks = (std::min(_minGames, largestMinimum) * minimumsPerGroup + block - 1) / block;
			_groupStart = _groupEnd;
			_groupEnd += std::min(blocks * block, _maxGames - _groupStart);

			// Continue the seed sequence across groups so deterministic policies don't replay the same pairs for more confidence.
			std::vector<uint64_t> seeds((_groupEnd - _groupStart + 1) / 2);
			for (uint64_t& seed : seeds)
				seed = _groupSeeds();

			_starts = SampleSkillKickoffs(_runtimeFactory, seeds);
		}

		/** The pool's benchmark with the fewest games so far, taking turns among equals. */
		int SelectBenchmark() {
			int bestOffset = 0;
			int bestCount = INT_MAX;

			for (int offset = 0; offset < (int)_pool.size(); offset++) {
				const int count = _assignedByBenchmark[_pool[(_poolCursor + offset) % _pool.size()]];

				if (count < bestCount) {
					bestOffset = offset;
					bestCount = count;
				}
			}

			const int benchmarkIdx = _pool[(_poolCursor + bestOffset) % _pool.size()];
			_poolCursor = (_poolCursor + bestOffset + 1) % (int)_pool.size();

			return benchmarkIdx;
		}

		PolicyVersionManager& _manager;
		const SkillTrackerConfig& _config;
		const SkillRuntimeFactory& _runtimeFactory;
		const int _modeIdx;
		SkillTestResults& _results;
		Report& _report;
		const bool _dropshot;
		const int _minGames;
		const int _maxGames;

		const std::vector<int> _pool;
		int _poolCursor = 0;
		int _currentModel = 0;
		std::map<int, int> _benchmarkModels;
		std::map<int, int> _assignedByBenchmark;

		std::vector<PolicyMatchSnapshot> _starts;
		int _assignedGames = 0;
		int _pairedBenchmark = 0;

		/** The current group's games, as a range of assigned games. */
		int _groupStart = 0;
		int _groupEnd = 0;

		/** Games finished since JudgeTimeouts last counted them. */
		int _unjudgedScoredGames = 0;
		int _unjudgedNoScoreGames = 0;
		std::mt19937_64 _groupSeeds;
	};

	// Drops the main phase's results against each benchmark whose post-test expected result is outside the expected-win window,
	// replaying the rest until no benchmark is, and prunes those benchmarks except a protected anchor.
	// results' modes and counts then hold the replayed results.
	// Returns true when that discarded every scored game; the current ratings are then the ones the test started from.
	bool DiscardOutOfWindowBenchmarkResults(
		PolicyVersionManager& manager,
		SkillTestResults& results,
		const SkillRating& prevCurRatings,
		uint64_t elapsedTimesteps
	) {
		auto& skill = manager.skill;
		bool discardedAllScoredGames = false;
		std::set<int> excludedBenchmarkIndices = {};

		auto replaySkillResults = [&]() {
			results.modes = GetSupportedSkillModes(manager.baseEnvSetConfig);
			results.scoredGames = 0;
			results.noScoreGames = 0;
			skill.curRatings = prevCurRatings;
			SeedSkillTestRatings(manager, prevCurRatings, elapsedTimesteps);

			for (const SkillMatchResult& result : results.matches)
				if (!excludedBenchmarkIndices.contains(result.benchmarkIdx))
					ApplySkillMatchResult(manager, results, result);
		};

		auto findNewlyInvalidBenchmarks = [&]() {
			bool foundNewInvalidBenchmark = false;
			std::set<SkillBenchmarkModeKey> checkedPairs = {};

			for (const SkillMatchResult& result : results.matches) {
				if (!result.scored)
					continue;
				if (excludedBenchmarkIndices.contains(result.benchmarkIdx))
					continue;

				SkillBenchmarkModeKey key = {result.benchmarkIdx, result.modeIdx};
				if (checkedPairs.contains(key))
					continue;
				checkedPairs.insert(key);

				const std::string& modeName = results.modes[result.modeIdx].name;
				SkillEstimate current = GetEstimateOrDefault(skill.curRatings, modeName, skill.config);
				SkillEstimate opponent = GetEstimateOrDefault(skill.benchmarks[result.benchmarkIdx].ratings, modeName, skill.config);
				float currentWinProb = GetExpectedWinProbability(current, opponent, skill.config);

				if (IsBenchmarkOutsideExpectedWinWindow(currentWinProb, skill.config)) {
					excludedBenchmarkIndices.insert(result.benchmarkIdx);
					foundNewInvalidBenchmark = true;
				}
			}

			return foundNewInvalidBenchmark;
		};

		while (findNewlyInvalidBenchmarks())
			replaySkillResults();

		if (!excludedBenchmarkIndices.empty()) {
			int discardedScoredGames = 0;
			int discardedNoScoreGames = 0;

			for (const SkillMatchResult& result : results.matches) {
				if (!excludedBenchmarkIndices.contains(result.benchmarkIdx))
					continue;
				if (result.scored)
					discardedScoredGames++;
				else
					discardedNoScoreGames++;
			}

			RG_LOG(
				"Discarding SkillTest data from "
				<< excludedBenchmarkIndices.size() << " benchmark(s): post-test expected result was outside the "
				<< FormatBenchmarkExpectedWinWindowThreshold(skill.config) << "% expected win/loss window (" << discardedScoredGames
				<< " scored, " << discardedNoScoreGames << " no-score game(s) removed)."
			);

			SkillBenchmarkRegistry benchmarkRegistry =
				OpenBenchmarkRegistry(ResolveBenchmarkFolder(manager.saveFolder, manager.skillBenchmarkFolder));
			const std::string protectedAnchorId = GetProtectedSkillAnchorId(manager);

			for (int i = (int)skill.benchmarks.size() - 1; i >= 0; i--) {
				if (!excludedBenchmarkIndices.contains(i))
					continue;

				if (IsProtectedSkillAnchor(skill.benchmarks[i], protectedAnchorId, skill.curRatings, skill.config)) {
					RG_LOG(
						"Keeping SkillTest anchor benchmark " << skill.benchmarks[i].id << " although its post-test data was discarded."
					);
					continue;
				}

				RG_LOG(
					"Pruning SkillTest benchmark " << skill.benchmarks[i].id << ": post-test data was outside the "
												   << FormatBenchmarkExpectedWinWindowThreshold(skill.config)
												   << "% expected win/loss window."
				);

				RemoveSkillBenchmark(skill.benchmarks, i, benchmarkRegistry);
			}

			if (discardedScoredGames > 0 && results.scoredGames == 0) {
				discardedAllScoredGames = true;
				RG_LOG(
					"Skill test discarded all scored benchmark data; ratings only became less certain and no new benchmark will be saved."
				);
			}
		}

		return discardedAllScoredGames;
	}
}

std::vector<int> RocketForge::PolicyVersionManager::BuildSkillBenchmarkPool(
	const SkillRating& currentRatings,
	const std::string& mode,
	const std::vector<SkillBenchmark>& benchmarks,
	const SkillTrackerConfig& config,
	int targetCount
) {
	std::vector<SkillBenchmarkCandidate> candidates = {};
	std::vector<SkillBenchmarkCandidate> lowerRated = {};
	std::vector<SkillBenchmarkCandidate> higherRated = {};
	SkillEstimate current = GetEstimateOrDefault(currentRatings, mode, config);

	for (int i = 0; i < (int)benchmarks.size(); i++) {
		SkillEstimate estimate = GetEstimateOrDefault(benchmarks[i].ratings, mode, config);
		float currentWinProbability = GetExpectedWinProbability(current, estimate, config);
		if (IsBenchmarkOutsideExpectedWinWindow(currentWinProbability, config))
			continue;

		SkillBenchmarkCandidate candidate = {};
		candidate.index = i;
		candidate.distanceFromEven = fabsf(currentWinProbability - 0.5f);
		candidate.ratingDelta = estimate.mu - current.mu;
		candidate.timesteps = benchmarks[i].timesteps;
		candidates.push_back(candidate);
		if (candidate.ratingDelta < 0.0f)
			lowerRated.push_back(candidate);
		else if (candidate.ratingDelta > 0.0f)
			higherRated.push_back(candidate);
	}

	if (candidates.empty())
		return {};

	targetCount = RS_CLAMP(targetCount, 1, (int)candidates.size());

	if ((int)candidates.size() <= targetCount) {
		std::vector<int> indices = {};
		for (const SkillBenchmarkCandidate& candidate : candidates)
			indices.push_back(candidate.index);
		return indices;
	}

	std::sort(lowerRated.begin(), lowerRated.end(), [](const SkillBenchmarkCandidate& a, const SkillBenchmarkCandidate& b) {
		if (a.ratingDelta != b.ratingDelta)
			return a.ratingDelta > b.ratingDelta;
		return a.timesteps > b.timesteps;
	});
	std::sort(higherRated.begin(), higherRated.end(), [](const SkillBenchmarkCandidate& a, const SkillBenchmarkCandidate& b) {
		if (a.ratingDelta != b.ratingDelta)
			return a.ratingDelta < b.ratingDelta;
		return a.timesteps > b.timesteps;
	});

	std::vector<int> selected = {};
	std::set<int> selectedIndices = {};

	AddClosestSkillBenchmarkCandidates(selected, selectedIndices, candidates, RS_MIN(3, targetCount), targetCount);
	AddRatingCoverageSkillBenchmarkCandidates(selected, selectedIndices, lowerRated, RS_MIN(2, targetCount), targetCount);
	AddRatingCoverageSkillBenchmarkCandidates(selected, selectedIndices, higherRated, RS_MIN(2, targetCount), targetCount);
	AddRandomSkillBenchmarkCandidate(selected, selectedIndices, candidates, targetCount);
	AddClosestSkillBenchmarkCandidates(selected, selectedIndices, candidates, targetCount - (int)selected.size(), targetCount);

	return selected;
}

bool RocketForge::PolicyVersionManager::EnsureInitialSkillBenchmark(const RocketForge::NetworkSet& modelsToClone, uint64_t curTimesteps) {
	if (!skill.config.enabled)
		return false;

	RG_NO_GRAD;

	skill.curRatings.EnsureDefaultModes(skill.config);
	PruneBenchmarks();
	if (!skill.benchmarks.empty())
		return false;

	RG_LOG("Skill tracker has no benchmarks; saving the current model as the initial benchmark anchor...");
	AddBenchmark(modelsToClone, curTimesteps);
	SaveBenchmarks();

	skill.nextRunTimestep = curTimesteps + GetSkillRunIntervalTimesteps(skill.config, 0);
	RG_LOG(
		"Next skill test scheduled at " << FormatTimesteps(skill.nextRunTimestep) << " (in "
										<< FormatTimesteps(skill.nextRunTimestep - curTimesteps) << " timesteps)"
	);
	return true;
}

uint64_t RocketForge::PolicyVersionManager::GetTimestepsSinceLastSkillTest(uint64_t totalTimesteps, uint64_t lastRunTimestep) {
	if (lastRunTimestep == 0 || totalTimesteps <= lastRunTimestep)
		return 0;

	return totalTimesteps - lastRunTimestep;
}

bool RocketForge::PolicyVersionManager::ReportFixedOpponentWinShare(
	Report& report,
	const std::string& winShareKey,
	const FixedSeriesRecord& record
) {
	const int scoredGames = record.wins + record.losses;
	if (scoredGames <= 0)
		return false;

	report[winShareKey] = record.wins / (double)scoredGames;
	return true;
}

bool RocketForge::PolicyVersionManager::ReportFixedOpponentMMR(
	Report& report,
	const std::string& ratingKey,
	const std::string& sigmaKey,
	const std::string& opponentName,
	const std::string& modeName,
	float baseRating,
	const FixedSeriesRecord& record,
	const SkillTrackerConfig& config
) {
	std::stringstream line;
	line << "SkillTest " << modeName << " vs " << opponentName << ": Record=" << record.wins << "-" << record.losses
		 << " | No-score=" << record.noScoreGames;

	const std::optional<SkillEstimate> mmr = EstimateFixedOpponentMMR(baseRating, record, config);

	if (!mmr.has_value()) {
		RG_LOG(line.str() << " | MMR=n/a (no scored games)");
		return false;
	}

	report[ratingKey] = mmr->mu;
	report[sigmaKey] = mmr->sigma;
	RG_LOG(line.str() << " | MMR=" << std::fixed << std::setprecision(1) << mmr->mu << " +/- " << mmr->sigma);

	const SkillEstimate gap = {mmr->mu - baseRating, mmr->sigma};
	const float winProbability = GetGapWinProbability(gap, config);

	if (IsWinProbabilityLopsided(winProbability, config.anchorRetireExpectedWinProb)) {
		RG_LOG(
			"Warning: SkillTest " << modeName << " " << opponentName
								  << " has lost resolution: the current policy's expected win probability is "
								  << FormatProbabilityPercent(winProbability) << "; a closer opponent would measure MMR more precisely."
		);
	}

	return true;
}

void RocketForge::PolicyVersionManager::RunSkillMatches(PPOLearner* ppo, Report& report, uint64_t totalTimesteps) {
	RG_NO_GRAD;

	report["Debug/Skill MMR Scale Version"] = MMR_SCALE_VERSION;
	skill.curRatings.EnsureDefaultModes(skill.config);

	// Prunes first; with no benchmark left there is nothing to test against, so the policy becomes the first one and the test waits.
	if (EnsureInitialSkillBenchmark(ppo->Networks(), totalTimesteps)) {
		for (const SkillMode& mode : GetSupportedSkillModes(baseEnvSetConfig)) {
			SkillEstimate& estimate = skill.curRatings.GetEstimate(mode.name, skill.config);
			report["Skill/Rating " + mode.name] = estimate.mu;
			report["Skill/Rating Sigma " + mode.name] = estimate.sigma;
			report["Skill/Games " + mode.name] = 0;
			report["Skill/Draws " + mode.name] = 0;
		}

		report["Debug/Skill Benchmarks"] = skill.benchmarks.size();
		report["Skill/Next Run Timestep"] = skill.nextRunTimestep;
		return;
	}

	// Every phase of the test adds each game it played here, scored or not, before the interval is computed.
	int totalSkillTestGames = 0;

	SkillTestResults results = {};
	results.modes = GetSupportedSkillModes(baseEnvSetConfig);
	std::vector<SkillRuntimeFactory> runtimeFactories = {};
	for (const SkillMode& mode : results.modes)
		runtimeFactories.push_back(MakeSkillRuntimeFactory(baseEnvSetConfig, skill.config, *ppo, mode.teamSize));

	SkillRating prevCurRatings = skill.curRatings;

	// A first test (or legacy stats without a last-run timestep) has no carried uncertainty to grow from.
	const uint64_t elapsedTimesteps = GetTimestepsSinceLastSkillTest(totalTimesteps, skill.lastRunTimestep);
	SeedSkillTestRatings(*this, prevCurRatings, elapsedTimesteps);

	Timer skillTestTimer = {};
	skill.testTiming = {};

	// Benchmarks one mode's games spread over.
	const int maxSkillBenchmarkPool = 8;
	const int skillBenchmarkPoolTarget = RS_MIN(maxSkillBenchmarkPool, (int)skill.benchmarks.size());

	std::stringstream modeList;

	for (const SkillMode& mode : results.modes)
		modeList << (mode.teamSize > 1 ? ", " : "") << mode.name;

	RG_LOG(
		"Running skill test at " << FormatTimesteps(totalTimesteps) << " (Modes=" << modeList.str() << ")\n"
								 << "Max Arenas=" << GetSkillMaxArenas(skill.config, baseEnvSetConfig) << ", Min Games="
								 << skill.config.minGames << ", Max Games=" << skill.config.maxGames << ", Target Confidence=" << std::fixed
								 << std::setprecision(1) << (skill.config.targetConfidence * 100.0f) << "%"
	);

	auto fnPrintAnchorRecords = [&]() {
		for (const SkillMode& mode : results.modes) {
			if (mode.benchmarkRecords.empty())
				continue;

			RG_LOG("----- SkillTest Anchor Records: " << mode.name << " -----");

			for (const auto& pair : mode.benchmarkRecords) {
				const int benchmarkIdx = FindBenchmarkById(skill.benchmarks, pair.first);
				if (benchmarkIdx < 0)
					continue;

				const SkillBenchmark* benchmark = &skill.benchmarks[benchmarkIdx];

				const SkillBenchmarkRecord& record = pair.second;
				if (record.games == 0 && record.noScoreGames == 0)
					continue;

				std::string observedWin = record.games > 0 ? FormatProbabilityPercent(record.wins / (float)record.games) : "n/a";
				const SkillEstimate currentEstimate = GetEstimateOrDefault(skill.curRatings, mode.name, skill.config);
				const SkillEstimate benchmarkEstimate = GetEstimateOrDefault(benchmark->ratings, mode.name, skill.config);
				RG_LOG(
					"  " << benchmark->id << ": Rating=" << std::fixed << std::setprecision(1) << benchmarkEstimate.mu << " | Record="
						 << record.wins << "-" << record.losses << " | Observed win=" << observedWin << " | Final rating-implied win="
						 << FormatProbabilityPercent(GetExpectedWinProbability(currentEstimate, benchmarkEstimate, skill.config))
				);
			}
		}
	};

	SeriesPlayedAhead playedAhead = {};

	// Main phase: play each mode against its benchmark pool, updating the current rating after every scored game.
	// Every mode and its reference series play in one run, since a few of each one's games last far longer than the rest.
	SkillMatchRun run(baseEnvSetConfig, skill.config, ppo->device);
	std::vector<std::unique_ptr<RatingGames>> ratingGames;

	for (size_t modeIdx = 0; modeIdx < results.modes.size(); modeIdx++) {
		const std::string& modeName = results.modes[modeIdx].name;
		const std::vector<int> benchmarkPool =
			BuildSkillBenchmarkPool(prevCurRatings, modeName, skill.benchmarks, skill.config, skillBenchmarkPoolTarget);

		if (benchmarkPool.empty()) {
			RG_LOG(
				"Skipping SkillTest mode " << modeName << ": all " << skill.benchmarks.size() << " benchmark(s) are outside the "
										   << FormatBenchmarkExpectedWinWindowThreshold(skill.config) << "% expected win/loss window."
			);
			continue;
		}

		RG_LOG("SkillTest " << modeName << " selected " << benchmarkPool.size() << " fixed benchmark anchor(s):");

		for (int benchmarkIdx : benchmarkPool) {
			const SkillEstimate currentEstimate = GetEstimateOrDefault(prevCurRatings, modeName, skill.config);
			const SkillEstimate benchmarkEstimate = GetEstimateOrDefault(skill.benchmarks[benchmarkIdx].ratings, modeName, skill.config);
			RG_LOG(
				"  - " << skill.benchmarks[benchmarkIdx].id << " | Rating=" << std::fixed << std::setprecision(1) << benchmarkEstimate.mu
					   << " | Sigma=" << std::fixed << std::setprecision(1) << benchmarkEstimate.sigma << " | Prior rating-implied win="
					   << FormatProbabilityPercent(GetExpectedWinProbability(currentEstimate, benchmarkEstimate, skill.config))
			);
		}

		ratingGames.push_back(
			std::make_unique<RatingGames>(run, *this, ppo, runtimeFactories[modeIdx], benchmarkPool, (int)modeIdx, results, report)
		);
		run.AddGameSet(*ratingGames.back());
	}

	const std::map<int, std::unique_ptr<FixedSeriesGames>> seriesAhead =
		AddSeriesAhead(*this, ppo, report, runtimeFactories, run, playedAhead);

	if (!ratingGames.empty() || !seriesAhead.empty())
		AddSkillMatchTiming(skill.testTiming, run.Play());

	for (const auto& [teamSize, games] : seriesAhead)
		playedAhead.records[teamSize] = games->Records();

	if (results.Inconclusive()) {
		SeedSkillTestRatings(*this, prevCurRatings, elapsedTimesteps);
		RG_LOG(
			"Skill test inconclusive: " << results.inconclusiveReason
										<< ". Ratings only became less certain, and benchmarks were left unchanged."
		);
	}

	// Replay: drop the results against benchmarks the final ratings put outside the expected-win window.
	const bool discardedAllScoredGames =
		!results.Inconclusive() && DiscardOutOfWindowBenchmarkResults(*this, results, prevCurRatings, elapsedTimesteps);

	// Reference phase: measure MMR against the anchor benchmark or the user's skill references.
	if (skill.config.referenceGamesPerOpponent > 0) {
		Timer referenceTimer = {};
		totalSkillTestGames += UsesAutoSkillAnchor(*this)
			? RunSkillAnchorSeries(*this, ppo, report, results.modes, runtimeFactories, playedAhead)
			: RunSkillReferenceSeries(*this, ppo, report, results.modes, runtimeFactories, playedAhead);
		report["Timing/Skill Test References Time"] = referenceTimer.Elapsed();
	}

	LogSkillProgress(*this, results);
	fnPrintAnchorRecords();

	for (const SkillMode& mode : results.modes) {
		SkillEstimate& estimate = skill.curRatings.GetEstimate(mode.name, skill.config);
		report["Skill/Rating " + mode.name] = estimate.mu;
		report["Skill/Rating Sigma " + mode.name] = estimate.sigma;
	}

	for (const SkillMode& mode : results.modes)
		report["Skill/Games " + mode.name] = mode.games;
	for (const SkillMode& mode : results.modes)
		report["Skill/Draws " + mode.name] = mode.noScoreGames;

	// Save the current policy as a new benchmark unless the test measured nothing.
	if (!results.Inconclusive() && !discardedAllScoredGames) {
		AddBenchmark(ppo->Networks(), totalTimesteps);
		PruneBenchmarks();
		SaveBenchmarks();
	}

	if (results.Inconclusive() || discardedAllScoredGames)
		report["Skill/Inconclusive"] = 1;

	const double skillTestTimeSeconds = skillTestTimer.Elapsed();
	report[SKILL_TEST_TIME_METRIC] = skillTestTimeSeconds;
	ReportSkillMatchTiming(report, skill.testTiming);
	const PolicyMatchTiming& timing = skill.testTiming;

	// The GUI's Skill panel ends its Running state when it sees a line starting "Skill test completed in <seconds>s".
	RG_LOG(
		"----------------------------\n"
		<< "Skill test completed in " << FormatSeconds(skillTestTimeSeconds) << " (physics " << FormatSeconds(timing.physicsSeconds)
		<< ", observations " << FormatSeconds(timing.obsMaskSeconds) << ", uploads " << FormatSeconds(timing.gpuTransferSeconds)
		<< ", inference " << FormatSeconds(timing.inferenceSeconds) << ", actions "
		<< FormatSeconds(timing.actionParseSeconds + timing.actionStepSeconds) << ", scheduling "
		<< FormatSeconds(SkillMatchSchedulingSeconds(timing)) << ")"
	);

	skill.lastRunTimestep = totalTimesteps;

	totalSkillTestGames += results.gamesPlayed;
	if (baseEnvSetConfig.envCreateCfg.mode == GameMode::DROPSHOT && totalSkillTestGames > 0)
		report["Timing/Skill Test Seconds Per Game"] = skillTestTimeSeconds / totalSkillTestGames;

	skill.nextRunTimestep = totalTimesteps + GetSkillRunIntervalTimesteps(skill.config, totalSkillTestGames);
	report["Skill/Next Run Timestep"] = skill.nextRunTimestep;
	RG_LOG(
		"Next skill test scheduled at " << FormatTimesteps(skill.nextRunTimestep) << " (in "
										<< FormatTimesteps(skill.nextRunTimestep - totalTimesteps) << " timesteps)"
	);
}

int RocketForge::PolicyVersionManager::SelectAnchorBenchmark(
	const std::vector<SkillBenchmark>& benchmarks,
	const std::string& currentAnchorId,
	const SkillRating& currentRatings,
	const SkillTrackerConfig& config
) {
	auto isLopsided = [&](const SkillBenchmark& benchmark) {
		const float currentWinProbability = GetMostOneSidedCurrentWinProbabilityAgainstBenchmark(currentRatings, benchmark, config);
		return IsWinProbabilityLopsided(currentWinProbability, config.anchorRetireExpectedWinProb);
	};

	const int currentAnchorIdx = currentAnchorId.empty() ? -1 : FindBenchmarkById(benchmarks, currentAnchorId);
	if (currentAnchorIdx >= 0 && !isLopsided(benchmarks[currentAnchorIdx]))
		return currentAnchorIdx;

	int selectedIdx = -1;

	for (int i = 0; i < (int)benchmarks.size(); i++) {
		if (isLopsided(benchmarks[i]))
			continue;

		if (selectedIdx < 0 || GetBenchmarkSkillPoint(benchmarks[i], config) > GetBenchmarkSkillPoint(benchmarks[selectedIdx], config))
			selectedIdx = i;
	}

	const std::string selectedId = selectedIdx >= 0 ? benchmarks[selectedIdx].id : "none (every benchmark is lopsided)";

	if (currentAnchorId.empty()) {
		RG_LOG("SkillTest anchor: selecting " << selectedId);
	} else if (currentAnchorIdx < 0) {
		RG_LOG("SkillTest anchor " << currentAnchorId << " is not loaded on this lineage; selecting " << selectedId);
	} else {
		RG_LOG(
			"SkillTest anchor " << currentAnchorId << " retired: the current policy's expected result is outside the " << std::fixed
								<< std::setprecision(1) << (config.anchorRetireExpectedWinProb * 100.0f) << "% win/loss window; selecting "
								<< selectedId
		);
	}

	return selectedIdx;
}

std::vector<std::string> RocketForge::PolicyVersionManager::MakeReferenceMetricLabels(const std::vector<std::string>& displayNames) {
	// The full form joins every part of the name with '-', so a label never holds the '/' that separates W&B sections.
	auto fullLabel = [](const std::string& displayName) {
		std::string label = {};
		bool pendingSeparator = false;

		for (char c : displayName) {
			if (c == '/' || std::isspace((unsigned char)c)) {
				pendingSeparator = true;
				continue;
			}

			if (pendingSeparator && !label.empty())
				label += '-';
			pendingSeparator = false;
			label += c;
		}

		return label;
	};

	// The short form is the name's first part, such as "Nexto" from "Nexto / RLBotPack / Imported Models".
	auto shortLabel = [&](const std::string& displayName) { return fullLabel(displayName.substr(0, displayName.find('/'))); };

	std::map<std::string, int> shortCounts = {};
	for (const std::string& displayName : displayNames)
		shortCounts[shortLabel(displayName)]++;

	std::vector<std::string> labels = {};

	for (const std::string& displayName : displayNames) {
		const std::string label = shortLabel(displayName);
		labels.push_back(shortCounts[label] > 1 || label.empty() ? fullLabel(displayName) : label);
	}

	return labels;
}

RocketForge::FixedSeriesOpponent RocketForge::PolicyVersionManager::MakeSkillReferenceOpponent(
	PPOLearner* ppo,
	PolicyVersion& reference,
	int teamSize
) const {
	return MakeSkillReferenceOpponentWithFactory(MakeSkillRuntimeFactory(baseEnvSetConfig, skill.config, *ppo, teamSize), reference);
}

std::vector<RocketForge::FixedSeriesRecord> RocketForge::PolicyVersionManager::RunFixedSkillSeries(
	PPOLearner* ppo,
	const std::vector<FixedSeriesOpponent>& opponents,
	int teamSize,
	int gamesPerOpponent,
	const FixedSeriesOpponent* subject
) {
	const SkillRuntimeFactory runtimeFactory = MakeSkillRuntimeFactory(baseEnvSetConfig, skill.config, *ppo, teamSize);
	return RunFixedSeriesWithFactory(*this, ppo, runtimeFactory, opponents, gamesPerOpponent, subject);
}
