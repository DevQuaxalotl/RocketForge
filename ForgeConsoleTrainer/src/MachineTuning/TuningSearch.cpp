#include "TuningSearch.h"

#include "TuningRules.h"

#include "TrainingSetup/HyperparameterOverrides.h"

#include <algorithm>
#include <map>
#include <utility>

namespace RocketForge::MachineTuning {

	const RocketForge::EnumNames<TunableSetting> TUNABLE_SETTING_NAMES = {{
		{TunableSetting::PerformanceCoresOnly, "Environment/Performance Cores Only"},
		{TunableSetting::Games, "Environment/Games"},
		{TunableSetting::CollectionThreads, "Environment/Collection Threads"},
		{TunableSetting::IdleSpinMicroseconds, "Environment/Idle Spin Microseconds"},
		{TunableSetting::MicroBatchSize, "Training/Micro Batch Size"},
	}};

	const RocketForge::EnumNames<TrialEnd> TRIAL_END_NAMES = {{
		{TrialEnd::Finished, "finished"},
		{TrialEnd::Failed, "failed"},
		{TrialEnd::TimedOut, "timed out"},
		{TrialEnd::Stopped, "stopped"},
	}};

	const RocketForge::EnumNames<TuningEnd> TUNING_END_NAMES = {{
		{TuningEnd::Improved, "improved"},
		{TuningEnd::NothingFaster, "nothing faster"},
		{TuningEnd::FinalCheckFailed, "final check failed"},
		{TuningEnd::BaselineFailed, "baseline failed"},
		{TuningEnd::CurrentSettingsFailed, "current settings failed"},
		{TuningEnd::Stopped, "stopped"},
	}};

	void Trial::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("settings", settings);
		ar.Field("warmupIterations", warmupIterations);
		ar.Field("measuredIterations", measuredIterations);
		ar.Field("timeLimitSeconds", timeLimitSeconds);
	}

	void TrialOutcome::Serialize(RocketForge::JsonArchive& ar) {
		ar.EnumField("end", end, TRIAL_END_NAMES);
		ar.Field("result", result);
		ar.Field("seconds", seconds);
		ar.Field("failure", failure);
	}

	void TuningStep::Serialize(RocketForge::JsonArchive& ar) {
		ar.EnumField("setting", setting, TUNABLE_SETTING_NAMES);
		ar.Field("value", value);
		ar.Field("sps", sps);
		ar.Field("gain", gain);
		ar.Field("accepted", accepted);
		ar.Field("verdict", verdict);
	}

	void TrialRecord::Serialize(RocketForge::JsonArchive& ar) {
		ar.Field("phase", phase);
		ar.Field("trial", trial);
		ar.Field("outcome", outcome);
	}

	void TuningReport::Serialize(RocketForge::JsonArchive& ar) {
		ar.EnumField("end", end, TUNING_END_NAMES);
		ar.Field("changes", changes);
		ar.Field("originalSps", originalSps);
		ar.Field("tunedSps", tunedSps);
		ar.Field("steps", steps);
		ar.Field("trials", trials);
		ar.Field("failure", failure);
	}

	namespace {
		/** A trial that takes this many times what the baseline's speed predicts can't win, so it's stopped. */
		constexpr double TIME_LIMIT_FACTOR = 5;

		/** Why a setting whose candidates are all its current value gets no trials. */
		const char* const NO_OTHER_VALUE = "there's no other value to try";

		/** Slow arena counts in a row that end the climb. */
		constexpr int SLOW_COUNTS_TO_STOP = 2;

		/** One value for each tunable setting. Performance Cores Only is 0 or 1. */
		using Values = std::map<TunableSetting, int64_t>;

		/** Ends the search from inside a step. */
		struct SearchEnded {
			TuningEnd end;
			std::string failure;
		};

		std::string FormatValue(TunableSetting setting, int64_t value) {
			if (setting == TunableSetting::PerformanceCoresOnly)
				return value ? "true" : "false";

			return std::to_string(value);
		}

		RocketForgeTraining::StageParameterOverride MakeOverride(TunableSetting setting, int64_t value) {
			const std::string name = TUNABLE_SETTING_NAMES.NameOf(setting);
			const size_t slash = name.find('/');
			return {.group = name.substr(0, slash), .name = name.substr(slash + 1), .value = FormatValue(setting, value)};
		}

		std::string FirstLine(const std::string& text) {
			return text.substr(0, text.find('\n'));
		}

		/** Why a candidate's trial rules it out. */
		std::string FailureVerdict(const TrialOutcome& outcome) {
			if (outcome.end == TrialEnd::TimedOut)
				return "too slow: stopped after " + std::to_string((int)TIME_LIMIT_FACTOR) + " times the expected time";

			return "failed: " + FirstLine(outcome.failure);
		}

		class Search {
		public:
			Search(const TuningInputs& inputs, const RunTrialFunction& runTrial, const TuningEvents& events) :
					_inputs(inputs),
					_runTrial(runTrial),
					_events(events),
					_stepsPerArena(inputs.estimatedStepsPerArena) {
				const RocketForge::ProcessSettings process = RocketForge::ReadProcessSettings(inputs.machineSettings);
				_original = {
					{TunableSetting::PerformanceCoresOnly, process.performanceCoresOnly ? 1 : 0},
					{TunableSetting::CollectionThreads, process.collectionThreads},
					{TunableSetting::IdleSpinMicroseconds, process.idleSpinMicroseconds},
					{TunableSetting::Games, inputs.arenas},
					{TunableSetting::MicroBatchSize, inputs.microBatchSize},
				};
				_current = _original;
			}

			TuningReport Run() {
				try {
					RunBaseline();
					TuneSettings();
					RunFinalCheck();
				} catch (const SearchEnded& ended) {
					_report.end = ended.end;
					_report.failure = ended.failure;
				}

				_report.changes = ChangesIn(_current);
				return std::move(_report);
			}

		private:
			const TuningInputs& _inputs;
			const RunTrialFunction& _runTrial;
			const TuningEvents& _events;

			/** Where the search started, and the winners so far. */
			Values _original;
			Values _current;

			/** Steps each arena plays per iteration at the original arena count. */
			double _stepsPerArena;
			int _measuredIterations = MIN_MEASURED_ITERATIONS;
			std::optional<double> _timeLimitSeconds;

			/**
			 * The rows per pass that the memory fit left of each microbatch size,
			 * by arena count, which decides how much memory is free.
			 */
			std::map<int64_t, std::map<int64_t, int64_t>> _fittedRows;
			std::set<int> _failedArenaCounts;
			TuningReport _report;

			bool Tunes(TunableSetting setting) const { return _inputs.tuned.contains(setting); }

			Overrides ChangesIn(const Values& values) const {
				Overrides changes;

				for (const auto& [setting, value] : values) {
					if (value != _original.at(setting))
						changes.push_back(MakeOverride(setting, value));
				}

				return changes;
			}

			Values CurrentWith(TunableSetting setting, int64_t value) const {
				Values values = _current;
				values[setting] = value;
				return values;
			}

			/** Runs and records one trial. Ends the search when it was stopped. */
			TrialOutcome RunTrial(const std::string& phase, const Values& values) {
				const double arenas = (double)values.at(TunableSetting::Games);
				const double stepsPerArena = _stepsPerArena * (double)_original.at(TunableSetting::Games) / arenas;
				const Trial trial = {
					.settings = RocketForgeTraining::LayerParameterOverrides(_inputs.machineSettings, ChangesIn(values)),
					.warmupIterations = WarmupIterations(stepsPerArena),
					.measuredIterations = _measuredIterations,
					.timeLimitSeconds = _timeLimitSeconds,
				};

				const TrialOutcome outcome = _runTrial(trial);
				_report.trials.push_back({phase, trial, outcome});
				if (outcome.end == TrialEnd::Stopped)
					throw SearchEnded{TuningEnd::Stopped, {}};

				if (outcome.end == TrialEnd::Finished)
					_fittedRows[values.at(TunableSetting::Games)][values.at(TunableSetting::MicroBatchSize)] =
						outcome.result.microBatchRows;

				return outcome;
			}

			/** The speed of settings that already worked. One failure can be bad luck, so only a second in a row ends the search. */
			double MeasureWorking(const std::string& phase, const Values& values) {
				TrialOutcome outcome = RunTrial(phase, values);
				if (outcome.end != TrialEnd::Finished)
					outcome = RunTrial(phase, values);

				if (outcome.end != TrialEnd::Finished)
					throw SearchEnded{
						TuningEnd::CurrentSettingsFailed,
						outcome.failure.empty() ? FailureVerdict(outcome) : outcome.failure,
					};

				return outcome.result.overallSps;
			}

			void AddStep(const TuningStep& step) {
				_report.steps.push_back(step);
				if (_events.onStep)
					_events.onStep(step);
			}

			/** Says why a tuned setting gets no trials, so that its silence isn't read as having been tuned. */
			void AddSkippedStep(TunableSetting setting, const std::string& reason) {
				const int64_t value = _current.at(setting);
				AddStep({.setting = setting, .value = FormatValue(setting, value), .verdict = "skipped: " + reason});
			}

			void RunBaseline() {
				_timeLimitSeconds = BASELINE_TIME_LIMIT_SECONDS;
				const TrialOutcome baseline = RunTrial("baseline", _current);
				if (baseline.end != TrialEnd::Finished)
					throw SearchEnded{TuningEnd::BaselineFailed, baseline.failure};

				_measuredIterations = MeasuredIterations(baseline.result.overallSps, _inputs.timestepsPerIteration);
				const double addedSteps = (double)(_measuredIterations - MIN_MEASURED_ITERATIONS) * (double)_inputs.timestepsPerIteration;
				const double trialSeconds = baseline.seconds + (addedSteps > 0 ? addedSteps / baseline.result.overallSps : 0);

				_timeLimitSeconds = trialSeconds * TIME_LIMIT_FACTOR;
				_report.originalSps = baseline.result.overallSps;
				_report.tunedSps = baseline.result.overallSps;
				if (baseline.result.stepsPerArena > 0)
					_stepsPerArena = (double)baseline.result.stepsPerArena;

				if (_events.onBaseline) {
					TuningInputs measured = _inputs;
					measured.estimatedStepsPerArena = _stepsPerArena;
					_events.onBaseline(baseline, PlannedTrials(measured), trialSeconds);
				}
			}

			void TuneSettings() {
				if (Tunes(TunableSetting::PerformanceCoresOnly)) {
					if (_inputs.cpu.hybrid)
						TryCandidate(TunableSetting::PerformanceCoresOnly, 1 - _current.at(TunableSetting::PerformanceCoresOnly));
					else
						AddSkippedStep(TunableSetting::PerformanceCoresOnly, "this CPU's cores are all one kind");
				}

				// How many threads help, and how long they should spin, depends on how much work the arenas give each step.
				if (Tunes(TunableSetting::Games))
					ClimbArenas();

				if (Tunes(TunableSetting::CollectionThreads)) {
					const bool performanceCoresOnly = _current.at(TunableSetting::PerformanceCoresOnly) != 0;
					const RLGC::CpuCounts& cpu = UsableCpu(_inputs.cpu, performanceCoresOnly);
					const std::vector<int> candidates = ThreadCandidates(cpu, (int)_current.at(TunableSetting::CollectionThreads));
					for (const int threads : candidates)
						TryCandidate(TunableSetting::CollectionThreads, threads);

					if (candidates.empty())
						AddSkippedStep(TunableSetting::CollectionThreads, NO_OTHER_VALUE);
				}

				if (Tunes(TunableSetting::IdleSpinMicroseconds)) {
					const std::vector<int> candidates = IdleSpinCandidates((int)_current.at(TunableSetting::IdleSpinMicroseconds));
					for (const int microseconds : candidates)
						TryCandidate(TunableSetting::IdleSpinMicroseconds, microseconds);

					if (candidates.empty())
						AddSkippedStep(TunableSetting::IdleSpinMicroseconds, NO_OTHER_VALUE);
				}

				if (Tunes(TunableSetting::MicroBatchSize)) {
					if (_inputs.usesCuda)
						TuneMicroBatch();
					else
						AddSkippedStep(TunableSetting::MicroBatchSize, "training here doesn't use CUDA");
				}

				if (Tunes(TunableSetting::Games))
					CheckNeighboringArenas();
			}

			/** Compares a value with the current one on alternating rounds, and makes it the current one when it wins. */
			void TryCandidate(TunableSetting setting, int64_t value) {
				const std::string phase = TUNABLE_SETTING_NAMES.NameOf(setting);
				const Values candidate = CurrentWith(setting, value);
				TuningStep step = {.setting = setting, .value = FormatValue(setting, value)};
				std::vector<double> currentSpeeds, candidateSpeeds;
				std::optional<bool> wins;

				while (!wins) {
					const bool currentFirst = currentSpeeds.size() % 2 == 0;
					if (currentFirst)
						currentSpeeds.push_back(MeasureWorking(phase, _current));

					const TrialOutcome outcome = RunTrial(phase, candidate);

					if (outcome.end != TrialEnd::Finished) {
						step.verdict = FailureVerdict(outcome);
						AddStep(step);
						return;
					}

					if (setting == TunableSetting::MicroBatchSize && RepeatsFittedRows(value)) {
						step.sps = outcome.result.overallSps;
						step.verdict = SameRowsVerdict(value);
						AddStep(step);
						return;
					}

					candidateSpeeds.push_back(outcome.result.overallSps);
					if (!currentFirst)
						currentSpeeds.push_back(MeasureWorking(phase, _current));

					wins = CandidateWins(currentSpeeds, candidateSpeeds);
				}

				step.sps = Median(candidateSpeeds);
				step.gain = step.sps / Median(currentSpeeds) - 1;
				step.accepted = *wins;
				step.verdict = *wins ? "keep" : "unchanged";
				if (*wins)
					_current = candidate;

				AddStep(step);
			}

			void TuneMicroBatch() {
				const int64_t current = _current.at(TunableSetting::MicroBatchSize);
				const std::vector<int64_t> candidates = MicroBatchCandidates(_inputs.batchSize);
				if (std::ranges::all_of(candidates, [current](int64_t rows) { return rows == current; }))
					AddSkippedStep(TunableSetting::MicroBatchSize, NO_OTHER_VALUE);

				for (const int64_t rows : candidates) {
					if (rows == current)
						continue;

					if (RepeatsFittedRows(rows)) {
						AddStep({
							.setting = TunableSetting::MicroBatchSize,
							.value = std::to_string(rows),
							.verdict = SameRowsVerdict(rows),
						});
						continue;
					}

					TryCandidate(TunableSetting::MicroBatchSize, rows);
				}
			}

			/** The memory fit of each microbatch size that ran at the current arena count. */
			const std::map<int64_t, int64_t>& FittedRows() { return _fittedRows[_current.at(TunableSetting::Games)]; }

			/**
			 * The rows per pass that a microbatch size gets, or 0 when that isn't known yet.
			 * The memory fit only lowers a size, so one that's between a larger size and what that was fitted to gets the same rows.
			 */
			int64_t FittedRowsOf(int64_t rows) {
				const std::map<int64_t, int64_t>& fittedRows = FittedRows();

				for (const auto& [size, fitted] : fittedRows) {
					if (size > rows && fitted > 0 && fitted <= rows)
						return fitted;
				}

				const auto measured = fittedRows.find(rows);
				return measured == fittedRows.end() ? 0 : measured->second;
			}

			/** Whether another size already ran with the rows per pass that this one gets. */
			bool RepeatsFittedRows(int64_t rows) {
				const int64_t fittedRows = FittedRowsOf(rows);
				return fittedRows > 0 && std::ranges::any_of(FittedRows(), [rows, fittedRows](const auto& entry) {
						   return entry.first != rows && entry.second == fittedRows;
					   });
			}

			std::string SameRowsVerdict(int64_t rows) {
				return "same rows per pass as a size that was already tried (" + std::to_string(FittedRowsOf(rows)) + ")";
			}

			std::vector<int> CountsAround(int arenas) const {
				const int highest = _inputs.maxArenas.value_or(HighestArenas(_inputs.arenas, _stepsPerArena, _inputs.gaeLookaheadSteps));
				return ArenaCandidates(arenas, _inputs.lowestArenas, highest);
			}

			/** Adds one trial of an arena count to its speeds. A count that fails leaves speeds and isn't tried again. */
			std::optional<double> MeasureArenas(int arenas, std::map<int, std::vector<double>>& speeds) {
				const std::string phase = TUNABLE_SETTING_NAMES.NameOf(TunableSetting::Games);
				if (arenas == _current.at(TunableSetting::Games))
					return speeds[arenas].emplace_back(MeasureWorking(phase, _current));

				const TrialOutcome outcome = RunTrial(phase, CurrentWith(TunableSetting::Games, arenas));
				if (outcome.end == TrialEnd::Finished)
					return speeds[arenas].emplace_back(outcome.result.overallSps);

				speeds.erase(arenas);
				_failedArenaCounts.insert(arenas);
				AddStep({.setting = TunableSetting::Games, .value = std::to_string(arenas), .verdict = FailureVerdict(outcome)});
				return std::nullopt;
			}

			/** Runs more rounds of the counts in speeds, alternating between descending and ascending. */
			void AddArenaRounds(int rounds, std::map<int, std::vector<double>>& speeds) {
				for (int round = 0; round < rounds; round++) {
					std::vector<int> counts;
					for (const auto& [arenas, countSpeeds] : speeds)
						counts.push_back(arenas);

					if (round % 2 == 0)
						std::ranges::reverse(counts);

					for (const int arenas : counts)
						MeasureArenas(arenas, speeds);
				}
			}

			/** Speed rises with the arena count and then flattens, so each count runs once, upward, until it stops paying off. */
			void ClimbArenas() {
				const int current = (int)_current.at(TunableSetting::Games);
				const std::vector<int> counts = CountsAround(current);

				if (counts.size() == 1) {
					AddSkippedStep(TunableSetting::Games, "no other arena count fits this stage");
					return;
				}

				std::map<int, std::vector<double>> speeds;
				double fastest = 0;
				int slowInARow = 0;

				for (const int arenas : counts) {
					const std::optional<double> sps = MeasureArenas(arenas, speeds);
					fastest = std::max(fastest, sps.value_or(0));
					slowInARow = sps && *sps >= fastest * CLOSE_TO_FASTEST ? 0 : slowInARow + 1;
					if (slowInARow == SLOW_COUNTS_TO_STOP)
						break;
				}

				if (!speeds.contains(current))
					fastest = std::max(fastest, *MeasureArenas(current, speeds));

				// One trial is enough to rule out a count this far behind, but not to choose between the others.
				std::erase_if(speeds, [current, fastest](const auto& entry) {
					return entry.first != current && Median(entry.second) < fastest * CLOSE_TO_FASTEST;
				});
				if (speeds.size() > 1)
					AddArenaRounds(ARENA_ROUNDS - 1, speeds);

				KeepBestArenas(speeds);
			}

			/**
			 * The threads and the microbatch can move the best arena count a little,
			 * so the chosen count is compared with its neighbors again.
			 */
			void CheckNeighboringArenas() {
				const int current = (int)_current.at(TunableSetting::Games);
				const std::vector<int> counts = CountsAround(current);
				const auto chosen = std::ranges::find(counts, current);
				std::map<int, std::vector<double>> speeds = {{current, {}}};
				if (chosen != counts.begin())
					speeds[*std::prev(chosen)];
				if (std::next(chosen) != counts.end())
					speeds[*std::next(chosen)];

				std::erase_if(speeds, [this](const auto& entry) { return _failedArenaCounts.contains(entry.first); });
				if (speeds.size() == 1)
					return;

				AddArenaRounds(ARENA_ROUNDS, speeds);
				KeepBestArenas(speeds);
			}

			void KeepBestArenas(const std::map<int, std::vector<double>>& speeds) {
				const int current = (int)_current.at(TunableSetting::Games);
				const int chosen = ChooseArenas(speeds, current);
				const auto byMedian = [](const auto& entry) { return Median(entry.second); };
				const int fastest = std::ranges::max_element(speeds, {}, byMedian)->first;

				const double sps = Median(speeds.at(chosen));
				const bool changes = chosen != current;
				std::string verdict = changes ? "keep" : "unchanged";
				if (chosen != fastest)
					verdict += " (close to the fastest, " + std::to_string(fastest) + ")";

				_current[TunableSetting::Games] = chosen;
				AddStep({
					.setting = TunableSetting::Games,
					.value = std::to_string(chosen),
					.sps = sps,
					.gain = sps / Median(speeds.at(current)) - 1,
					.accepted = changes,
					.verdict = verdict,
				});
			}

			/** Compares the result with the original settings, because small errors in each step add up. */
			void RunFinalCheck() {
				if (ChangesIn(_current).empty()) {
					_report.end = TuningEnd::NothingFaster;
					return;
				}

				const std::string phase = "final check";
				std::vector<double> originalSpeeds, tunedSpeeds;

				for (int round = 0; round < FINAL_CHECK_ROUNDS; round++) {
					const bool originalFirst = round % 2 == 0;
					if (originalFirst)
						originalSpeeds.push_back(MeasureWorking(phase, _original));

					tunedSpeeds.push_back(MeasureWorking(phase, _current));
					if (!originalFirst)
						originalSpeeds.push_back(MeasureWorking(phase, _original));
				}

				_report.originalSps = Median(originalSpeeds);
				_report.tunedSps = Median(tunedSpeeds);
				_report.end = FinalCheckPasses(originalSpeeds, tunedSpeeds) ? TuningEnd::Improved : TuningEnd::FinalCheckFailed;
			}
		};
	}

	TuningReport TuneMachine(const TuningInputs& inputs, const RunTrialFunction& runTrial, const TuningEvents& events) {
		return Search(inputs, runTrial, events).Run();
	}

}
