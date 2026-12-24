#include <gtest/gtest.h>

#include "MachineTuning/TuningRules.h"
#include "MachineTuning/TuningSearch.h"

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace RocketForge::MachineTuning;

namespace {
	const std::string CORES = "Performance Cores Only";
	const std::string THREADS = "Collection Threads";
	const std::string SPIN = "Idle Spin Microseconds";
	const std::string GAMES = "Games";
	const std::string MICRO_BATCH = "Micro Batch Size";

	constexpr int BASE_ARENAS = 256;
	constexpr double BASE_STEPS_PER_ARENA = 585;

	const std::set<TunableSetting> EVERY_SETTING = {
		TunableSetting::PerformanceCoresOnly,
		TunableSetting::CollectionThreads,
		TunableSetting::IdleSpinMicroseconds,
		TunableSetting::Games,
		TunableSetting::MicroBatchSize,
	};

	/** A trial's settings by name. */
	using Values = std::map<std::string, std::string>;

	Values ValuesOf(const Overrides& overrides) {
		Values values;
		for (const auto& override : overrides)
			values[override.name] = override.value;

		return values;
	}

	std::string ValueOr(const Values& values, const std::string& name, const std::string& fallback) {
		const auto found = values.find(name);
		return found == values.end() ? fallback : found->second;
	}

	int ArenasOf(const Values& values) {
		return std::stoi(ValueOr(values, GAMES, std::to_string(BASE_ARENAS)));
	}

	/** A machine whose speed is a function of the settings, and which can be told to change a trial's outcome by its position. */
	struct FakeMachine {
		std::function<double(const Values&)> speed = [](const Values&) { return 100'000.0; };

		/** Changes the outcome of trial number index, counted from 0 for the baseline. */
		std::function<void(int index, const Values&, TrialOutcome&)> change;
		double stepsPerArena = BASE_STEPS_PER_ARENA;

		std::vector<Trial> trials;

		TrialOutcome operator()(const Trial& trial) {
			const Values values = ValuesOf(trial.settings);

			TrialOutcome outcome;
			outcome.seconds = 60;
			outcome.result.overallSps = speed(values);
			outcome.result.stepsPerArena = (int64_t)(stepsPerArena * BASE_ARENAS / ArenasOf(values));
			outcome.result.microBatchRows = std::stoll(ValueOr(values, MICRO_BATCH, "50000"));
			if (change)
				change((int)trials.size(), values, outcome);

			trials.push_back(trial);
			return outcome;
		}

		/** Every value the trials used for a setting, in trial order; fallback where a trial didn't set it. */
		std::vector<std::string> Used(const std::string& name, const std::string& fallback = "") const {
			std::vector<std::string> used;
			for (const Trial& trial : trials)
				used.push_back(ValueOr(ValuesOf(trial.settings), name, fallback));

			return used;
		}

		bool Ran(const std::string& name, const std::string& value) const { return std::ranges::count(Used(name), value) > 0; }
	};

	TuningInputs DefaultInputs() {
		TuningInputs inputs;
		inputs.tuned = EVERY_SETTING;
		inputs.timestepsPerIteration = 200'000;
		inputs.arenas = BASE_ARENAS;
		inputs.batchSize = 200'000;
		inputs.microBatchSize = 50'000;
		inputs.estimatedStepsPerArena = BASE_STEPS_PER_ARENA;
		inputs.usesCuda = true;
		inputs.cpu.hybrid = true;
		inputs.cpu.allCores = {.automaticThreads = 24, .physicalCores = 16};
		inputs.cpu.performanceCores = {.automaticThreads = 16, .physicalCores = 8};
		return inputs;
	}

	TuningInputs InputsTuning(std::set<TunableSetting> tuned) {
		TuningInputs inputs = DefaultInputs();
		inputs.tuned = std::move(tuned);
		return inputs;
	}

	TuningReport Tune(const TuningInputs& inputs, FakeMachine& machine) {
		return TuneMachine(inputs, std::ref(machine));
	}

	RocketForgeTraining::StageParameterOverride Setting(const std::string& group, const std::string& name, const std::string& value) {
		return {.group = group, .name = name, .value = value};
	}

	std::vector<TuningStep> StepsFor(const TuningReport& report, TunableSetting setting) {
		std::vector<TuningStep> steps;
		std::ranges::copy_if(report.steps, std::back_inserter(steps), [&](const TuningStep& step) { return step.setting == setting; });
		return steps;
	}

	const TuningStep* FindStep(const TuningReport& report, TunableSetting setting, const std::string& value) {
		const auto found =
			std::ranges::find_if(report.steps, [&](const TuningStep& step) { return step.setting == setting && step.value == value; });
		return found == report.steps.end() ? nullptr : &*found;
	}

	/** Looks speeds up by arena count. */
	std::function<double(const Values&)> SpeedByArenas(std::map<int, double> speeds) {
		return [speeds = std::move(speeds)](const Values& values) { return speeds.at(ArenasOf(values)); };
	}
}

TEST(TuneMachine, FindsEachFasterValueAndCarriesItForward) {
	FakeMachine machine;
	machine.speed = [](const Values& values) {
		const double threads = ValueOr(values, THREADS, "0") == "22" ? 1.1 : 1;
		const double games = ArenasOf(values) == 512 ? 1.1 : 1;
		return 100'000 * threads * games;
	};

	const TuningReport report = Tune(DefaultInputs(), machine);

	EXPECT_EQ(report.end, TuningEnd::Improved);
	EXPECT_EQ(ValuesOf(report.changes), (Values{{THREADS, "22"}, {GAMES, "512"}}));
	EXPECT_NEAR(report.originalSps, 100'000, 1);
	EXPECT_NEAR(report.tunedSps, 121'000, 1);

	// Each winner is in every later trial, until the final check runs the original settings again.
	const TuningStep* threads = FindStep(report, TunableSetting::CollectionThreads, "22");
	ASSERT_NE(threads, nullptr);
	EXPECT_TRUE(threads->accepted);
	EXPECT_NEAR(threads->gain, 0.1, 1e-9);

	for (const TrialRecord& record : report.trials) {
		const Values values = ValuesOf(record.trial.settings);
		if (record.phase == "Environment/Collection Threads" || record.phase == "Training/Micro Batch Size")
			EXPECT_EQ(ArenasOf(values), 512) << record.phase;
		if (record.phase == "Training/Micro Batch Size")
			EXPECT_EQ(ValueOr(values, THREADS, ""), "22");
	}
}

TEST(TuneMachine, KeepsCurrentValuesUnderNoise) {
	for (const bool fastFirst : {false, true}) {
		SCOPED_TRACE(fastFirst);
		FakeMachine machine;
		machine.change = [fastFirst](int index, const Values&, TrialOutcome& outcome) {
			outcome.result.overallSps *= (index % 2 == 0) == fastFirst ? 1.07 : 0.93;
		};

		const TuningReport report = Tune(InputsTuning({TunableSetting::CollectionThreads, TunableSetting::IdleSpinMicroseconds}), machine);

		EXPECT_EQ(report.end, TuningEnd::NothingFaster);
		EXPECT_TRUE(report.changes.empty());
		EXPECT_FALSE(std::ranges::any_of(report.trials, [](const TrialRecord& record) { return record.phase == "final check"; }));
	}
}

TEST(TuneMachine, FixedSettingsAreInEveryTrialAndNeverTuned) {
	TuningInputs inputs = DefaultInputs();
	inputs.tuned.erase(TunableSetting::PerformanceCoresOnly);
	inputs.machineSettings = {Setting("Environment", CORES, "true")};

	FakeMachine machine;
	const TuningReport report = Tune(inputs, machine);

	EXPECT_EQ(machine.Used(CORES), std::vector<std::string>(machine.trials.size(), "true"));
	EXPECT_TRUE(StepsFor(report, TunableSetting::PerformanceCoresOnly).empty());

	// The pool sizes itself from the performance cores, so those set the thread counts to try.
	EXPECT_TRUE(machine.Ran(THREADS, "14"));
	EXPECT_TRUE(machine.Ran(THREADS, "8"));
	EXPECT_FALSE(machine.Ran(THREADS, "22"));
}

TEST(TuneMachine, OtherFileEntriesReachEveryTrial) {
	TuningInputs inputs = DefaultInputs();
	inputs.machineSettings = {Setting("Training", "Training CUDA Graphs", "false")};

	FakeMachine machine;
	machine.speed = [](const Values& values) { return ValueOr(values, THREADS, "0") == "22" ? 110'000 : 100'000; };
	const TuningReport report = Tune(inputs, machine);

	EXPECT_EQ(machine.Used("Training CUDA Graphs"), std::vector<std::string>(machine.trials.size(), "false"));
	EXPECT_EQ(ValuesOf(report.changes), (Values{{THREADS, "22"}}));
}

TEST(TuneMachine, ARetunedSettingStartsFromTheFilesValue) {
	TuningInputs inputs = InputsTuning({TunableSetting::Games});
	inputs.machineSettings = {Setting("Environment", GAMES, "512")};
	inputs.arenas = 512;

	FakeMachine machine;
	const TuningReport report = Tune(inputs, machine);

	EXPECT_EQ(machine.Used(GAMES).front(), "512");
	EXPECT_EQ(report.end, TuningEnd::NothingFaster);
	EXPECT_TRUE(report.changes.empty());
}

TEST(TuneMachine, TheArenaClimbStopsAfterTwoSlowCounts) {
	FakeMachine machine;
	machine.speed =
		SpeedByArenas({{128, 100}, {192, 130}, {256, 160}, {384, 200}, {512, 203}, {768, 190}, {1024, 185}, {1536, 300}, {2048, 300}});
	const TuningReport report = Tune(InputsTuning({TunableSetting::Games}), machine);

	EXPECT_EQ(ValuesOf(report.changes), (Values{{GAMES, "384"}}));
	EXPECT_TRUE(machine.Ran(GAMES, "1024"));
	EXPECT_FALSE(machine.Ran(GAMES, "1536"));
	EXPECT_FALSE(machine.Ran(GAMES, "2048"));
}

TEST(TuneMachine, TheCurrentArenaCountIsAlwaysMeasured) {
	TuningInputs inputs = InputsTuning({TunableSetting::Games});
	inputs.arenas = 1024;
	inputs.maxArenas = 384;
	inputs.machineSettings = {Setting("Environment", GAMES, "1024")};

	FakeMachine machine;
	machine.speed = SpeedByArenas({{128, 170}, {192, 100}, {256, 100}, {384, 170}, {1024, 204}});
	const TuningReport report = Tune(inputs, machine);

	// The climb itself stops at 256, before it reaches 1024.
	const bool climbReached1024 = std::ranges::any_of(report.trials, [](const TrialRecord& record) {
		return record.phase == "Environment/Games" && ArenasOf(ValuesOf(record.trial.settings)) == 1024;
	});
	EXPECT_TRUE(climbReached1024);
	EXPECT_TRUE(report.changes.empty());
	EXPECT_EQ(report.end, TuningEnd::NothingFaster);
}

TEST(TuneMachine, ArenasStayAtThirtyTwoStepsEach) {
	FakeMachine machine;
	machine.stepsPerArena = 64;
	machine.speed = [](const Values& values) { return 1'000.0 * ArenasOf(values); };
	const TuningReport report = Tune(InputsTuning({TunableSetting::Games}), machine);

	for (const std::string& arenas : machine.Used(GAMES, "256"))
		EXPECT_LE(std::stoi(arenas), 512);

	EXPECT_EQ(ValuesOf(report.changes), (Values{{GAMES, "512"}}));

	// The baseline warms up by the estimate, and later trials by what the baseline reported.
	EXPECT_EQ(machine.trials.front().warmupIterations, WarmupIterations(BASE_STEPS_PER_ARENA));

	const std::vector<std::string> games = machine.Used(GAMES, "256");
	for (size_t i = 1; i < machine.trials.size(); i++)
		EXPECT_EQ(machine.trials[i].warmupIterations, WarmupIterations(64.0 * 256 / std::stoi(games[i]))) << games[i];
}

TEST(TuneMachine, ArenasKeepThreeGaeLookaheadsOfStepsEach) {
	TuningInputs inputs = InputsTuning({TunableSetting::Games});
	inputs.gaeLookaheadSteps = 12;

	FakeMachine machine;
	machine.stepsPerArena = 64;
	machine.speed = [](const Values& values) { return 1'000.0 * ArenasOf(values); };
	const TuningReport report = Tune(inputs, machine);

	// 256 arenas of 64 steps, shared out 36 steps each.
	for (const std::string& arenas : machine.Used(GAMES, "256"))
		EXPECT_LE(std::stoi(arenas), 455);

	EXPECT_EQ(ValuesOf(report.changes), (Values{{GAMES, "384"}}));
}

TEST(TuneMachine, AFailedOrSlowCandidateIsOutAndTuningContinues) {
	FakeMachine machine;
	machine.change = [](int, const Values& values, TrialOutcome& outcome) {
		const std::string microBatch = ValueOr(values, MICRO_BATCH, "");
		if (microBatch == "100000") {
			outcome.end = TrialEnd::Failed;
			outcome.failure = "exit code 1\nCUDA out of memory";
		} else if (microBatch == "200000") {
			outcome.end = TrialEnd::TimedOut;
		}
	};
	const TuningReport report = Tune(InputsTuning({TunableSetting::MicroBatchSize, TunableSetting::Games}), machine);

	const TuningStep* failed = FindStep(report, TunableSetting::MicroBatchSize, "100000");
	ASSERT_NE(failed, nullptr);
	EXPECT_FALSE(failed->accepted);
	EXPECT_NE(failed->verdict.find("exit code 1"), std::string::npos) << failed->verdict;
	EXPECT_EQ(failed->verdict.find('\n'), std::string::npos) << failed->verdict;

	const TuningStep* slow = FindStep(report, TunableSetting::MicroBatchSize, "200000");
	ASSERT_NE(slow, nullptr);
	EXPECT_FALSE(slow->accepted);
	EXPECT_NE(slow->verdict.find("too slow"), std::string::npos) << slow->verdict;

	EXPECT_NE(FindStep(report, TunableSetting::MicroBatchSize, "25000"), nullptr);
	EXPECT_EQ(report.steps.back().setting, TunableSetting::Games);
	EXPECT_EQ(report.end, TuningEnd::NothingFaster);
}

TEST(TuneMachine, AnArenaCountThatFailsIsOut) {
	FakeMachine machine;
	machine.speed = [](const Values& values) { return 1'000.0 * ArenasOf(values); };
	machine.change = [](int, const Values& values, TrialOutcome& outcome) {
		if (ArenasOf(values) > 512)
			outcome.end = TrialEnd::Failed;
	};
	const TuningReport report = Tune(InputsTuning({TunableSetting::Games}), machine);

	EXPECT_EQ(ValuesOf(report.changes), (Values{{GAMES, "512"}}));
	EXPECT_NE(FindStep(report, TunableSetting::Games, "768"), nullptr);
	EXPECT_FALSE(machine.Ran(GAMES, "1536"));

	// A count that already failed isn't tried again as a neighbor.
	EXPECT_EQ(std::ranges::count(machine.Used(GAMES), "768"), 1);
}

TEST(TuneMachine, EveryTrialHasATimeLimit) {
	FakeMachine machine;
	Tune(DefaultInputs(), machine);

	// The baseline has nothing to compare with, so only a fixed ceiling stops one that hangs.
	ASSERT_GT(machine.trials.size(), size_t(1));
	EXPECT_EQ(machine.trials.front().timeLimitSeconds, std::optional<double>(BASELINE_TIME_LIMIT_SECONDS));

	for (size_t i = 1; i < machine.trials.size(); i++)
		EXPECT_EQ(machine.trials[i].timeLimitSeconds, std::optional<double>(300));
}

TEST(TuneMachine, AMicrobatchTheFitRepeatsRunsOnce) {
	FakeMachine machine;
	machine.change = [](int, const Values&, TrialOutcome& outcome) {
		outcome.result.microBatchRows = std::min<int64_t>(outcome.result.microBatchRows, 80'000);
	};
	const TuningReport report = Tune(InputsTuning({TunableSetting::MicroBatchSize}), machine);

	EXPECT_LE(std::ranges::count(machine.Used(MICRO_BATCH), "100000"), 1);
	const TuningStep* repeated = FindStep(report, TunableSetting::MicroBatchSize, "100000");
	ASSERT_NE(repeated, nullptr);
	EXPECT_NE(repeated->verdict.find("same rows"), std::string::npos) << repeated->verdict;

	// A size the fit leaves alone still gets its rounds.
	EXPECT_GT(std::ranges::count(machine.Used(MICRO_BATCH), "25000"), 1);
}

TEST(TuneMachine, AMemoryFitCountsOnlyForItsOwnArenaCount) {
	FakeMachine machine;
	machine.speed = [](const Values& values) { return ArenasOf(values) == 128 ? 110'000.0 : 100'000.0; };
	machine.change = [](int, const Values& values, TrialOutcome& outcome) {
		// Only the chosen count leaves enough memory for the stage's own size.
		if (!values.contains(MICRO_BATCH))
			outcome.result.microBatchRows = ArenasOf(values) == 128 ? 200'000 : 100'000;
	};

	TuningInputs inputs = InputsTuning({TunableSetting::Games, TunableSetting::MicroBatchSize});
	inputs.microBatchSize = 200'000;
	const TuningReport report = Tune(inputs, machine);

	EXPECT_EQ(ValuesOf(report.changes), (Values{{GAMES, "128"}}));
	const TuningStep* smaller = FindStep(report, TunableSetting::MicroBatchSize, "100000");
	ASSERT_NE(smaller, nullptr);
	EXPECT_EQ(smaller->verdict, "unchanged");
}

TEST(TuneMachine, TrialsAfterTheBaselineMeasureAboutTwentySeconds) {
	TuningInputs inputs = InputsTuning({TunableSetting::CollectionThreads});
	inputs.timestepsPerIteration = 50'000;

	FakeMachine machine;
	double trialSeconds = 0;
	TuneMachine(inputs, std::ref(machine), {.onBaseline = [&](const TrialOutcome&, int, double seconds) { trialSeconds = seconds; }});

	// The baseline takes 60 s with 12 iterations of half a second each, and 40 of them are 20 s.
	ASSERT_GT(machine.trials.size(), size_t(1));
	EXPECT_EQ(machine.trials[0].measuredIterations, MIN_MEASURED_ITERATIONS);
	EXPECT_EQ(machine.trials[1].measuredIterations, 40);
	EXPECT_DOUBLE_EQ(trialSeconds, 74);
	EXPECT_EQ(machine.trials[1].timeLimitSeconds, std::optional<double>(370));

	EXPECT_EQ(MeasuredIterations(1e9, 50'000), MAX_MEASURED_ITERATIONS);
	EXPECT_EQ(MeasuredIterations(0, 50'000), MIN_MEASURED_ITERATIONS);
}

TEST(TuneMachine, SaysWhichStepsThisMachineCannotTest) {
	TuningInputs inputs = DefaultInputs();
	inputs.cpu.hybrid = false;
	inputs.cpu.performanceCores = {};
	inputs.usesCuda = false;
	inputs.lowestArenas = BASE_ARENAS;
	inputs.maxArenas = BASE_ARENAS;

	FakeMachine machine;
	const TuningReport report = Tune(inputs, machine);

	EXPECT_EQ(machine.Used(CORES), std::vector<std::string>(machine.trials.size(), ""));
	EXPECT_EQ(machine.Used(MICRO_BATCH), std::vector<std::string>(machine.trials.size(), ""));
	EXPECT_EQ(machine.Used(GAMES), std::vector<std::string>(machine.trials.size(), ""));
	EXPECT_FALSE(StepsFor(report, TunableSetting::CollectionThreads).empty());

	const std::vector<std::tuple<TunableSetting, std::string, std::string>> skipped = {
		{TunableSetting::PerformanceCoresOnly, "false", "skipped: this CPU's cores are all one kind"},
		{TunableSetting::Games, "256", "skipped: no other arena count fits this stage"},
		{TunableSetting::MicroBatchSize, "50000", "skipped: training here doesn't use CUDA"},
	};

	for (const auto& [setting, value, verdict] : skipped) {
		SCOPED_TRACE(TUNABLE_SETTING_NAMES.NameOf(setting));
		const std::vector<TuningStep> steps = StepsFor(report, setting);
		ASSERT_EQ(steps.size(), size_t(1));
		EXPECT_EQ(steps.front().value, value);
		EXPECT_EQ(steps.front().verdict, verdict);
		EXPECT_EQ(steps.front().sps, 0);
		EXPECT_FALSE(steps.front().accepted);
	}
}

TEST(TuneMachine, PlansNoTrialsWhenNoStepCanRun) {
	TuningInputs inputs = InputsTuning({TunableSetting::PerformanceCoresOnly, TunableSetting::MicroBatchSize});
	inputs.cpu.hybrid = false;
	inputs.usesCuda = false;

	FakeMachine machine;
	const TuningReport report = Tune(inputs, machine);

	EXPECT_EQ(PlannedTrials(inputs), 0);
	EXPECT_EQ(machine.trials.size(), size_t(1));
	EXPECT_EQ(report.end, TuningEnd::NothingFaster);
}

TEST(TuneMachine, ACurrentSettingsFailureIsRetriedOnce) {
	// Trial 1 is the current value's first round.
	const auto failBetween = [](int first, int last) {
		return [first, last](int index, const Values&, TrialOutcome& outcome) {
			if (index < first || index > last)
				return;

			outcome.end = TrialEnd::Failed;
			outcome.failure = "the driver reset";
		};
	};

	FakeMachine recovers;
	recovers.change = failBetween(1, 1);
	EXPECT_EQ(Tune(InputsTuning({TunableSetting::CollectionThreads}), recovers).end, TuningEnd::NothingFaster);

	FakeMachine keepsFailing;
	keepsFailing.change = failBetween(1, 2);
	const TuningReport report = Tune(InputsTuning({TunableSetting::CollectionThreads}), keepsFailing);
	EXPECT_EQ(report.end, TuningEnd::CurrentSettingsFailed);
	EXPECT_EQ(report.failure, "the driver reset");
	EXPECT_EQ(keepsFailing.trials.size(), size_t(3));
}

TEST(TuneMachine, AFailedBaselineStops) {
	FakeMachine machine;
	machine.change = [](int, const Values&, TrialOutcome& outcome) {
		outcome.end = TrialEnd::Failed;
		outcome.failure = "no such stage";
	};
	const TuningReport report = Tune(DefaultInputs(), machine);

	EXPECT_EQ(report.end, TuningEnd::BaselineFailed);
	EXPECT_EQ(report.failure, "no such stage");
	EXPECT_EQ(machine.trials.size(), size_t(1));
}

TEST(TuneMachine, AStopEndsTheSearch) {
	constexpr int STOPPED_TRIAL = 5;
	FakeMachine machine;
	machine.change = [](int index, const Values&, TrialOutcome& outcome) {
		if (index == STOPPED_TRIAL)
			outcome.end = TrialEnd::Stopped;
	};
	const TuningReport report = Tune(DefaultInputs(), machine);

	// The first step loses in two rounds, so trials 1 to 4 settle it.
	EXPECT_EQ(report.end, TuningEnd::Stopped);
	EXPECT_EQ(machine.trials.size(), size_t(STOPPED_TRIAL + 1));
	EXPECT_EQ(report.trials.size(), size_t(STOPPED_TRIAL + 1));
	EXPECT_EQ(report.steps.size(), size_t(1));
}

TEST(TuneMachine, AFailedFinalCheckKeepsTheOriginal) {
	const TuningInputs inputs = InputsTuning({TunableSetting::CollectionThreads});
	const auto fasterWithFewerThreads = [](const Values& values) { return ValueOr(values, THREADS, "0") == "22" ? 110'000 : 100'000; };

	FakeMachine lasting;
	lasting.speed = fasterWithFewerThreads;
	ASSERT_EQ(Tune(inputs, lasting).end, TuningEnd::Improved);
	const int finalCheckStart = (int)lasting.trials.size() - 2 * FINAL_CHECK_ROUNDS;

	FakeMachine vanishing;
	vanishing.speed = fasterWithFewerThreads;
	vanishing.change = [finalCheckStart](int index, const Values&, TrialOutcome& outcome) {
		if (index >= finalCheckStart)
			outcome.result.overallSps = 100'000;
	};
	const TuningReport report = Tune(inputs, vanishing);

	EXPECT_EQ(report.end, TuningEnd::FinalCheckFailed);
	EXPECT_EQ(vanishing.trials.size(), lasting.trials.size());
}

TEST(TuneMachine, PlannedTrialsCoverEveryStep) {
	FakeMachine machine;
	machine.speed =
		SpeedByArenas({{128, 100}, {192, 130}, {256, 160}, {384, 203}, {512, 200}, {768, 198}, {1024, 185}, {1536, 180}, {2048, 170}});

	int plannedTrials = 0;
	const TuningReport report =
		TuneMachine(DefaultInputs(), std::ref(machine), {.onBaseline = [&](const TrialOutcome&, int planned, double) {
						plannedTrials = planned;
					}});

	EXPECT_EQ(PlannedTrials(DefaultInputs()), 82);
	EXPECT_EQ(plannedTrials, 82);
	EXPECT_EQ(ValuesOf(report.changes), (Values{{GAMES, "384"}}));

	const int trialsAfterTheBaseline = (int)machine.trials.size() - 1;
	EXPECT_LE(trialsAfterTheBaseline, plannedTrials);
}
