#pragma once

#include "Commands/TrainingBenchmarkResult.h"

#include "TrainingSetup/TrainingParameterOverride.h"

#include <RLGymCPP/ThreadPool.h>
#include <RocketForgeInference/Core/JsonArchive.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace RocketForge::MachineTuning {

	using Overrides = std::vector<RocketForgeTraining::StageParameterOverride>;

	/** In the order the search tunes them. */
	enum class TunableSetting { PerformanceCoresOnly, Games, CollectionThreads, IdleSpinMicroseconds, MicroBatchSize };

	/** "Environment/Games" and so on: the names --skip, --retune and --exec use. */
	extern const RocketForge::EnumNames<TunableSetting> TUNABLE_SETTING_NAMES;

	struct Trial {
		/** Every execution setting the trial uses, the file's included. */
		Overrides settings;
		int warmupIterations = 0;
		int measuredIterations = 0;
		std::optional<double> timeLimitSeconds;

		/** Writes this to the tuning log, which keeps every run's steps and trials. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	enum class TrialEnd { Finished, Failed, TimedOut, Stopped };

	extern const RocketForge::EnumNames<TrialEnd> TRIAL_END_NAMES;

	struct TrialOutcome {
		TrialEnd end = TrialEnd::Finished;
		Cli::TrainingBenchmarkResult result;
		double seconds = 0;

		/** Why it failed, with the last lines of its output. */
		std::string failure;

		/** Writes this to the tuning log, which keeps every run's steps and trials. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	using RunTrialFunction = std::function<TrialOutcome(const Trial&)>;

	struct TuningInputs {
		/** The machine file's settings, which every trial uses unless the search replaces one. */
		Overrides machineSettings;
		std::set<TunableSetting> tuned;

		/** The stage's values with the machine file applied. */
		int64_t timestepsPerIteration = 0;
		int arenas = 0;
		int64_t batchSize = 0;
		int64_t microBatchSize = 0;

		int lowestArenas = 1;

		/** Replaces the limit that keeps each arena's share of an iteration long enough. */
		std::optional<int> maxArenas;

		/** Sets the baseline's warmup; later trials scale the steps the baseline reported. */
		double estimatedStepsPerArena = 0;

		/** The stage's GaeLookaheadSteps, which the highest arena count leaves each arena several of; 0 ignores it. */
		double gaeLookaheadSteps = 0;
		bool usesCuda = false;
		RLGC::MachineCpuCounts cpu;
	};

	/** What the search decided about one value. */
	struct TuningStep {
		TunableSetting setting;
		std::string value;

		/** Median speed over its trials; 0 when it has none. */
		double sps = 0;

		/** Share faster than the value it was compared with; negative when slower. */
		double gain = 0;
		bool accepted = false;
		std::string verdict;

		/** Writes this to the tuning log, which keeps every run's steps and trials. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	struct TrialRecord {
		std::string phase;
		Trial trial;
		TrialOutcome outcome;

		/** Writes this to the tuning log, which keeps every run's steps and trials. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	enum class TuningEnd { Improved, NothingFaster, FinalCheckFailed, BaselineFailed, CurrentSettingsFailed, Stopped };

	extern const RocketForge::EnumNames<TuningEnd> TUNING_END_NAMES;

	struct TuningReport {
		TuningEnd end = TuningEnd::NothingFaster;

		/** Only tuned settings whose value differs from where the search started. */
		Overrides changes;
		double originalSps = 0;
		double tunedSps = 0;
		std::vector<TuningStep> steps;
		std::vector<TrialRecord> trials;

		/** Set when a trial of settings that should work ended the search. */
		std::string failure;

		/** Writes this to the tuning log, which keeps every run's steps and trials. */
		void Serialize(RocketForge::JsonArchive& ar);
	};

	struct TuningEvents {
		/** trialSeconds is what each later trial should take, which is longer than the baseline when it measures more iterations. */
		std::function<void(const TrialOutcome& baseline, int plannedTrials, double trialSeconds)> onBaseline;
		std::function<void(const TuningStep&)> onStep;
	};

	/**
 * Looks for faster values of the tuned settings, one setting at a time, and keeps each winner for the next one.
 * Noise between runs is large, so a value only wins on alternating rounds, and the result is checked against the start at the end.
 */
	TuningReport TuneMachine(const TuningInputs& inputs, const RunTrialFunction& runTrial, const TuningEvents& events = {});

}
