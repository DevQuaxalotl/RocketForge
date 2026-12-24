#pragma once

#include "TuningSearch.h"

#include <TrainingSetup/ArenaLimit.h>

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace RocketForge::MachineTuning {

	/** Alternating rounds of the final check. */
	constexpr int FINAL_CHECK_ROUNDS = 4;

	/** Rounds behind every choice between arena counts. */
	constexpr int ARENA_ROUNDS = 3;

	/** A count slower than this share of the fastest is too slow to be chosen. */
	constexpr double CLOSE_TO_FASTEST = 0.95;

	/** What a trial measures at least, and all that a baseline does, whose speed isn't known yet. */
	constexpr int MIN_MEASURED_ITERATIONS = 12;

	/** Bounds the time of a trial whose iterations take far longer than the baseline's speed says. */
	constexpr int MAX_MEASURED_ITERATIONS = 200;

	constexpr double MEASURED_SECONDS = 20;

	/** Far longer than a baseline takes even on a slow machine, so only one that hangs reaches it. */
	constexpr double BASELINE_TIME_LIMIT_SECONDS = 30 * 60;

	/** 0 for no speeds. */
	double Median(std::vector<double> speeds);

	/**
 * Whether the candidate beats the current value. Speeds are by round, as many for each.
 * Unset while more rounds are needed.
 */
	std::optional<bool> CandidateWins(std::span<const double> current, std::span<const double> candidate);

	bool FinalCheckPasses(std::span<const double> original, std::span<const double> tuned);

	/**
 * The current count when it's nearly as fast as the fastest, else the smallest count that is.
 * speeds holds each count's trials; current must be one of them.
 */
	int ChooseArenas(const std::map<int, std::vector<double>>& speeds, int current);

	/** Enough iterations for every arena to leave its fresh start behind. */
	int WarmupIterations(double stepsPerArena);

	/**
	 * Enough iterations to measure for about MEASURED_SECONDS at the baseline's speed,
	 * because the clock speeds that the power and heat of a setting allow take seconds to settle.
	 */
	int MeasuredIterations(double sps, int64_t timestepsPerIteration);

	/** The listed counts between the limits, with current added, ascending. */
	std::vector<int> ArenaCandidates(int current, int lowest, int highest);

	/** Micro batch sizes for 1, 2, 4 and 8 passes, rounded up, without repeats, largest first. */
	std::vector<int64_t> MicroBatchCandidates(int64_t batchSize);

	/** Collection Threads values other than current: 0, automatic - 2, physical cores, without two that mean the same size. */
	std::vector<int> ThreadCandidates(const RLGC::CpuCounts& cpu, int current);

	/** Idle Spin Microseconds values other than current. */
	std::vector<int> IdleSpinCandidates(int current);

	/** The CPU counts that a run's collection pool sizes itself from. */
	const RLGC::CpuCounts& UsableCpu(const RLGC::MachineCpuCounts& cpu, bool performanceCoresOnly);

	/** The usual number of trials after the baseline, for the time estimate; 0 when no step can run on this machine. */
	int PlannedTrials(const TuningInputs& inputs);

}
