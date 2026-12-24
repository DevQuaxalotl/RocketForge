#include "TuningRules.h"

#include "TrainingSetup/HyperparameterOverrides.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace RocketForge::MachineTuning {

	namespace {
		/** A smaller gain isn't worth a change, and is hard to tell from noise. */
		constexpr double MINIMUM_GAIN = 1.03;

		/** Rounds of one comparison, and of one where the candidate lost a round. */
		constexpr size_t PAIR_ROUNDS = 3;
		constexpr size_t EXTENDED_PAIR_ROUNDS = 5;

		constexpr int FINAL_CHECK_WINS = FINAL_CHECK_ROUNDS - 1;

		/** The current count stays when it reaches this share of the fastest. */
		constexpr double KEEP_CURRENT_ARENAS = 0.97;

		/** Otherwise the smallest count that reaches this share wins. */
		constexpr double SMALLEST_FAST_ARENAS = 0.98;

		constexpr int ARENA_COUNTS[] = {128, 192, 256, 384, 512, 768, 1024, 1536, 2048};
		constexpr int IDLE_SPIN_MICROSECONDS[] = {0, 50, 200};
		constexpr int MICRO_BATCH_PASSES[] = {1, 2, 4, 8};

		/** Every arena starts fresh, and an episode's first steps aren't typical of training. */
		constexpr double WARMUP_STEPS_PER_ARENA = 300;
		constexpr int MINIMUM_WARMUP_ITERATIONS = 5;

		/** CPUs that one of the thread counts to try leaves free for the collection and inference threads. */
		constexpr int SPARE_THREADS = 2;

		int RoundsWon(std::span<const double> current, std::span<const double> candidate) {
			int won = 0;
			for (size_t round = 0; round < current.size(); round++)
				won += candidate[round] > current[round] ? 1 : 0;

			return won;
		}

		bool IsFasterByMinimumGain(std::span<const double> current, std::span<const double> candidate) {
			return Median({candidate.begin(), candidate.end()}) >= Median({current.begin(), current.end()}) * MINIMUM_GAIN;
		}

		int64_t DividedRoundedUp(int64_t value, int64_t divisor) {
			return (value + divisor - 1) / divisor;
		}
	}

	double Median(std::vector<double> speeds) {
		if (speeds.empty())
			return 0;

		std::ranges::sort(speeds);
		const size_t middle = speeds.size() / 2;
		return speeds.size() % 2 == 1 ? speeds[middle] : (speeds[middle - 1] + speeds[middle]) / 2;
	}

	std::optional<bool> CandidateWins(std::span<const double> current, std::span<const double> candidate) {
		const size_t rounds = current.size();
		const int lost = (int)rounds - RoundsWon(current, candidate);

		// Two lost rounds already rule out four of five.
		if (lost >= 2)
			return false;

		const bool canDecide = rounds == PAIR_ROUNDS || rounds >= EXTENDED_PAIR_ROUNDS;
		if (!canDecide)
			return std::nullopt;

		if (!IsFasterByMinimumGain(current, candidate))
			return false;

		const bool needsMoreRounds = lost > 0 && rounds < EXTENDED_PAIR_ROUNDS;
		return needsMoreRounds ? std::nullopt : std::optional(true);
	}

	bool FinalCheckPasses(std::span<const double> original, std::span<const double> tuned) {
		return RoundsWon(original, tuned) >= FINAL_CHECK_WINS && IsFasterByMinimumGain(original, tuned);
	}

	int ChooseArenas(const std::map<int, std::vector<double>>& speeds, int current) {
		double fastest = 0;
		for (const auto& [count, countSpeeds] : speeds)
			fastest = std::max(fastest, Median(countSpeeds));

		if (Median(speeds.at(current)) >= fastest * KEEP_CURRENT_ARENAS)
			return current;

		const auto isFast = [fastest](const auto& entry) { return Median(entry.second) >= fastest * SMALLEST_FAST_ARENAS; };
		return std::ranges::find_if(speeds, isFast)->first;
	}

	int WarmupIterations(double stepsPerArena) {
		if (stepsPerArena <= 0)
			return MINIMUM_WARMUP_ITERATIONS;

		return std::max(MINIMUM_WARMUP_ITERATIONS, (int)std::ceil(WARMUP_STEPS_PER_ARENA / stepsPerArena));
	}

	std::vector<int> ArenaCandidates(int current, int lowest, int highest) {
		std::set<int> counts = {current};

		for (const int count : ARENA_COUNTS) {
			if (count >= lowest && count <= highest)
				counts.insert(count);
		}

		return {counts.begin(), counts.end()};
	}

	std::vector<int64_t> MicroBatchCandidates(int64_t batchSize) {
		std::vector<int64_t> sizes;

		for (const int passes : MICRO_BATCH_PASSES) {
			const int64_t rows = DividedRoundedUp(batchSize, passes);
			if (sizes.empty() || rows < sizes.back())
				sizes.push_back(rows);
		}

		return sizes;
	}

	std::vector<int> ThreadCandidates(const RLGC::CpuCounts& cpu, int current) {
		const auto sizeOf = [&cpu](int threads) { return threads == 0 ? cpu.automaticThreads : threads; };
		std::set<int> seenSizes = {sizeOf(current)};
		std::vector<int> candidates;

		const int automatic = 0;

		for (const int threads : {automatic, cpu.automaticThreads - SPARE_THREADS, cpu.physicalCores}) {
			if (threads >= 0 && sizeOf(threads) > 0 && seenSizes.insert(sizeOf(threads)).second)
				candidates.push_back(threads);
		}

		return candidates;
	}

	std::vector<int> IdleSpinCandidates(int current) {
		std::vector<int> candidates;

		for (const int microseconds : IDLE_SPIN_MICROSECONDS) {
			if (microseconds != current)
				candidates.push_back(microseconds);
		}

		return candidates;
	}

	const RLGC::CpuCounts& UsableCpu(const RLGC::MachineCpuCounts& cpu, bool performanceCoresOnly) {
		return performanceCoresOnly && cpu.hybrid ? cpu.performanceCores : cpu.allCores;
	}

	int MeasuredIterations(double sps, int64_t timestepsPerIteration) {
		if (sps <= 0 || timestepsPerIteration <= 0)
			return MIN_MEASURED_ITERATIONS;

		const double iterations = std::ceil(MEASURED_SECONDS * sps / (double)timestepsPerIteration);
		return (int)std::clamp(iterations, (double)MIN_MEASURED_ITERATIONS, (double)MAX_MEASURED_ITERATIONS);
	}

	int PlannedTrials(const TuningInputs& inputs) {
		constexpr int PAIR_TRIALS = 2 * (int)PAIR_ROUNDS;

		/** Arena counts that are usually close enough to the fastest to run again. */
		constexpr int CLOSE_ARENA_COUNTS = 4;

		/** A count and its two neighbors. */
		constexpr int NEIGHBORHOOD = 3;

		const RocketForge::ProcessSettings current = RocketForge::ReadProcessSettings(inputs.machineSettings);
		int trials = 0;

		if (inputs.tuned.contains(TunableSetting::PerformanceCoresOnly) && inputs.cpu.hybrid)
			trials += PAIR_TRIALS;

		if (inputs.tuned.contains(TunableSetting::CollectionThreads)) {
			const RLGC::CpuCounts& cpu = UsableCpu(inputs.cpu, current.performanceCoresOnly);
			trials += PAIR_TRIALS * (int)ThreadCandidates(cpu, current.collectionThreads).size();
		}

		if (inputs.tuned.contains(TunableSetting::IdleSpinMicroseconds))
			trials += PAIR_TRIALS * (int)IdleSpinCandidates(current.idleSpinMicroseconds).size();

		if (inputs.tuned.contains(TunableSetting::Games)) {
			const int highest =
				inputs.maxArenas.value_or(HighestArenas(inputs.arenas, inputs.estimatedStepsPerArena, inputs.gaeLookaheadSteps));
			const int counts = (int)ArenaCandidates(inputs.arenas, inputs.lowestArenas, highest).size();
			if (counts > 1)
				trials +=
					counts + (ARENA_ROUNDS - 1) * std::min(counts, CLOSE_ARENA_COUNTS) + ARENA_ROUNDS * std::min(counts, NEIGHBORHOOD);
		}

		if (inputs.tuned.contains(TunableSetting::MicroBatchSize) && inputs.usesCuda) {
			const std::vector<int64_t> sizes = MicroBatchCandidates(inputs.batchSize);
			trials += PAIR_TRIALS * (int)(sizes.size() - std::ranges::count(sizes, inputs.microBatchSize));
		}

		// The final check runs only after a step that can find something faster.
		return trials == 0 ? 0 : trials + 2 * FINAL_CHECK_ROUNDS;
	}

}
