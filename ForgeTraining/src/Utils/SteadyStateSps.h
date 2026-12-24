#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace RocketForge
{
	/** Accumulates per-iteration timing into steady-state steps-per-second, skipping the first `warmupIterations`. */
	struct SteadyStateSps
	{
		int warmupIterations = 0;

		/** phaseSeconds holds the iteration's "Timing/Phase " metrics; a phase missing from an iteration counts as zero there. */
		void AddIteration(uint64_t timesteps, double collectionSeconds, double consumptionSeconds, const std::map<std::string, double>& phaseSeconds = {});

		int MeasuredIterations() const;

		/** Σ timesteps / Σ (collection + consumption) over the measured iterations. */
		double OverallSps() const;

		/** Σ timesteps / Σ collection over the measured iterations. */
		double CollectionSps() const;

		/** Σ timesteps / Σ consumption over the measured iterations. */
		double ConsumptionSps() const;

		/** Mean seconds per measured iteration of each phase metric. */
		std::map<std::string, double> MeanPhaseSeconds() const;

		/** One line of totals, then one line per phase when any were recorded. */
		std::string Summary() const;

	private:
		int _iterationsSeen = 0;
		int _measuredIterations = 0;
		uint64_t _timesteps = 0;
		double _collectionSeconds = 0;
		double _consumptionSeconds = 0;
		std::map<std::string, double> _phaseSeconds;
	};
}
