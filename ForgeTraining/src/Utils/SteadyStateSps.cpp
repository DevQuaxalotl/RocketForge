#include "SteadyStateSps.h"

#include <RocketForgeLearner/Metrics/Report.h>

#include <cmath>
#include <iomanip>
#include <sstream>

namespace
{
	double SafeRate(uint64_t timesteps, double seconds)
	{
		return seconds > 0 ? timesteps / seconds : 0;
	}
}

void RocketForge::SteadyStateSps::AddIteration(
	uint64_t timesteps,
	double collectionSeconds,
	double consumptionSeconds,
	const std::map<std::string, double>& phaseSeconds)
{
	_iterationsSeen++;
	if (_iterationsSeen <= warmupIterations)
		return;

	_measuredIterations++;
	_timesteps += timesteps;
	_collectionSeconds += collectionSeconds;
	_consumptionSeconds += consumptionSeconds;
	for (const auto& [name, seconds] : phaseSeconds)
		_phaseSeconds[name] += seconds;
}

std::map<std::string, double> RocketForge::SteadyStateSps::MeanPhaseSeconds() const
{
	std::map<std::string, double> means;
	if (_measuredIterations == 0)
		return means;

	for (const auto& [name, seconds] : _phaseSeconds)
		means[name] = seconds / _measuredIterations;
	return means;
}

int RocketForge::SteadyStateSps::MeasuredIterations() const
{
	return _measuredIterations;
}

double RocketForge::SteadyStateSps::OverallSps() const
{
	return SafeRate(_timesteps, _collectionSeconds + _consumptionSeconds);
}

double RocketForge::SteadyStateSps::CollectionSps() const
{
	return SafeRate(_timesteps, _collectionSeconds);
}

double RocketForge::SteadyStateSps::ConsumptionSps() const
{
	return SafeRate(_timesteps, _consumptionSeconds);
}

std::string RocketForge::SteadyStateSps::Summary() const
{
	std::ostringstream summary;
	if (_measuredIterations == 0) {
		summary << "Steady state: no measured iterations (" << warmupIterations << " warmup)";
		return summary.str();
	}

	const double totalSeconds = _collectionSeconds + _consumptionSeconds;
	const double collectionPercent = totalSeconds > 0 ? 100.0 * _collectionSeconds / totalSeconds : 0;

	summary << "Steady state (" << _measuredIterations << " iterations after " << warmupIterations << " warmup): overall "
			<< std::llround(OverallSps()) << " SPS, collection " << std::llround(CollectionSps()) << " SPS, consumption "
			<< std::llround(ConsumptionSps()) << " SPS, collection " << std::llround(collectionPercent) << "% of time";

	const std::string phasePrefix = RocketForge::PHASE_TIME_METRIC_PREFIX;
	for (const auto& [name, meanSeconds] : MeanPhaseSeconds()) {
		const std::string label = name.starts_with(phasePrefix) ? name.substr(phasePrefix.size()) : name;
		const double consumptionPercent = _consumptionSeconds > 0 ? 100.0 * meanSeconds * _measuredIterations / _consumptionSeconds : 0;

		summary << "\n  " << label << ": " << std::fixed << std::setprecision(1) << meanSeconds * 1000.0 << " ms per iteration ("
				<< std::llround(consumptionPercent) << "% of consumption)";
	}

	return summary.str();
}
