#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace RocketForge {
	/** Every this many iterations, the console also prints the metrics that move slowly or only matter when tuning. */
	inline constexpr uint64_t PERIODIC_METRICS_INTERVAL = 10;

	/** Whether the console prints the periodic metrics for this iteration: the first of a run, then every interval after it. */
	bool IsPeriodicMetricsIteration(uint64_t iteration);

	/**
	 * The rows the console prints for one iteration, for Report::Display.
	 * A leading '-' indents a row and an empty string is a blank line, with blank lines never stacked or at either end.
	 * The report itself, which Weights & Biases and the GUI dashboard read, always holds every metric.
	 */
	std::vector<std::string> ConsoleMetricKeys(bool includePeriodic);

	/**
	 * The rows the console prints for a transfer iteration, in print order.
	 * It leaves out the Transfer/Matches/* rows, which the runtime appends when the report holds them.
	 * Report::Display skips keys the report lacks, so a listed key may be absent on some iterations.
	 */
	std::vector<std::string> TransferConsoleMetricKeys();

	/**
	 * Whether the console prints this metric only on periodic iterations. Leading dashes are ignored; unknown keys are not periodic.
	 * The GUI dashboard reads its cards from the printed lines, so a metric it reads must never be periodic.
	 */
	bool IsPeriodicConsoleMetric(const std::string& key);
}
