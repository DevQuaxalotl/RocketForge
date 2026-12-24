#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace RocketForge {

	/** Fractions from 0 to 1; unset when the reading isn't available. */
	struct MachineLoad {
		std::optional<double> cpu;
		std::optional<double> memory;

		/** The GPU that training uses, which is CUDA's first device. */
		std::optional<double> gpu;
		std::optional<double> gpuMemory;
		std::string gpuName;
		uint64_t gpuMemoryBytes = 0;
	};

	/** Measures for the given time. Returns early when stopRequested returns true. */
	MachineLoad MeasureMachineLoad(std::chrono::milliseconds duration, const std::function<bool()>& stopRequested = {});

	/** One message per reading above its limit; empty when the machine is idle enough to benchmark on. */
	std::vector<std::string> DescribeHighLoad(const MachineLoad& load);

	/** "CPU 4%, GPU 3%, memory 41%, GPU memory 14%", or "..., GPU load wasn't checked". */
	std::string FormatMachineLoad(const MachineLoad& load);

	/** Busy fraction between two readings of /proc/stat's first line; unset when they don't parse or no time passed. */
	std::optional<double> CpuLoadBetween(const std::string& earlierStat, const std::string& laterStat);

	/** Used fraction from /proc/meminfo: 1 - MemAvailable / MemTotal. Unset when either is missing. */
	std::optional<double> MemoryLoadFrom(const std::string& meminfo);
}
