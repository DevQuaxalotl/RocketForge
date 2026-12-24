#pragma once

#include "TuningSearch.h"

#include <filesystem>
#include <string>
#include <vector>

namespace RocketForge::MachineTuning {

	/**
	 * Runs this program with the given training-benchmark arguments, which must write their result to resultPath.
	 * The process ends at the trial's time limit, or when a stop is requested.
	 * A failed start, exit code or result comes back as TrialEnd::Failed.
	 */
	TrialOutcome RunTrialProcess(const Trial& trial, const std::vector<std::string>& arguments, const std::filesystem::path& resultPath);

}
