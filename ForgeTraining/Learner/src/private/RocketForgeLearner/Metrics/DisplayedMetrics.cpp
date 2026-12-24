#include <RocketForgeLearner/Metrics/DisplayedMetrics.h>

#include <algorithm>

namespace {
	struct DisplayedMetric {
		std::string key;
		bool periodic = false;
	};

	inline constexpr bool PERIODIC = true;

	// In print order.
	// Metrics the report holds but this list omits (Debug/*, Opponents/*, Goal Replay/*)
	// reach only Weights & Biases and the GUI dashboard.
	const std::vector<DisplayedMetric>& DisplayedMetrics() {
		static const std::vector<DisplayedMetric> rows = {
			{"Rewards/Average Step Reward"},
			{"Gameplay/Episode Length"},
			{""},
			{"Critic/Mean Absolute Advantage"},
			{"Critic/Mean Absolute Return"},
			{"Critic/Mean Absolute Value Target"},
			{"Critic/Returns STD"},
			{"Rewards/Clipped Reward Portion"},
			{""},
			{"Policy/Entropy"},
			{"Policy/Loss"},
			{"Policy/Entropy Bonus Ratio", PERIODIC},
			{"Policy/Entropy Coefficient 1v1", PERIODIC},
			{"Policy/Entropy Coefficient 2v2", PERIODIC},
			{"Policy/Entropy Coefficient 3v3", PERIODIC},
			{"Entropy Controller/Coefficient 1v1", PERIODIC},
			{"-Entropy Controller/Decision 1v1", PERIODIC},
			{"-Entropy Controller/Next Coefficient 1v1", PERIODIC},
			{"-Entropy Controller/Gated 1v1", PERIODIC},
			{"Entropy Controller/Coefficient 2v2", PERIODIC},
			{"-Entropy Controller/Decision 2v2", PERIODIC},
			{"-Entropy Controller/Next Coefficient 2v2", PERIODIC},
			{"-Entropy Controller/Gated 2v2", PERIODIC},
			{"Entropy Controller/Coefficient 3v3", PERIODIC},
			{"-Entropy Controller/Decision 3v3", PERIODIC},
			{"-Entropy Controller/Next Coefficient 3v3", PERIODIC},
			{"-Entropy Controller/Gated 3v3", PERIODIC},
			{"Critic/Loss"},
			{"Critic/Twin Disagreement", PERIODIC},
			{"Goal Critic/Loss", PERIODIC},
			{"-Goal Critic/Blend Beta", PERIODIC},
			{"-Goal Critic/Blend Scale", PERIODIC},
			{"-Goal Critic/Value-Outcome Correlation", PERIODIC},
			{"-Goal Critic/Advantage-Outcome Correlation", PERIODIC},
			{"-Goal Critic/Outcome Rows Share", PERIODIC},
			{"-Goal Critic/Zero-Sum Corrected Share", PERIODIC},
			{"Policy/Guiding Loss", PERIODIC},
			{"Optimizer/Fisher Penalty", PERIODIC},
			{"-Optimizer/Fisher Grad Share", PERIODIC},
			{"-Optimizer/Fisher Coefficient", PERIODIC},
			{"-Optimizer/Fisher Max Channel KL", PERIODIC},
			{"Reach/Aux Loss", PERIODIC},
			{"-Reach/Car Accuracy", PERIODIC},
			{"-Reach/Ball Accuracy", PERIODIC},
			{"-Reach/Coupling", PERIODIC},
			{"-Reach/Policy Aux Loss", PERIODIC},
			{"-Reach/Critic Aux Loss", PERIODIC},
			{"-Reach/Policy Grad Share", PERIODIC},
			{"-Reach/Policy Full Grad Share", PERIODIC},
			{"-Reach/Critic Grad Share", PERIODIC},
			{"-Reach/Critic Full Grad Share", PERIODIC},
			{"SIL/Loss", PERIODIC},
			{"-SIL/Frac", PERIODIC},
			{"-SIL/Gate Uses Hpos", PERIODIC},
			{"Policy/KL Divergence"},
			{"Policy/Clip Fraction"},
			{""},
			{"Policy/Update Magnitude"},
			{"Optimizer/Wiener Mean Gain", PERIODIC},
			{"Optimizer/Wiener Max Gain", PERIODIC},
			{"Optimizer/Wiener Gain EffRank", PERIODIC},
			{"Critic/Update Magnitude"},
			{"Policy/Shared Head Update Magnitude"},
			{""},
			{"Progress/Collection Steps Per Second"},
			{"Progress/Consumption Steps Per Second"},
			{"Progress/Steps Per Second"},
			{"-PPG/Policy Phase Steps Per Second", PERIODIC},
			{"-PPG/Auxiliary Phase Steps Per Second", PERIODIC},
			{""},
			{"Timing/Collection Time"},
			{"-Timing/Inference Time"},
			{"-Timing/Env Step Time"},
			{"-Timing/Reward Time"},
			{"Timing/Consumption Time"},
			{"Timing/Iteration Time"},
			{"Timing/Skill Test Time"},
			{""},
			{"Progress/Collected Timesteps"},
			{"Progress/Total Timesteps"},
			{"Progress/Total Iterations"},
			{"Progress/Game Hours"},
			{""},
			{"Skill/Next Run Timestep"},
			{"Skill/Rating 1v1"},
			{"Skill/Rating 2v2"},
			{"Skill/Rating 3v3"}
		};

		return rows;
	}

	std::string WithoutIndent(const std::string& key) {
		return key.substr(std::min(key.find_first_not_of('-'), key.size()));
	}
}

bool RocketForge::IsPeriodicMetricsIteration(uint64_t iteration) {
	return iteration >= 1 && (iteration - 1) % PERIODIC_METRICS_INTERVAL == 0;
}

std::vector<std::string> RocketForge::ConsoleMetricKeys(bool includePeriodic) {
	std::vector<std::string> keys;

	for (const DisplayedMetric& row : DisplayedMetrics()) {
		if (row.periodic && !includePeriodic)
			continue;

		// Dropping a heading's rows must not leave its blank lines behind.
		if (row.key.empty() && (keys.empty() || keys.back().empty()))
			continue;

		keys.push_back(row.key);
	}

	if (!keys.empty() && keys.back().empty())
		keys.pop_back();

	return keys;
}

std::vector<std::string> RocketForge::TransferConsoleMetricKeys() {
	return {
		"Transfer/Learn Accuracy",
		"Transfer/Learn Loss",
		"Transfer/Timesteps",
		"Transfer/Student Episode Probability",
		"Transfer/Student Played Fraction",
		"Transfer/Student Episode Accuracy",
		"Transfer/Student Episode Loss",
		"Optimizer/Fisher Penalty",
		"Optimizer/Fisher Grad Share",
		"Transfer/Optimizer Steps",
		"Transfer/Supervised Rows",
		"Transfer/Skipped Rows",
		"",
		"Progress/Collection Steps Per Second",
		"Progress/Consumption Steps Per Second",
		"Progress/Steps Per Second",
		"",
		"Timing/Collection Time",
		"Timing/Consumption Time",
		"Transfer/Evaluation Time",
		"Timing/Iteration Time",
		"",
		"Transfer/Next Evaluation",
		"Progress/Collected Timesteps",
		"Progress/Total Timesteps",
		"Progress/Total Iterations",
		"Progress/Game Hours"
	};
}

bool RocketForge::IsPeriodicConsoleMetric(const std::string& key) {
	const std::string bare = WithoutIndent(key);

	return std::any_of(DisplayedMetrics().begin(), DisplayedMetrics().end(), [&](const DisplayedMetric& row) {
		return row.periodic && WithoutIndent(row.key) == bare;
	});
}
