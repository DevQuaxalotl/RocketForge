#include <gtest/gtest.h>

#include <RocketForgeLearner/Metrics/DisplayedMetrics.h>
#include <RocketForgeLearner/Metrics/Report.h>

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace RocketForge;

namespace {

	bool Contains(const std::vector<std::string>& keys, const std::string& key) {
		return std::find(keys.begin(), keys.end(), key) != keys.end();
	}

	bool AnyStartsWith(const std::vector<std::string>& keys, const std::string& prefix) {
		return std::any_of(keys.begin(), keys.end(), [&](const std::string& key) { return key.find(prefix) != std::string::npos; });
	}

}

TEST(DisplayedMetrics, FirstIterationAndEveryTenthAfterAreTheInterval) {
	struct Case {
		uint64_t iteration;
		bool periodic;
	};

	for (const Case& testCase :
		 {Case{1, true}, Case{11, true}, Case{21, true}, Case{2, false}, Case{10, false}, Case{12, false}, Case{20, false}}) {
		SCOPED_TRACE(testCase.iteration);

		EXPECT_EQ(IsPeriodicMetricsIteration(testCase.iteration), testCase.periodic);
	}
}

TEST(DisplayedMetrics, EveryIterationRowsAlwaysPrint) {
	for (const bool includePeriodic : {false, true}) {
		SCOPED_TRACE(includePeriodic);
		const std::vector<std::string> keys = ConsoleMetricKeys(includePeriodic);

		for (const char* key :
			 {"Rewards/Average Step Reward",
			  "Progress/Total Iterations",
			  "Progress/Game Hours",
			  "Skill/Rating 1v1",
			  "-Timing/Env Step Time",
			  "Policy/Loss"})
			EXPECT_TRUE(Contains(keys, key)) << key;
	}
}

TEST(DisplayedMetrics, PeriodicRowsPrintOnlyOnPeriodicIterations) {
	const std::vector<std::string> periodic = ConsoleMetricKeys(true);
	const std::vector<std::string> quiet = ConsoleMetricKeys(false);

	for (const char* key : {"Entropy Controller/Coefficient 1v1", "-SIL/Frac", "-PPG/Policy Phase Steps Per Second"}) {
		EXPECT_TRUE(Contains(periodic, key)) << key;
		EXPECT_FALSE(Contains(quiet, key)) << key;
	}
}

TEST(DisplayedMetrics, UnprintedRowsNeverPrint) {
	for (const bool includePeriodic : {false, true}) {
		SCOPED_TRACE(includePeriodic);
		const std::vector<std::string> keys = ConsoleMetricKeys(includePeriodic);

		for (const char* prefix : {"Debug/", "Opponents/", "Goal Replay/"})
			EXPECT_FALSE(AnyStartsWith(keys, prefix)) << prefix;
	}
}

TEST(DisplayedMetrics, BlankLinesNeverStackOrLead) {
	for (const bool includePeriodic : {false, true}) {
		SCOPED_TRACE(includePeriodic);
		const std::vector<std::string> keys = ConsoleMetricKeys(includePeriodic);

		ASSERT_FALSE(keys.empty());
		EXPECT_FALSE(keys.front().empty());
		EXPECT_FALSE(keys.back().empty());

		for (size_t index = 1; index < keys.size(); index++)
			EXPECT_FALSE(keys[index].empty() && keys[index - 1].empty()) << "at row " << index;
	}
}

TEST(DisplayedMetrics, PeriodicRowsAreHiddenBetweenPrints) {
	Report report;
	report["Entropy Controller/Coefficient 1v1"] = 1.0;
	report["Rewards/Average Step Reward"] = 2.0;

	std::ostringstream text;
	std::streambuf* original = std::cout.rdbuf(text.rdbuf());
	report.Display(ConsoleMetricKeys(false));
	std::cout.rdbuf(original);

	EXPECT_NE(text.str().find("Rewards/Average Step Reward"), std::string::npos);
	EXPECT_EQ(text.str().find("Entropy Controller"), std::string::npos);
}

TEST(TransferConsoleMetricKeys, ListsTimingAndNextEvaluation) {
	const std::vector<std::string> keys = TransferConsoleMetricKeys();

	for (const char* key :
		 {"Timing/Collection Time",
		  "Timing/Consumption Time",
		  "Timing/Iteration Time",
		  "Transfer/Evaluation Time",
		  "Transfer/Next Evaluation",
		  "Progress/Collection Steps Per Second",
		  "Progress/Consumption Steps Per Second",
		  "Progress/Steps Per Second",
		  "Progress/Game Hours"})
		EXPECT_EQ(std::count(keys.begin(), keys.end(), key), 1) << key;

	ASSERT_FALSE(keys.empty());
	EXPECT_FALSE(keys.front().empty());
	EXPECT_FALSE(keys.back().empty());

	for (size_t index = 1; index < keys.size(); index++)
		EXPECT_FALSE(keys[index].empty() && keys[index - 1].empty()) << "at row " << index;

	EXPECT_FALSE(AnyStartsWith(keys, "Transfer/Matches/"));
}

TEST(DisplayedMetrics, PeriodicLookupIgnoresIndentDashes) {
	EXPECT_TRUE(IsPeriodicConsoleMetric("Entropy Controller/Decision 1v1"));
	EXPECT_TRUE(IsPeriodicConsoleMetric("-Entropy Controller/Decision 1v1"));
	EXPECT_FALSE(IsPeriodicConsoleMetric("Rewards/Average Step Reward"));
	EXPECT_FALSE(IsPeriodicConsoleMetric("No Such Key"));
}
