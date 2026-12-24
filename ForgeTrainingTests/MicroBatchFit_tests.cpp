#include <gtest/gtest.h>

#include <RocketForgeLearner/Training/MicroBatchFit.h>

using namespace RocketForge;

TEST(MicroBatchFit, NeverRaisesAndRespectsStepAndFloor) {
	struct Case {
		const char* label;
		double availableBytes;
		double bytesPerRow;
		int64_t current;
		int64_t expected;
	};

	constexpr double USABLE = 0.5;
	const Case cases[] = {
		{"ample memory keeps the current rows", 1e12, 1000, 50000, 50000},
		{"tight memory rounds down to the step", 4000.0 * 1000 / USABLE, 1000, 50000, 3840},
		{"an exact step stays", 4096.0 * 1000 / USABLE, 1000, 50000, 4096},
		{"tiny memory floors at the minimum", 1000, 1000, 50000, MIN_FITTED_MICRO_BATCH},
		{"the floor never raises a smaller current", 1000, 1000, 300, 300},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		EXPECT_EQ(FitMicroBatchRows(testCase.availableBytes, testCase.bytesPerRow, testCase.current, USABLE), testCase.expected);
	}
}

TEST(MicroBatchFit, MeasuredBytesPerRowUsesThePeakAboveTheBase) {
	EXPECT_DOUBLE_EQ(MeasuredBytesPerRow(5000, 1000, 4), 1000);
	EXPECT_DOUBLE_EQ(MeasuredBytesPerRow(1000, 1000, 4), 1);
	EXPECT_DOUBLE_EQ(MeasuredBytesPerRow(500, 1000, 4), 1);
	EXPECT_DOUBLE_EQ(MeasuredBytesPerRow(5000, 1000, 0), 4000);
}
