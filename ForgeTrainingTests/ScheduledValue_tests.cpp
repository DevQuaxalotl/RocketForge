#include <gtest/gtest.h>

#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeLearner/Training/ScheduledValue.h>

#include <algorithm>
#include <cmath>

namespace {
	void AssertNear(float actual, float expected, float tolerance) {
		ASSERT_TRUE(std::abs(actual - expected) <= tolerance);
	}
}

TEST(ScheduledValue, SineOscillatesAroundTarget) {
	RocketForge::ScheduledFloat schedule(0.02f, 0.01f, 100);

	AssertNear(schedule.ValueAt(0), 0.02f, 0.000001f);
	AssertNear(schedule.ValueAt(25), 0.03f, 0.000001f);
	AssertNear(schedule.ValueAt(50), 0.02f, 0.000001f);
	AssertNear(schedule.ValueAt(75), 0.01f, 0.000001f);
	AssertNear(schedule.ValueAt(100), 0.02f, 0.000001f);
}

TEST(ScheduledValue, MinMaxComesFromTargetAndAmplitude) {
	RocketForge::ScheduledFloat schedule(0.02f, 0.01f, 100);

	AssertNear(schedule.MinValue(), 0.01f, 0.000001f);
	AssertNear(schedule.MaxValue(), 0.03f, 0.000001f);
}

TEST(ScheduledValue, AssignmentFromConfiguredScheduleReadsAsTarget) {
	RocketForge::ScheduledFloat source;
	source.target = 0.02f;
	source.amplitude = 0.01f;
	source.period = 100;

	RocketForge::ScheduledFloat assigned = 0.f;
	assigned = source;

	AssertNear((float)assigned, 0.02f, 0.000001f);
	AssertNear(assigned.Update(25), 0.03f, 0.000001f);
}

TEST(ScheduledValue, GetReadsCachedUpdatedValue) {
	RocketForge::ScheduledFloat schedule(0.02f, 0.01f, 100);

	schedule.Update(25);

	AssertNear(schedule.Get(), 0.03f, 0.000001f);
	AssertNear((float)schedule, 0.03f, 0.000001f);
}

TEST(ScheduledValue, RampsMoveBetweenTheirEndpointsAndHold) {
	struct Case {
		const char* label;
		RocketForge::ScheduledFloat ramp;
		uint64_t timestep;
		float expected;
	};

	const RocketForge::ScheduledFloat exponential =
		RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 1e-4f, 2.5e-5f, 100, 300);
	const RocketForge::ScheduledFloat linear = RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::LINEAR, 1.f, 0.5f, 0, 100);
	const RocketForge::ScheduledFloat cosine = RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::COSINE, 1.f, 0.f, 0, 100);

	const Case cases[] = {
		{ "exponential before start", exponential, 0, 1e-4f },
		{ "exponential at start", exponential, 100, 1e-4f },
		{ "exponential midpoint", exponential, 200, 5e-5f },
		{ "exponential at end", exponential, 300, 2.5e-5f },
		{ "exponential after end", exponential, 1000, 2.5e-5f },
		{ "linear midpoint", linear, 50, 0.75f },
		{ "linear at end", linear, 100, 0.5f },
		{ "linear after end", linear, 500, 0.5f },
		{ "cosine quarter", cosine, 25, 0.853553f },
		{ "cosine midpoint", cosine, 50, 0.5f },
		{ "cosine at end", cosine, 100, 0.f },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		const float rampScale = std::max(std::abs(testCase.ramp.MinValue()), std::abs(testCase.ramp.MaxValue()));
		const float tolerance = 1e-6f * rampScale;
		ASSERT_NEAR(testCase.ramp.ValueAt(testCase.timestep), testCase.expected, tolerance);
	}
}

TEST(ScheduledValue, RampMinMaxAreItsEndpoints) {
	RocketForge::ScheduledFloat ramp = RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::LINEAR, 1.f, 0.25f, 0, 100);
	AssertNear(ramp.MinValue(), 0.25f, 0.000001f);
	AssertNear(ramp.MaxValue(), 1.f, 0.000001f);
}

TEST(ScheduledValue, ExponentialRampRejectsZeroOrSignChangingEndpoints) {
	ASSERT_FALSE(RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 1.f, 0.f, 0, 100).HasValidShapeInputs());
	ASSERT_FALSE(RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 1.f, -1.f, 0, 100).HasValidShapeInputs());
	ASSERT_TRUE(RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 1.f, 0.25f, 0, 100).HasValidShapeInputs());
	ASSERT_TRUE(RocketForge::ScheduledFloat(0.02f, 0.01f, 100).HasValidShapeInputs());
}

TEST(ScheduledValue, ValidationRejectsSchedulesThatCannotRun) {
	struct Case {
		const char* label;
		RocketForge::ScheduledFloat schedule;
		bool valid;
	};

	const Case cases[] = {
		{"constant", RocketForge::ScheduledFloat(0.02f), true},
		{"sine", RocketForge::ScheduledFloat(0.02f, 0.01f, 100), true},
		{"sine without a period", RocketForge::ScheduledFloat(0.02f, 0.01f, 0), false},
		{"ramp", RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::LINEAR, 1.f, 0.5f, 0, 100), true},
		{"ramp ending before it starts", RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::LINEAR, 1.f, 0.5f, 100, 50), false},
		{"non-finite target", RocketForge::ScheduledFloat(std::nanf("")), false},
		{"exponential ramp through zero",
		 RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 1.f, -1.f, 0, 100),
		 false},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		ASSERT_EQ(testCase.schedule.ValidationError() == nullptr, testCase.valid);
	}
}

TEST(ScheduledValue, FloatAssignmentClearsARamp) {
	RocketForge::ScheduledFloat value = RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::LINEAR, 1.f, 0.5f, 0, 100);
	value = 0.3f;
	ASSERT_FALSE(value.IsScheduled());
	AssertNear(value.ValueAt(50), 0.3f, 0.000001f);
}

TEST(LearnerConfig, LearningRateSchedulesComposeWithWarmStart) {
	RocketForge::LearnerConfig config = {};
	config.training.policy.learningRate = RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::LINEAR, 2e-4f, 1e-4f, 0, 100);
	config.training.critic.learningRate = 1e-4f;

	RocketForge::EffectiveLearningRates warm = RocketForge::UpdateLearningRates(config.training, 100, 0.1f);
	ASSERT_NEAR(warm.policy, 1e-5f, 1e-9f);
	ASSERT_NEAR(warm.critic, 1e-4f, 1e-9f);

	RocketForge::EffectiveLearningRates settled = RocketForge::UpdateLearningRates(config.training, 100, 1.f);
	ASSERT_NEAR(settled.policy, 1e-4f, 1e-9f);
}
