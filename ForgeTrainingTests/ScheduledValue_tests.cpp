#include <gtest/gtest.h>

#include <GigaLearnCPP/PPO/PPOLearnerConfig.h>
#include <GigaLearnCPP/ScheduledValue.h>

#include <algorithm>
#include <cmath>

namespace {
	void AssertNear(float actual, float expected, float tolerance) {
		ASSERT_TRUE(std::abs(actual - expected) <= tolerance);
	}
}

TEST(ScheduledValue, SineOscillatesAroundTarget) {
	GGL::ScheduledFloat schedule(0.02f, 0.01f, 100);

	AssertNear(schedule.ValueAt(0), 0.02f, 0.000001f);
	AssertNear(schedule.ValueAt(25), 0.03f, 0.000001f);
	AssertNear(schedule.ValueAt(50), 0.02f, 0.000001f);
	AssertNear(schedule.ValueAt(75), 0.01f, 0.000001f);
	AssertNear(schedule.ValueAt(100), 0.02f, 0.000001f);
}

TEST(ScheduledValue, MinMaxComesFromTargetAndAmplitude) {
	GGL::ScheduledFloat schedule(0.02f, 0.01f, 100);

	AssertNear(schedule.MinValue(), 0.01f, 0.000001f);
	AssertNear(schedule.MaxValue(), 0.03f, 0.000001f);
}

TEST(ScheduledValue, AssignmentFromConfiguredScheduleReadsAsTarget) {
	GGL::ScheduledFloat source;
	source.target = 0.02f;
	source.amplitude = 0.01f;
	source.period = 100;

	GGL::ScheduledFloat assigned = 0.f;
	assigned = source;

	AssertNear((float)assigned, 0.02f, 0.000001f);
	AssertNear(assigned.Update(25), 0.03f, 0.000001f);
}

TEST(ScheduledValue, GetAndResolveReadCachedUpdatedValue) {
	GGL::ScheduledFloat schedule(0.02f, 0.01f, 100);

	schedule.Update(25);

	AssertNear(schedule.Get(), 0.03f, 0.000001f);
	AssertNear((float)schedule, 0.03f, 0.000001f);
	AssertNear(GGL::Resolve(schedule), 0.03f, 0.000001f);
	AssertNear(GGL::Resolve(0.5f), 0.5f, 0.000001f);
}

TEST(ScheduledValue, RampsMoveBetweenTheirEndpointsAndHold) {
	struct Case {
		const char* label;
		GGL::ScheduledFloat ramp;
		uint64_t timestep;
		float expected;
	};

	const GGL::ScheduledFloat exponential = GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::EXPONENTIAL, 1e-4f, 2.5e-5f, 100, 300);
	const GGL::ScheduledFloat linear = GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::LINEAR, 1.f, 0.5f, 0, 100);
	const GGL::ScheduledFloat cosine = GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::COSINE, 1.f, 0.f, 0, 100);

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
	GGL::ScheduledFloat ramp = GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::LINEAR, 1.f, 0.25f, 0, 100);
	AssertNear(ramp.MinValue(), 0.25f, 0.000001f);
	AssertNear(ramp.MaxValue(), 1.f, 0.000001f);
}

TEST(ScheduledValue, ExponentialRampRejectsZeroOrSignChangingEndpoints) {
	ASSERT_FALSE(GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::EXPONENTIAL, 1.f, 0.f, 0, 100).HasValidShapeInputs());
	ASSERT_FALSE(GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::EXPONENTIAL, 1.f, -1.f, 0, 100).HasValidShapeInputs());
	ASSERT_TRUE(GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::EXPONENTIAL, 1.f, 0.25f, 0, 100).HasValidShapeInputs());
	ASSERT_TRUE(GGL::ScheduledFloat(0.02f, 0.01f, 100).HasValidShapeInputs());
}

TEST(ScheduledValue, FloatAssignmentClearsARamp) {
	GGL::ScheduledFloat value = GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::LINEAR, 1.f, 0.5f, 0, 100);
	value = 0.3f;
	ASSERT_FALSE(value.IsScheduled());
	AssertNear(value.ValueAt(50), 0.3f, 0.000001f);
}

TEST(PPOLearnerConfig, LearningRateSchedulesComposeWithWarmStart) {
	GGL::PPOLearnerConfig config = {};
	config.policyLR = GGL::ScheduledFloat::Ramp(GGL::ScheduleShape::LINEAR, 2e-4f, 1e-4f, 0, 100);
	config.criticLR = 1e-4f;

	GGL::EffectiveLearningRates warm = GGL::UpdateLearningRates(config, 100, 0.1f);
	ASSERT_NEAR(warm.policy, 1e-5f, 1e-9f);
	ASSERT_NEAR(warm.critic, 1e-4f, 1e-9f);

	GGL::EffectiveLearningRates settled = GGL::UpdateLearningRates(config, 100, 1.f);
	ASSERT_NEAR(settled.policy, 1e-4f, 1e-9f);
}
