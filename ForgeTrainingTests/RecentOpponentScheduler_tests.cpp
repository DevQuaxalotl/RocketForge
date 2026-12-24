#include <gtest/gtest.h>

#include <RocketForgeLearner/Opponents/OpponentCohort.h>
#include <RocketForgeLearner/Opponents/OpponentSlots.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <vector>

namespace {
	bool Near(float actual, float expected, float tolerance = 1e-5f)
	{
		return std::abs(actual - expected) <= tolerance;
	}
}

TEST(OpponentSampleTracker, BoundsHistoricalSampleWeight)
{
	RocketForge::OpponentSampleTracker tracker(0.15f, 100);

	tracker.AddSamples(100, 100);
	tracker.AddSamples(0, 100);
	ASSERT_TRUE(Near(tracker.GetSampleFraction(), 0.5f));

	tracker.AddSamples(0, 100);
	ASSERT_TRUE(Near(tracker.GetSampleFraction(), 0.25f));
}

namespace {
	RocketForge::PolicyVersionKey Version(uint64_t timesteps) {
		return { "test", timesteps };
	}
}

TEST(RecentOpponentScheduler, StackStartsWithRandomSelectableVersions)
{
	bool observedCohortWithoutNewest = false;
	for (uint64_t seed = 0; seed < 100; seed++) {
		RocketForge::RecentOpponentStack stack(3, 100, seed);
		stack.Update({ Version(10), Version(20), Version(30), Version(40) }, {}, 0);
		ASSERT_EQ(stack.GetSelectable().size(), (size_t)3);
		ASSERT_FALSE(stack.GetDraining().has_value());
		observedCohortWithoutNewest = observedCohortWithoutNewest
			|| std::find(stack.GetSelectable().begin(), stack.GetSelectable().end(), Version(40))
				== stack.GetSelectable().end();
	}
	ASSERT_TRUE(observedCohortWithoutNewest);
}

TEST(RecentOpponentScheduler, StackWaitsForDrainBeforeNextRotation)
{
	const std::vector<RocketForge::PolicyVersionKey> versions = {Version(10), Version(20), Version(30), Version(40), Version(50)};
	RocketForge::RecentOpponentStack stack(3, 100, 5);
	stack.Update(versions, {}, 0);
	std::map<RocketForge::PolicyVersionKey, int> active;
	for (const RocketForge::PolicyVersionKey& version : stack.GetSelectable())
		active[version] = 1;
	stack.Update(versions, active, 100);

	ASSERT_TRUE(stack.GetDraining().has_value());
	const RocketForge::PolicyVersionKey draining = stack.GetDraining().value();
	ASSERT_TRUE(active.contains(draining));
	ASSERT_TRUE(std::find(stack.GetSelectable().begin(), stack.GetSelectable().end(), draining)
		== stack.GetSelectable().end());
	ASSERT_EQ(stack.GetRotationCount(), (uint64_t)1);

	stack.Update(versions, { { draining, 1 } }, 200);
	ASSERT_EQ(stack.GetDraining().value(), draining);
	ASSERT_EQ(stack.GetRotationCount(), (uint64_t)1);
	ASSERT_EQ(stack.GetPendingRotationCount(), (uint64_t)1);

	stack.Update(versions, {}, 200);
	ASSERT_EQ(stack.GetRotationCount(), (uint64_t)2);
}

TEST(RecentOpponentScheduler, StackUsesTimestepRotationBoundaries)
{
	const std::vector<RocketForge::PolicyVersionKey> versions = {Version(10), Version(20), Version(30), Version(40)};
	RocketForge::RecentOpponentStack stack(2, 100, 7);
	stack.Update(versions, {}, 0);
	stack.Update(versions, {}, 99);
	ASSERT_EQ(stack.GetRotationCount(), (uint64_t)0);
	stack.Update(versions, {}, 100);
	ASSERT_EQ(stack.GetRotationCount(), (uint64_t)1);
	ASSERT_EQ(stack.GetNextRotationTimestep(), (uint64_t)200);
}

TEST(RecentOpponentScheduler, StackSelectsEpisodesRandomly)
{
	RocketForge::RecentOpponentStack stack(3, 100, 11);
	stack.Update({ Version(10), Version(20), Version(30) }, {}, 0);
	std::set<RocketForge::PolicyVersionKey> selected;
	for (int i = 0; i < 100; i++)
		selected.insert(stack.SelectForEpisode().value());
	ASSERT_TRUE(selected.size() > 1);
}

TEST(RecentOpponentScheduler, WeightedSlotsShareInferenceAndDrainOnlyAfterTheLastSlotLeaves)
{
	const auto first = Version(10), second = Version(20);
	const std::vector<RocketForge::PolicyVersionKey> versions = {first, second};
	std::map<RocketForge::PolicyVersionKey, double> shares = {{first, 1.0}, {second, 0.0}};
	RocketForge::RecentOpponentStack stack(2, 10, 27);
	stack.Update(versions, {}, 0, &shares);
	ASSERT_EQ(stack.GetSelectable(), (std::vector{ first, first }));

	shares = { { first, 0.0 }, { second, 1.0 } };
	stack.Update(versions, { { first, 1 } }, 10, &shares);
	ASSERT_FALSE(stack.GetDraining());
	for (uint64_t time = 20; !stack.GetDraining() && time <= 1000; time += 10)
		stack.Update(versions, { { first, 1 } }, time, &shares);

	ASSERT_EQ(stack.GetDraining(), first);
	ASSERT_EQ(stack.GetSelectable(), (std::vector{ second, second }));
	ASSERT_EQ(stack.SelectForEpisode(), second);
}

TEST(RecentOpponentScheduler, EpisodeFrequencyTracksTheFullPoolDrawWithOneOrThreeSlots)
{
	const auto hard = Version(1), easy = Version(2), unseen = Version(3);
	const std::vector<RocketForge::PolicyVersionKey> versions = {hard, easy, unseen};
	const std::map<RocketForge::PolicyVersionKey, double> shares = {{hard, 0.72}, {easy, 0.03}, {unseen, 0.25}};
	for (int capacity : { 1, 3 }) {
		SCOPED_TRACE(capacity);
		RocketForge::RecentOpponentStack stack(capacity, 1, 42);
		std::map<RocketForge::PolicyVersionKey, int> selected;
		for (uint64_t step = 0; step < 12000; ++step) {
			stack.Update(versions, {}, step, &shares);
			++selected[stack.SelectForEpisode().value()];
		}

		for (const auto& [version, share] : shares)
			ASSERT_NEAR(selected[version] / 12000.0, share, 0.025);
	}
}

TEST(RecentOpponentScheduler, PfspLeavesSlotsEmptyWhenOnlyTheDrainingVersionIsAvailable) {
	const std::vector<RocketForge::PolicyVersionKey> versions = {Version(10), Version(20)};
	RocketForge::RecentOpponentStack stack(1, 100, 31);
	stack.Update(versions, {}, 0);
	const RocketForge::PolicyVersionKey first = stack.GetSelectable().at(0);
	stack.Update(versions, {{first, 1}}, 100);
	ASSERT_EQ(stack.GetDraining(), first);

	const std::map<RocketForge::PolicyVersionKey, double> shares = {{first, 1.0}};
	stack.Update({first}, {{first, 1}}, 100, &shares);

	ASSERT_TRUE(stack.GetSelectable().empty());
	ASSERT_EQ(stack.GetDraining(), first);
}

TEST(StaticOpponentScheduler, NativeCadenceOnlyInfersAtBoundary)
{
	int cadenceStep = 0;
	ASSERT_TRUE(RocketForge::ShouldInferStaticOpponentAction(cadenceStep));

	cadenceStep = RocketForge::AdvanceStaticOpponentCadence(cadenceStep, 2);
	ASSERT_FALSE(RocketForge::ShouldInferStaticOpponentAction(cadenceStep));

	cadenceStep = RocketForge::AdvanceStaticOpponentCadence(cadenceStep, 2);
	ASSERT_TRUE(RocketForge::ShouldInferStaticOpponentAction(cadenceStep));
}

TEST(StaticOpponentScheduler, CohortIsBoundedAndPreservesModeCoverage)
{
	RocketForge::StaticOpponentCohort cohort({{0, 1}, {1, 2}, {2, 3}, {3, 1}, {4, 3}}, 3, 100, 29);
	cohort.Update({}, 0);

	ASSERT_EQ(cohort.GetSelectable().size(), (size_t)3);
	ASSERT_TRUE(cohort.HasCompatibleVersion(1));
	ASSERT_TRUE(cohort.HasCompatibleVersion(2));
	ASSERT_TRUE(cohort.HasCompatibleVersion(3));
	ASSERT_FALSE(cohort.GetDraining().has_value());
}

TEST(StaticOpponentScheduler, WaitsForRemovedPolicyToDrain)
{
	const std::vector<RocketForge::StaticOpponentCandidate> candidates = {{0, 1}, {1, 1}, {2, 3}, {3, 1}, {4, 1}};
	RocketForge::StaticOpponentCohort cohort(candidates, 3, 100, 13);
	cohort.Update({}, 0);
	std::map<int, int> active;
	for (int versionIndex : cohort.GetSelectable())
		active[versionIndex] = 1;
	cohort.Update(active, 100);

	ASSERT_TRUE(cohort.GetDraining().has_value());
	const int draining = cohort.GetDraining().value();
	ASSERT_TRUE(active.contains(draining));
	ASSERT_TRUE(std::find(cohort.GetSelectable().begin(), cohort.GetSelectable().end(), draining)
		== cohort.GetSelectable().end());
	ASSERT_EQ(cohort.GetRotationCount(), (uint64_t)1);
	ASSERT_TRUE(cohort.HasCompatibleVersion(3));

	cohort.Update({{draining, 1}}, 200);
	ASSERT_EQ(cohort.GetRotationCount(), (uint64_t)1);
	ASSERT_EQ(cohort.GetPendingRotationCount(), (uint64_t)1);

	cohort.Update({}, 200);
	ASSERT_EQ(cohort.GetRotationCount(), (uint64_t)2);
}

TEST(StaticOpponentScheduler, SelectsCompatibleEpisodesRandomly)
{
	RocketForge::StaticOpponentCohort cohort({{0, 3}, {1, 1}}, 2, 100, 17);
	cohort.Update({}, 0);
	std::set<int> selected;
	for (int i = 0; i < 100; i++)
		selected.insert(cohort.SelectForEpisode(1).value());
	ASSERT_EQ(selected.size(), (size_t)2);
	ASSERT_EQ(cohort.SelectForEpisode(3).value(), 0);
}

TEST(StaticOpponentScheduler, UsesTimestepRotationBoundaries)
{
	const std::vector<RocketForge::StaticOpponentCandidate> candidates = {{0, 3}, {1, 3}, {2, 3}};
	RocketForge::StaticOpponentCohort cohort(candidates, 2, 100, 19);
	cohort.Update({}, 0);
	cohort.Update({}, 99);
	ASSERT_EQ(cohort.GetRotationCount(), (uint64_t)0);
	cohort.Update({}, 100);
	ASSERT_EQ(cohort.GetRotationCount(), (uint64_t)1);
	ASSERT_EQ(cohort.GetNextRotationTimestep(), (uint64_t)200);
}
