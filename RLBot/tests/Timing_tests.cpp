#include <gtest/gtest.h>
#include "Runtime/RLBotTiming.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace RLGC;
namespace flat = rlbot::flat;

namespace {
    /** For output delays, whose draws the tests check in general rather than one by one. */
    constexpr uint32_t SEED = 7;

    Action Throttle(float throttle) {
        Action action = {};
        action.throttle = throttle;

        return action;
    }

    /** The throttles the game applies on the ticks after the packet of frame, which reports the throttle shown. */
    std::vector<float> UpcomingThrottles(const RLBotSentControls& sent, uint32_t frame, int ticks, int inputDelay, float shown) {
        std::vector<float> throttles;
        for (const Action& controls : sent.Upcoming(frame, ticks, inputDelay, Throttle(shown)))
            throttles.push_back(controls.throttle);

        return throttles;
    }

    // The game stores a stick value as one byte, so a packet reports it rounded.
    float AsTheGameReports(float value) {
        return value >= 0.f ? std::round(value * 127.f) / 127.f : std::round(value * 128.f) / 128.f;
    }

    /**
     * Runs the meter against a game that applies controls inputDelay ticks after the packet they answer.
     * The car's throttle flips between +throttle and -throttle every flipEvery ticks,
     * and the gaps between packets, in ticks, repeat packetGaps.
     */
    int MeasuredDelay(int inputDelay, int flipEvery, const std::vector<int>& packetGaps, float throttle = 1.f) {
        RLBotInputDelayMeter meter;
        std::map<int, float> sentAtFrame;
        float applied = 0;
        int nextPacket = 0;
        int packetTicks = 1;
        size_t gapIndex = 0;
        constexpr int FRAME_AMOUNT = 240;

        for (int frame = 0; frame < FRAME_AMOUNT; frame++) {
            if (sentAtFrame.count(frame - inputDelay))
                applied = sentAtFrame[frame - inputDelay];

            if (frame != nextPacket)
                continue;

            meter.Seen(frame, Throttle(AsTheGameReports(applied)), packetTicks);

            const float sent = (frame / flipEvery) % 2 == 0 ? throttle : -throttle;
            sentAtFrame[frame] = sent;
            meter.Sent(frame, Throttle(sent));

            packetTicks = packetGaps[gapIndex++ % packetGaps.size()];
            nextPacket = frame + packetTicks;
        }

        return meter.Delay();
    }
}

TEST(RLBotTiming, ClockCountsFramesAndRestartsOnABreak) {
    RLBotPacketClock clock;

    RLBotPacketStep step = clock.Advance(1000);
    ASSERT_TRUE(step.restarted);
    ASSERT_EQ(step.ticks, 0);

    step = clock.Advance(1001);
    ASSERT_FALSE(step.restarted);
    ASSERT_EQ(step.ticks, 1);

    // The same packet again moves nothing.
    step = clock.Advance(1001);
    ASSERT_FALSE(step.restarted);
    ASSERT_EQ(step.ticks, 0);

    step = clock.Advance(1001 + RLBotPacketClock::MAX_GAP_TICKS);
    ASSERT_FALSE(step.restarted);
    ASSERT_EQ(step.ticks, RLBotPacketClock::MAX_GAP_TICKS);

    step = clock.Advance(1001 + 2 * RLBotPacketClock::MAX_GAP_TICKS + 1);
    ASSERT_TRUE(step.restarted);
    ASSERT_EQ(step.ticks, 0);

    // A frame that went back, as after a state set or a new match.
    step = clock.Advance(5);
    ASSERT_TRUE(step.restarted);
    ASSERT_EQ(step.ticks, 0);

    ASSERT_EQ(clock.Advance(6).ticks, 1);

    clock.Restart();
    ASSERT_TRUE(clock.Advance(7).restarted);

    // The frame number wraps around without a break in play.
    clock.Restart();
    clock.Advance(std::numeric_limits<uint32_t>::max());
    step = clock.Advance(0);
    ASSERT_FALSE(step.restarted);
    ASSERT_EQ(step.ticks, 1);
}

TEST(RLBotTiming, WaitLastsFromAGoalUntilPlayResumes) {
    using flat::MatchPhase;
    const bool waiting = true;

    for (MatchPhase phase : {MatchPhase::GoalScored, MatchPhase::Replay, MatchPhase::Countdown}) {
        ASSERT_TRUE(RLBotWaitsForKickoff(phase, !waiting));
        ASSERT_TRUE(RLBotWaitsForKickoff(phase, waiting));
    }

    for (MatchPhase phase : {MatchPhase::Kickoff, MatchPhase::Active}) {
        ASSERT_FALSE(RLBotWaitsForKickoff(phase, !waiting));
        ASSERT_FALSE(RLBotWaitsForKickoff(phase, waiting));
    }

    // These don't start a wait: a bot started outside a match still plays, and a pause keeps its history.
    for (MatchPhase phase : {MatchPhase::Inactive, MatchPhase::Paused, MatchPhase::Ended}) {
        ASSERT_FALSE(RLBotWaitsForKickoff(phase, !waiting));
        ASSERT_TRUE(RLBotWaitsForKickoff(phase, waiting));
    }
}

TEST(RLBotTiming, MeterReportsOneUntilItHasEnoughSamples) {
    RLBotInputDelayMeter meter;
    ASSERT_EQ(meter.Delay(), 1);

    const int inputDelay = 3;
    int frame = 0;
    float throttle = 1.f;
    meter.Sent(frame, Throttle(throttle));

    for (int sample = 1; sample <= RLBotInputDelayMeter::MIN_SAMPLES; sample++) {
        throttle = -throttle;
        frame += 10;
        meter.Sent(frame, Throttle(throttle));
        meter.Seen(frame + inputDelay, Throttle(throttle), 1);

        ASSERT_EQ(meter.Delay(), sample < RLBotInputDelayMeter::MIN_SAMPLES ? 1 : inputDelay);
    }
}

TEST(RLBotTiming, MeterMeasuresTheGameDelay) {
    const std::vector<int> everyTick = {1};

    for (int inputDelay = 1; inputDelay <= 4; inputDelay++) {
        for (int flipEvery : {1, 2, 4, 8})
            ASSERT_EQ(MeasuredDelay(inputDelay, flipEvery, everyTick), inputDelay) << "flip every " << flipEvery;
    }
}

TEST(RLBotTiming, MeterCountsTheShortestDelayWhenEveryPacketSkipsTicks) {
    // With a packet every 2 ticks, a change that took 3 ticks first shows 4 ticks later,
    // in a packet that hides 1 tick: the count is 3, never more than the truth.
    const int flipEvery = 8;
    const std::vector<int> everyOtherTick = {2};
    const int threeTicks = 3;
    const int twoTicks = 2;
    const int readsLow = 1;

    ASSERT_EQ(MeasuredDelay(threeTicks, flipEvery, everyOtherTick), threeTicks);
    ASSERT_EQ(MeasuredDelay(twoTicks, flipEvery, everyOtherTick), readsLow);
}

TEST(RLBotTiming, MeterPrefersPacketsThatFollowByOneTick) {
    // Some packets skip a tick and read low, but the packets that don't are exact.
    const int flipEvery = 8;
    const std::vector<int> mixedGaps = {1, 2};

    for (int inputDelay = 1; inputDelay <= 4; inputDelay++)
        ASSERT_EQ(MeasuredDelay(inputDelay, flipEvery, mixedGaps), inputDelay);
}

TEST(RLBotTiming, MeterComparesControlsAsTheGameRoundsThem) {
    const int inputDelay = 2;
    const int flipEvery = 4;
    const std::vector<int> everyTick = {1};

    // 0.3 comes back as 38/127 and -0.3 as -38/128, which equal neither each other nor what was sent.
    const float throttle = 0.3f;

    ASSERT_EQ(MeasuredDelay(inputDelay, flipEvery, everyTick, throttle), inputDelay);
}

TEST(RLBotTiming, MeterDropsChangesTheGameNeverShowed) {
    RLBotInputDelayMeter meter;
    const int packetTicks = 1;

    for (int sample = 0; sample < 2 * RLBotInputDelayMeter::MIN_SAMPLES; sample++) {
        const int frame = sample * 200;
        meter.Sent(frame, Throttle(0.f));
        meter.Sent(frame + 1, Throttle(1.f));

        // Far too late to be the change above, as when the car was demolished in between.
        meter.Seen(frame + 100, Throttle(1.f), packetTicks);
    }

    ASSERT_EQ(meter.Delay(), 1);

    // A change sent before play stopped isn't measured against a packet from after it.
    for (int sample = 0; sample < 2 * RLBotInputDelayMeter::MIN_SAMPLES; sample++) {
        const int frame = 10000 + sample * 20;
        meter.Sent(frame, Throttle(0.f));
        meter.Sent(frame + 1, Throttle(1.f));
        meter.ClearPending();
        meter.Seen(frame + 6, Throttle(1.f), packetTicks);
    }

    ASSERT_EQ(meter.Delay(), 1);
}

TEST(RLBotTiming, SendDelayLeavesTheGameItsShare) {
    struct Case {
        int actionDelay;
        int inputDelay;
        int sendDelay;
    };

    // An input delay of 1 is no game delay at all; past the action delay the action goes out at once.
    const Case cases[] = {
        {7, 1, 7},
        {7, 3, 5},
        {2, 3, 0},
        {1, 4, 0},
        {0, 1, 0},
    };

    for (const Case& c : cases) {
        SCOPED_TRACE(::testing::Message() << "action delay " << c.actionDelay << ", input delay " << c.inputDelay);
        ASSERT_EQ(RLBotSendDelayTicks(c.actionDelay, c.inputDelay), c.sendDelay);
    }
}

TEST(RLBotTiming, OutputDelayHoldsEachOutputBackItsTicks) {
    constexpr int HELD_TICKS = 3;
    constexpr int FRAMES = 20;
    RLBotOutputDelay delay({HELD_TICKS, HELD_TICKS}, SEED);

    for (int frame = 0; frame < FRAMES; frame++) {
        const float decided = (float)(frame + 1);
        const float sent = delay.Next((uint32_t)frame, Throttle(decided)).throttle;

        // Until an output is that old, the neutral controls an episode starts with go out.
        EXPECT_EQ(sent, std::max(0.f, decided - HELD_TICKS)) << frame;
    }
}

TEST(RLBotTiming, OutputDelaySendsTheNewestOldEnoughOutputWhenPacketsSkipTicks) {
    constexpr int HELD_TICKS = 2;
    RLBotOutputDelay delay({HELD_TICKS, HELD_TICKS}, SEED);

    // Frames 0, 3, 4, 7: by frame 4 the output from frame 0 is the newest that is two ticks old; by 7 it's frame 4's.
    const uint32_t frames[] = {0, 3, 4, 7};
    const float decided[] = {1.f, 2.f, 3.f, 4.f};
    const float expected[] = {0.f, 1.f, 1.f, 3.f};

    for (size_t i = 0; i < std::size(frames); i++)
        EXPECT_EQ(delay.Next(frames[i], Throttle(decided[i])).throttle, expected[i]) << frames[i];
}

TEST(RLBotTiming, OutputDelayCountsAcrossFrameWraparound) {
    constexpr int HELD_TICKS = 2;
    constexpr uint32_t LAST_FRAME = std::numeric_limits<uint32_t>::max();
    RLBotOutputDelay delay({HELD_TICKS, HELD_TICKS}, SEED);

    delay.Next(LAST_FRAME - 1, Throttle(1.f));
    delay.Next(LAST_FRAME, Throttle(2.f));
    delay.Next(0, Throttle(3.f));

    EXPECT_EQ(delay.Next(1, Throttle(4.f)).throttle, 2.f);
}

TEST(RLBotTiming, OutputDelayDrawsADelayForEachChangeFromItsRange) {
    constexpr RLBotTickRange TICKS = {2, 5};
    constexpr int CHANGE_EVERY = 2;
    constexpr int CHANGES = 1000;
    RLBotOutputDelay delay(TICKS, SEED);

    // Each output names its change, so what goes out tells which change it was and how long that took.
    // Change 0 isn't counted, since it equals the neutral controls an episode starts with.
    std::set<int> delaysSeen;
    int latestSent = 0;
    int skipped = 0;

    for (int frame = 0; frame < CHANGES * CHANGE_EVERY; frame++) {
        const int change = frame / CHANGE_EVERY;
        const int sent = (int)delay.Next((uint32_t)frame, Throttle((float)change)).throttle;
        ASSERT_GE(sent, latestSent) << frame;

        if (sent == latestSent)
            continue;

        delaysSeen.insert(frame - sent * CHANGE_EVERY);
        skipped += sent - latestSent - 1;
        latestSent = sent;
    }

    EXPECT_EQ(delaysSeen, (std::set<int>{2, 3, 4, 5}));
    EXPECT_GT(skipped, 0);
}

TEST(RLBotTiming, OutputDelayRepeatsItsDrawsForASeedButNotAfterAClear) {
    constexpr RLBotTickRange TICKS = {2, 5};
    constexpr int FRAMES = 200;

    const auto playEpisode = [](RLBotOutputDelay& delay) {
        std::vector<float> sent;
        for (int frame = 0; frame < FRAMES; frame++)
            sent.push_back(delay.Next((uint32_t)frame, Throttle((float)frame)).throttle);

        return sent;
    };

    RLBotOutputDelay match(TICKS, SEED);
    const std::vector<float> firstEpisode = playEpisode(match);
    match.Clear();
    const std::vector<float> secondEpisode = playEpisode(match);

    RLBotOutputDelay replay(TICKS, SEED);
    EXPECT_EQ(playEpisode(replay), firstEpisode);
    replay.Clear();
    EXPECT_EQ(playEpisode(replay), secondEpisode);

    EXPECT_NE(firstEpisode, secondEpisode);
}

TEST(RLBotTiming, TickRangesAreANumberOrTwoInOrder) {
    struct Case {
        std::string text;
        std::optional<std::pair<int, int>> range;
    };

    const Case cases[] = {
        {"0", {{0, 0}}},
        {"3", {{3, 3}}},
        {"2-5", {{2, 5}}},
        {"4-4", {{4, 4}}},
        {"", std::nullopt},
        {"-3", std::nullopt},
        {"5-2", std::nullopt},
        {"2-", std::nullopt},
        {"2--5", std::nullopt},
        {"2-5-7", std::nullopt},
        {"2.5", std::nullopt},
        {"auto", std::nullopt},
    };

    for (const Case& c : cases) {
        SCOPED_TRACE(c.text);
        const std::optional<RLBotTickRange> range = ParseRLBotTickRange(c.text);
        ASSERT_EQ(range.has_value(), c.range.has_value());

        if (range)
            EXPECT_EQ(std::pair(range->shortest, range->longest), *c.range);
    }
}

TEST(RLBotTiming, LookAheadCoversWhatTheActionDelayCannot) {
    struct Case {
        int actionDelay;
        int inputDelay;
        int lookAhead;
    };

    const Case cases[] = {
        {7, 1, 0},
        {7, 3, 0},
        {2, 3, 0},
        {1, 4, 2},
        {0, 1, 0},
        {0, 4, 3},
    };

    for (const Case& c : cases) {
        SCOPED_TRACE(::testing::Message() << "action delay " << c.actionDelay << ", input delay " << c.inputDelay);
        ASSERT_EQ(RLBotLookAheadTicks(c.actionDelay, c.inputDelay), c.lookAhead);

        // Sent early, applied late and decided ahead, every action lands actionDelay ticks after the state it was decided on.
        const int gameDelay = c.inputDelay - 1;
        const int landsAfter =
            RLBotSendDelayTicks(c.actionDelay, c.inputDelay) + gameDelay - RLBotLookAheadTicks(c.actionDelay, c.inputDelay);
        ASSERT_EQ(landsAfter, c.actionDelay);
    }
}

TEST(RLBotTiming, SentControlsGivesWhatTheGameAppliesOnATick) {
    constexpr int INPUT_DELAY = 2;
    RLBotSentControls sent;

    for (uint32_t frame = 10; frame <= 13; frame++)
        sent.Sent(frame, Throttle((float)frame));

    // The newest controls sent stay held once they apply.
    EXPECT_EQ(UpcomingThrottles(sent, 13, 3, INPUT_DELAY, 11.f), (std::vector<float>{12.f, 13.f, 13.f}));

    // Nothing was sent early enough to apply yet, so the game still holds what it had.
    EXPECT_EQ(UpcomingThrottles(sent, 10, 1, INPUT_DELAY, -1.f), (std::vector<float>{-1.f}));
}

TEST(RLBotTiming, SentControlsNeverGoBackBehindWhatTheGameShows) {
    constexpr int INPUT_DELAY = 4;
    constexpr int TICKS = 3;
    constexpr float FIRST = 0.25f;
    constexpr float SECOND = 0.5f;
    RLBotSentControls sent;

    sent.Sent(5, Throttle(FIRST));
    sent.Sent(10, Throttle(SECOND));

    // The second controls arrived two ticks early, so the first don't come back.
    EXPECT_EQ(UpcomingThrottles(sent, 12, TICKS, INPUT_DELAY, SECOND), (std::vector<float>{SECOND, SECOND, SECOND}));

    // On time, they apply four ticks after they were sent.
    EXPECT_EQ(UpcomingThrottles(sent, 12, TICKS, INPUT_DELAY, FIRST), (std::vector<float>{FIRST, SECOND, SECOND}));

    // Late, they are expected on the next tick.
    EXPECT_EQ(UpcomingThrottles(sent, 15, TICKS, INPUT_DELAY, FIRST), (std::vector<float>{SECOND, SECOND, SECOND}));

    // An episode's first controls can come early too.
    EXPECT_EQ(UpcomingThrottles(sent, 6, TICKS, INPUT_DELAY, FIRST), (std::vector<float>{FIRST, FIRST, FIRST}));
}

TEST(RLBotTiming, SentControlsHoldsTheNewestThroughSkippedFrames) {
    constexpr int INPUT_DELAY = 2;
    RLBotSentControls sent;

    // Frames 0, 3, 4, 7: frame 6 applies what was sent on frame 4, and frame 5 what was sent on frame 3.
    const uint32_t frames[] = {0, 3, 4, 7};
    for (uint32_t frame : frames)
        sent.Sent(frame, Throttle((float)frame));

    EXPECT_EQ(UpcomingThrottles(sent, 4, 5, INPUT_DELAY, 0.f), (std::vector<float>{3.f, 4.f, 4.f, 4.f, 7.f}));
}

TEST(RLBotTiming, SentControlsCountsAcrossFrameWraparound) {
    constexpr int INPUT_DELAY = 2;
    constexpr uint32_t LAST_FRAME = std::numeric_limits<uint32_t>::max();
    RLBotSentControls sent;

    sent.Sent(LAST_FRAME - 1, Throttle(1.f));
    sent.Sent(LAST_FRAME, Throttle(2.f));
    sent.Sent(0, Throttle(3.f));

    EXPECT_EQ(UpcomingThrottles(sent, 0, 2, INPUT_DELAY, 1.f), (std::vector<float>{2.f, 3.f}));
}

TEST(RLBotTiming, SentControlsForgetsOldAndClearedRecords) {
    constexpr uint32_t RECORDS = static_cast<uint32_t>(RLBotSentControls::MAX_RECORDS) + 1;
    constexpr int ONE_TICK = 1;
    constexpr float SHOWN = -1.f;
    RLBotSentControls sent;

    for (uint32_t frame = 0; frame < RECORDS; frame++)
        sent.Sent(frame, Throttle((float)frame));

    // Only frame 0's record is old enough, and it was dropped to keep the history short.
    const int wholeHistory = (int)RECORDS - 1;
    EXPECT_EQ(UpcomingThrottles(sent, RECORDS - 2, ONE_TICK, wholeHistory, SHOWN), (std::vector<float>{SHOWN}));
    EXPECT_EQ(UpcomingThrottles(sent, RECORDS - 1, ONE_TICK, ONE_TICK, SHOWN), (std::vector<float>{(float)(RECORDS - 1)}));

    sent.Clear();
    EXPECT_EQ(UpcomingThrottles(sent, RECORDS - 1, ONE_TICK, ONE_TICK, SHOWN), (std::vector<float>{SHOWN}));
}
