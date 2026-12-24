#include <gtest/gtest.h>
#include "TestSupport.h"
#include "SimulatedMatch.h"
#include "Development/RLBotTrackingScore.h"

#include <vector>

namespace flat = rlbot::flat;

namespace {
    constexpr RocketSim::EngineId ENGINE = SimulatedMatch::ENGINE;
    constexpr RocketSim::GameMode SOCCAR = RocketSim::GameMode::SOCCAR;
    const std::vector<unsigned> BOT_CAR = {0};
    constexpr int TICK_SKIP = 8;

    void AddPacket(RLBotTrackingScorer& scorer, SimulatedMatch& match, flat::MatchPhase phase) {
        const flatbuffers::DetachedBuffer buffer = match.Packet(phase);
        scorer.Add(*flatbuffers::GetRoot<flat::GamePacket>(buffer.data()));
    }

    float MeanCarPositionError(const std::vector<RLBotTrackingSample>& samples) {
        float sum = 0;
        int count = 0;

        for (const RLBotTrackingSample& sample : samples) {
            if (sample.car != RLBotTrackingSample::BALL) {
                sum += sample.posError;
                count++;
            }
        }

        return count ? sum / count : 0.f;
    }

    struct GapCase {
        const char* name;
        int gapTicks;
    };
}

TEST(RLBotTrackingScore, FollowsASimulatedMatchCloserThanHoldingThePacket) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    // At full throttle a car covers about 10 units a tick, so holding the packet misses by that much per tick of gap.
    constexpr float TRACKED_LIMIT = 0.5f;
    constexpr float HELD_MINIMUM = 5.f;
    constexpr int PACKETS = 120;

    const GapCase cases[] = {
        {"every tick", 1},
        {"every third tick", 3},
    };

    for (const GapCase& gap : cases) {
        SCOPED_TRACE(gap.name);

        SimulatedMatch match;
        RLBotTrackingScorer scorer(ENGINE, SOCCAR, TICK_SKIP, BOT_CAR);
        AddPacket(scorer, match, flat::MatchPhase::Active);

        for (int packet = 0; packet < PACKETS; packet++) {
            match.Step(gap.gapTicks, packet);
            AddPacket(scorer, match, flat::MatchPhase::Active);
        }

        const size_t carsAndBall = 3;
        ASSERT_EQ(scorer.Simulated().size(), PACKETS * carsAndBall);
        ASSERT_EQ(scorer.Held().size(), scorer.Simulated().size());

        for (const RLBotTrackingSample& sample : scorer.Simulated()) {
            EXPECT_EQ(sample.ticks, gap.gapTicks);
            EXPECT_EQ(sample.controlled, sample.car == 0);
            EXPECT_FALSE(sample.groundDiffers);
            EXPECT_FALSE(sample.jumpedDiffers);
        }

        EXPECT_LT(MeanCarPositionError(scorer.Simulated()), TRACKED_LIMIT);
        EXPECT_GT(MeanCarPositionError(scorer.Held()), HELD_MINIMUM * gap.gapTicks);
    }
}

TEST(RLBotTrackingScore, SkipsPacketsBetweenEpisodes) {
    ROCKETFORGE_REQUIRE_ROCKETSIM();
    ROCKETFORGE_REQUIRE_ENGINE(ENGINE);

    constexpr int PACKETS = 10;
    const int oneTick = 1;

    SimulatedMatch match;
    RLBotTrackingScorer scorer(ENGINE, SOCCAR, TICK_SKIP, BOT_CAR);

    for (int packet = 0; packet < PACKETS; packet++) {
        match.Step(oneTick, packet);
        AddPacket(scorer, match, flat::MatchPhase::Countdown);
    }

    EXPECT_TRUE(scorer.Simulated().empty());

    // The first packet of play only starts the tracker; the next one is the first scored.
    AddPacket(scorer, match, flat::MatchPhase::Active);
    EXPECT_TRUE(scorer.Simulated().empty());

    match.Step(oneTick, PACKETS);
    AddPacket(scorer, match, flat::MatchPhase::Active);
    EXPECT_FALSE(scorer.Simulated().empty());
}
