#include <gtest/gtest.h>

#include "TestSupport.h"

#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <Rewards/RewardCache.h>
#include <RocketForgeLearner/Ratings/SkillTestRuntime.h>
#include <TrainingStage.h>

#include <memory>
#include <vector>

using namespace RocketForge;

namespace {
	struct BallHeightTag {
		using ValueType = std::vector<float>;
	};
}

TEST(RewardCache, KeepsAValueForItsTickUntilTheArenaResets) {
	RewardCacheBase cache;
	RLGC::GameState state = {};
	state.userInfo = &cache;
	state.lastTickCount = 100;
	state.players.resize(2);
	state.players[1].index = 1;

	int computed = 0;
	const auto ballHeight = [&] {
		return GetCachedPerPlayer<BallHeightTag>(state.players[1], state, [&](const RLGC::Player&, const RLGC::GameState& current) {
			computed++;
			return current.ball.pos.z;
		});
	};

	state.ball.pos.z = 500;
	EXPECT_EQ(ballHeight(), 500);
	EXPECT_EQ(ballHeight(), 500);
	EXPECT_EQ(computed, 2);

	// A reset moves the ball without advancing the tick.
	cache.Reset();
	state.ball.pos.z = 93;
	EXPECT_EQ(ballHeight(), 93);

	state.lastTickCount++;
	state.ball.pos.z = 120;
	EXPECT_EQ(ballHeight(), 120);
}

namespace {
	/** The least a stage needs to create an environment. */
	class OneRewardStage : public TrainingStage {
	public:
		explicit OneRewardStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {}

		std::vector<RewardSpec> GetRewardSpecs() const override { return {{new RLGC::AirReward(), 1.f}}; }

	protected:
		std::vector<WeightedStateSetter> GetStateSetters() const override { return {{new RLGC::KickoffState(), 1.f}}; }
	};

	/** Counts the caches its environments still hold. */
	class CountedCacheStage : public OneRewardStage {
	public:
		using OneRewardStage::OneRewardStage;

		std::unique_ptr<RewardCacheBase> CreateRewardCache() const override { return std::make_unique<CountedCache>(live); }

		mutable int live = 0;

	private:
		struct CountedCache : RewardCacheBase {
			int& live;

			explicit CountedCache(int& live) : live(live) { live++; }

			~CountedCache() override { live--; }
		};
	};
}

// A stage lives through every skill test, so caches that only it freed would pile up.
TEST(RewardCache, SkillTestArenasFreeTheirs) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const std::unique_ptr<CountedCacheStage> stage = TrainingStage::Create<CountedCacheStage>(std::make_unique<Agent>());

	RLGC::EnvSetConfig config = {};
	config.envCreateFn = stage->environmentCreateFunc;

	const int teamSize = 1;
	const bool attachRuntimeComponents = true;

	{
		const PolicyMatchArena arena = MakeSkillPolicyMatchArena(config, teamSize, attachRuntimeComponents);
		EXPECT_EQ(stage->live, 1);
		EXPECT_NE(arena.userInfo, nullptr);
	}

	EXPECT_EQ(stage->live, 0);
}

TEST(RewardCache, StagesEmptyItWhenTheirArenaResets) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const uint64_t tick = 100;

	const std::unique_ptr<OneRewardStage> stage = TrainingStage::Create<OneRewardStage>(std::make_unique<Agent>());
	const int arenas = 1;
	RLGC::EnvCreateResult environment =
		stage->CreateEnvironment(0, RLGC::EnvCreateConfig(arenas, static_cast<uint8_t>(RocketSim::GameMode::SOCCAR)));
	const std::unique_ptr<RocketSim::Arena> arena(environment.arena);

	CachedValue<BallHeightTag::ValueType>& slot = static_cast<RewardCacheBase*>(environment.userInfo)->GetSlot<BallHeightTag>();
	slot.MarkComputed(tick);
	ASSERT_TRUE(slot.IsValid(tick));

	environment.resetUserInfo();
	EXPECT_FALSE(slot.IsValid(tick));
}
