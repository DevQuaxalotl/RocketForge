#include "TestSupport.h"
#include <DebugSettings.h>
#include <RLGymCPP/EnvSet/ArenaShare.h>
#include <RLGymCPP/EnvSet/EnvSet.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/CombinedState.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <TrainingStage.h>

using namespace RLGC;
using namespace RocketForge;

namespace {
	/** A kickoff that names a focus car (or a car id no car has) and declares it as told. */
	class TestFocusSetter : public KickoffState {
	public:
		TestFocusSetter(bool declaresFocus, bool namesFocusCar, bool namesMissingCar = false)
			: _declaresFocus(declaresFocus), _namesFocusCar(namesFocusCar), _namesMissingCar(namesMissingCar) {}

		bool UsesFocusCar() const override { return _declaresFocus; }

		void ResetArena(Arena* arena) override {
			KickoffState::ResetArena(arena);
			trainingFocusCarId = -1;
			if (_namesMissingCar)
				trainingFocusCarId = 9999;
			else if (_namesFocusCar)
				trainingFocusCarId = (int)(*arena->GetCars().begin())->id;
		}

	private:
		bool _declaresFocus, _namesFocusCar, _namesMissingCar;
	};

	class TestNormalSetter : public KickoffState {};

	/** Declares a focus car or not, without touching an arena, so setter selection can be checked arena-free. */
	struct DeclaringSetter : StateSetter {
		explicit DeclaringSetter(bool usesFocusCar) : usesFocusCar(usesFocusCar) {}
		bool UsesFocusCar() const override { return usesFocusCar; }
		void ResetArena(Arena*) override { trainingFocusCarId = usesFocusCar ? 0 : -1; }
		bool usesFocusCar;
	};

	/** A normal setter and a focus setter at focusWeight, over the given team sizes. */
	class FocusSplitStage : public TrainingStage {
	public:
		FocusSplitStage(std::unique_ptr<Agent> agent, std::vector<WeightedTeamSize> teamSizes, float focusWeight)
			: TrainingStage(std::move(agent)), _focusWeight(focusWeight) {
			weightedTeamSizes = std::move(teamSizes);
		}

	protected:
		std::vector<WeightedStateSetter> GetStateSetters() const override {
			std::vector<WeightedStateSetter> setters;
			if (_focusWeight < 1.f)
				setters.push_back({ new DeclaringSetter(false), 1.f - _focusWeight });
			setters.push_back({ new DeclaringSetter(true), _focusWeight });
			return setters;
		}

	public:
		void SetFocusWeight(float focusWeight) { _focusWeight = focusWeight; }

	private:
		float _focusWeight;
	};

	/** Records the role of every state setter the stage builds. */
	class BuildRecordingStage : public FocusSplitStage {
	public:
		using FocusSplitStage::FocusSplitStage;
		mutable std::vector<ScenarioRole> builtRoles;

	protected:
		std::unique_ptr<StateSetter> BuildStateSetter(int blueSize, int orangeSize, bool filter, ScenarioRole role) const override {
			builtRoles.push_back(role);
			return FocusSplitStage::BuildStateSetter(blueSize, orangeSize, filter, role);
		}
	};

	/** Trains one adaptive and one fixed reward with a single setter of the given type. */
	class AdaptiveWeightStage : public TrainingStage {
	public:
		AdaptiveWeightStage(std::unique_ptr<Agent> agent, StateSetterType setterType) :
				TrainingStage(std::move(agent)),
				_setterType(setterType) {}

		std::vector<RewardSpec> GetRewardSpecs() const override {
			const float target = 0.1f, minWeight = 0.f, maxWeight = 2.f;
			return {
				{new AirReward(), 1.f, AdaptiveWeightSettings::TargetReward(target, minWeight, maxWeight)},
				{new GoalReward(), 150.f},
			};
		}

	protected:
		std::vector<WeightedStateSetter> GetStateSetters() const override {
			const bool usesFocusCar = false;
			auto* setter = new DeclaringSetter(usesFocusCar);
			setter->setterType = _setterType;

			// A mix of setters takes its child's type only at a reset, so the stage has to ask the child.
			return {{new CombinedState({{setter, 1.f}}), 1.f}};
		}

	private:
		StateSetterType _setterType;
	};

	std::unique_ptr<FocusSplitStage> MakeFocusStage(std::vector<WeightedTeamSize> teamSizes, float focusWeight) {
		auto agent = std::make_unique<Agent>();
		agent->maxTeamSize = 3;
		return TrainingStage::Create<FocusSplitStage>(std::move(agent), std::move(teamSizes), focusWeight);
	}

	EnvCreateConfig SplitConfig(int numArenas) {
		EnvCreateConfig config(numArenas, (uint8_t)RocketSim::GameMode::SOCCAR);
		config.splitFocusArenas = true;
		return config;
	}

	int CountRole(const FocusArenaPlan& plan, ScenarioRole role) {
		return (int)std::count(plan.roles.begin(), plan.roles.end(), role);
	}
}

TEST(StateSetter, FocusDeclarationMustMatchReset) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	struct Case {
		const char* label;
		bool declaresFocus, namesFocusCar, namesMissingCar, shouldFail;
	};

	const Case cases[] = {
		{ "declared focus with a focus car", true, true, false, false },
		{ "declared focus without one", true, false, false, true },
		{ "undeclared with a focus car", false, true, false, true },
		{ "undeclared without one", false, false, false, false },
		{ "a focus car id no car has", true, false, true, true },
	};

	std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR));
	arena->AddCar(RocketSim::Team::BLUE);
	arena->AddCar(RocketSim::Team::ORANGE);

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		TestFocusSetter setter(testCase.declaresFocus, testCase.namesFocusCar, testCase.namesMissingCar);
		setter.ResetArena(arena.get());

		if (testCase.shouldFail)
			EXPECT_THROW(EnvSet::CheckFocusDeclaration(setter, *arena), std::runtime_error);
		else
			EXPECT_NO_THROW(EnvSet::CheckFocusDeclaration(setter, *arena));
	}
}

// The stage always wraps its setters in a CombinedState, so the error has to name the child that reset the arena.
TEST(StateSetter, FocusDeclarationErrorNamesTheChosenSetter) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR));
	arena->AddCar(RocketSim::Team::BLUE);
	arena->AddCar(RocketSim::Team::ORANGE);

	TestFocusSetter undeclared(false, true);
	CombinedState outer({ { &undeclared, 1.f } });
	CombinedState wrapper({ { &outer, 1.f } });
	wrapper.ResetArena(arena.get());

	try {
		EnvSet::CheckFocusDeclaration(wrapper, *arena);
		FAIL() << "an undeclared focus car passed the check";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find("TestFocusSetter"), std::string::npos) << error.what();
	}
}

TEST(CombinedState, FocusDeclarationFollowsChildren) {
	DeclaringSetter focusA(true), focusB(true), normal(false);

	EXPECT_TRUE(CombinedState({ { &focusA, 1.f }, { &focusB, 2.f } }).UsesFocusCar());
	EXPECT_FALSE(CombinedState({ { &normal, 1.f } }).UsesFocusCar());

	// A mixed set is one the stage didn't split; each reset reports the chosen child's declaration.
	CombinedState focusFirst({ { &focusA, 1.f }, { &normal, 0.f } });
	EXPECT_FALSE(focusFirst.UsesFocusCar());
	focusFirst.ResetArena(nullptr);
	EXPECT_TRUE(focusFirst.LastResetSetter().UsesFocusCar());

	CombinedState normalFirst({ { &normal, 1.f }, { &focusA, 0.f } });
	normalFirst.ResetArena(nullptr);
	EXPECT_FALSE(normalFirst.LastResetSetter().UsesFocusCar());
}

TEST(RoundArenaCount, RoundsToWholeArenas) {
	struct Case {
		int arenas;
		double exactCount;
		int expected;
	};

	const Case cases[] = {
		{ 8, 0.4, 1 }, { 8, 0, 0 }, { 8, 3.5, 4 }, { 8, 7.9, 7 }, { 8, 8, 8 }, { 1, 0.5, 0 }, { 1, 1.0, 1 }, { 24, 1.2, 1 },
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testing::Message() << testCase.arenas << " arenas, " << testCase.exactCount);
		EXPECT_EQ(RoundArenaCount(testCase.arenas, testCase.exactCount), testCase.expected);
	}
}

TEST(ApportionArenas, LargestRemainder) {
	EXPECT_EQ(ApportionArenas({ 2.6, 1.3, 1.1 }), (std::vector<int>{ 3, 1, 1 }));
	EXPECT_EQ(ApportionArenas({ 0.4, 0.4, 0.4 }), (std::vector<int>{ 1, 0, 0 }));
	EXPECT_EQ(ApportionArenas({}), std::vector<int>{});
}

TEST(TrainingStage, SplitsFocusArenasPerTeamSize) {
	auto stage = MakeFocusStage({ { 1, 1.f }, { 2, 1.f } }, 0.05f);
	const FocusArenaPlan plan = stage->PlanFocusArenas(SplitConfig(16));

	ASSERT_EQ(plan.roles.size(), 16u);
	ASSERT_EQ(plan.groups.size(), 2u);
	for (const FocusArenaGroup& group : plan.groups) {
		SCOPED_TRACE(testing::Message() << group.teamSizeA << "v" << group.teamSizeB);
		EXPECT_EQ(group.focusArenas, 1);
		EXPECT_NEAR(group.configuredShare, 0.05, 1e-6);
	}

	for (int index = 0; index < 16; index++) {
		const ScenarioRole role = plan.roles[index];
		ASSERT_NE(role, ScenarioRole::FULL_MIX);
		EXPECT_EQ(stage->GetScenarioStateSetter(1, 1, role)->UsesFocusCar(), role == ScenarioRole::FOCUS);
	}
}

// Training arenas, the debug render and reward analysis all build their setters through the one overridable function.
TEST(TrainingStage, EveryStateSetterGoesThroughTheOverride) {
	auto agent = std::make_unique<Agent>();
	agent->maxTeamSize = 3;
	auto stage = TrainingStage::Create<BuildRecordingStage>(std::move(agent), std::vector<WeightedTeamSize>{ { 1, 1.f } }, 0.25f);

	stage->GetStateSetter(1, 1);
	for (const ScenarioRole role : { ScenarioRole::FULL_MIX, ScenarioRole::FOCUS, ScenarioRole::NORMAL })
		stage->GetScenarioStateSetter(1, 1, role);

	const std::vector<ScenarioRole> expected = { ScenarioRole::FULL_MIX, ScenarioRole::FULL_MIX, ScenarioRole::FOCUS, ScenarioRole::NORMAL };
	EXPECT_EQ(stage->builtRoles, expected);
}

TEST(TrainingStage, FocusArenasSpreadOverGroup) {
	auto stage = MakeFocusStage({ { 1, 1.f } }, 0.25f);
	const FocusArenaPlan plan = stage->PlanFocusArenas(SplitConfig(8));

	std::vector<int> focusIndices;
	for (int index = 0; index < 8; index++)
		if (plan.roles[index] == ScenarioRole::FOCUS)
			focusIndices.push_back(index);

	ASSERT_EQ(focusIndices.size(), 2u);
	EXPECT_GT(focusIndices[1] - focusIndices[0], 1);
}

TEST(TrainingStage, OnlyFocusSettersMakeEveryArenaFocus) {
	auto stage = MakeFocusStage({ { 1, 1.f } }, 1.f);

	EXPECT_EQ(CountRole(stage->PlanFocusArenas(SplitConfig(4)), ScenarioRole::FOCUS), 4);
	EXPECT_EQ(stage->ScenarioRoleFor(0, SplitConfig(1), 1, 1), ScenarioRole::FOCUS);
}

TEST(TrainingStage, SingleArenaStaysNormal) {
	auto stage = MakeFocusStage({ { 1, 1.f } }, 0.05f);
	const FocusArenaPlan plan = stage->PlanFocusArenas(SplitConfig(1));

	EXPECT_EQ(plan.roles, std::vector<ScenarioRole>{ ScenarioRole::NORMAL });
	ASSERT_EQ(plan.groups.size(), 1u);
	EXPECT_TRUE(plan.groups[0].droppedFocus);
	EXPECT_EQ(stage->ScenarioRoleFor(0, SplitConfig(1), 1, 1), ScenarioRole::NORMAL);
}

TEST(TrainingStage, SplitIsOptIn) {
	auto stage = MakeFocusStage({ { 1, 1.f } }, 0.05f);
	EnvCreateConfig config(8, (uint8_t)RocketSim::GameMode::SOCCAR);

	for (int index = 0; index < 8; index++)
		EXPECT_EQ(stage->ScenarioRoleFor(index, config, 1, 1), ScenarioRole::FULL_MIX);

	EXPECT_FALSE(stage->GetScenarioStateSetter(1, 1, ScenarioRole::FULL_MIX)->UsesFocusCar());
}

TEST(TrainingStage, ForcedSetterSetsEveryRole) {
	auto stage = MakeFocusStage({ { 1, 1.f } }, 0.25f);
	ForgeDebug::DebugSettings debug;
	debug.forceSingleStateSetter = true;
	debug.forceStateSetterIndex = 1;
	stage->SetDebugSettings(&debug);

	for (ScenarioRole role : { ScenarioRole::FOCUS, ScenarioRole::NORMAL, ScenarioRole::FULL_MIX })
		EXPECT_TRUE(stage->GetScenarioStateSetter(1, 1, role)->UsesFocusCar());
}

TEST(TrainingStage, WarnsWhenFocusShareOversized) {
	auto stage = MakeFocusStage({ { 1, 1.f }, { 2, 1.f }, { 3, 1.f } }, 0.05f);
	const FocusArenaPlan plan = stage->PlanFocusArenas(SplitConfig(8));

	ASSERT_EQ(plan.groups.size(), 3u);
	for (const FocusArenaGroup& group : plan.groups) {
		SCOPED_TRACE(testing::Message() << group.teamSizeA << "v" << group.teamSizeB);
		EXPECT_EQ(group.focusArenas, 1);
		EXPECT_NEAR(group.realizedShare, 1.0 / group.arenas, 1e-9);
		EXPECT_TRUE(group.oversized);
	}
}

TEST(TrainingStage, FindsAdaptiveRewardsThatNoSetterCanFeed) {
	const auto findFor = [](StateSetterType setterType, int teamSizeA, int teamSizeB) {
		auto agent = std::make_unique<Agent>();
		agent->maxTeamSize = 2;
		return TrainingStage::Create<AdaptiveWeightStage>(std::move(agent), setterType)
			->AdaptiveRewardsWithoutSamples(teamSizeA, teamSizeB);
	};

	EXPECT_EQ(findFor(StateSetterType::Scenario, 1, 1), std::vector<std::string>{AirReward().GetName()});
	EXPECT_TRUE(findFor(StateSetterType::Random, 1, 1).empty());

	// An uneven matchup takes its weights from an even one, so it never measures its own.
	EXPECT_TRUE(findFor(StateSetterType::Scenario, 1, 2).empty());
}

TEST(TrainingStage, FocusPlanIsReplannedAfterSettersChange) {
	auto stage = MakeFocusStage({ { 1, 1.f } }, 0.25f);
	const EnvCreateConfig config = SplitConfig(8);
	const auto countFocusRoles = [&] {
		int focus = 0;
		for (int index = 0; index < 8; index++)
			focus += stage->ScenarioRoleFor(index, config, 1, 1) == ScenarioRole::FOCUS;
		return focus;
	};
	EXPECT_EQ(countFocusRoles(), 2);

	stage->SetFocusWeight(0.5f);
	stage->ApplySegmentId("replanned", "");
	EXPECT_EQ(countFocusRoles(), 4);
}
