#include <gtest/gtest.h>

#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/TypeName.h>

#include <map>
#include <string>

namespace {
	template <typename T, int N>
	struct TemplateProbe {};

	struct InnerProbe {};
}

TEST(StableTypeName, GivesTheSameNameForEveryCompilersSpelling)
{
	struct Case {
		const char* label;
		const char* compilerName;
		const char* expected;
	};

	const Case cases[] = {
		{"msvc class", "class RLGC::DefaultAction", "DefaultAction"},
		{"msvc struct", "struct RocketForge::Foo", "Foo"},
		{"itanium nested", "N4RLGC13DefaultActionE", "DefaultAction"},
		{"itanium plain", "13DefaultAction", "DefaultAction"},
		{"demangled", "RLGC::DefaultAction", "DefaultAction"},
		{"already stable", "DefaultAction", "DefaultAction"},
		{"msvc template", "class RLGC::Wrapper<class RLGC::Inner,3>", "Wrapper<Inner,3>"},
		{"demangled template", "RLGC::Wrapper<RLGC::Inner, 3>", "Wrapper<Inner,3>"},
		{"itanium template", "N4RLGC7WrapperIN4RLGC5InnerELi3EEE", "Wrapper<Inner,3>"},
		{"msvc anonymous namespace", "struct `anonymous namespace'::Probe", "Probe"},
		{"itanium anonymous namespace", "N12_GLOBAL__N_15ProbeE", "Probe"},
	};

	for (const Case& testCase : cases) {
		SCOPED_TRACE(testCase.label);
		EXPECT_EQ(RLGC::StableTypeName(testCase.compilerName), testCase.expected);
	}
}

TEST(StableTypeName, TypeInfoOverloadMatchesTheExpectedName)
{
	EXPECT_EQ(RLGC::StableTypeName(typeid(RLGC::DefaultAction)), "DefaultAction");
	EXPECT_EQ(RLGC::StableTypeName(typeid(TemplateProbe<InnerProbe, 3>)), "TemplateProbe<InnerProbe,3>");
}

// Reward names feed setup hashes and critic heads, so the shared demangling must leave them unchanged.
TEST(GetRewardTypeName, KeepsExistingRewardNames)
{
	EXPECT_EQ(RLGC::GetRewardTypeName(typeid(RLGC::VelocityPlayerToBallReward)), "VelocityPlayerToBallReward");
	EXPECT_EQ(RLGC::GetRewardTypeName(typeid(RLGC::TouchBallReward)), "TouchBallReward");
}
