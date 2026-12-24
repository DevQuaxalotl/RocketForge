#include <gtest/gtest.h>

#include <StageRegistry.h>
#include <RocketForgeInference/Agents/Agent.h>

#include <algorithm>

TEST(StageRegistry, GetCompatibleStages_FiltersIncompatible) {
	RocketForge::StageRegistry::RegisterOrReplace("test-compat-teamsize1", nullptr, RocketForge::StageCompatInfo{.minAgentTeamSize = 1});
	RocketForge::StageRegistry::RegisterOrReplace("test-compat-teamsize3", nullptr, RocketForge::StageCompatInfo{.minAgentTeamSize = 3});

	Agent agent1; agent1.maxTeamSize = 1;
	Agent agent3; agent3.maxTeamSize = 3;

	auto for1 = RocketForge::StageRegistry::GetCompatibleStages(agent1);
	auto for3 = RocketForge::StageRegistry::GetCompatibleStages(agent3);

	auto contains = [](const std::vector<std::string>& v, const std::string& s) {
		return std::find(v.begin(), v.end(), s) != v.end();
	};

	// agent with maxTeamSize=3 sees both stages
	ASSERT_TRUE(contains(for3, "test-compat-teamsize1"));
	ASSERT_TRUE(contains(for3, "test-compat-teamsize3"));

	// agent with maxTeamSize=1 sees only the size-1 stage
	ASSERT_TRUE(contains(for1, "test-compat-teamsize1"));
	ASSERT_FALSE(contains(for1, "test-compat-teamsize3"));
}

TEST(StageRegistry, GetCompatInfo_ReturnsDefaultForUnknown) {
	RocketForge::StageCompatInfo info = RocketForge::StageRegistry::GetCompatInfo("nonexistent-stage");
	ASSERT_EQ(info.minAgentTeamSize, 1);
}

namespace {
	class RegistryNoUpdateCallStage : public RocketForge::TrainingStage {
	public:
		explicit RegistryNoUpdateCallStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {
			timestepsPerIteration = 123'000;
		}
	};
}

REGISTER_STAGE("test-registry-update-configs", RegistryNoUpdateCallStage, RocketForge::StageCompatInfo{});

TEST(StageRegistry, CreateAppliesStagePropertiesWithoutExplicitUpdateConfigs) {
	std::unique_ptr<RocketForge::TrainingStage> stage =
		RocketForge::StageRegistry::Create("test-registry-update-configs", std::make_unique<Agent>());
	ASSERT_EQ(stage->learnerConfig.rollout.timestepsPerIteration, 123'000);
}

TEST(StageRegistry, RejectsASecondRegistrationOfOneNameAndKeepsTheFirst) {
	const std::string name = "test-registry-duplicate";
	RocketForge::StageRegistry::RegisterOrReplace(name, nullptr, RocketForge::StageCompatInfo{.minAgentTeamSize = 2});

	EXPECT_THROW(
		RocketForge::StageRegistry::Register(name, nullptr, RocketForge::StageCompatInfo{.minAgentTeamSize = 3}),
		std::runtime_error
	);
	EXPECT_EQ(RocketForge::StageRegistry::GetCompatInfo(name).minAgentTeamSize, 2);
}

namespace {
	class RegistryCopiedStage : public RocketForge::TrainingStage {
	public:
		explicit RegistryCopiedStage(std::unique_ptr<Agent> agent) : TrainingStage(std::move(agent)) {}
	};
}

TEST(StageRegistry, RejectsAStageClassRegisteredUnderASecondName) {
	const RocketForge::StageEntry entry{nullptr, RocketForge::StageCompatInfo{}};
	const std::type_index stageType(typeid(RegistryCopiedStage));
	RocketForge::StageRegistry::Register("test-registry-class-first", entry, stageType, "RegistryCopiedStage");

	// A registration line copied from another stage, with its name changed and its class left behind.
	try {
		RocketForge::StageRegistry::Register("test-registry-class-copy", entry, stageType, "RegistryCopiedStage");
		FAIL() << "Registered one stage class under two names";
	} catch (const std::runtime_error& error) {
		const std::string message = error.what();

		EXPECT_NE(message.find("RegistryCopiedStage"), std::string::npos) << message;
		EXPECT_NE(message.find("test-registry-class-first"), std::string::npos) << message;
		EXPECT_NE(message.find("test-registry-class-copy"), std::string::npos) << message;
	}

	const std::vector<std::string> stages = RocketForge::StageRegistry::GetAvailableStages();
	EXPECT_EQ(std::count(stages.begin(), stages.end(), "test-registry-class-copy"), 0);
}
