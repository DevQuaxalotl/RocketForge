#include <gtest/gtest.h>
#include "TestSupport.h"
#include <Storage/ImportedModelStorage.h>

#include <fstream>
#include <ATen/Parallel.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeInference/Networks/HlGaussCheckpoint.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeInference/Agents/Agent.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RocketForgeInference/EntityObs/EntityObs.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>

using namespace RocketForge;

TEST(HlGauss, MixedFormatRolloutUsesLiveEntityValueForTimeoutsAndSavesActorOnlyPolicy) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	auto makeEnv = [](int index, const RLGC::EnvCreateConfig&) {
		RLGC::EnvCreateResult env{};
		env.arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);

		for (int pair = 0; pair <= index; ++pair) {
			env.arena->AddCar(RocketSim::Team::BLUE);
			env.arena->AddCar(RocketSim::Team::ORANGE);
		}

		env.obsBuilder = new RocketForge::EntityObs(3);
		env.actionParser = new RLGC::DefaultAction;
		env.stateSetter = new RLGC::KickoffState;
		env.rewards = {{new RLGC::VelocityPlayerToBallReward, 1.f}};
		return env;
	};

	Agent agent;
	{
		using namespace RocketForge::Entity;
		agent.ConfigureEntityEncoder(
			{.width = 24, .layers = {CrossAttention{Tokens::Self, Tokens::Field, 3}, Repeat(2, {FeedForward{Tokens::Self, 32}})}},
			{16}
		);
	}
	RocketForge::LearnerConfig config;
	config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
	config.numGames = 3;
	config.networks.policy = agent.policy;
	config.networks.critic = agent.critic;
	config.networks.sharedHead = agent.sharedHead;
	config.PPO().useReachability.emplace();
	config.critic.useHlGauss.emplace();
	ASSERT_TRUE(config.UsesHlGauss());
	ASSERT_FALSE(config.PPO().useReachability->gateEnabled);

	config.critic.useHlGauss->warmPasses = 0;
	config.advantages.criticTargetLambda = 1.f;
	config.rollout.batchSize = config.rollout.timestepsPerIteration = 24;
	config.rollout.microBatchSize = 8;
	config.PPO().epochs = 1;

	config.PPO().useEntropyController.reset();
	config.obsStandardization.enabled = true;
	config.advantages.standardizeReturns = false;
	config.sendMetrics = config.skillTracker.enabled = false;

	config.runtime.checkpointFolder = RocketForgeTests::TestTempDir();
	config.runtime.checkpointSnapshotFolder = RocketForgeTests::TestTempDir("snapshots");
	config.runtime.stopAfterIterations = 2;

	int reports = 0;
	config.runtime.onIterationReport = [&](const Report& report) {
		++reports;
		ASSERT_GT(report["Reach/Training Rows"], 0);
		ASSERT_EQ(report["Critic/Target Lambda"], 1.f);
		ASSERT_GT(report["Debug/Fisher Rows"], 0);
		ASSERT_EQ(report["Debug/Critic HL-Gauss Live"], 1);
		ASSERT_EQ(report["Debug/Critic HL-Gauss Passes"], reports);

		for (const char* key :
			 {"Critic/Value Error 1v1", "Critic/Value Error 2v2", "Critic/Value Error 3v3", "Critic/HL-Gauss Cross Entropy"}) {
			ASSERT_TRUE(report.Has(key)) << key;
			ASSERT_TRUE(std::isfinite(report[key])) << key;
		}
	};

	// The learner's constructor sets torch's thread count, so these tiny attention batches drop to one worker after it.
	// The previous count is restored when the test ends.
	struct RestoreTorchThreads {
		int previous = at::get_num_threads();

		~RestoreTorchThreads() { at::set_num_threads(previous); }
	} restoreThreads;

	Learner learner(makeEnv, config);
	ASSERT_NE(learner.TrainingAlgorithm().GoalHead(), nullptr);
	at::set_num_threads(1);
	learner.Start();
	ASSERT_EQ(reports, 2);

	const auto checkpoint = config.runtime.checkpointFolder / std::to_string(learner.TotalTimesteps());
	const auto snapshot = config.runtime.checkpointSnapshotFolder / checkpoint.filename();

	std::filesystem::create_directories(snapshot);
	std::ofstream(snapshot / "TRANSFER_ADAM.lt") << "stale";

	const bool saveVersionSnapshot = true;
	learner.Save(saveVersionSnapshot);
	ASSERT_FALSE(std::filesystem::exists(snapshot / "TRANSFER_ADAM.lt"));

	const auto saved = HlGaussCheckpoint::Read(checkpoint);
	ASSERT_TRUE(saved.has_value());
	ASSERT_TRUE(saved->live);

	const auto inspection = RocketForgeTraining::InspectImportSource(snapshot);
	ASSERT_TRUE(inspection.files.usesHlGauss);
	ASSERT_TRUE(inspection.files.CanResumeTraining());
	const auto imported = RocketForgeTests::TestTempDir("imported");
	std::filesystem::create_directories(imported);
	for (const auto& name : inspection.filesToCopy)
		std::filesystem::copy_file(snapshot / name, imported / name);

	RocketForge::PPOLearner restored(learner.ObsSize(), learner.NumActions(), config, torch::kCPU);
	restored.LoadFrom(imported);
	ASSERT_TRUE(restored.Readout().UsesHistogram());
	for (const char* name : {"hlg", "goal_critic", "reach_phi", "reach_psi_car", "reach_psi_ball"})
		ASSERT_TRUE(torch::equal(restored.FindModel(name)->CopyParams(), learner.TrainingAlgorithm().FindModel(name)->CopyParams()))
			<< name;

	std::ofstream(imported / "REACH_PHI_OPTIM.lt", std::ios::trunc).close();
	ASSERT_FALSE(RocketForgeTraining::InspectImportSource(imported).files.CanResumeTraining());
	std::ofstream(snapshot / "HLG_OPTIM.lt", std::ios::trunc).close();
	ASSERT_FALSE(RocketForgeTraining::InspectImportSource(snapshot).files.CanResumeTraining());
	ASSERT_EQ(learner.TrainingAlgorithm().ClonePolicy().Histogram(), nullptr);
}
