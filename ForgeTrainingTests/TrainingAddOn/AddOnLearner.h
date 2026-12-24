#pragma once

#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

/** A small PPO learner and random experience for it, shared by the tests of the parts a bot can add or replace. */
namespace ForgeTests {
	constexpr int OBS_WIDTH = 12;
	constexpr int ACTIONS = 5;
	constexpr int SHARED_WIDTH = 10;
	constexpr int64_t ROWS = 64;
	constexpr float RATE = 1e-3f;
	constexpr uint64_t NETWORK_SEED = 20261219;
	constexpr int BUFFER_SEED = 77;
	constexpr const char* REPLAYS = "Debug/Training Graph Replays";

	struct LearnerSetup {
		std::vector<RocketForge::TrainingAddOnConfig> addOns;
		bool sharedHead = true;

		/** Turns on RocketForge's own goal critic, which also gives the critic a trunk. */
		bool goalCritic = false;

		/** Gives the critic a trunk without the goal critic. */
		bool criticTrunk = false;

		/** Turns on RocketForge's self-imitation, whose rollouts the test prepares itself. */
		bool selfImitation = false;
		RocketForge::TrainingPrecision precision = RocketForge::TrainingPrecision::FP32;
		bool trainingGraphs = false, standardizeObs = false;
		float policyRate = RATE, criticRate = RATE;
		int criticNetworks = 1;

		/** Trains the policy with Wiener Adam and gives the critic HL-Gauss, both of which treat a rollout's first pass differently. */
		bool firstPassFeatures = false;
		int64_t microBatchRows = ROWS / 4;
		std::optional<RocketForge::CustomOptimizerConfig> policyOptimizer, criticOptimizer;
		RocketSim::GameMode gameMode = RocketSim::GameMode::SOCCAR;
	};

	RocketForge::LearnerConfig MakeConfig(const LearnerSetup& setup);

	/** A learner together with the settings it reads, which are declared first so they outlive it. */
	struct TestLearner {
		std::unique_ptr<RocketForge::LearnerConfig> config;
		std::unique_ptr<RocketForge::PPOLearner> learner;

		RocketForge::PPOLearner* operator->() const { return learner.get(); }

		RocketForge::PPOLearner& operator*() const { return *learner; }
	};

	/** Builds the learner with weights drawn from NETWORK_SEED. */
	TestLearner MakeLearner(const LearnerSetup& setup, torch::Device device = torch::kCPU);

	/** ROWS random rows with valid actions, drawn from seed. */
	RocketForge::ExperienceTensors MakeExperience(torch::Device device, uint64_t seed);

	/** Runs one update on data and returns its report. */
	RocketForge::Report TrainOn(RocketForge::PPOLearner& learner, RocketForge::ExperienceTensors data, int update = 0);

	/** Runs `updates` updates, each on its own experience, and returns the last one's report. */
	RocketForge::Report Train(RocketForge::PPOLearner& learner, int updates = 1);

	/** A CPU copy of the model's weights, flattened. */
	torch::Tensor Weights(const RocketForge::Model& model);

	/** A device, precision and choice of CUDA graphs to train with. */
	struct TrainingRun {
		torch::Device device;
		RocketForge::TrainingPrecision precision;
		bool graphs;

		std::string Name() const;
	};

	/** The CPU in FP32, and with a GPU, every precision there with and without graphs. */
	std::vector<TrainingRun> TrainingRuns();

	/** Expects actual to have every network of expected, with exactly its weights. */
	void ExpectSameNetworks(const RocketForge::PPOLearner& actual, const RocketForge::PPOLearner& expected);

	/** What building the learner throws, or an empty string when it builds. */
	std::string BuildError(const LearnerSetup& setup);
}
