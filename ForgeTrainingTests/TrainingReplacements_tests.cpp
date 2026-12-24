#include "TestSupport.h"
#include "TrainingAddOn/AddOnLearner.h"
#include "TrainingAddOn/ClippedPolicyLoss.h"
#include "TrainingAddOn/CuriosityReward.h"
#include "TrainingAddOn/OwnValueCritic.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnSet.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/Checkpoints/CheckpointFolders.h>
#include <Storage/ImportedModelStorage.h>

#include <gtest/gtest.h>
#include <torch/cuda.h>

#include <fstream>
#include <functional>
#include <limits>

using namespace RocketForge;
using namespace ForgeTests;
using nlohmann::json;
using torch::Tensor;

namespace {
	// The rewards of a rollout of ROWS rows that the add-on set at hand adds to.
	class RewardRollout {
	public:
		explicit RewardRollout(TrainingAddOnSet& addOns, const std::vector<Tensor>& values) : _addOns(addOns), _values(values) {}

		Tensor Add(Tensor rewards, Report& report) {
			const auto unused = [] { return Tensor(); };
			const AddOnRolloutSource source{
				.label = [](const std::string&) { return Tensor(); },
				.rewards = rewards,
				.obs = unused,
				.truncObs = unused,
				.actions = unused,
				.actionMasks = unused,
				.logProbs = unused,
				.policyProbs = unused,
				.values = _values,
				.truncValues = {}
			};
			_addOns.AddRewards(source, rewards, report);

			return rewards;
		}

	private:
		TrainingAddOnSet& _addOns;
		const std::vector<Tensor>& _values;
	};

	// Doubles the rewards it is shown, or returns the bad ones its "bad" setting names.
	class DoubledReward : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestDoubledReward";

		explicit DoubledReward(const TrainingAddOnBuild& build) : _bad(build.settings.value("bad", "")) {}

		bool AddsRewards() const override { return true; }

		Tensor RolloutRewards(const RolloutRewardRows& rows) override {
			if (_bad == "shape")
				return rows.rewards.unsqueeze(1);
			if (_bad == "nonfinite")
				return torch::full_like(rows.rewards, std::numeric_limits<float>::quiet_NaN());

			return _bad == "none" ? Tensor() : rows.rewards.clone();
		}

	private:
		std::string _bad;
	};

	// A policy loss that isn't one term per row.
	class MeanPolicyLossAddOn : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestMeanPolicyLoss";

		explicit MeanPolicyLossAddOn(const TrainingAddOnBuild&) {}

		bool ReplacesPolicyLoss() const override { return true; }

		Tensor PolicyLoss(const TrainingRows& rows) override { return rows.logProbs.mean(); }
	};

	// Keeps the action probabilities of the last microbatch the update showed it, and its observations and masks.
	class ProbsRecorder : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestProbsRecorder";
		static inline Tensor probs, obs, masks;

		explicit ProbsRecorder(const TrainingAddOnBuild&) {}

		Tensor Loss(const TrainingRows& rows) override {
			probs = rows.probs.detach().clone();
			obs = rows.obs.clone();
			masks = rows.actionMasks.clone();

			return {};
		}
	};

	std::string ConfigError(LearnerConfig config) {
		try {
			PPOLearner(OBS_WIDTH, ACTIONS, config, torch::kCPU);
		} catch (const std::invalid_argument& error) {
			return error.what();
		}

		return {};
	}

	REGISTER_TRAINING_ADDON("TestProbsRecorder", ProbsRecorder)
	REGISTER_TRAINING_ADDON("TestDoubledReward", DoubledReward)
	REGISTER_TRAINING_ADDON("TestMeanPolicyLoss", MeanPolicyLossAddOn)
}

TEST(CustomPolicyLoss, PposOwnObjectiveThroughTheHookTrainsTheSameWeights) {
	constexpr int UPDATES = 3;

	for (const TrainingRun& run : TrainingRuns()) {
		SCOPED_TRACE(run.Name());
		const LearnerSetup setup{.precision = run.precision, .trainingGraphs = run.graphs};
		LearnerSetup replaced = setup;
		replaced.addOns = {{ClippedPolicyLoss::NAME}};
		const TestLearner builtIn = MakeLearner(setup, run.device);
		const TestLearner custom = MakeLearner(replaced, run.device);
		const Tensor built = Weights(custom->Networks().Policy());

		const Report builtInReport = Train(*builtIn, UPDATES);
		const Report customReport = Train(*custom, UPDATES);

		EXPECT_FALSE(Weights(custom->Networks().Policy()).equal(built));
		ExpectSameNetworks(*custom, *builtIn);
		EXPECT_EQ(customReport["Policy/Loss"], builtInReport["Policy/Loss"]);
		EXPECT_EQ(customReport.Has(REPLAYS) && customReport[REPLAYS] > 0, run.graphs);
	}
}

TEST(CustomPolicyLoss, ADifferentLossTrainsThePolicyDifferently) {
	// Without a shared head, nothing the policy's loss trains reaches the critic.
	const TestLearner builtIn = MakeLearner({.sharedHead = false});
	const TestLearner narrow = MakeLearner({.addOns = {{ClippedPolicyLoss::NAME, {{"clipRange", 0.01f}}}}, .sharedHead = false});

	Train(*builtIn);
	Train(*narrow);

	EXPECT_FALSE(Weights(narrow->Networks().Policy()).equal(Weights(builtIn->Networks().Policy())));
	EXPECT_TRUE(Weights(*narrow->Networks().Critic()).equal(Weights(*builtIn->Networks().Critic())));
}

TEST(CustomPolicyLoss, ALossWithoutATermForEachRowIsRefusedByTheAddOnsName) {
	const TestLearner learner = MakeLearner({.addOns = {{MeanPolicyLossAddOn::NAME}}});

	try {
		Train(*learner);
		FAIL() << "a policy loss of one number was accepted";
	} catch (const c10::Error& error) {
		EXPECT_NE(std::string(error.what()).find(MeanPolicyLossAddOn::NAME), std::string::npos) << error.what();
	}
}

TEST(CustomPolicyLoss, TwoReplacementsOrTheEntropyControllerAreRefused) {
	const std::string twice = BuildError({.addOns = {{ClippedPolicyLoss::NAME}, {MeanPolicyLossAddOn::NAME}}});
	EXPECT_NE(twice.find(std::string("\"") + ClippedPolicyLoss::NAME + "\" already replaces the policy loss"), std::string::npos) << twice;

	LearnerConfig config = MakeConfig({.addOns = {{ClippedPolicyLoss::NAME}}});
	config.PPO().useEntropyController.emplace();
	const std::string controlled = ConfigError(config);
	EXPECT_NE(controlled.find("the entropy controller can't measure"), std::string::npos) << controlled;
}

TEST(PPOLearner, InferredPolicyProbabilitiesMatchTheUpdatesForAnyMicrobatch) {
	// At a policy rate this small the weights don't move, so the update's probabilities stay those of the built policy.
	constexpr float STILL = 1e-30f;
	const TestLearner chunked = MakeLearner({.addOns = {{ProbsRecorder::NAME}}, .policyRate = STILL, .criticRate = 0});
	Train(*chunked);
	EXPECT_TRUE(torch::allclose(chunked->InferPolicyProbs(ProbsRecorder::obs, ProbsRecorder::masks), ProbsRecorder::probs));

	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED);
	const Tensor probs = chunked->InferPolicyProbs(data.states, data.actionMasks);

	ASSERT_EQ(probs.sizes(), (std::vector<int64_t>{ROWS, ACTIONS}));
	EXPECT_FALSE(probs.requires_grad());
	EXPECT_TRUE(torch::allclose(probs.sum(1), torch::ones({ROWS})));

	const Tensor masked = probs.masked_select(data.actionMasks == 0);
	const float floor = chunked->Config().networks.inference.minActionProbability;
	EXPECT_LE(masked.max().item<float>(), floor);

	constexpr int64_t WHOLE = ROWS, UNEVEN = 7;

	for (const int64_t microBatchRows : {WHOLE, UNEVEN}) {
		SCOPED_TRACE(microBatchRows);
		const TestLearner other = MakeLearner({.microBatchRows = microBatchRows});
		EXPECT_TRUE(torch::allclose(other->InferPolicyProbs(data.states, data.actionMasks), probs));
	}
}

TEST(NetworkReward, EachAddOnSeesTheRewardsThoseBeforeItAdded) {
	const TestLearner learner = MakeLearner({.addOns = {{CuriosityReward::NAME, {{"weight", 0.5f}}}, {DoubledReward::NAME}}});
	TrainingAddOnSet& addOns = *learner->CustomAddOns();
	ASSERT_TRUE(addOns.AddsRewards());

	const Tensor errors = torch::arange(1, ROWS + 1).to(torch::kFloat32);
	const Tensor rewards = torch::ones({ROWS});
	Report report;
	const std::vector<Tensor> values = {errors, Tensor()};
	const Tensor total = RewardRollout(addOns, values).Add(rewards, report);

	// The first rollout's errors are divided by their own mean, so the reward's mean is its weight.
	const Tensor curiosity = errors / errors.mean() * 0.5f;
	EXPECT_TRUE(torch::allclose(total, 2 * (rewards + curiosity)));
	EXPECT_TRUE(rewards.equal(torch::ones({ROWS}))) << "the rollout's own rewards changed in place";
	EXPECT_FLOAT_EQ(report["Add-Ons/TestCuriosityReward Reward"], 0.5f);
	EXPECT_FLOAT_EQ(report["Add-Ons/TestDoubledReward Reward"], 1.5f);
}

TEST(NetworkReward, RewardsThatAreNotOneFiniteNumberPerRowAreRefused) {
	for (const char* bad : {"shape", "nonfinite"}) {
		SCOPED_TRACE(bad);
		const TestLearner learner = MakeLearner({.addOns = {{DoubledReward::NAME, {{"bad", bad}}}}});
		Report report;
		EXPECT_THROW(RewardRollout(*learner->CustomAddOns(), {}).Add(torch::ones({ROWS}), report), c10::Error);
	}

	const TestLearner none = MakeLearner({.addOns = {{DoubledReward::NAME, {{"bad", "none"}}}}});
	Report report;
	const Tensor rewards = torch::ones({ROWS});
	EXPECT_TRUE(RewardRollout(*none->CustomAddOns(), {}).Add(rewards, report).equal(rewards));
}

TEST(NetworkReward, ADecomposedCriticRefusesTheAddOn) {
	LearnerConfig config = MakeConfig({.addOns = {{CuriosityReward::NAME}}});
	config.critic.decomposed.enabled = true;
	const std::string error = ConfigError(config);
	EXPECT_NE(error.find("a decomposed critic can't train on"), std::string::npos) << error;
}

TEST(NetworkReward, OnlyThePredictorLearnsAndTheErrorShrinks) {
	const TestLearner learner = MakeLearner({.addOns = {{CuriosityReward::NAME, {{"learningRate", 0.01f}}}}});
	const auto headOf = [&](const char* name) -> Model& {
		return *learner->FindModel(std::string("addon_") + CuriosityReward::NAME + "_" + name);
	};
	const auto error = [&] {
		torch::NoGradGuard noGrad;
		const Tensor obs = MakeExperience(torch::kCPU, NETWORK_SEED + 1).states;
		return learner->CustomAddOns()->RolloutValues({obs, obs}).at(0).mean().item<float>();
	};
	const Tensor target = Weights(headOf(CuriosityReward::TARGET_NAME));
	const float before = error();
	constexpr int UPDATES = 10;

	Train(*learner, UPDATES);

	EXPECT_TRUE(Weights(headOf(CuriosityReward::TARGET_NAME)).equal(target));
	EXPECT_LT(error(), before);
}

TEST(NoCritic, AStageWithoutOneTrainsThePolicy) {
	struct Case {
		const char* name;
		LearnerSetup setup;
	};

	const Case cases[] = {
		{"shared head", {.criticNetworks = 0}},
		{"no shared head", {.sharedHead = false, .criticNetworks = 0}},
		{"standardized observations", {.sharedHead = false, .standardizeObs = true, .criticNetworks = 0}}
	};

	for (const Case& stage : cases) {
		SCOPED_TRACE(stage.name);
		const TestLearner learner = MakeLearner(stage.setup);
		EXPECT_EQ(learner->Networks().Critic(), nullptr);
		const Tensor built = Weights(learner->Networks().Policy());

		const Report report = Train(*learner);

		EXPECT_FALSE(Weights(learner->Networks().Policy()).equal(built));
		EXPECT_FALSE(report.Has("Critic/Loss"));
		EXPECT_FALSE(report.Has("Critic/Update Magnitude"));
	}
}

TEST(NoCritic, TheUpdateStaysInItsGraphs) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	const TestLearner learner = MakeLearner({.trainingGraphs = true, .criticNetworks = 0}, device);
	constexpr int UPDATES = 3;

	const Report report = Train(*learner, UPDATES);

	EXPECT_TRUE(report.Has(REPLAYS) && report[REPLAYS] > 0);
}

TEST(NoCritic, TheSharedHeadTrainsAtThePolicysRate) {
	constexpr float CRITIC_RATE = RATE / 10;
	const TestLearner without = MakeLearner({.criticRate = CRITIC_RATE, .criticNetworks = 0});
	EXPECT_EQ(without->Training().SharedHeadGroup()->LearningRate(), RATE);

	const TestLearner with = MakeLearner({.criticRate = CRITIC_RATE});
	EXPECT_EQ(with->Training().SharedHeadGroup()->LearningRate(), CRITIC_RATE);
}

TEST(NoCritic, PartsThatNeedACriticAreRefusedByName) {
	struct Case {
		const char* named;
		std::function<void(LearnerConfig&)> enable;
	};

	const Case cases[] = {
		{"decomposed critic", [](LearnerConfig& config) { config.critic.decomposed.enabled = true; }},
		{"Goal Critic", [](LearnerConfig& config) { config.PPO().useGoalCritic.emplace(); }},
		{"HL-Gauss", [](LearnerConfig& config) { config.critic.useHlGauss.emplace(); }},
		{"Self Imitation", [](LearnerConfig& config) { config.PPO().useSelfImitation.emplace(); }},
		{"shareCriticTrunk", [](LearnerConfig& config) { config.PPO().shareCriticTrunk = true; }},
		{"Critic Target Lambda", [](LearnerConfig& config) { config.advantages.criticTargetLambda = 0.9f; }},
		{"Reach encoder coupling", [](LearnerConfig& config) { config.PPO().useReachability.emplace().encoderCoupling.emplace(); }},
	};

	for (const Case& part : cases) {
		SCOPED_TRACE(part.named);
		LearnerConfig config = MakeConfig({.criticNetworks = 0});
		EXPECT_EQ(AlgorithmValidationError(config), nullptr);

		part.enable(config);

		const char* error = AlgorithmValidationError(config);
		ASSERT_NE(error, nullptr);
		EXPECT_NE(std::string(error).find(part.named), std::string::npos) << error;
	}

	EXPECT_NE(AlgorithmValidationError(MakeConfig({.criticNetworks = -1})), nullptr);
}

TEST(NoCritic, CheckpointsMoveBetweenStagesWithAndWithoutACritic) {
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("no-critic");

	// The learner writes the stats first, and SaveTo checks its networks against them.
	const auto save = [&](PPOLearner& learner, int criticNetworks) {
		std::ofstream(folder / RUNNING_STATS_FILE_NAME) << json{{"critic_networks", criticNetworks}, {"total_timesteps", ROWS}};
		learner.SaveTo(folder);
	};

	const TestLearner without = MakeLearner({.criticNetworks = 0});
	Train(*without);
	save(*without, 0);

	EXPECT_FALSE(std::filesystem::exists(folder / "CRITIC.lt"));
	EXPECT_EQ(CheckpointFolders::CheckpointCriticNetworks(folder), 0);
	const auto files = RocketForgeTraining::InspectImportedModelTrainingFiles(folder);
	EXPECT_EQ(files.MissingTrainingFiles(), std::vector<std::string>{});

	const TestLearner resumed = MakeLearner({.criticNetworks = 0});
	resumed->LoadFrom(folder);
	ExpectSameNetworks(*resumed, *without);

	// A stage that adds a critic keeps the policy and starts the critic as it was built.
	const TestLearner with = MakeLearner({});
	const Tensor builtCritic = Weights(*with->Networks().Critic());
	with->LoadFrom(folder);
	EXPECT_TRUE(Weights(with->Networks().Policy()).equal(Weights(without->Networks().Policy())));
	EXPECT_TRUE(Weights(*with->Networks().Critic()).equal(builtCritic));

	// A stage that drops the critic leaves the saved one behind, also when it saves into the same folder.
	// It reads none of the critic's files, so it loads without them too.
	Train(*with);
	save(*with, 1);
	ASSERT_TRUE(std::filesystem::exists(folder / "CRITIC.lt"));
	std::filesystem::remove(folder / "CRITIC.lt");
	const TestLearner dropped = MakeLearner({.criticNetworks = 0});
	dropped->LoadFrom(folder);
	EXPECT_TRUE(Weights(dropped->Networks().Policy()).equal(Weights(with->Networks().Policy())));
	save(*dropped, 0);
	EXPECT_FALSE(std::filesystem::exists(folder / "CRITIC.lt"));
	EXPECT_FALSE(std::filesystem::exists(folder / "CRITIC_OPTIM.lt"));
}

TEST(NoCritic, AStageResumesFromAGoalCriticsCheckpoint) {
	const TestLearner goal = MakeLearner({.goalCritic = true});
	Train(*goal);
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("no-critic-from-goal");
	std::ofstream(folder / RUNNING_STATS_FILE_NAME)
		<< json{{"critic_networks", 1}, {"goal_critic", true}, {"critic_trunk", true}, {"total_timesteps", ROWS}};
	goal->SaveTo(folder);

	const TestLearner without = MakeLearner({.criticNetworks = 0});
	without->LoadFrom(folder);

	EXPECT_TRUE(Weights(without->Networks().Policy()).equal(Weights(goal->Networks().Policy())));
	Train(*without);
}
