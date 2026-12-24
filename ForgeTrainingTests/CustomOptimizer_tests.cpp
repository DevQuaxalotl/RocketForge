#include "TestSupport.h"
#include "CustomOptimizer/PlainAdam.h"
#include "TrainingAddOn/AddOnLearner.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/AlgorithmValidation.h>
#include <RocketForgeLearner/Training/TrainableNetworks.h>

#include <gtest/gtest.h>
#include <torch/cuda.h>

using namespace RocketForge;
using namespace ForgeTests;
using nlohmann::json;
using torch::Tensor;

namespace {
	constexpr double RELATIVE_TOLERANCE = 1e-3, ABSOLUTE_TOLERANCE = 1e-5;

	CustomOptimizerConfig PlainAdamLike(const LearnerConfig& config, json settings = json::object()) {
		settings["epsilon"] = config.training.optimizer.adamEpsilon;

		return {PlainAdam::NAME, std::move(settings)};
	}

	// Trains every network of the policy's and the critic's groups with PlainAdam.
	LearnerSetup WithPlainAdam(LearnerSetup setup, const json& settings = json::object()) {
		setup.policyOptimizer = setup.criticOptimizer = PlainAdamLike(MakeConfig(setup), settings);

		return setup;
	}

	void ExpectCloseNetworks(const PPOLearner& actual, const PPOLearner& expected) {
		for (const Model* model : expected.Models()) {
			const Model* other = actual.FindModel(model->modelName);
			ASSERT_NE(other, nullptr) << model->modelName;
			EXPECT_TRUE(torch::allclose(Weights(*other), Weights(*model), RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE)) << model->modelName;
		}
	}

	// Steps like SGD, and declares the state its settings ask for.
	class PlainSgd : public CustomOptimizer {
	public:
		static constexpr const char* NAME = "TestPlainSgd";

		explicit PlainSgd(const CustomOptimizerBuild& build) : _parameters(build.parameters), _rate(build.learningRate) {
			const std::string state = build.settings.value("state", "");
			if (state == "empty name")
				build.addState("", torch::zeros({}));
			else if (state == "twice")
				for (int i = 0; i < 2; ++i)
					build.addState("same", torch::zeros({}));
			else if (state == "undefined")
				build.addState("unset", {});
		}

		void Step() override {
			for (const ModelParameter& parameter : _parameters) {
				Tensor weights = parameter.tensor;
				if (weights.grad().defined())
					weights.sub_(weights.grad() * _rate);
			}
		}

	private:
		std::vector<ModelParameter> _parameters;
		Tensor _rate;
	};

	// Trains one head on the value targets with the optimizer its settings name.
	class OptimizedHead : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestOptimizedHead";

		explicit OptimizedHead(const TrainingAddOnBuild& build) :
				_head(build.addHead(
					"head",
					{.inputs = build.featureWidth,
					 .outputs = 1,
					 .learningRate = RATE,
					 .customOptimizer = CustomOptimizerConfig{build.settings.at("optimizer").get<std::string>()}}
				)) {}

		bool SupportsCapture() const override { return true; }

		Tensor Loss(const TrainingRows& rows) override {
			const Tensor predicted = _head.Forward(rows.features).flatten().to(torch::kFloat32);

			return ((predicted - rows.returns).square() * rows.valid).sum() / rows.validCount;
		}

	private:
		Model& _head;
	};

	REGISTER_OPTIMIZER("TestPlainSgd", PlainSgd)
	REGISTER_TRAINING_ADDON("TestOptimizedHead", OptimizedHead)
}

TEST(CustomOptimizer, AdamWrittenAsOneTrainsAsTheBuiltInAdamDoes) {
	constexpr int UPDATES = 3;
	const TestLearner builtIn = MakeLearner({.goalCritic = true});
	const TestLearner custom = MakeLearner(WithPlainAdam({.goalCritic = true}));
	const Tensor built = Weights(custom->Networks().Policy());

	Train(*builtIn, UPDATES);
	const Report report = Train(*custom, UPDATES);

	EXPECT_FALSE(Weights(custom->Networks().Policy()).equal(built));
	ExpectCloseNetworks(*custom, *builtIn);

	const PPOConfig& ppo = custom->Config().PPO();
	const int stepsPerUpdate = ppo.epochs * static_cast<int>(ROWS / custom->Config().rollout.batchSize);

	for (const std::string network : {"policy", "critic", "critic_trunk", "goal_critic"}) {
		SCOPED_TRACE(network);
		EXPECT_EQ(report[PlainAdam::STEPS_METRIC + network], UPDATES * stepsPerUpdate);
		EXPECT_EQ(report[PlainAdam::PASSES_METRIC + network], UPDATES * ppo.epochs);
	}
}

TEST(CustomOptimizer, TheSelfImitationScoringHeadsFollowTheCriticsChoice) {
	const TestLearner learner = MakeLearner(WithPlainAdam({.selfImitation = true}));

	// The scoring heads are built the first time a rollout is prepared.
	ExperienceBuffer experience(NETWORK_SEED, learner->device);
	experience.data = MakeExperience(learner->device, NETWORK_SEED);
	const Tensor rewards = torch::rand({ROWS}), values = torch::zeros({ROWS}), terminals = torch::zeros({ROWS}, torch::kInt8);
	Report report;
	learner->PrepareSelfImitation(experience.data, rewards, values, rewards, terminals, {}, report);

	const bool firstIteration = false;
	learner->Learn(experience, report, firstIteration);

	for (const std::string head : {"sil_scoring_mean", "sil_scoring_upper1", "sil_scoring_upper2"}) {
		SCOPED_TRACE(head);
		EXPECT_EQ(report[PlainAdam::STEPS_METRIC + head], report[std::string(PlainAdam::STEPS_METRIC) + "critic"]);
		EXPECT_EQ(report[PlainAdam::PASSES_METRIC + head], learner->Config().PPO().epochs);
	}
}

TEST(CustomOptimizer, OneThatSupportsGraphsStepsInsideThem) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	constexpr int UPDATES = 3;
	const std::vector<TrainingAddOnConfig> addOns = {{OptimizedHead::NAME, {{"optimizer", PlainAdam::NAME}}}};

	for (const TrainingPrecision precision : {TrainingPrecision::FP32, TrainingPrecision::FP16, TrainingPrecision::BF16}) {
		SCOPED_TRACE(TRAINING_PRECISION_NAMES.NameOf(precision));
		const LearnerSetup setup{.addOns = addOns, .precision = precision, .trainingGraphs = true};
		const TestLearner eager = MakeLearner(WithPlainAdam(setup, {{"capture", false}}), device);
		const TestLearner captured = MakeLearner(WithPlainAdam(setup), device);

		const Report eagerReport = Train(*eager, UPDATES);
		const Report capturedReport = Train(*captured, UPDATES);

		EXPECT_FALSE(eagerReport.Has(REPLAYS));
		EXPECT_TRUE(capturedReport.Has(REPLAYS) && capturedReport[REPLAYS] > 0);
		ExpectCloseNetworks(*captured, *eager);

		const std::string steps = std::string(PlainAdam::STEPS_METRIC) + "policy";
		EXPECT_EQ(capturedReport[steps], eagerReport[steps]);
	}
}

TEST(CustomOptimizer, ACheckpointRestoresItsStateAndTheRateStaysTheStages) {
	const LearnerSetup setup = WithPlainAdam({});
	const TestLearner continued = MakeLearner(setup);
	Train(*continued);
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("custom-optimizer");
	continued->SaveTo(folder);

	LearnerSetup slower = setup;
	slower.policyRate = 0;
	const TestLearner resumed = MakeLearner(setup), frozen = MakeLearner(slower);
	resumed->LoadFrom(folder);
	frozen->LoadFrom(folder);

	const Report continuedReport = Train(*continued);
	const Report resumedReport = Train(*resumed);
	Train(*frozen);

	const std::string steps = std::string(PlainAdam::STEPS_METRIC) + "policy";
	EXPECT_EQ(resumedReport[steps], continuedReport[steps]);

	for (const Model* model : continued->Models())
		EXPECT_TRUE(Weights(*resumed->FindModel(model->modelName)).equal(Weights(*model))) << model->modelName;

	const TestLearner saved = MakeLearner(setup);
	saved->LoadFrom(folder);
	EXPECT_TRUE(Weights(frozen->Networks().Policy()).equal(Weights(saved->Networks().Policy())));
}

TEST(CustomOptimizer, AnotherOptimizersStateStartsItOver) {
	// A shared head would keep its own optimizer's state, so the loaded learner wouldn't train as a fresh one.
	const LearnerSetup builtIn{.sharedHead = false};
	const LearnerSetup custom = WithPlainAdam(builtIn);
	LearnerSetup sgd = builtIn;
	sgd.policyOptimizer = sgd.criticOptimizer = CustomOptimizerConfig{PlainSgd::NAME};

	struct Case {
		const char* name;
		LearnerSetup saved, loaded;
	};

	const Case cases[] =
		{{"built-in to custom", builtIn, custom}, {"custom to built-in", custom, builtIn}, {"custom to custom", sgd, custom}};

	for (const Case& change : cases) {
		SCOPED_TRACE(change.name);
		const TestLearner saved = MakeLearner(change.saved);
		Train(*saved);
		const std::filesystem::path folder = RocketForgeTests::TestTempDir("custom-optimizer-change");
		saved->SaveTo(folder);

		const TestLearner loaded = MakeLearner(change.loaded);
		loaded->LoadFrom(folder);
		EXPECT_TRUE(Weights(loaded->Networks().Policy()).equal(Weights(saved->Networks().Policy())));

		// A fresh optimizer over the loaded weights trains as the loaded learner does.
		const TestLearner fresh = MakeLearner(change.loaded);
		for (const Model* model : loaded->Models())
			fresh->FindModel(model->modelName)->CopyWeightsFrom(*model);
		Train(*loaded);
		Train(*fresh);
		EXPECT_TRUE(Weights(loaded->Networks().Policy()).equal(Weights(fresh->Networks().Policy())));
	}
}

TEST(CustomOptimizer, AnAddOnsHeadTrainsWithTheOneItNames) {
	const TestLearner sgd = MakeLearner({.addOns = {{OptimizedHead::NAME, {{"optimizer", PlainSgd::NAME}}}}});
	const TestLearner adam = MakeLearner({.addOns = {{OptimizedHead::NAME, {{"optimizer", PlainAdam::NAME}}}}});
	const std::string head = std::string("addon_") + OptimizedHead::NAME + "_head";
	const Tensor built = Weights(*sgd->FindModel(head));

	Train(*sgd);
	Train(*adam);

	EXPECT_FALSE(Weights(*sgd->FindModel(head)).equal(built));
	EXPECT_FALSE(Weights(*sgd->FindModel(head)).equal(Weights(*adam->FindModel(head))));
}

TEST(CustomOptimizer, AnUnknownNameOrBadSettingsOrStateIsRefused) {
	struct Case {
		CustomOptimizerConfig optimizer;
		const char* reason;
	};

	const Case cases[] = {
		{{"NoSuchOptimizer"}, "No optimizer is registered as \"NoSuchOptimizer\""},
		{{"NoSuchOptimizer"}, PlainAdam::NAME},
		{{PlainAdam::NAME, json::array()}, "must be a JSON object"},
		{{PlainAdam::NAME, {{"epsilon", "small"}}}, "\"epsilon\" of optimizer \"TestPlainAdam\" must be a number"},
		{{PlainAdam::NAME, {{"epsilon", -1}}}, "must be at least 0"},
		{{PlainSgd::NAME, {{"state", 3}}}, "rejected its settings"},
		{{PlainSgd::NAME, {{"state", "empty name"}}}, "needs a name"},
		{{PlainSgd::NAME, {{"state", "undefined"}}}, "needs a name"},
		{{PlainSgd::NAME, {{"state", "twice"}}}, "is declared twice"},
	};

	for (const Case& refused : cases) {
		SCOPED_TRACE(refused.optimizer.name + " " + refused.optimizer.settings.dump());
		const std::string error = BuildError({.policyOptimizer = refused.optimizer});
		EXPECT_NE(error.find(refused.reason), std::string::npos) << error;
	}
}

TEST(CustomOptimizer, PreflightRefusesPartsThisProgramDoesNotHold) {
	const auto preflightError = [](const LearnerSetup& setup) -> std::string {
		try {
			RequireRegisteredParts(MakeConfig(setup));
		} catch (const std::invalid_argument& error) {
			return error.what();
		}

		return {};
	};

	const CustomOptimizerConfig missing{"NoSuchOptimizer"}, negative{PlainAdam::NAME, {{"epsilon", -1}}};
	EXPECT_NE(preflightError({.policyOptimizer = missing}).find("NoSuchOptimizer"), std::string::npos);
	EXPECT_NE(preflightError({.criticOptimizer = missing}).find("NoSuchOptimizer"), std::string::npos);
	EXPECT_NE(preflightError({.criticOptimizer = negative}).find("must be at least 0"), std::string::npos);
	EXPECT_NE(preflightError({.addOns = {{"NoSuchAddOn"}}}).find("NoSuchAddOn"), std::string::npos);

	const LearnerSetup held = WithPlainAdam({.addOns = {{OptimizedHead::NAME, {{"optimizer", PlainSgd::NAME}}}}});
	EXPECT_EQ(preflightError(held), "");
}

TEST(CustomOptimizer, ItReplacesWienerAdamInTheAlgorithmsChecks) {
	LearnerConfig config = MakeConfig({.sharedHead = false});
	config.UsePPG();
	config.training.policy.optimizer = ModelOptimType::WIENER_ADAM;
	const char* error = AlgorithmValidationError(config);
	ASSERT_NE(error, nullptr);
	EXPECT_NE(std::string(error).find("WIENER_ADAM requires PPO"), std::string::npos) << error;

	config.training.policy.customOptimizer = CustomOptimizerConfig{PlainAdam::NAME};

	EXPECT_STREQ(AlgorithmValidationError(config), nullptr);
}
