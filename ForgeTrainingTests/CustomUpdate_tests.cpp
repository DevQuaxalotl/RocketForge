#include "TestSupport.h"
#include "TrainingAddOn/AddOnLearner.h"
#include "TrainingAddOn/ClippedPolicyLoss.h"
#include "TrainingAddOn/OwnPpoUpdate.h"
#include "TrainingAddOn/PhasedUpdate.h"
#include "TrainingAddOn/ReturnProbe.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/Optimizers/CustomOptimizer.h>

#include <gtest/gtest.h>
#include <torch/cuda.h>

#include <functional>
#include <limits>
#include <stdexcept>

using namespace RocketForge;
using namespace ForgeTests;
using torch::Tensor;

namespace {
	constexpr const char* SKIPPED_STEPS = "Optimizer/Skipped Steps";

	// Runs whatever the test at hand puts in script.
	class ScriptedUpdate : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestScriptedUpdate";
		static inline std::function<void(TrainingUpdate&)> script;

		explicit ScriptedUpdate(const TrainingAddOnBuild&) {}

		bool ReplacesUpdate() const override { return true; }

		void Update(TrainingUpdate& update) override { script(update); }
	};

	// A scripted update whose steps can run in CUDA graphs.
	class RecordedUpdate : public ScriptedUpdate {
	public:
		static constexpr const char* NAME = "TestRecordedUpdate";

		using ScriptedUpdate::ScriptedUpdate;

		bool SupportsCapture() const override { return true; }
	};

	// Notes which pass the learner said each of its steps belongs to, and leaves the weights alone.
	class PassRecorder : public CustomOptimizer {
	public:
		static constexpr const char* NAME = "TestPassRecorder";
		static inline std::vector<int> passes;

		explicit PassRecorder(const CustomOptimizerBuild&) { passes.clear(); }

		void BeginPass(int pass) override { _pass = pass; }

		void Step() override { passes.push_back(_pass); }

	private:
		int _pass = -1;
	};

	REGISTER_TRAINING_ADDON("TestScriptedUpdate", ScriptedUpdate)
	REGISTER_TRAINING_ADDON("TestRecordedUpdate", RecordedUpdate)
	REGISTER_OPTIMIZER("TestPassRecorder", PassRecorder)

	Report TrainWith(PPOLearner& learner, std::function<void(TrainingUpdate&)> script, int updates = 1) {
		ScriptedUpdate::script = std::move(script);
		Report report = Train(learner, updates);
		ScriptedUpdate::script = {};

		return report;
	}

	bool HasGradients(const PPOLearner& learner) {
		for (const Model* model : learner.Models())
			for (const Tensor& parameter : model->parameters())
				if (parameter.grad().defined())
					return true;

		return false;
	}

	// The gradients of a policy loss on every row, from a backward pass of the update's own.
	void BackwardOnRollout(TrainingUpdate& update) {
		const UpdateRows rows = update.Rollout();
		NetworkSet& networks = update.Networks();
		const Tensor probs = networks.PolicyProbs(networks.SharedFeatures(rows.obs), rows.actionMasks);
		const Tensor logProbs = (probs + 1e-11f).log().gather(1, rows.actions.unsqueeze(1)).flatten();
		(-(logProbs * rows.advantages).mean()).backward();
	}

	testing::AssertionResult Contains(const std::string& text, const std::string& part) {
		if (text.find(part) != std::string::npos)
			return testing::AssertionSuccess();

		return testing::AssertionFailure() << "\"" << part << "\" isn't in \"" << text << "\"";
	}

	std::string UpdateError(std::function<void(TrainingUpdate&)> script) {
		const TestLearner learner = MakeLearner({.addOns = {{ScriptedUpdate::NAME}}});

		try {
			TrainWith(*learner, std::move(script));
		} catch (const std::exception& error) {
			return error.what();
		}

		return {};
	}

	Tensor PolicyGradientLoss(const TrainingRows& rows) {
		return -(rows.logProbs * rows.advantages * rows.valid).sum() / rows.validCount;
	}
}

TEST(CustomUpdate, PpoThroughTheHookTrainsTheSameWeights) {
	constexpr int UPDATES = 3;

	const auto expectSame = [](const TrainingRun& run, bool firstPassFeatures) {
		SCOPED_TRACE(run.Name() + (firstPassFeatures ? ", Wiener Adam and HL-Gauss" : ", two critics"));
		LearnerSetup setup{
			.precision = run.precision,
			.trainingGraphs = run.graphs,
			.criticNetworks = firstPassFeatures ? 1 : 2,
			.firstPassFeatures = firstPassFeatures
		};
		const TestLearner builtIn = MakeLearner(setup, run.device);
		setup.addOns = {{OwnPpoUpdate::NAME}};
		const TestLearner own = MakeLearner(setup, run.device);

		for (int update = 0; update < UPDATES; ++update) {
			Report expected, actual;

			for (const auto& [learner, report] : {std::pair{&builtIn, &expected}, std::pair{&own, &actual}}) {
				ExperienceTensors data = MakeExperience(run.device, NETWORK_SEED + update);

				// With a coefficient on every row, both updates sum the bonus in the same order, so the weights match to the last bit.
				data.entropyCoefficients = torch::full({ROWS}, 0.02f, torch::TensorOptions(run.device));
				*report = TrainOn(**learner, std::move(data), update);
			}

			for (const char* metric : {"Policy/Entropy", "Policy/KL Divergence", "Critic/Loss", "Policy/Update Magnitude"})
				EXPECT_NEAR(actual[metric], expected[metric], 1e-5) << metric;
			if (run.graphs && update > 0)
				EXPECT_GT(actual[REPLAYS], 0);
		}

		ExpectSameNetworks(*own, *builtIn);
	};

	for (const TrainingRun& run : TrainingRuns())
		for (const bool firstPassFeatures : {false, true})
			expectSame(run, firstPassFeatures);
}

TEST(CustomUpdate, OnlyTheFirstStepOnFreshRowsCountsAsTheRolloutsFirstPass) {
	const LearnerSetup setup{.addOns = {{ScriptedUpdate::NAME}}, .policyOptimizer = CustomOptimizerConfig{PassRecorder::NAME}};
	const TestLearner learner = MakeLearner(setup);

	TrainWith(*learner, [](TrainingUpdate& update) {
		UpdateRows rows = update.Rollout();
		update.Step(update.MakeBatch(rows), {}, PolicyGradientLoss);

		// Rows from before the first shuffle don't use up its first pass.
		const UpdateBatch batch = update.Shuffle().front();
		update.Step(batch, {}, PolicyGradientLoss);
		update.Step(batch, {}, PolicyGradientLoss);
		update.Step(update.Shuffle().front(), {}, PolicyGradientLoss);

		rows.fresh = true;
		update.Step(update.MakeBatch(rows), {}, PolicyGradientLoss);

		for (const bool fresh : {false, true}) {
			BackwardOnRollout(update);
			update.ApplyGradients(fresh);
		}
	});
	EXPECT_EQ(PassRecorder::passes, (std::vector<int>{1, 0, 1, 1, 0, 1, 0}));
}

TEST(CustomUpdate, StepsOfTwoKindsTrainTheSameWithGraphsAsWithout) {
	ROCKETFORGE_REQUIRE_CUDA();
	constexpr int UPDATES = 6;

	for (const TrainingRun& run : TrainingRuns()) {
		if (!run.graphs)
			continue;

		SCOPED_TRACE(run.Name());
		LearnerSetup setup{.addOns = {{PhasedUpdate::NAME}}, .precision = run.precision};
		const TestLearner eager = MakeLearner(setup, run.device);
		setup.trainingGraphs = true;
		const TestLearner graphs = MakeLearner(setup, run.device);
		const Model* head = graphs->FindModel("addon_TestPhasedUpdate_value");
		ASSERT_NE(head, nullptr);
		const Tensor before = Weights(*head);

		Train(*eager, UPDATES);
		Report report = Train(*graphs, UPDATES);
		EXPECT_GT(report[REPLAYS], 0);
		EXPECT_FALSE(Weights(*head).equal(before));
		ExpectSameNetworks(*graphs, *eager);
	}
}

TEST(CustomUpdate, LoadingACheckpointDropsWhatTheUpdateKept) {
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("custom-update-load");
	const TestLearner learner = MakeLearner({.addOns = {{PhasedUpdate::NAME}}});
	const Model* head = learner->FindModel("addon_TestPhasedUpdate_value");
	ASSERT_NE(head, nullptr);
	const Tensor start = Weights(*head);
	learner->SaveTo(folder);

	// The second phase, which trains the head, needs two rollouts, and the one from before the load doesn't count.
	Train(*learner);
	learner->LoadFrom(folder);
	Train(*learner);
	EXPECT_TRUE(Weights(*head).equal(start));

	Train(*learner);
	EXPECT_FALSE(Weights(*head).equal(start));
}

TEST(CustomUpdate, StepTrainsOnlyWhatItsLossReaches) {
	const TestLearner learner = MakeLearner({.addOns = {{ScriptedUpdate::NAME}}});
	const Tensor policy = Weights(learner->Networks().Policy()), critic = Weights(*learner->Networks().Critic());

	TrainWith(*learner, [](TrainingUpdate& update) { update.Step(update.Shuffle().front(), {}, PolicyGradientLoss); });
	EXPECT_FALSE(Weights(learner->Networks().Policy()).equal(policy));
	EXPECT_TRUE(Weights(*learner->Networks().Critic()).equal(critic));
}

TEST(CustomUpdate, MakeBatchHoldsEveryRowOnceWhateverItsMicrobatches) {
	// 21 rows don't fill equal microbatches, so the last one is padded.
	constexpr int64_t KEPT = 21;

	// HL-Gauss is what makes the CPU split a dense batch.
	const TestLearner learner = MakeLearner({.addOns = {{ScriptedUpdate::NAME}}, .firstPassFeatures = true});
	double seen = 0, rowCount = 0;
	int chunks = 0;
	int64_t chunkedRows = 0;

	TrainWith(*learner, [&](TrainingUpdate& update) {
		UpdateRows rows = update.Rollout();
		EXPECT_EQ(rows.obs.size(0), ROWS);

		for (Tensor* column : {&rows.obs, &rows.actions, &rows.actionMasks})
			*column = column->narrow(0, 0, KEPT);
		rows.rolloutLogProbs = rows.advantages = rows.returns = Tensor();
		rows.columns["place"] = torch::arange(KEPT, torch::kFloat32);

		const UpdateBatch batch = update.MakeBatch(rows);
		EXPECT_EQ(batch.Rows(), KEPT);

		update.Step(batch, {}, [&](const TrainingRows& chunk) {
			EXPECT_FALSE(chunk.advantages.defined());
			seen += (chunk.columns.at("place") * chunk.valid).sum().item<double>();
			rowCount = chunk.validCount.item<double>();
			++chunks;
			chunkedRows += chunk.obs.size(0);

			return (chunk.logProbs * chunk.valid).sum() / chunk.validCount;
		});
	});
	EXPECT_EQ(seen, KEPT * (KEPT - 1) / 2);
	EXPECT_EQ(rowCount, KEPT);
	EXPECT_GT(chunks, 1);
	EXPECT_GT(chunkedRows, KEPT);
}

TEST(CustomUpdate, RolloutLeavesOutTheRowsThatDontTrain) {
	const TestLearner learner = MakeLearner({.addOns = {{ScriptedUpdate::NAME}}});
	ExperienceTensors data = MakeExperience(learner->device, NETWORK_SEED);
	data.valid = torch::ones({ROWS});
	data.valid.slice(0, 0, 10).zero_();
	const Tensor expected = data.states.slice(0, 10);
	Tensor kept;

	ScriptedUpdate::script = [&](TrainingUpdate& update) { kept = update.Rollout().obs; };
	TrainOn(*learner, std::move(data));
	ScriptedUpdate::script = {};

	EXPECT_TRUE(kept.equal(expected));
}

TEST(CustomUpdate, ApplyGradientsStepsAsStepDoes) {
	const LearnerSetup setup{.addOns = {{ScriptedUpdate::NAME}}, .microBatchRows = ROWS};
	const TestLearner stepped = MakeLearner(setup), applied = MakeLearner(setup);

	TrainWith(*stepped, [](TrainingUpdate& update) {
		UpdateRows rows = update.Rollout();
		update.Step(update.MakeBatch(rows), {}, PolicyGradientLoss);
	});
	TrainWith(*applied, [](TrainingUpdate& update) {
		BackwardOnRollout(update);
		EXPECT_TRUE(update.ApplyGradients());
	});

	// MakeBatch shuffles its rows, so the two sums round differently.
	const Tensor expected = Weights(stepped->Networks().Policy()), actual = Weights(applied->Networks().Policy());
	EXPECT_TRUE(actual.allclose(expected, 1e-4, 1e-6));
	EXPECT_FALSE(actual.equal(Weights(MakeLearner(setup)->Networks().Policy())));
}

TEST(CustomUpdate, StepsAndGradientsOfItsOwnMixTheSameWithGraphsAsWithout) {
	ROCKETFORGE_REQUIRE_CUDA();
	constexpr int UPDATES = 4;

	const auto mixed = [](TrainingUpdate& update) {
		for (const UpdateBatch& batch : update.Shuffle()) {
			update.Step(batch, {.criticLoss = true}, PolicyGradientLoss);
			BackwardOnRollout(update);
			EXPECT_TRUE(update.ApplyGradients());
		}
	};

	for (const TrainingRun& run : TrainingRuns()) {
		if (!run.graphs)
			continue;

		SCOPED_TRACE(run.Name());
		LearnerSetup setup{.addOns = {{RecordedUpdate::NAME}}, .precision = run.precision};
		const TestLearner eager = MakeLearner(setup, run.device);
		setup.trainingGraphs = true;
		const TestLearner graphs = MakeLearner(setup, run.device);

		TrainWith(*eager, mixed, UPDATES);
		Report report = TrainWith(*graphs, mixed, UPDATES);
		EXPECT_GT(report[REPLAYS], 0);
		ExpectSameNetworks(*graphs, *eager);
	}
}

TEST(CustomUpdate, AStepReadsEachRowsEntropyCoefficientWithoutThePolicysHelp) {
	constexpr int UPDATES = 4;

	const auto script = [](TrainingUpdate& update) {
		const auto ownBonus = [](const TrainingRows& rows) {
			EXPECT_FALSE(rows.probs.defined());
			const Tensor probs = rows.networks.PolicyProbs(rows.features, rows.actionMasks);
			const Tensor entropies = -(probs * (probs + 1e-11f).log()).sum(1);

			return -(entropies * rows.entropyScale * rows.valid).sum() / rows.validCount;
		};
		update.Step(update.Shuffle(ROWS).front(), {.name = "shuffled", .policy = false}, ownBonus);
		update.Step(update.MakeBatch(update.Rollout()), {.name = "made", .policy = false}, ownBonus);
	};

	const auto train = [&](const TrainingRun& run, bool graphs, bool perRow) {
		TestLearner learner =
			MakeLearner({.addOns = {{RecordedUpdate::NAME}}, .precision = run.precision, .trainingGraphs = graphs}, run.device);
		ScriptedUpdate::script = script;

		for (int update = 0; update < UPDATES; ++update) {
			ExperienceTensors data = MakeExperience(run.device, NETWORK_SEED + update);
			if (perRow)
				data.entropyCoefficients = torch::linspace(0, 1, ROWS, torch::TensorOptions(run.device));
			TrainOn(*learner, std::move(data), update);
		}

		ScriptedUpdate::script = {};

		return learner;
	};

	for (const TrainingRun& run : TrainingRuns()) {
		SCOPED_TRACE(run.Name());
		const bool eager = false, perRow = true;
		const TestLearner expected = train(run, eager, perRow);
		ExpectSameNetworks(*train(run, run.graphs, perRow), *expected);
		EXPECT_FALSE(Weights(expected->Networks().Policy()).equal(Weights(train(run, eager, !perRow)->Networks().Policy())));
	}
}

TEST(CustomUpdate, RolloutKeepsEachRowsEntropyCoefficient) {
	const TestLearner learner = MakeLearner({.addOns = {{ScriptedUpdate::NAME}}});
	ExperienceTensors data = MakeExperience(learner->device, NETWORK_SEED);
	data.entropyCoefficients = data.states.select(1, 0).clone();
	int64_t misplaced = 0;

	ScriptedUpdate::script = [&](TrainingUpdate& update) {
		update.Step(update.MakeBatch(update.Rollout()), {}, [&](const TrainingRows& rows) {
			misplaced += ((rows.entropyScale != rows.obs.select(1, 0)) * rows.valid).sum().item<int64_t>();
			return PolicyGradientLoss(rows);
		});
	};
	TrainOn(*learner, std::move(data));
	ScriptedUpdate::script = {};
	EXPECT_EQ(misplaced, 0);
}

TEST(CustomUpdate, AnExceptionInAStepLeavesNoGradientsBehind) {
	// HL-Gauss makes the CPU split the batch, so the first microbatch has left gradients when the second one fails.
	const TestLearner learner = MakeLearner({.addOns = {{ScriptedUpdate::NAME}}, .firstPassFeatures = true});

	TrainWith(*learner, [&](TrainingUpdate& update) {
		int chunks = 0;
		const auto failing = [&](const TrainingRows& rows) {
			if (++chunks == 2)
				throw std::runtime_error("stop");
			return PolicyGradientLoss(rows);
		};
		constexpr int64_t EVERY_ROW = ROWS;
		EXPECT_THROW(update.Step(update.Shuffle(EVERY_ROW).front(), {}, failing), std::runtime_error);
		EXPECT_FALSE(HasGradients(*learner));
		EXPECT_TRUE(update.Step(update.Shuffle().front(), {}, PolicyGradientLoss));
	});
}

TEST(CustomUpdate, AnUpdateCanTakeNoSteps) {
	const LearnerSetup setup{.addOns = {{ScriptedUpdate::NAME}}};
	const TestLearner learner = MakeLearner(setup);

	TrainWith(*learner, [](TrainingUpdate&) {});
	ExpectSameNetworks(*learner, *MakeLearner(setup));
}

TEST(CustomUpdate, AStageWithoutACriticLeavesOutTheCriticsLoss) {
	const TestLearner learner = MakeLearner({.addOns = {{OwnPpoUpdate::NAME}}, .criticNetworks = 0});
	const Tensor before = Weights(learner->Networks().Policy());

	const Report report = Train(*learner);
	EXPECT_FALSE(Weights(learner->Networks().Policy()).equal(before));
	EXPECT_FALSE(report.Has("Critic/Loss"));
}

TEST(CustomUpdate, ANonfiniteLossLeavesEveryNetworkAsItWas) {
	const TestLearner learner = MakeLearner({.addOns = {{ScriptedUpdate::NAME}}});
	const Tensor policy = Weights(learner->Networks().Policy());

	Report report = TrainWith(*learner, [](TrainingUpdate& update) {
		const auto badLoss = [](const TrainingRows& rows) { return PolicyGradientLoss(rows) * std::numeric_limits<float>::quiet_NaN(); };
		EXPECT_FALSE(update.Step(update.Shuffle().front(), {}, badLoss));

		(update.Networks().Policy().parameters().front().sum() * std::numeric_limits<float>::infinity()).backward();
		EXPECT_FALSE(update.ApplyGradients());
	});
	EXPECT_EQ(report[SKIPPED_STEPS], 2);
	EXPECT_TRUE(Weights(learner->Networks().Policy()).equal(policy));
}

TEST(CustomUpdate, OtherAddOnsTrainInTheStepsThatAskForTheirLosses) {
	for (const bool asks : {false, true}) {
		SCOPED_TRACE(asks);
		const TestLearner learner = MakeLearner({.addOns = {{ScriptedUpdate::NAME}, {ReturnProbe::NAME}}});
		const Model* probe = learner->FindModel("addon_TestReturnProbe_head");
		ASSERT_NE(probe, nullptr);
		const Tensor before = Weights(*probe);

		TrainWith(*learner, [&](TrainingUpdate& update) {
			update.Step(update.Shuffle().front(), {.addOnLosses = asks}, PolicyGradientLoss);
		});
		EXPECT_EQ(Weights(*probe).equal(before), !asks);
	}
}

TEST(CustomUpdate, MisuseStopsWithTheReason) {
	struct Case {
		const char* error;
		std::function<void(TrainingUpdate&)> script;
	};

	const Case cases[] = {
		{"Two kinds of step are named \"main\"",
		 [](TrainingUpdate& update) {
			 for (const bool critic : {false, true})
				 update.Step(update.Shuffle().front(), {.criticLoss = critic}, PolicyGradientLoss);
		 }},
		{"must be one number",
		 [](TrainingUpdate& update) { update.Step(update.Shuffle().front(), {}, [](const TrainingRows& rows) { return rows.logProbs; }); }},
		{"has no loss that reaches a network",
		 [](TrainingUpdate& update) { update.Step(update.Shuffle().front(), {}, [](const TrainingRows&) { return Tensor(); }); }},
		{"\"returns\" of a batch needs one entry for each",
		 [](TrainingUpdate& update) {
			 UpdateRows rows = update.Rollout();
			 rows.returns = rows.returns.slice(0, 1);
			 update.MakeBatch(rows);
		 }},
		{"The critic's loss needs a batch with returns",
		 [](TrainingUpdate& update) {
			 UpdateRows rows = update.Rollout();
			 rows.returns = Tensor();
			 update.Step(update.MakeBatch(rows), {.criticLoss = true}, PolicyGradientLoss);
		 }},
		{"only train on batches from Shuffle",
		 [](TrainingUpdate& update) { update.Step(update.MakeBatch(update.Rollout()), {.addOnLosses = true}, PolicyGradientLoss); }},
		{"found gradients that a backward pass of the update's own left",
		 [](TrainingUpdate& update) {
			 BackwardOnRollout(update);
			 update.Step(update.Shuffle().front(), {}, PolicyGradientLoss);
		 }},
		{"A batch needs observations", [](TrainingUpdate& update) { update.MakeBatch({}); }}
	};

	for (const Case& test : cases) {
		SCOPED_TRACE(test.error);
		EXPECT_TRUE(Contains(UpdateError(test.script), test.error));
	}
}

TEST(CustomUpdate, AStageThatNeedsPposUpdateIsRefused) {
	const std::string goalCritic = BuildError({.addOns = {{OwnPpoUpdate::NAME}}, .goalCritic = true});
	EXPECT_TRUE(Contains(goalCritic, "turn off PPO().useGoalCritic"));

	const std::string twoReplacements = BuildError({.addOns = {{OwnPpoUpdate::NAME}, {ClippedPolicyLoss::NAME}}});
	EXPECT_TRUE(Contains(twoReplacements, "replaces the policy loss, but \"TestOwnPpoUpdate\" already replaces the update"));
}
