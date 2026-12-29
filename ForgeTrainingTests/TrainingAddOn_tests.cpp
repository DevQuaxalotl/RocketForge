#include "TestSupport.h"
#include "CustomEncoder/GatedRowEncoder.h"
#include "TrainingAddOn/AddOnLearner.h"
#include "TrainingAddOn/GoalValueCritic.h"
#include "TrainingAddOn/ReturnProbe.h"

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnSet.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingUpdate.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeLearner/Advantages/AdvantageStage.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/LearnerIteration.h>
#include <RocketForgeLearner/Training/ExperienceBuffer.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

#include <ATen/DeviceAccelerator.h>
#include <gtest/gtest.h>
#include <torch/cuda.h>

using namespace RocketForge;
using namespace ForgeTests;
using nlohmann::json;
using torch::Tensor;

namespace {
	/** What the recording add-on's last Loss call was shown. */
	struct SeenRows {
		int obsWidth = 0, featureWidth = 0, actions = 0;
		int valueFeatureWidth = 0;
		bool criticTrunk = false;
		std::vector<int64_t> obs, features, probs, logProbs, returns;
		int calls = 0;
	};

	SeenRows g_seen;

	std::vector<int64_t> Shape(const Tensor& tensor) {
		return tensor.defined() ? tensor.sizes().vec() : std::vector<int64_t>{};
	}

	/** Raises the log probability of the actions the rollout took, and records what each call was shown. */
	class ActionCloning : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestActionCloning";

		explicit ActionCloning(const TrainingAddOnBuild& build) : _coefficient(build.settings.value("coefficient", 1.f)) {
			g_seen = {build.obsWidth, build.featureWidth, build.actions, build.valueFeatureWidth, build.criticTrunk};
		}

		Tensor Loss(const TrainingRows& rows) override {
			g_seen.obs = Shape(rows.obs);
			g_seen.features = Shape(rows.features);
			g_seen.probs = Shape(rows.probs);
			g_seen.logProbs = Shape(rows.logProbs);
			g_seen.returns = Shape(rows.returns);
			++g_seen.calls;

			return -(rows.logProbs.flatten() * rows.valid).sum() / rows.validCount * _coefficient;
		}

	private:
		float _coefficient;
	};

	/** Adds no loss and asks for no head. */
	class Idle : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestIdleAddOn";

		explicit Idle(const TrainingAddOnBuild&) {}

		Tensor Loss(const TrainingRows&) override { return {}; }
	};

	/** Asks for the heads its "heads" setting names, and adds no loss. */
	class NamedHeads : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestNamedHeads";

		explicit NamedHeads(const TrainingAddOnBuild& build) {
			for (const std::string name : build.settings.at("heads"))
				build.addHead(name, {.inputs = build.featureWidth, .outputs = 1});
		}

		Tensor Loss(const TrainingRows&) override { return {}; }
	};

	/** Returns a term for every row, which isn't a loss the update can add. */
	class PerRowLoss : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestPerRowLoss";

		explicit PerRowLoss(const TrainingAddOnBuild&) {}

		Tensor Loss(const TrainingRows& rows) override { return rows.valid; }
	};

	// Declares the labels its "labels" setting names, and adds no loss.
	class NamedLabels : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestNamedLabels";

		explicit NamedLabels(const TrainingAddOnBuild& build) {
			const auto noLabel = [](const RLGC::Player&, const RLGC::GameState&, std::optional<RocketSim::Team>) { return 0.f; };

			for (const std::string name : build.settings.at("labels"))
				build.addLabel(name, noLabel);

			if (build.settings.value("unsetFunction", false))
				build.addLabel("unset", {});
		}

		Tensor Loss(const TrainingRows&) override { return {}; }
	};

	// What RowColumns' Loss calls were shown.
	struct SeenColumns {
		int calls = 0;

		// Calls whose columns didn't sit beside the rows they were written for.
		int misplaced = 0;
		std::vector<std::string> names;
		std::vector<int64_t> pair;
	};

	SeenColumns g_columns;

	// Carries the first number of each row's value features through a rollout into two columns,
	// and counts the Loss calls whose columns no longer sit beside those rows.
	// "short" leaves a row out of a column and "reshape" changes the advantages' shape, both of which the learner refuses.
	class RowColumns : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestRowColumns";
		static constexpr const char* ID_COLUMN = "id";
		static constexpr const char* PAIR_COLUMN = "pair";
		static constexpr float PAIR_SCALE = 2;

		explicit RowColumns(const TrainingAddOnBuild& build) :
				_short(build.settings.value("short", false)),
				_reshape(build.settings.value("reshape", false)) {
			g_columns = {};
		}

		bool ReadsValueFeatures() const override { return true; }

		Tensor RolloutValues(const RolloutValueRows& rows) override { return rows.valueFeatures.select(1, 0); }

		void PrepareRollout(RolloutRows& rows) override {
			const int64_t count = rows.values.size(0) - (_short ? 1 : 0);
			const Tensor ids = rows.values.narrow(0, 0, count);
			rows.columns[ID_COLUMN] = ids;
			rows.columns[PAIR_COLUMN] = torch::stack({ids, ids * PAIR_SCALE}, 1);

			if (_reshape)
				rows.advantages = rows.advantages.unsqueeze(1);
		}

		Tensor Loss(const TrainingRows& rows) override {
			const Tensor ids = rows.valueFeatures.select(1, 0);
			const Tensor& pair = rows.columns.at(PAIR_COLUMN);
			const bool placed = rows.columns.at(ID_COLUMN).equal(ids) && pair.select(1, 1).equal(ids * PAIR_SCALE);

			++g_columns.calls;
			g_columns.misplaced += !placed;
			g_columns.pair = Shape(pair);
			g_columns.names.clear();
			for (const auto& [name, column] : rows.columns)
				g_columns.names.push_back(name);

			return {};
		}

	private:
		bool _short, _reshape;
	};

	struct SeenByUpdate {
		std::vector<std::string> names;
		int64_t misplaced = 0;
		UpdateRows rollout;
	};

	SeenByUpdate g_update;

	// Replaces the update, and counts the rows whose column no longer sits beside the observations it was written for.
	class ColumnUpdate : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestColumnUpdate";
		static constexpr const char* COLUMN = "first obs";

		explicit ColumnUpdate(const TrainingAddOnBuild&) { g_update = {}; }

		bool ReplacesUpdate() const override { return true; }

		void PrepareRollout(RolloutRows& rows) override { rows.columns[COLUMN] = rows.obs().select(1, 0); }

		void Update(TrainingUpdate& update) override {
			g_update.rollout = update.Rollout();

			const auto loss = [](const TrainingRows& rows) {
				g_update.misplaced += (rows.columns.at(COLUMN) != rows.obs.select(1, 0)).sum().item<int64_t>();
				g_update.names.clear();
				for (const auto& [name, column] : rows.columns)
					g_update.names.push_back(name);

				return (rows.logProbs * rows.valid).sum() / rows.validCount;
			};

			for (const UpdateBatch& batch : update.Shuffle())
				update.Step(batch, {.addOnLosses = true}, loss);
		}
	};

	Tensor g_chosenRows;

	// Trains on the rows of g_chosenRows, whatever it holds.
	class ChosenRows : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestChosenRows";

		explicit ChosenRows(const TrainingAddOnBuild&) {}

		void PrepareRollout(RolloutRows& rows) override { rows.trains = g_chosenRows; }
	};

	// Trains on the first half of the rows.
	class FirstHalfRows : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestFirstHalfRows";

		explicit FirstHalfRows(const TrainingAddOnBuild&) {}

		static Tensor Rows(int64_t rows) { return torch::arange(rows) < rows / 2; }

		void PrepareRollout(RolloutRows& rows) override { rows.trains = Rows(rows.advantages.size(0)); }
	};

	// Renaming the unused column moves "target" to the other slot without changing either tensor's shape or type.
	class ReorderedColumns : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestReorderedColumns";
		static constexpr const char* METRIC = "Test/Target Sum";

		explicit ReorderedColumns(const TrainingAddOnBuild& build) : _sum(torch::zeros({}, build.device)) {}

		bool SupportsCapture() const override { return true; }

		void PrepareRollout(RolloutRows& rows) override {
			rows.columns["target"] = torch::ones_like(rows.advantages);
			rows.columns[_first ? "before" : "unused"] = torch::zeros_like(rows.advantages);
			_first = false;
		}

		Tensor Loss(const TrainingRows& rows) override {
			_sum.add_((rows.columns.at("target") * rows.valid).sum());

			return {};
		}

		void FinishUpdate(Report& report) override {
			report[METRIC] = _sum.item<double>();
			_sum.zero_();
		}

	private:
		bool _first = true;
		Tensor _sum;
	};

	// A network that addHead can't describe: one layer applied twice, with a buffer beside its weights.
	struct RepeatedLayer : torch::nn::Module {
		torch::nn::Linear layer;
		Tensor shift;

		explicit RepeatedLayer(int width) :
				layer(register_module("layer", torch::nn::Linear(width, width))),
				shift(register_buffer("shift", torch::zeros({width}))) {}

		// A layout of its own for each case, each differing from a plain RepeatedLayer in one way.
		void ChangeLayout(const std::string& change) {
			if (change == "buffer shape")
				shift.resize_({1});
			else if (change == "extra layer")
				register_module("extra", torch::nn::Linear(1, 1));
		}

		Tensor Forward(const Tensor& rows) { return layer(torch::tanh(layer(rows)) + shift).sum(1); }
	};

	// Trains a head with an encoder and a module of its own to predict each row's value target from the observations,
	// and keeps a running total of the rollout's log probabilities as saved state.
	class OwnNetworks : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestOwnNetworks";
		static constexpr const char* HEAD_NAME = "encoded";
		static constexpr const char* MODULE_NAME = "repeated";

		explicit OwnNetworks(const TrainingAddOnBuild& build) :
				_head(build.addHead(
					HEAD_NAME,
					{.inputs = build.settings.value("inputs", build.obsWidth),
					 .outputs = 1,
					 .layerSizes = {8},
					 .learningRate = RATE,
					 .customEncoder = CustomEncoderConfig{ForgeTests::GatedRowEncoderImpl::NAME, {{"width", 6}, {"prefix", PREFIX}}}}
				)),
				_module(std::make_shared<RepeatedLayer>(build.obsWidth)) {
			_module->ChangeLayout(build.settings.value("change", ""));
			build.addModule(MODULE_NAME, _module, {.learningRate = build.settings.value("moduleRate", RATE)});
			module = _module;

			total = torch::zeros({build.settings.value("stateWidth", 1)}, torch::TensorOptions().device(build.device));
			for (const std::string name : build.settings.value("states", json::array({"total"})))
				build.addState(name, total);
		}

		bool SupportsCapture() const override { return true; }

		Tensor Loss(const TrainingRows& rows) override {
			const Tensor predicted = _head.Forward(rows.obs).flatten() + _module->Forward(rows.obs);
			const Tensor error = (predicted.to(torch::kFloat) - rows.returns).square() * rows.valid;
			total.add_((rows.rolloutLogProbs * rows.valid).sum());

			return error.sum() / rows.validCount;
		}

		static constexpr int PREFIX = 3;

		// The last built add-on's module and running total.
		inline static std::shared_ptr<RepeatedLayer> module;
		inline static Tensor total;

	private:
		Model& _head;
		std::shared_ptr<RepeatedLayer> _module;
	};

	// Asks for a head whose encoder has the big-pad token.
	class BigPadHead : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestBigPadHead";

		explicit BigPadHead(const TrainingAddOnBuild& build) {
			Entity::EncoderPlan encoder;
			encoder.input.bigPadTokens = true;
			build.addHead("pads", {.inputs = build.obsWidth, .outputs = 1, .encoder = encoder});
		}

		Tensor Loss(const TrainingRows&) override { return {}; }
	};

	REGISTER_TRAINING_ADDON("TestBigPadHead", BigPadHead)
	REGISTER_TRAINING_ADDON("TestOwnNetworks", OwnNetworks)
	REGISTER_TRAINING_ADDON("TestReorderedColumns", ReorderedColumns)
	REGISTER_TRAINING_ADDON("TestActionCloning", ActionCloning)
	REGISTER_TRAINING_ADDON("TestIdleAddOn", Idle)
	REGISTER_TRAINING_ADDON("TestNamedHeads", NamedHeads)
	REGISTER_TRAINING_ADDON("TestPerRowLoss", PerRowLoss)
	REGISTER_TRAINING_ADDON("TestNamedLabels", NamedLabels)
	REGISTER_TRAINING_ADDON("TestRowColumns", RowColumns)
	REGISTER_TRAINING_ADDON("TestChosenRows", ChosenRows)
	REGISTER_TRAINING_ADDON("TestFirstHalfRows", FirstHalfRows)
	REGISTER_TRAINING_ADDON("TestColumnUpdate", ColumnUpdate)

	TrainingAddOnConfig Probe(json settings = json::object()) {
		return {ReturnProbe::NAME, std::move(settings)};
	}

	Model& ProbeHead(const PPOLearner& learner) {
		Model* head = learner.FindModel(std::string("addon_") + ReturnProbe::NAME + "_" + ReturnProbe::HEAD_NAME);
		if (!head)
			throw std::logic_error("the learner has no return probe head");

		return *head;
	}

	// The rollout facts an add-on's PrepareRollout reads, for the experience's rows as two cars of one arena.
	struct RolloutFacts {
		Tensor goals, terminals, arenaSteps, orange;

		// The observations that follow the two truncated rows.
		Tensor nextStates;
	};

	// Blue's rows come first and orange's after, each one trajectory that ends truncated.
	// Blue scores partway through, which ends both cars' episodes there.
	RolloutFacts MakeRolloutFacts() {
		constexpr int64_t STEPS = ROWS / 2, GOAL_STEP = 9, CARS = 2;
		constexpr uint64_t NEXT_STATE_SEED = 5;
		RolloutFacts facts;
		facts.goals = torch::zeros({ROWS});
		facts.terminals = torch::zeros({ROWS}, torch::kInt8);
		facts.arenaSteps = torch::arange(STEPS).repeat({CARS});
		facts.orange = torch::cat({torch::zeros({STEPS}, torch::kUInt8), torch::ones({STEPS}, torch::kUInt8)});

		for (int64_t car = 0; car < CARS; ++car) {
			const int64_t first = car * STEPS;
			facts.goals[first + GOAL_STEP] = car == 0 ? 1.f : -1.f;
			facts.terminals[first + GOAL_STEP] = static_cast<int8_t>(RLGC::TerminalType::NORMAL);
			facts.terminals[first + STEPS - 1] = static_cast<int8_t>(RLGC::TerminalType::TRUNCATED);
		}

		torch::manual_seed(NEXT_STATE_SEED);
		facts.nextStates = torch::randn({CARS, OBS_WIDTH});

		return facts;
	}

	// What the critic's heads read for these observations.
	Tensor ValueFeatures(const PPOLearner& learner, const Tensor& states) {
		torch::NoGradGuard noGrad;
		const NetworkSet& networks = learner.Networks();

		return networks.ValueFeatures(networks.SharedFeatures(states.to(learner.device)));
	}

	// One rollout taken through the add-ons' rollout hooks, as consumption takes it.
	struct PreparedRollout {
		std::vector<Tensor> values, truncValues, columns;
		Tensor advantages, trains;
		Report report;
	};

	PreparedRollout PrepareRollout(PPOLearner& learner, const ExperienceTensors& data, const RolloutFacts& facts) {
		TrainingAddOnSet& addOns = *learner.CustomAddOns();
		PreparedRollout prepared;
		prepared.advantages = data.advantages.cpu().clone();

		const auto valuesOf = [&](const Tensor& states) {
			std::vector<Tensor> values = addOns.RolloutValues({states, ValueFeatures(learner, states)});
			for (Tensor& value : values)
				value = value.defined() ? value.cpu() : value;

			return values;
		};
		prepared.values = valuesOf(data.states);
		prepared.truncValues = valuesOf(facts.nextStates);

		const AddOnRolloutSource source{
			.label = [&](const std::string&) { return facts.goals; },
			.terminals = facts.terminals,
			.arenaSteps = facts.arenaSteps,
			.orange = facts.orange,
			.rewards = facts.goals,
			.obs = [&] { return data.states; },
			.truncObs = [&] { return facts.nextStates; },
			.actions = [&] { return data.actions; },
			.actionMasks = [&] { return data.actionMasks; },
			.logProbs = [&] { return data.logProbs; },
			.policyProbs = [&] { return learner.InferPolicyProbs(data.states, data.actionMasks); },
			.values = prepared.values,
			.truncValues = prepared.truncValues
		};
		constexpr float RETURN_SCALE = 1;
		prepared.columns = addOns.PrepareRollout(source, RETURN_SCALE, prepared.advantages, prepared.trains, prepared.report);

		return prepared;
	}

	// Runs one update on data with the rollout's columns and advantages, and returns its report.
	Report TrainPrepared(PPOLearner& learner, ExperienceTensors data, const PreparedRollout& prepared, int update = 0) {
		data.advantages = prepared.advantages.to(learner.device);
		for (const Tensor& column : prepared.columns)
			data.addOnColumns.push_back(column.to(learner.device));

		return TrainOn(learner, std::move(data), update);
	}

	// The goal critic add-on with a head shaped as RocketForge's own goal head is for MakeConfig's critic.
	TrainingAddOnConfig GoalValue(json settings = json::object()) {
		settings["layers"] = json::array();

		return {GoalValueCritic::NAME, std::move(settings)};
	}

	Model& GoalValueHead(const PPOLearner& learner) {
		Model* head = learner.FindModel(std::string("addon_") + GoalValueCritic::NAME + "_" + GoalValueCritic::HEAD_NAME);
		if (!head)
			throw std::logic_error("the learner has no goal value head");

		return *head;
	}

	// A learner with RocketForge's goal critic and the add-on beside it, the add-on's head starting from the built-in head's weights.
	TestLearner MakeTwinGoalLearner(LearnerSetup setup, torch::Device device = torch::kCPU) {
		setup.addOns = {GoalValue()};
		setup.goalCritic = true;
		TestLearner learner = MakeLearner(setup, device);
		GoalValueHead(*learner).CopyWeightsFrom(*learner->GoalHead());

		return learner;
	}

	// The built-in goal critic's own preparation of the same rollout: its values, its targets and the advantages it leaves.
	struct BuiltInGoals {
		Tensor values, truncValues, targets, advantages;
		Report report;
	};

	BuiltInGoals PrepareBuiltInGoals(PPOLearner& learner, const ExperienceTensors& data, const RolloutFacts& facts) {
		torch::NoGradGuard noGrad;
		const GoalCritic& goal = *learner.Goal();
		BuiltInGoals result;
		result.values = goal.Values(ValueFeatures(learner, data.states)).cpu();
		result.truncValues = goal.Values(ValueFeatures(learner, facts.nextStates)).cpu();
		result.advantages = data.advantages.cpu().clone();
		const std::vector<GoalCriticRow> rows = GoalCriticRows(facts.goals, facts.arenaSteps, facts.orange);
		result.targets = goal.Prepare(rows, facts.terminals, result.values, result.truncValues, result.advantages, result.report);

		return result;
	}
}

TEST(TrainingAddOnRegistry, AnUnknownNameIsRefusedWithTheNamesThisProgramHolds) {
	const std::string error = BuildError({.addOns = {{"NoSuchAddOn"}}});

	EXPECT_NE(error.find("\"NoSuchAddOn\""), std::string::npos) << error;
	EXPECT_NE(error.find(std::string("\"") + ReturnProbe::NAME + "\""), std::string::npos) << error;
}

TEST(TrainingAddOnSet, SettingsTheAddOnRejectsAreRefused) {
	const json rejected[] = {{{"coefficient", -1}}, {{"hidden", 0}}, {{"coeficient", 1}}, {{"hidden", "wide"}}, json::array()};

	for (const json& settings : rejected) {
		SCOPED_TRACE(settings.dump());
		EXPECT_THROW(MakeLearner({.addOns = {Probe(settings)}}), std::invalid_argument);
	}
}

TEST(TrainingAddOnRegistry, AStagesSettingsAreCheckedAndFilledInWithTheDefaults) {
	const json resolved = TrainingAddOnRegistry::ResolveSettings(ReturnProbe::NAME, {{"hidden", 32}});
	EXPECT_EQ(resolved, (json{{"coefficient", 0.5f}, {"hidden", 32}, {"learningRate", 1e-3f}, {"capture", true}}));

	struct Case {
		json settings;
		const char* reason;
	};

	const Case cases[] = {
		{{{"coefficient", -1}}, "\"coefficient\" of training add-on \"TestReturnProbe\" must be at least 0"},
		{{{"hidden", 1.5}}, "must be an integer"},
		{{{"capture", 1}}, "must be true or false"},
		{{{"learningRate", "fast"}}, "must be a number"}
	};

	for (const Case& refused : cases) {
		SCOPED_TRACE(refused.settings.dump());
		const std::string error = BuildError({.addOns = {Probe(refused.settings)}});
		EXPECT_NE(error.find(refused.reason), std::string::npos) << error;
	}
}

TEST(TunableSetting, TextAndRangesNameWhatTheyAccept) {
	const TunableSetting choice{.name = "mode", .defaultValue = "sum", .choices = {"sum", "mean", "max"}};
	EXPECT_EQ(choice.ValueError("mean"), "");
	EXPECT_EQ(choice.ValueError("median"), "must be sum, mean or max");
	EXPECT_EQ(choice.ValueError(1), "must be text");

	const TunableSetting share{.name = "share", .defaultValue = 0.5f, .minimum = 0, .maximum = 1};
	EXPECT_EQ(share.ValueError(1), "");
	EXPECT_EQ(share.ValueError(1.5), "must be at most 1");
}

TEST(TrainingAddOnSet, NetworksAndStateOfItsOwnTrainAndAreRestoredFromACheckpoint) {
	const LearnerSetup setup{.addOns = {{OwnNetworks::NAME}}};
	const auto headOf = [](const TestLearner& learner) -> Model& {
		return *learner->FindModel(std::string("addon_") + OwnNetworks::NAME + "_" + OwnNetworks::HEAD_NAME);
	};
	const TestLearner trained = MakeLearner(setup);
	const std::shared_ptr<RepeatedLayer> module = OwnNetworks::module;
	const Tensor total = OwnNetworks::total;
	const Tensor builtHead = Weights(headOf(trained)), builtModule = module->layer->weight.detach().clone();
	module->shift.fill_(0.25f);

	Train(*trained);

	EXPECT_FALSE(Weights(headOf(trained)).equal(builtHead));
	EXPECT_FALSE(module->layer->weight.equal(builtModule));
	const Tensor logProbs = MakeExperience(torch::kCPU, NETWORK_SEED + 1).logProbs;
	constexpr double TOLERANCE = 1e-3;
	ASSERT_NEAR(total.item<double>(), logProbs.sum().item<double>() * trained->Config().PPO().epochs, TOLERANCE);

	const std::filesystem::path folder = RocketForgeTests::TestTempDir("training-add-on-networks");
	trained->SaveTo(folder);
	const TestLearner restored = MakeLearner(setup);
	restored->LoadFrom(folder);

	EXPECT_TRUE(Weights(headOf(restored)).equal(Weights(headOf(trained))));
	EXPECT_TRUE(OwnNetworks::module->layer->weight.equal(module->layer->weight));
	EXPECT_TRUE(OwnNetworks::module->shift.equal(module->shift));
	EXPECT_TRUE(OwnNetworks::total.equal(total));

	const TestLearner wider = MakeLearner({.addOns = {{OwnNetworks::NAME, {{"stateWidth", 2}}}}});
	EXPECT_ANY_THROW(wider->LoadFrom(folder));
}

TEST(TrainingAddOnSet, AModuleSavedWithAnotherLayoutIsRefusedAndLeftAsItWas) {
	const auto withChange = [](const char* change) { return LearnerSetup{.addOns = {{OwnNetworks::NAME, {{"change", change}}}}}; };
	const std::filesystem::path root = RocketForgeTests::TestTempDir("training-add-on-layouts");

	for (const char* change : {"buffer shape", "extra layer"}) {
		SCOPED_TRACE(change);
		const std::filesystem::path folder = root / change;
		std::filesystem::create_directories(folder);
		MakeLearner(withChange(change))->SaveTo(folder);

		const TestLearner plain = MakeLearner(withChange(""));
		EXPECT_THROW(plain->LoadFrom(folder), c10::Error);
		EXPECT_EQ(OwnNetworks::module->shift.size(0), OBS_WIDTH);
	}
}

TEST(TrainingAddOnSet, ASaveWithoutStateRemovesTheStateItsFolderHeld) {
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("training-add-on-stale-state");
	const std::filesystem::path stateFile = folder / "ADDON_STATE.lt";

	MakeLearner({.addOns = {{OwnNetworks::NAME}}})->SaveTo(folder);
	ASSERT_TRUE(std::filesystem::exists(stateFile));

	MakeLearner({.addOns = {{Idle::NAME}}})->SaveTo(folder);
	EXPECT_FALSE(std::filesystem::exists(stateFile));
}

// An encoder reads the boost pads of its model's game mode, which differ between modes.
TEST(TrainingAddOnSet, AHeadGetsTheStagesGameMode) {
	const TestLearner learner = MakeLearner({.addOns = {Probe()}, .gameMode = RocketSim::GameMode::HOOPS});

	EXPECT_EQ(ProbeHead(*learner).config.gameMode, RocketSim::GameMode::HOOPS);
}

TEST(TrainingAddOnSet, ABigPadHeadIsRefusedOnlyWhereObservationsAreStandardized) {
	const LearnerSetup standardized{.addOns = {{BigPadHead::NAME}}, .standardizeObs = true};
	const char* const reason = "can't be used with observation standardization";

	EXPECT_NE(BuildError(standardized).find(reason), std::string::npos) << BuildError(standardized);
	EXPECT_EQ(BuildError({.addOns = {{BigPadHead::NAME}}}).find(reason), std::string::npos);
}

TEST(PPOLearner, TrainingFromACheckpointStartsAtTheFirstLossScale) {
	ROCKETFORGE_REQUIRE_CUDA();
	constexpr const char* SCALE = "Optimizer/AMP Loss Scale";
	constexpr int UPDATES_THAT_RAISE_THE_SCALE = 12;
	const LearnerSetup setup{.precision = TrainingPrecision::FP16};
	const torch::Device device(torch::kCUDA);
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("loss-scale");

	const TestLearner learner = MakeLearner(setup, device);
	learner->SaveTo(folder);
	const double firstScale = Train(*learner)[SCALE];
	ASSERT_NE(Train(*learner, UPDATES_THAT_RAISE_THE_SCALE)[SCALE], firstScale);

	learner->LoadFrom(folder);
	EXPECT_EQ(Train(*learner)[SCALE], firstScale);
}

TEST(TrainingAddOnSet, AModuleWithoutALearningRateKeepsItsWeights) {
	const TestLearner learner = MakeLearner({.addOns = {{OwnNetworks::NAME, {{"moduleRate", 0}}}}});
	const Tensor built = OwnNetworks::module->layer->weight.detach().clone();

	Train(*learner);

	EXPECT_TRUE(OwnNetworks::module->layer->weight.equal(built));
}

TEST(TrainingAddOnSet, AHeadThatReadsObservationsStandardizesThemAsThePolicyDoes) {
	const TestLearner learner = MakeLearner({.addOns = {{OwnNetworks::NAME}}});
	const Model& head = *learner->FindModel(std::string("addon_") + OwnNetworks::NAME + "_" + OwnNetworks::HEAD_NAME);
	const Tensor affine = torch::rand({2, OBS_WIDTH});

	learner->CustomAddOns()->SetInputAffine(affine);
	EXPECT_TRUE(head.GetInputAffine().equal(affine.narrow(1, 0, OwnNetworks::PREFIX)));

	learner->CustomAddOns()->SetInputAffine({});
	EXPECT_FALSE(head.GetInputAffine().defined());

	const std::string error = BuildError({.addOns = {{OwnNetworks::NAME, {{"inputs", OBS_WIDTH + 1}}}}});
	EXPECT_NE(error.find("reads observations, so it needs"), std::string::npos) << error;
}

TEST(TrainingAddOnSet, StateWithoutANameOrDeclaredTwiceIsRefused) {
	for (const json& states : {json::array({""}), json::array({"twin", "twin"})}) {
		SCOPED_TRACE(states.dump());
		EXPECT_THROW(MakeLearner({.addOns = {{OwnNetworks::NAME, {{"states", states}}}}}), std::invalid_argument);
	}
}

TEST(TrainingAddOnSet, TheAddOnThatKeepsTheUpdateOutOfItsGraphsIsNamed) {
	const TestLearner safe = MakeLearner({.addOns = {Probe(), {OwnNetworks::NAME}}});
	EXPECT_EQ(safe->CustomAddOns()->CaptureBlocker(), "");

	const TestLearner blocked = MakeLearner({.addOns = {Probe(), {Idle::NAME}}});
	EXPECT_EQ(blocked->CustomAddOns()->CaptureBlocker(), Idle::NAME);
}

TEST(TrainingAddOnSet, NetworksOfItsOwnTrainInACapturedUpdateAsInAnEagerOne) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	constexpr int UPDATES = 3;
	constexpr double RELATIVE_TOLERANCE = 1e-3, ABSOLUTE_TOLERANCE = 1e-5;
	std::vector<Tensor> modules, totals;

	for (const bool trainingGraphs : {false, true}) {
		const TestLearner learner = MakeLearner({.addOns = {{OwnNetworks::NAME}}, .trainingGraphs = trainingGraphs}, device);
		const Report report = Train(*learner, UPDATES);

		EXPECT_EQ(report.Has("Debug/Training Graph Replays"), trainingGraphs);
		modules.push_back(OwnNetworks::module->layer->weight.detach().cpu());
		totals.push_back(OwnNetworks::total.cpu());
	}

	EXPECT_TRUE(torch::allclose(modules[1], modules[0], RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
	EXPECT_TRUE(torch::allclose(totals[1], totals[0], RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
}

TEST(TrainingAddOnSet, AnAddOnListedTwiceIsRefused) {
	EXPECT_THROW(MakeLearner({.addOns = {Probe(), Probe({{"coefficient", 1}})}}), std::invalid_argument);
}

TEST(TrainingAddOnSet, AHeadNameThatCannotNameAFileOfItsOwnIsRefused) {
	const json refused[] = {
		json::array({"twin", "twin"}),
		json::array({"twin", "Twin"}),
		json::array({"left", "left_optim"}),
		json::array({"sub/head"}),
		json::array({""})
	};

	for (const json& heads : refused) {
		SCOPED_TRACE(heads.dump());
		EXPECT_THROW(MakeLearner({.addOns = {{NamedHeads::NAME, {{"heads", heads}}}}}), std::invalid_argument);
	}

	const json accepted = json::array({"left", "right-2"});
	EXPECT_TRUE(BuildError({.addOns = {{NamedHeads::NAME, {{"heads", accepted}}}}}).empty());
}

TEST(TrainingAddOn, TheLossTrainsTheAddOnsHeadAndItsMetricIsReported) {
	const TestLearner learner = MakeLearner({.addOns = {Probe()}});
	const Tensor before = Weights(ProbeHead(*learner));

	const Report report = Train(*learner);

	EXPECT_FALSE(Weights(ProbeHead(*learner)).equal(before));
	ASSERT_TRUE(report.Has(ReturnProbe::LOSS_METRIC));
	EXPECT_GT(report[ReturnProbe::LOSS_METRIC], 0);
}

TEST(TrainingAddOnSet, ALossThatIsNotOneNumberIsRefusedByTheAddOnsName) {
	const TestLearner learner = MakeLearner({.addOns = {{PerRowLoss::NAME}}});
	std::string error;

	try {
		Train(*learner);
	} catch (const c10::Error& refused) {
		error = refused.what();
	}

	EXPECT_NE(error.find(PerRowLoss::NAME), std::string::npos) << error;
}

TEST(TrainingAddOn, TheHeadTrainsWhicheverOfThePolicyAndTheCriticIsFrozen) {
	struct Case {
		float policyRate, criticRate;
	};

	for (const Case& rates : {Case{0, 0}, Case{RATE, 0}, Case{0, RATE}}) {
		SCOPED_TRACE("policy rate " + std::to_string(rates.policyRate) + ", critic rate " + std::to_string(rates.criticRate));
		const TestLearner learner = MakeLearner({.addOns = {Probe()}, .policyRate = rates.policyRate, .criticRate = rates.criticRate});
		const Tensor before = Weights(ProbeHead(*learner));

		const Report report = Train(*learner);

		EXPECT_FALSE(Weights(ProbeHead(*learner)).equal(before));
		EXPECT_GT(report[ReturnProbe::LOSS_METRIC], 0);
	}
}

TEST(TrainingAddOn, AnAddOnOnAFrozenModelTrainsOnlyItsOwnHead) {
	const TestLearner learner = MakeLearner({.addOns = {Probe()}, .policyRate = 0, .criticRate = 0});
	const Tensor policy = Weights(learner->Networks().Policy());
	const Tensor sharedHead = Weights(*learner->Networks().SharedHead());
	const Tensor critic = Weights(*learner->Networks().Critic());

	Train(*learner);

	EXPECT_TRUE(Weights(learner->Networks().Policy()).equal(policy));
	EXPECT_TRUE(Weights(*learner->Networks().SharedHead()).equal(sharedHead));
	EXPECT_TRUE(Weights(*learner->Networks().Critic()).equal(critic));
}

TEST(TrainingAddOn, ALossOnTheFeaturesTrainsTheSharedHead) {
	const TestLearner with = MakeLearner({.addOns = {Probe()}});
	const TestLearner without = MakeLearner({.addOns = {Probe({{"coefficient", 0}})}});
	ASSERT_TRUE(Weights(*with->Networks().SharedHead()).equal(Weights(*without->Networks().SharedHead())));

	Train(*with);
	Train(*without);

	EXPECT_FALSE(Weights(*with->Networks().SharedHead()).equal(Weights(*without->Networks().SharedHead())));
}

TEST(TrainingAddOn, ALossOnTheLogProbabilitiesTrainsThePolicy) {
	const TestLearner cloning = MakeLearner({.addOns = {{ActionCloning::NAME}}});
	const TestLearner plain = MakeLearner({});

	Train(*cloning);
	Train(*plain);

	EXPECT_FALSE(Weights(cloning->Networks().Policy()).equal(Weights(plain->Networks().Policy())));
}

TEST(TrainingAddOn, AnAddOnWithoutALossLeavesTheUpdateAsItWas) {
	const TestLearner idle = MakeLearner({.addOns = {{Idle::NAME}}});
	const TestLearner plain = MakeLearner({});

	Train(*idle);
	Train(*plain);

	EXPECT_TRUE(Weights(idle->Networks().Policy()).equal(Weights(plain->Networks().Policy())));
	EXPECT_TRUE(Weights(*idle->Networks().Critic()).equal(Weights(*plain->Networks().Critic())));
}

TEST(TrainingAddOn, TheLossSeesEveryRowOfEachEpochWithTheWidthsItWasBuiltFor) {
	struct Case {
		bool sharedHead;
		int featureWidth;
	};

	for (const Case& networks : {Case{true, SHARED_WIDTH}, Case{false, OBS_WIDTH}}) {
		SCOPED_TRACE(networks.sharedHead ? "with a shared head" : "without a shared head");
		const TestLearner learner = MakeLearner({.addOns = {{ActionCloning::NAME}}, .sharedHead = networks.sharedHead});

		Train(*learner);

		EXPECT_EQ(g_seen.obsWidth, OBS_WIDTH);
		EXPECT_EQ(g_seen.featureWidth, networks.featureWidth);
		EXPECT_EQ(g_seen.actions, ACTIONS);

		// How many rows one call sees is the update's choice; every call of these whole batches sees as many.
		ASSERT_FALSE(g_seen.obs.empty());
		const int64_t rows = g_seen.obs.front();
		EXPECT_EQ(g_seen.calls * rows, learner->Config().PPO().epochs * ROWS);
		EXPECT_EQ(g_seen.obs, (std::vector<int64_t>{rows, OBS_WIDTH}));
		EXPECT_EQ(g_seen.features, (std::vector<int64_t>{rows, networks.featureWidth}));
		EXPECT_EQ(g_seen.probs, (std::vector<int64_t>{rows, ACTIONS}));
		EXPECT_EQ(g_seen.logProbs, (std::vector<int64_t>{rows}));
		EXPECT_EQ(g_seen.returns, (std::vector<int64_t>{rows}));
	}
}

TEST(TrainingAddOn, ACheckpointRestoresTheAddOnsHeadAtItsOwnRate) {
	constexpr float HEAD_RATE = 3e-3f;
	const LearnerSetup setup{.addOns = {Probe({{"learningRate", HEAD_RATE}})}};
	const TestLearner trained = MakeLearner(setup);
	Train(*trained);
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("training-add-on");
	trained->SaveTo(folder);

	const TestLearner restored = MakeLearner(setup);
	ASSERT_FALSE(Weights(ProbeHead(*restored)).equal(Weights(ProbeHead(*trained))));
	restored->LoadFrom(folder);

	EXPECT_TRUE(Weights(ProbeHead(*restored)).equal(Weights(ProbeHead(*trained))));
	EXPECT_EQ(restored->Training().GroupFor(ProbeHead(*restored)).LearningRate(), HEAD_RATE);
}

TEST(TrainingAddOn, ACheckpointSavedWithoutTheAddOnLeavesItsHeadAsBuilt) {
	const TestLearner plain = MakeLearner({});
	Train(*plain);
	const std::filesystem::path folder = RocketForgeTests::TestTempDir("training-add-on-plain");
	plain->SaveTo(folder);

	const TestLearner probing = MakeLearner({.addOns = {Probe()}});
	const Tensor built = Weights(ProbeHead(*probing));
	probing->LoadFrom(folder);

	EXPECT_TRUE(Weights(ProbeHead(*probing)).equal(built));
	EXPECT_TRUE(Weights(probing->Networks().Policy()).equal(Weights(plain->Networks().Policy())));
}

TEST(TrainingAddOn, ACaptureSafeAddOnKeepsTheUpdateInItsGraphs) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	constexpr int UPDATES = 3;

	// The frozen rows check that a recording still stages what the add-on reads when the critic's own loss doesn't.
	struct Case {
		const char* name;
		bool capture;
		float policyRate, criticRate;
		bool replays;
	};

	const Case cases[] = {
		{"capture-safe add-on", true, RATE, RATE, true},
		{"capture-safe add-on, frozen critic", true, RATE, 0, true},
		{"capture-safe add-on, frozen model", true, 0, 0, true},
		{"add-on that needs an eager update", false, RATE, RATE, false},
	};

	for (const Case& addOn : cases) {
		SCOPED_TRACE(addOn.name);
		const TestLearner learner = MakeLearner(
			{.addOns = {Probe({{"capture", addOn.capture}})},
			 .trainingGraphs = true,
			 .policyRate = addOn.policyRate,
			 .criticRate = addOn.criticRate},
			device
		);

		const Report report = Train(*learner, UPDATES);

		EXPECT_EQ(report.Has(REPLAYS) && report[REPLAYS] > 0, addOn.replays);
		EXPECT_GT(report[ReturnProbe::LOSS_METRIC], 0);
	}
}

TEST(TrainingAddOn, ACapturedUpdateTrainsTheHeadAsAnEagerOneDoes) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);
	constexpr int UPDATES = 3;
	constexpr double RELATIVE_TOLERANCE = 1e-3, ABSOLUTE_TOLERANCE = 1e-5, LOSS_TOLERANCE = 1e-3;

	const TestLearner eager = MakeLearner({.addOns = {Probe()}}, device);
	const TestLearner captured = MakeLearner({.addOns = {Probe()}, .trainingGraphs = true}, device);
	const Tensor built = Weights(ProbeHead(*eager));
	ASSERT_TRUE(Weights(ProbeHead(*captured)).equal(built));

	const Report eagerReport = Train(*eager, UPDATES);
	const Report capturedReport = Train(*captured, UPDATES);

	const Tensor eagerHead = Weights(ProbeHead(*eager));
	EXPECT_FALSE(eagerHead.equal(built));
	EXPECT_TRUE(torch::allclose(Weights(ProbeHead(*captured)), eagerHead, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
	ASSERT_NEAR(capturedReport[ReturnProbe::LOSS_METRIC], eagerReport[ReturnProbe::LOSS_METRIC], LOSS_TOLERANCE);
}

TEST(TrainingAddOn, ReducedPrecisionTrainingTrainsTheHead) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(torch::kCUDA);

	for (const TrainingPrecision precision : {TrainingPrecision::FP16, TrainingPrecision::BF16}) {
		SCOPED_TRACE(TRAINING_PRECISION_NAMES.NameOf(precision));
		const TestLearner learner = MakeLearner({.addOns = {Probe()}, .precision = precision}, device);
		const Tensor before = Weights(ProbeHead(*learner));

		const Report report = Train(*learner);

		const Tensor after = Weights(ProbeHead(*learner));
		EXPECT_FALSE(after.equal(before));
		EXPECT_TRUE(torch::isfinite(after).all().item<bool>());
		EXPECT_GT(report[ReturnProbe::LOSS_METRIC], 0);
	}
}

TEST(TrainingAddOnSet, ALabelWithoutANameOrAFunctionOrDeclaredTwiceIsRefused) {
	const json refused[] = {
		{{"labels", json::array({""})}},
		{{"labels", json::array({"twin", "twin"})}},
		{{"labels", json::array()}, {"unsetFunction", true}}
	};

	for (const json& settings : refused) {
		SCOPED_TRACE(settings.dump());
		EXPECT_THROW(MakeLearner({.addOns = {{NamedLabels::NAME, settings}}}), std::invalid_argument);
	}

	const TestLearner learner = MakeLearner({.addOns = {{NamedLabels::NAME, {{"labels", json::array({"left", "right"})}}}}});
	const std::vector<RolloutLabel> labels = learner->CustomAddOns()->Labels();

	ASSERT_EQ(labels.size(), 2u);
	EXPECT_EQ(labels[0].name, std::string(NamedLabels::NAME) + "/left");
	EXPECT_EQ(labels[1].name, std::string(NamedLabels::NAME) + "/right");
}

TEST(TrainingAddOnRollout, EachAddOnsColumnsReachItsLossBesideTheRowsTheyWereWrittenFor) {
	// The goal add-on's one column comes first in the batch, so RowColumns must be handed its own two and not that one.
	const TestLearner learner = MakeLearner({.addOns = {{GoalValueCritic::NAME}, {RowColumns::NAME}, {Idle::NAME}}, .sharedHead = false});
	ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);
	data.states.select(1, 0).copy_(torch::arange(ROWS));

	const PreparedRollout prepared = PrepareRollout(*learner, data, MakeRolloutFacts());
	ASSERT_EQ(prepared.columns.size(), 3u);
	TrainPrepared(*learner, data, prepared);

	EXPECT_GT(g_columns.calls, 0);
	EXPECT_EQ(g_columns.misplaced, 0);
	EXPECT_EQ(g_columns.names, (std::vector<std::string>{RowColumns::ID_COLUMN, RowColumns::PAIR_COLUMN}));
	ASSERT_EQ(g_columns.pair.size(), 2u);
	EXPECT_EQ(g_columns.pair[1], 2);
}

TEST(TrainingAddOnRollout, AReplacedUpdateReadsItsOwnColumnsAndTheOtherAddOnsReadTheirs) {
	// RowColumns' two columns come first, so the update must be handed the third.
	const TestLearner learner = MakeLearner({.addOns = {{RowColumns::NAME}, {ColumnUpdate::NAME}}, .sharedHead = false});
	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);

	const PreparedRollout prepared = PrepareRollout(*learner, data, MakeRolloutFacts());
	ASSERT_EQ(prepared.columns.size(), 3u);
	TrainPrepared(*learner, data, prepared);

	EXPECT_EQ(g_update.names, std::vector<std::string>{ColumnUpdate::COLUMN});
	EXPECT_EQ(g_update.misplaced, 0);
	EXPECT_TRUE(g_update.rollout.columns.at(ColumnUpdate::COLUMN).equal(g_update.rollout.obs.select(1, 0)));
	EXPECT_GT(g_columns.calls, 0);
	EXPECT_EQ(g_columns.misplaced, 0);
}

TEST(TrainingAddOnRollout, AColumnOrAdvantagesThatDoNotCoverEveryRowAreRefusedByTheAddOnsName) {
	for (const char* fault : {"short", "reshape"}) {
		SCOPED_TRACE(fault);
		const TestLearner learner = MakeLearner({.addOns = {{RowColumns::NAME, {{fault, true}}}}, .sharedHead = false});
		const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);
		std::string error;

		try {
			PrepareRollout(*learner, data, MakeRolloutFacts());
		} catch (const c10::Error& refused) {
			error = refused.what();
		}

		EXPECT_NE(error.find(RowColumns::NAME), std::string::npos) << error;
	}
}

TEST(TrainingAddOnRollout, AChoiceOfTrainingRowsNeedsOneBoolPerRowAndARowToTrainOn) {
	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);

	struct Case {
		const char* name;
		Tensor choice;
		bool accepted;
	};

	const Case cases[] = {
		{"some rows", torch::arange(ROWS) % 2 == 0, true},
		{"no rows", torch::zeros({ROWS}, torch::kBool), false},
		{"too few entries", torch::ones({ROWS - 1}, torch::kBool), false},
		{"numbers", torch::ones({ROWS}), false},
	};

	for (const Case& test : cases) {
		SCOPED_TRACE(test.name);
		g_chosenRows = test.choice;
		const TestLearner learner = MakeLearner({.addOns = {{ChosenRows::NAME}}, .sharedHead = false});
		std::string error;

		try {
			const PreparedRollout prepared = PrepareRollout(*learner, data, MakeRolloutFacts());
			EXPECT_TRUE(prepared.trains.equal(test.choice));
		} catch (const c10::Error& refused) {
			error = refused.what();
		}

		EXPECT_EQ(error.empty(), test.accepted) << error;
		EXPECT_EQ(error.find(ChosenRows::NAME) != std::string::npos, !test.accepted) << error;
	}
}

TEST(TrainingAddOnRollout, ARowTrainsOnlyWhenEveryAddOnKeepsIt) {
	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);
	const TestLearner learner = MakeLearner({.addOns = {{FirstHalfRows::NAME}, {ChosenRows::NAME}}, .sharedHead = false});
	const Tensor firstHalf = FirstHalfRows::Rows(ROWS), evenRows = torch::arange(ROWS) % 2 == 0;

	g_chosenRows = evenRows;
	EXPECT_TRUE(PrepareRollout(*learner, data, MakeRolloutFacts()).trains.equal(firstHalf.logical_and(evenRows)));

	// The second add-on takes the first one's choice away and makes none of its own.
	g_chosenRows = Tensor();
	EXPECT_TRUE(PrepareRollout(*learner, data, MakeRolloutFacts()).trains.equal(firstHalf));

	// Each choice is fine alone, but no row is in both.
	g_chosenRows = firstHalf.logical_not();
	EXPECT_THROW(PrepareRollout(*learner, data, MakeRolloutFacts()), c10::Error);
}

TEST(TrainingAddOnRollout, ABatchWithoutTheColumnsTheAddOnsSetIsRefused) {
	const TestLearner learner = MakeLearner({.addOns = {{RowColumns::NAME}}, .sharedHead = false});
	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);
	PreparedRollout prepared = PrepareRollout(*learner, data, MakeRolloutFacts());
	prepared.columns.clear();

	EXPECT_THROW(TrainPrepared(*learner, data, prepared), c10::Error);
}

TEST(TrainingAddOnRollout, AGoalCriticWrittenAsAnAddOnPreparesARolloutAsTheBuiltInOneDoes) {
	const TestLearner learner = MakeTwinGoalLearner({});
	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);
	const RolloutFacts facts = MakeRolloutFacts();

	const BuiltInGoals builtIn = PrepareBuiltInGoals(*learner, data, facts);
	const PreparedRollout prepared = PrepareRollout(*learner, data, facts);

	ASSERT_EQ(prepared.values.size(), 1u);
	EXPECT_TRUE(prepared.values[0].equal(builtIn.values));
	EXPECT_TRUE(prepared.truncValues[0].equal(builtIn.truncValues));
	ASSERT_EQ(prepared.columns.size(), 1u);
	EXPECT_TRUE(prepared.columns[0].equal(builtIn.targets));

	// Both add the goal advantage at the same default scale.
	EXPECT_FALSE(prepared.advantages.equal(data.advantages));
	EXPECT_TRUE(prepared.advantages.equal(builtIn.advantages));

	const std::string ownPrefix = GoalValueCritic::METRIC_PREFIX;
	EXPECT_FALSE(prepared.report.Has("Goal Critic/Mean Value"));
	ASSERT_TRUE(prepared.report.Has(ownPrefix + "Mean Value"));
	EXPECT_EQ(prepared.report[ownPrefix + "Mean Value"], builtIn.report["Goal Critic/Mean Value"]);
	EXPECT_EQ(prepared.report[ownPrefix + "Injected Advantage"], builtIn.report["Goal Critic/Injected Advantage"]);
}

TEST(TrainingAddOnRollout, ValueInferenceHandsTheAddOnsEveryRowWhateverTheChunkRows) {
	const TestLearner learner = MakeTwinGoalLearner({});
	const AdvantageStage stage(*learner.config, learner->ValueCritic().Needs());
	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);
	const RolloutFacts facts = MakeRolloutFacts();

	const auto predict = [&](int64_t maxChunkRows) {
		torch::NoGradGuard noGrad;
		RolloutTensors tensors;
		tensors.states = data.states;
		tensors.actionMasks = data.actionMasks;
		tensors.nextTruncStates = facts.nextStates;
		Report report;

		return stage.Predict(tensors, learner->ValueCritic(), learner->Goal(), learner->CustomAddOns(), maxChunkRows, report);
	};

	// The second size leaves a last chunk shorter than the others.
	constexpr int64_t UNEVEN_CHUNK_ROWS = ROWS / 4 + 1;
	const RolloutValues whole = predict(ROWS);
	const RolloutValues chunked = predict(UNEVEN_CHUNK_ROWS);

	for (const RolloutValues* values : {&whole, &chunked}) {
		ASSERT_EQ(values->addOnValues.size(), 1u);
		ASSERT_EQ(values->addOnTruncValues.size(), 1u);
		EXPECT_EQ(values->addOnValues[0].numel(), ROWS);
		EXPECT_TRUE(values->addOnValues[0].equal(values->goalValues));
		EXPECT_TRUE(values->addOnTruncValues[0].equal(values->goalTruncValues));
	}

	EXPECT_TRUE(torch::allclose(chunked.addOnValues[0], whole.addOnValues[0]));
}

TEST(TrainingAddOnRollout, AGoalValueOfItsOwnScalesTheTargetsOfAnUntrainedHead) {
	constexpr float GOAL_VALUE = 3;
	const TestLearner plain = MakeLearner({.addOns = {GoalValue({{"beta", 0}})}});
	const TestLearner scaled = MakeLearner({.addOns = {GoalValue({{"beta", 0}, {"goalValue", GOAL_VALUE}})}});
	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);
	RolloutFacts facts = MakeRolloutFacts();

	// A head that reads zero leaves each target equal to the discounted goal values that follow its row.
	for (const TestLearner* learner : {&plain, &scaled}) {
		torch::NoGradGuard noGrad;
		for (torch::Tensor& parameter : GoalValueHead(**learner).parameters())
			parameter.zero_();
	}

	const Tensor plainTargets = PrepareRollout(*plain, data, facts).columns.at(0);
	facts.goals = facts.goals * GOAL_VALUE;
	const Tensor scaledTargets = PrepareRollout(*scaled, data, facts).columns.at(0);

	EXPECT_GT(plainTargets.abs().max().item<float>(), 0);
	EXPECT_TRUE(torch::allclose(scaledTargets, plainTargets * GOAL_VALUE));
}

TEST(TrainingAddOnRollout, AGoalCriticWrittenAsAnAddOnTrainsItsHeadAsTheBuiltInOneDoes) {
	constexpr int UPDATES = 3;
	const TestLearner learner = MakeTwinGoalLearner({});
	const Tensor built = Weights(GoalValueHead(*learner));
	const RolloutFacts facts = MakeRolloutFacts();
	Report report;

	for (int update = 0; update < UPDATES; ++update) {
		ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1 + update);
		const BuiltInGoals builtIn = PrepareBuiltInGoals(*learner, data, facts);
		const PreparedRollout prepared = PrepareRollout(*learner, data, facts);
		ASSERT_TRUE(prepared.columns.at(0).equal(builtIn.targets));

		data.goalTargets = builtIn.targets;
		report = TrainPrepared(*learner, data, prepared, update);
	}

	const Tensor trained = Weights(GoalValueHead(*learner));
	EXPECT_FALSE(trained.equal(built));
	EXPECT_TRUE(trained.equal(Weights(*learner->GoalHead())));
	EXPECT_GT(report[std::string(GoalValueCritic::METRIC_PREFIX) + "Loss"], 0);
}

TEST(TrainingAddOnRollout, AGoalCriticAddOnOnASharedCriticTrunkTrainsEveryNetworkAsTheBuiltInOneDoes) {
	constexpr int UPDATES = 3;
	constexpr double RELATIVE_TOLERANCE = 1e-5, ABSOLUTE_TOLERANCE = 1e-7;
	const TestLearner builtIn = MakeLearner({.goalCritic = true});
	const TestLearner own = MakeLearner({.addOns = {GoalValue()}, .criticTrunk = true});
	ASSERT_EQ(own->GoalHead(), nullptr);
	ASSERT_NE(own->Networks().ValueTrunk(), nullptr);

	// The trained networks the two learners share; the add-on's head stands in for the built-in goal head.
	const std::vector<std::string> shared{SHARED_HEAD_MODEL_NAME, POLICY_MODEL_NAME, VALUE_TRUNK_MODEL_NAME, CriticNetworkName(0)};
	for (const std::string& name : shared)
		own->FindModel(name)->CopyWeightsFrom(*builtIn->FindModel(name));
	GoalValueHead(*own).CopyWeightsFrom(*builtIn->GoalHead());

	const Tensor builtTrunk = Weights(*own->Networks().ValueTrunk());
	const RolloutFacts facts = MakeRolloutFacts();

	for (int update = 0; update < UPDATES; ++update) {
		SCOPED_TRACE("update " + std::to_string(update));
		const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1 + update);
		const BuiltInGoals goals = PrepareBuiltInGoals(*builtIn, data, facts);
		const PreparedRollout prepared = PrepareRollout(*own, data, facts);
		ASSERT_TRUE(torch::allclose(prepared.columns.at(0), goals.targets, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
		ASSERT_TRUE(torch::allclose(prepared.advantages, goals.advantages, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));

		PreparedRollout builtInRollout;
		builtInRollout.advantages = goals.advantages;
		ExperienceTensors builtInData = data;
		builtInData.goalTargets = goals.targets;
		TrainPrepared(*builtIn, builtInData, builtInRollout, update);
		TrainPrepared(*own, data, prepared, update);
	}

	for (const std::string& name : shared) {
		SCOPED_TRACE(name);
		const Tensor trained = Weights(*own->FindModel(name));
		EXPECT_TRUE(torch::allclose(trained, Weights(*builtIn->FindModel(name)), RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
	}

	EXPECT_FALSE(Weights(*own->Networks().ValueTrunk()).equal(builtTrunk));
	EXPECT_TRUE(torch::allclose(Weights(GoalValueHead(*own)), Weights(*builtIn->GoalHead()), RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
}

TEST(TrainingAddOnRollout, FreezingTheCriticKeepsTheTrunkFixedWhileTheAddOnHeadTrains) {
	constexpr float FROZEN = 0;
	const TestLearner frozen = MakeLearner({.addOns = {GoalValue()}, .criticTrunk = true, .criticRate = FROZEN});
	const TestLearner trained = MakeLearner({.addOns = {GoalValue()}, .criticTrunk = true});
	const RolloutFacts facts = MakeRolloutFacts();
	const ExperienceTensors data = MakeExperience(torch::kCPU, NETWORK_SEED + 1);

	for (const TestLearner* learner : {&frozen, &trained}) {
		const bool moves = learner == &trained;
		SCOPED_TRACE(moves ? "critic trains" : "critic frozen");
		const Tensor trunk = Weights(*(*learner)->Networks().ValueTrunk());
		const Tensor head = Weights(GoalValueHead(**learner));
		TrainPrepared(**learner, data, PrepareRollout(**learner, data, facts));

		// The trunk steps at the critic's rate, so a frozen critic keeps it still; the add-on's head trains at its own rate.
		EXPECT_EQ(!Weights(*(*learner)->Networks().ValueTrunk()).equal(trunk), moves);
		EXPECT_FALSE(Weights(GoalValueHead(**learner)).equal(head));
	}
}

TEST(TrainingAddOnSet, TheBuildSaysWhetherTheCriticHasATrunkAndHowWideItsFeaturesAre) {
	constexpr int TRUNK_WIDTH = 16;

	for (const bool criticTrunk : {false, true}) {
		SCOPED_TRACE(criticTrunk ? "with a trunk" : "without a trunk");
		const TestLearner learner = MakeLearner({.addOns = {{ActionCloning::NAME}}, .criticTrunk = criticTrunk});

		EXPECT_EQ(g_seen.criticTrunk, criticTrunk);
		EXPECT_EQ(g_seen.valueFeatureWidth, criticTrunk ? TRUNK_WIDTH : SHARED_WIDTH);
	}
}

TEST(TrainingAddOnRollout, ChangingColumnOrderRecapturesOnceAndKeepsTheNamedTarget) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(at::accelerator::getAccelerator().value());
	const TestLearner learner = MakeLearner({.addOns = {{ReorderedColumns::NAME}}, .trainingGraphs = true}, device);
	const RolloutFacts facts = MakeRolloutFacts();
	constexpr int UPDATES = 3;

	for (int update = 0; update < UPDATES; ++update) {
		SCOPED_TRACE(update);
		const ExperienceTensors data = MakeExperience(device, NETWORK_SEED + 1 + update);
		const PreparedRollout prepared = PrepareRollout(*learner, data, facts);
		const Report report = TrainPrepared(*learner, data, prepared, update);

		ASSERT_GT(report["Debug/Training Graph Replays"], 0);
		EXPECT_EQ(report[ReorderedColumns::METRIC], ROWS * learner->Config().PPO().epochs);
		EXPECT_EQ(report["Timing/Graph Recaptures"], update == 1 ? 1 : 0);
	}
}

TEST(TrainingAddOnRollout, ACapturedUpdateReadsTheColumnsAsAnEagerOneDoes) {
	ROCKETFORGE_REQUIRE_CUDA();
	const torch::Device device(at::accelerator::getAccelerator().value());
	constexpr int UPDATES = 3;
	constexpr double RELATIVE_TOLERANCE = 1e-3, ABSOLUTE_TOLERANCE = 1e-5;
	const RolloutFacts facts = MakeRolloutFacts();
	std::vector<Tensor> heads;

	for (const bool trainingGraphs : {false, true}) {
		SCOPED_TRACE(trainingGraphs ? "captured" : "eager");
		const TestLearner learner = MakeTwinGoalLearner({.trainingGraphs = trainingGraphs}, device);
		const Tensor built = Weights(GoalValueHead(*learner));
		Report report;

		for (int update = 0; update < UPDATES; ++update) {
			ExperienceTensors data = MakeExperience(device, NETWORK_SEED + 1 + update);
			const BuiltInGoals builtIn = PrepareBuiltInGoals(*learner, data, facts);
			const PreparedRollout prepared = PrepareRollout(*learner, data, facts);
			data.goalTargets = builtIn.targets.to(device);
			report = TrainPrepared(*learner, data, prepared, update);
		}

		heads.push_back(Weights(GoalValueHead(*learner)));
		EXPECT_FALSE(heads.back().equal(built));
		EXPECT_TRUE(torch::allclose(heads.back(), Weights(*learner->GoalHead()), RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
		EXPECT_EQ(report.Has(REPLAYS) && report[REPLAYS] > 0, trainingGraphs);
	}

	EXPECT_TRUE(torch::allclose(heads[1], heads[0], RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));
}
