#include <gtest/gtest.h>

#include "GoldenRecording.h"
#include "TestSupport.h"

#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/LearnerIteration.h>
#include <RocketForgeLearner/Critic/DecomposedCritic.h>
#include <RocketForgeLearner/Advantages/DecomposedGAE.h>
#include <RocketForgeLearner/Advantages/AdvantageStage.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Critic/PopArtStats.h>
#include <RocketForgeLearner/AddOns/Reachability/Reachability.h>
#include <RocketForgeLearner/Rollout/RolloutGrid.h>
#include <RocketSim/Math.h>
#include <RocketForgeLearner/Util/WelfordStat.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObs.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/StateSetter.h>
#include <RLGymCPP/TerminalConditions/NoTouchCondition.h>
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

#include <nlohmann/json.hpp>
#include <torch/cuda.h>
#include <torch/serialize.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>

// Rollout-golden tests: what one seeded rollout's consumption produces (values, bootstrap values, advantages, critic targets),
// recorded per iteration and replayed against the current code.
// The recordings are local files named by FORGE_ROLLOUT_GOLDEN_DIR; FORGE_ROLLOUT_GOLDEN_RECORD=1 writes them instead of checking them,
// and FORGE_ROLLOUT_GOLDEN_CASES (comma-separated labels) limits that to the cases named, still checking the rest.
// Each configuration is recorded on the old carry-over collector (the case's label) and on fixed-T collection (fixed-t/<label>).
// Each row carries its collector step and player, so a collector that stores rows in another order can still find every recorded row.

using namespace RocketForge;
namespace fs = std::filesystem;

using RocketForge::RolloutTrajectory;
using RocketForgeTests::Golden::CpuRounding;
using RocketForgeTests::Golden::RoundingFor;

namespace {
	constexpr int64_t RANDOM_SEED = 20261201;
	constexpr int ITERATIONS = 2;
	constexpr int ARENAS = 3;
	constexpr int PLAYERS_PER_ARENA = 2;
	constexpr int64_t TIMESTEPS_PER_ITERATION = 256;
	constexpr int TERMINAL_AFTER_STEPS = 10;
	constexpr float NO_TOUCH_SECONDS = 1.f;

	/** How each arena's episodes end; the recording's meta repeats it so a reader of the files needn't open this test. */
	std::vector<std::string> ArenaEndings(bool legacyCollection) {
		return {
			"normal terminal after 10 steps",
			"no-touch truncation after 1 s (the env resets)",
			// The legacy recordings keep the cap's old setting name in their meta, so the text stays as recorded.
			legacyCollection ? "maxEpisodeDuration truncation after 1.5 s (experience only; the env plays on)" : "none; the cut at T truncates its columns",
		};
	}

	struct RolloutCase {
		std::string label;
		std::function<void(RocketForge::LearnerConfig&)> configure;
		bool decomposedCritic = false;

		/** Archived episode carry-over recording, used only for revaluation and row comparisons. */
		bool legacyCollection = false;

		bool CanCollect() const { return !legacyCollection; }
	};

	/** The three configurations every collection path is recorded with. */
	std::vector<RolloutCase> BaseCases() {
		return {
			{ "dense", [](RocketForge::LearnerConfig&) {} },
			{ "dense-standardized", [](RocketForge::LearnerConfig& config) { config.obsStandardization.enabled = true; } },
			{ "decomposed-popart",
				[](RocketForge::LearnerConfig& config) {
					config.critic.decomposed.enabled = true;
					config.policyUpdate.normalizeAdvantages = true;
				},
				true },
		};
	}

	std::vector<RolloutCase> LegacyCases() {
		std::vector<RolloutCase> cases = BaseCases();

		// The archived collector standardized dense observations on the host, and the networks now do it themselves,
		// so its standardized rows can't be replayed.
		std::erase_if(cases, [](const RolloutCase& rolloutCase) { return rolloutCase.label == "dense-standardized"; });

		for (RolloutCase& rolloutCase : cases)
			rolloutCase.legacyCollection = true;
		return cases;
	}

	/** Fixed-T collection at 256 steps over 6 columns, so T = 43, plus a goal-critic case that records the goal blend. */
	std::vector<RolloutCase> FixedStepCases() {
		std::vector<RolloutCase> cases = BaseCases();
		cases.push_back({"goal-critic", [](RocketForge::LearnerConfig& config) { config.PPO().useGoalCritic.emplace(); }});

		for (const bool live : {false, true}) {
			cases.push_back({live ? "reach-gated-live" : "reach-gated-warm", [live](RocketForge::LearnerConfig& config) {
								 config.PPO().useGoalCritic.emplace();
								 config.PPO().useReachability.emplace();
								 config.PPO().useReachability->gateEnabled = true;
								 config.critic.useHlGauss.emplace();
								 config.critic.useHlGauss->warmPasses = live ? 0 : 50;
								 config.advantages.criticTargetLambda = 0.8f;
							 }});
		}

		for (RolloutCase& rolloutCase : cases)
			rolloutCase.label = "fixed-t/" + rolloutCase.label;
		return cases;
	}

	std::vector<RolloutCase> AllCases() {
		std::vector<RolloutCase> cases = LegacyCases();
		for (const RolloutCase& rolloutCase : FixedStepCases())
			cases.push_back(rolloutCase);
		return cases;
	}

	/** A temp-folder name for a case label, which may hold a slash. */
	std::string TempName(const std::string& prefix, const std::string& label) {
		std::string name = prefix + label;
		std::replace(name.begin(), name.end(), '/', '_');
		return name;
	}

	/** Ends every episode as a normal terminal after a fixed number of steps. */
	struct StepLimitCondition : RLGC::TerminalCondition {
		int maxSteps;
		int steps = 0;

		explicit StepLimitCondition(int maxSteps) : maxSteps(maxSteps) {}

		void Reset(const RLGC::GameState&) override { steps = 0; }
		bool IsTerminal(const RLGC::GameState&) override { return ++steps >= maxSteps; }
		bool IsTruncation() override { return false; }
	};

	/** Kickoffs from a per-arena counter: the stock KickoffState doesn't repeat across two learners with the same seed. */
	struct CountedKickoffState : RLGC::StateSetter {
		int arenaIdx;
		int resets = 0;

		explicit CountedKickoffState(int arenaIdx) : arenaIdx(arenaIdx) { setterType = RLGC::StateSetterType::Kickoff; }

		void ResetArena(RocketSim::Arena* arena) override { arena->ResetToRandomKickoff(arenaIdx * 1000 + resets++); }
	};

	RLGC::EnvCreateFn MakeEnvFn() {
		return [](int arenaIdx, const RLGC::EnvCreateConfig& createConfig) {
			RocketSim::ArenaConfig arenaConfig = {};
			arenaConfig.engine = createConfig.engine;

			RLGC::EnvCreateResult env = {};
			env.arena = RocketSim::Arena::Create(createConfig.mode, arenaConfig);
			env.arena->AddCar(RocketSim::Team::BLUE);
			env.arena->AddCar(RocketSim::Team::ORANGE);
			env.obsBuilder = new RLGC::DefaultObs();
			env.actionParser = new RLGC::DefaultActionV1();
			env.stateSetter = new CountedKickoffState(arenaIdx);
			env.rewards = { { new RLGC::VelocityPlayerToBallReward, 1.f }, { new RLGC::FaceBallReward, 0.5f }, { new RLGC::TouchBallReward, 2.f } };
			env.rewards[1].reachGated = true;

			// One ending per arena, in ArenaEndings order; the third arena has no condition, so only the old collector's cap or a cut ends its trajectories.
			if (arenaIdx % ARENAS == 0)
				env.terminalConditions = { new StepLimitCondition(TERMINAL_AFTER_STEPS) };
			else if (arenaIdx % ARENAS == 1)
				env.terminalConditions = { new RLGC::NoTouchCondition(NO_TOUCH_SECONDS) };
			return env;
		};
	}

	RocketForge::LearnerConfig MakeConfig(const RolloutCase& rolloutCase, const fs::path& checkpointFolder) {
		RocketForge::LearnerConfig config = {};
		RocketForge::ApplyVersion1Defaults(config);
		config.compute.deviceType = RocketForge::LearnerDeviceType::CPU;
		config.randomSeed = RANDOM_SEED;
		config.engine = RocketSim::EngineId::V2;
		config.numGames = ARENAS;
		config.sendMetrics = false;
		config.skillTracker.enabled = false;
		config.tsPerSave = 1'000'000'000;
		config.runtime.checkpointFolder = checkpointFolder;
		config.runtime.stopAfterIterations = ITERATIONS;

		config.rollout.timestepsPerIteration = TIMESTEPS_PER_ITERATION;
		config.rollout.batchSize = TIMESTEPS_PER_ITERATION;
		config.rollout.microBatchSize = TIMESTEPS_PER_ITERATION / 4;
		config.PPO().epochs = 2;
		config.networks.policy.layerSizes = { 32, 32 };
		config.networks.critic.layerSizes = { 32, 32 };

		// The fork features are off, as in the quick tests.
		config.PPO().useGoalCritic.reset();
		config.critic.useHlGauss.reset();
		config.PPO().useReachability.reset();

		config.networks.policy.activationType = config.networks.critic.activationType = config.networks.sharedHead.activationType =
			RocketForge::ModelActivationType::RELU;
		config.auxiliaryActivation = RocketForge::ModelActivationType::LEAKY_RELU;

		config.PPO().useSelfImitation.reset();
		config.PPO().useEntropyController.reset();
		config.critic.networkCount = 1;
		config.policyUpdate.useFisherPenalty.reset();
		config.policyUpdate.policyObjective.mode = PolicyObjective::ClippedPPO;
		config.training.policy.optimizer = ModelOptimType::ADAM;

		rolloutCase.configure(config);
		return config;
	}

	/**************** Files ****************/

	fs::path IterationFolder(const fs::path& caseFolder, int iteration) {
		return caseFolder / ("iteration-" + std::to_string(iteration));
	}

	void WriteJson(const nlohmann::json& json, const fs::path& path) {
		std::ofstream out(path);
		out << json.dump(1);
	}

	nlohmann::json ReadJson(const fs::path& path) {
		std::ifstream in(path);
		return nlohmann::json::parse(in);
	}

	using TensorMap = std::map<std::string, torch::Tensor>;

	void SaveTensors(const TensorMap& tensors, const fs::path& path) {
		torch::serialize::OutputArchive archive;
		for (const auto& [name, tensor] : tensors) {
			if (tensor.defined())
				archive.write(name, tensor.cpu());
		}
		archive.save_to(path.string());
	}

	TensorMap LoadTensors(const fs::path& path) {
		torch::serialize::InputArchive archive;
		archive.load_from(path.string(), torch::kCPU);

		TensorMap tensors;
		for (const std::string& key : archive.keys())
			archive.read(key, tensors[key]);
		return tensors;
	}

	torch::Tensor DoubleTensor(const std::vector<double>& values) {
		return torch::tensor(values, torch::kFloat64);
	}

	/** Each row's trajectory ending (the terminal type of its trajectory's last row); the rollout holds only finished trajectories. */
	torch::Tensor TrajectoryEndings(const torch::Tensor& terminals) {
		torch::Tensor endings = torch::zeros_like(terminals);
		int8_t ending = RLGC::TerminalType::NOT_TERMINAL;
		for (int64_t row = terminals.size(0) - 1; row >= 0; row--) {
			const int8_t terminal = terminals[row].item<int8_t>();
			if (terminal != RLGC::TerminalType::NOT_TERMINAL)
				ending = terminal;
			endings[row].fill_(ending);
		}
		return endings;
	}

	/** The state consumption reads besides the rollout: the networks, the PopArt heads and the return std. */
	void SaveLearnerState(Learner& learner, const fs::path& folder) {
		fs::create_directories(folder);
		learner.TrainingAlgorithm().SaveTo(folder);

		nlohmann::json state = nlohmann::json::object();

		if (learner.TrainingAlgorithm().ValueCritic().HeadStats()) {
			state["head_names"] = learner.Envs().rewardHeadLayout->GetHeadNames();
			learner.TrainingAlgorithm().ValueCritic().SaveStats(state);
		}

		if (const auto& stats = learner.Advantages().ReturnStats()) {
			state["return_std"] = stats->GetSTD();
			state["return_count"] = stats->count;
		}
		WriteJson(state, folder / "learner_state.json");
	}

	/** What consumption reads from the collector, with each row's (step, player) key and its trajectory's ending. */
	TensorMap RolloutInputs(const RolloutConsumption& consumption, Learner& learner, bool legacyCollection) {
		const RolloutTrajectory& steps = consumption.steps;
		const RolloutTensors& tensors = consumption.tensors;
		const int64_t length = tensors.length;

		TensorMap inputs = {
			{ "row_steps", torch::tensor(steps.rowSteps, torch::kInt64) },
			{ "row_players", torch::tensor(steps.rowPlayers, torch::kInt32) },
			{ "states", tensors.states.clone() },
			{ "action_masks", tensors.actionMasks.clone() },
			{ "actions", tensors.actions.clone() },
			{ "log_probs", tensors.logProbs.clone() },
			{ "rewards", tensors.rewards.clone() },
			{ "terminals", tensors.terminals.clone() },
			{ "trajectory_endings", TrajectoryEndings(tensors.terminals) },
			{ "player_counts", tensors.playerCounts.clone() },
		};

		if (tensors.nextTruncStates.defined())
			inputs["bootstrap_states"] = tensors.nextTruncStates.clone();

		// The networks standardize the stored rows with the statistics frozen when this rollout began.
		const RocketForge::NetworkSet& networks = learner.TrainingAlgorithm().Networks();
		const torch::Tensor& affine = (networks.SharedHead() ? *networks.SharedHead() : networks.Policy()).GetInputAffine();
		if (affine.defined())
			inputs["input_affine"] = affine.clone();

		if (!legacyCollection)
			inputs["cuts"] = tensors.cuts.clone();

		if (!steps.goalRows.empty()) {
			std::vector<int64_t> arenaSteps;
			std::vector<float> rewards;
			std::vector<uint8_t> orange;
			for (const GoalCriticRow& row : steps.goalRows) {
				arenaSteps.push_back((int64_t)row.arenaStep);
				rewards.push_back(row.reward);
				orange.push_back(row.orange);
			}
			inputs["goal_row_arena_steps"] = torch::tensor(arenaSteps, torch::kInt64);
			inputs["goal_row_rewards"] = torch::tensor(rewards, torch::kFloat32);
			inputs["goal_row_orange"] = torch::tensor(orange, torch::kUInt8);
		}

		if (!steps.arenaIndices.empty())
			inputs["arena_indices"] = torch::tensor(steps.arenaIndices, torch::kInt32);

		if (!steps.headRewards.empty()) {
			const int64_t numHeads = (int64_t)steps.headRewards.size() / length;
			inputs["head_rewards"] = torch::from_blob(const_cast<float*>(steps.headRewards.data()), { length, numHeads }, torch::kFloat32).clone();
			inputs["sample_weights"] = consumption.advantages.sampleWeights;
			inputs["sample_presence"] = consumption.advantages.samplePresence;
		}

		// The live obs stats after the last step, for checking how bootstrap obs are standardized.
		if (learner.ObsStats()) {
			inputs["obs_stat_mean"] = DoubleTensor(learner.ObsStats()->GetMean());
			inputs["obs_stat_std"] = DoubleTensor(learner.ObsStats()->GetSTD());
			inputs["obs_stat_count"] = torch::tensor(learner.ObsStats()->count, torch::kInt64);
		}
		return inputs;
	}

	TensorMap ConsumptionOutputs(const RolloutConsumption& consumption) {
		const RolloutAdvantages& advantages = consumption.advantages;
		TensorMap outputs = {
			{ "values", consumption.values.values },
			{ "bootstrap_values", consumption.values.truncValues },
			{ "advantages", advantages.advantages },
			{ "target_values", advantages.targetValues },
			{ "returns", advantages.returns },
			{ "critic_targets", consumption.targets.targets },
			{ "critic_loss_weights", consumption.targets.lossWeights },
			{ "head_targets", advantages.headGAE.headTargets },
			{ "head_advantages", advantages.headGAE.headAdvantages },
			{ "value_predictions", advantages.headGAE.valPreds },
			{ "goal_values", consumption.values.goalValues },
			{ "goal_bootstrap_values", consumption.values.goalTruncValues },
			{ "goal_targets", advantages.goalTargets },
		};
		return outputs;
	}

	nlohmann::json MakeMeta(const RolloutCase& rolloutCase, int iteration, int64_t firstStep, int64_t stepsTaken, const TensorMap& inputs) {
		const torch::Tensor& terminals = inputs.at("terminals");

		nlohmann::json meta;
		meta["case"] = rolloutCase.label;
		meta["libtorch_version"] = TORCH_VERSION;
		meta["iteration"] = iteration;
		meta["engine"] = "v2";
		meta["random_seed"] = RANDOM_SEED;
		meta["torch_threads"] = 1;
		meta["arena_endings"] = ArenaEndings(rolloutCase.legacyCollection);
		meta["players_per_arena"] = PLAYERS_PER_ARENA;
		meta["first_step"] = firstStep;
		meta["steps_taken"] = stepsTaken - firstStep;
		meta["rows"] = terminals.size(0);
		meta["normal_terminals"] = (terminals == RLGC::TerminalType::NORMAL).sum().item<int64_t>();
		meta["truncations"] = (terminals == RLGC::TerminalType::TRUNCATED).sum().item<int64_t>();

		const torch::Tensor arenas = inputs.at("row_players").to(torch::kInt64).floor_divide(PLAYERS_PER_ARENA);
		for (int arena = 0; arena < ARENAS; arena++) {
			const torch::Tensor inArena = arenas == arena;
			meta["normal_terminals_by_arena"].push_back((inArena & (terminals == RLGC::TerminalType::NORMAL)).sum().item<int64_t>());
			meta["truncations_by_arena"].push_back((inArena & (terminals == RLGC::TerminalType::TRUNCATED)).sum().item<int64_t>());
		}
		meta["carried_over_rows"] = (inputs.at("row_steps") < firstStep).sum().item<int64_t>();
		if (inputs.contains("cuts"))
			meta["cuts"] = inputs.at("cuts").sum().item<int64_t>();
		return meta;
	}

	/** Runs the case's learner on the CPU and writes each iteration's before/ state, rollout, consumption and meta under caseFolder. */
	void RunCase(const RolloutCase& rolloutCase, const fs::path& caseFolder) {
		fs::remove_all(caseFolder);
		RocketForge::LearnerConfig config = MakeConfig(rolloutCase, RocketForgeTests::TestTempDir(TempName("rollout_golden_", rolloutCase.label)));

		Learner* learner = nullptr;
		int iteration = 1;
		int64_t stepsTaken = 0;
		int64_t iterationFirstStep = 0;

		config.runtime.onRolloutConsumed = [&](const RolloutConsumption& consumption) {
			const fs::path folder = IterationFolder(caseFolder, iteration);
			const TensorMap inputs = RolloutInputs(consumption, *learner, rolloutCase.legacyCollection);
			SaveTensors(inputs, folder / "rollout.pt");
			SaveTensors(ConsumptionOutputs(consumption), folder / "consumed.pt");
			WriteJson(MakeMeta(rolloutCase, iteration, iterationFirstStep, stepsTaken, inputs), folder / "meta.json");
		};

		// The update has run, so this is the state the next iteration's consumption starts from.
		config.runtime.onIterationReport = [&](const Report& report) {
			if (config.PPO().useReachability->gateEnabled) {
				EXPECT_GT(report["Reach/Beta"], 0);
				EXPECT_GT(report["Reach/Mean Reward Removed"], 0);
			}
			iteration++;
			iterationFirstStep = stepsTaken;
			if (iteration <= ITERATIONS)
				SaveLearnerState(*learner, IterationFolder(caseFolder, iteration) / "before");
		};

		const StepCallbackFn countSteps = [&](Learner*, const std::vector<RLGC::GameState>&, Report&) { ++stepsTaken; };

		Learner run(MakeEnvFn(), config, countSteps);
		learner = &run;

		if (config.PPO().useReachability->gateEnabled) {
			// Reproduce a warmed gate so the recording includes an actual reward adjustment.
			auto& gate = run.TrainingAlgorithm().reach->state.gate;
			gate.accuracyEMA = gate.agreementEMA = 1.f;
		}

		// The constructor sets torch to the machine's thread count; CPU results are only bit-stable on one thread.
		at::set_num_threads(1);
		SaveLearnerState(run, IterationFolder(caseFolder, 1) / "before");
		run.Start();
	}

	/**
	 * Recomputes an iteration's consumption from its recorded rollout and before/ state, as Learner does it.
	 * It must reproduce the recording exactly on the CPU, which is what makes running it on the GPU a check of the GPU path.
	 */
	void Revalue(const RolloutCase& rolloutCase, const fs::path& iterationFolder, torch::Device device, const fs::path& outPath) {
		torch::NoGradGuard noGrad;
		RocketForge::LearnerConfig config = MakeConfig(rolloutCase, {});
		const fs::path beforeFolder = iterationFolder / "before";
		const nlohmann::json state = ReadJson(beforeFolder / "learner_state.json");
		TensorMap rollout = LoadTensors(iterationFolder / "rollout.pt");

		const int obsSize = (int)rollout.at("states").size(1);
		const int numActions = (int)rollout.at("action_masks").size(1);
		const auto names = state.value("head_names", std::vector<std::string>{});
		PPOLearner learner(obsSize, numActions, config, device, true, names.empty() ? 1 : static_cast<int>(names.size()));
		auto& critic = learner.ValueCritic();

		if (rolloutCase.decomposedCritic) {
			critic.SetHeadNames(names);
			critic.LoadStats(state);
		}

		learner.LoadFrom(beforeFolder);

		if (rollout.contains("input_affine")) {
			learner.Networks().SetInputAffine(rollout.at("input_affine"));
			if (RocketForge::Model* goal = learner.GoalHead(); goal && goal->config.readsObservation)
				goal->SetInputAffine(rollout.at("input_affine"));
		}

		RocketForge::AdvantageStage stage(config, critic.Needs());
		RolloutTensors tensors;

		tensors.states = rollout.at("states");
		tensors.length = tensors.states.size(0);
		tensors.actionMasks = rollout.at("action_masks");
		tensors.terminals = rollout.at("terminals");
		tensors.playerCounts = rollout.at("player_counts");

		if (rollout.contains("bootstrap_states"))
			tensors.nextTruncStates = rollout.at("bootstrap_states");

		Report report;
		const auto values = stage.Predict(tensors, critic, learner.Goal(), learner.CustomAddOns(), learner.MicroBatchRows(), report);
		const auto streams = rolloutCase.decomposedCritic
			? RocketForge::RewardStreams{rollout.at("head_rewards"), rollout.at("sample_weights"), rollout.at("sample_presence")}
			: RocketForge::RewardStreams{rollout.at("rewards"), {}, {}};

		const RocketForge::ReturnScale scale{state.value("return_std", 1.f), state.value("return_count", 2LL) >= 2};
		const bool scaledRewards = false;

		// Without return statistics, a model's first rollout is scaled by its own returns, which Estimate measures itself.
		// The archived collector left that rollout in raw reward units.
		const bool scaledByOwnReturns = !scale.ready && !rolloutCase.legacyCollection;
		const auto advantages = scaledByOwnReturns ? stage.Estimate(tensors, values, streams, scaledRewards, report)
												   : stage.Estimate(tensors, values, streams, scale, scaledRewards, report);
		const auto targets = critic.PrepareTargets(tensors, values, advantages, report);

		TensorMap outputs = {
			{"values", values.values},
			{"advantages", advantages.advantages},
			{"returns", advantages.returns},
			{"target_values", advantages.targetValues},
			{"critic_targets", targets.targets}
		};
		if (values.truncValues.defined())
			outputs["bootstrap_values"] = values.truncValues;
		if (values.goalValues.defined())
			outputs["goal_values"] = values.goalValues;
		if (values.goalTruncValues.defined())
			outputs["goal_bootstrap_values"] = values.goalTruncValues;

		if (rolloutCase.decomposedCritic) {
			outputs["head_targets"] = advantages.headGAE.headTargets;
			outputs["head_advantages"] = advantages.headGAE.headAdvantages;
			outputs["value_predictions"] = advantages.combinedValues;
			outputs["critic_loss_weights"] = targets.lossWeights;
		}

		const auto* goalCritic = RocketForge::FindGoalCritic(config);
		const auto& terminals = tensors.terminals;
		// The goal blend adds to the main advantages in place, after the critic targets are taken.
		if (goalCritic) {
			const torch::Tensor& arenaSteps = rollout.at("goal_row_arena_steps");
			const torch::Tensor& rewards = rollout.at("goal_row_rewards");
			const torch::Tensor& orange = rollout.at("goal_row_orange");
			std::vector<GoalCriticRow> goalRows;
			for (int64_t row = 0; row < arenaSteps.size(0); row++)
				goalRows.push_back({ (uint64_t)arenaSteps[row].item<int64_t>(), rewards[row].item<float>(), orange[row].item<uint8_t>() != 0 });

			Report report;
			outputs["advantages"] = outputs["advantages"].clone();
			outputs["goal_targets"] =
				learner.Goal()
					->Prepare(goalRows, terminals, outputs["goal_values"], outputs["goal_bootstrap_values"], outputs["advantages"], report);
		}

		SaveTensors(outputs, outPath);
	}

	/**************** Comparing ****************/

	struct Tolerance {
		double relative = 0;
		double absolute = 0;
		CpuRounding rounding = CpuRounding::Exact;

		// Legacy CPU revaluation moved critic outputs and derived targets by at most 1.44e-6.
		// Of the collected inputs, only policy log probabilities moved, by at most 4.77e-7.
		double AbsoluteFor(std::string_view name) const {
			if (rounding == CpuRounding::Archived) {
				if (name == "log_probs")
					return 5e-7;

				if (name == "values" || name == "bootstrap_values" || name == "advantages" || name == "target_values" ||
					name == "critic_targets" || name == "head_advantages" || name == "head_targets" || name == "value_predictions")
					return 2e-6;
			}

			return absolute;
		}
	};

	void CompareTensorFiles(const fs::path& expectedPath, const fs::path& actualPath, Tolerance tolerance, std::vector<std::string>& mismatches) {
		const std::string file = expectedPath.filename().string();
		const TensorMap expected = LoadTensors(expectedPath);
		const TensorMap actual = LoadTensors(actualPath);

		for (const auto& [name, actualTensor] : actual) {
			if (!expected.contains(name))
				mismatches.push_back(file + "/" + name + ": not in the recording");
		}

		for (const auto& [name, expectedTensor] : expected) {
			const std::string path = file + "/" + name;
			if (!actual.contains(name)) {
				mismatches.push_back(path + ": missing");
				continue;
			}

			const torch::Tensor& actualTensor = actual.at(name);
			if (expectedTensor.sizes() != actualTensor.sizes() || expectedTensor.scalar_type() != actualTensor.scalar_type()) {
				mismatches.push_back(path + ": shape or dtype differs");
				continue;
			}

			const bool equalNan = true;
			const double relative = tolerance.relative;
			const double absolute = tolerance.AbsoluteFor(name);
			const bool matches = expectedTensor.is_floating_point()
				? torch::allclose(actualTensor.to(torch::kDouble), expectedTensor.to(torch::kDouble), relative, absolute, equalNan)
				: torch::equal(actualTensor, expectedTensor);

			if (!matches) {
				const double worst = (actualTensor.to(torch::kDouble) - expectedTensor.to(torch::kDouble)).abs().max().item<double>();
				mismatches.push_back(RocketForgeTests::Golden::TensorMismatch(path, worst));
			}
		}
	}

	void CompareJsonFiles(const fs::path& expectedPath, const fs::path& actualPath, std::vector<std::string>& mismatches) {
		auto expected = ReadJson(expectedPath);
		auto actual = ReadJson(actualPath);

		// The library version identifies the recording's producer. Older metadata omits it.
		if (expectedPath.filename() == "meta.json") {
			expected.erase("libtorch_version");
			actual.erase("libtorch_version");
		}

		if (expected != actual)
			mismatches.push_back(expectedPath.parent_path().filename().string() + "/" + expectedPath.filename().string() + ": differs");
	}

	std::string JoinMismatches(const std::vector<std::string>& mismatches) {
		std::string text;
		for (const std::string& mismatch : mismatches)
			text += "\n  " + mismatch;
		return text;
	}

	/** Reruns the case and compares every iteration's files with the recording exactly. */
	std::vector<std::string> CheckRun(const RolloutCase& rolloutCase, const fs::path& recordedCase) {
		const fs::path actualCase = RocketForgeTests::TestTempDir(TempName("rollout_golden_replay_", rolloutCase.label));
		RunCase(rolloutCase, actualCase);

		std::vector<std::string> mismatches;
		for (int iteration = 1; iteration <= ITERATIONS; iteration++) {
			const fs::path expected = IterationFolder(recordedCase, iteration);
			const fs::path actual = IterationFolder(actualCase, iteration);
			const Tolerance exact = {};
			CompareTensorFiles(expected / "rollout.pt", actual / "rollout.pt", exact, mismatches);
			CompareTensorFiles(expected / "consumed.pt", actual / "consumed.pt", exact, mismatches);
			CompareJsonFiles(expected / "meta.json", actual / "meta.json", mismatches);
			CompareJsonFiles(expected / "before" / "learner_state.json", actual / "before" / "learner_state.json", mismatches);
		}
		return mismatches;
	}

	/** Revalues every recorded iteration on device and compares the result with the recorded consumption. */
	std::vector<std::string> CheckRevalue(const RolloutCase& rolloutCase, const fs::path& recordedCase, torch::Device device, Tolerance tolerance) {
		std::vector<std::string> mismatches;
		for (int iteration = 1; iteration <= ITERATIONS; iteration++) {
			const fs::path folder = IterationFolder(recordedCase, iteration);
			const fs::path revalued =
				RocketForgeTests::TestTempDir(TempName("rollout_golden_revalue_", rolloutCase.label)) / ("iteration-" + std::to_string(iteration) + ".pt");
			Revalue(rolloutCase, folder, device, revalued);

			if (device.is_cpu() && rolloutCase.legacyCollection)
				tolerance.rounding = RoundingFor(rolloutCase.label, ReadJson(folder / "meta.json"));

			CompareTensorFiles(folder / "consumed.pt", revalued, tolerance, mismatches);
		}
		return mismatches;
	}

	/** Every iteration must hold each arena's own ending, or the recording can't show how each is consumed; a cut counts as a truncation. */
	void ExpectEveryEnding(const RolloutCase& rolloutCase, const fs::path& recordedCase) {
		const std::vector<std::string> endings = ArenaEndings(rolloutCase.legacyCollection);
		for (int iteration = 1; iteration <= ITERATIONS; iteration++) {
			SCOPED_TRACE("iteration " + std::to_string(iteration));
			const nlohmann::json meta = ReadJson(IterationFolder(recordedCase, iteration) / "meta.json");
			const nlohmann::json& normal = meta.at("normal_terminals_by_arena");
			const nlohmann::json& truncated = meta.at("truncations_by_arena");
			EXPECT_GT(normal[0].get<int64_t>(), 0) << endings[0];
			EXPECT_GT(truncated[1].get<int64_t>(), 0) << endings[1];
			EXPECT_GT(truncated[2].get<int64_t>(), 0) << endings[2];
		}
	}

	/** One fixed-T iteration's rollout and consumption. */
	struct FixedIterationOne {
		TensorMap inputs, outputs;
	};

	/** Runs a case's first iteration on fixed-T collection, with T steps per column, and keeps it in memory. */
	FixedIterationOne RunFixedIterationOne(RolloutCase rolloutCase, int64_t stepsPerColumn) {
		rolloutCase.legacyCollection = false;
		RocketForge::LearnerConfig config = MakeConfig(rolloutCase, RocketForgeTests::TestTempDir(TempName("rollout_golden_fixed_one_", rolloutCase.label)));
		config.rollout.timestepsPerIteration = stepsPerColumn * ARENAS * PLAYERS_PER_ARENA;
		config.runtime.stopAfterIterations = 1;

		FixedIterationOne result;
		Learner* learner = nullptr;
		config.runtime.onRolloutConsumed = [&](const RolloutConsumption& consumption) {
			result.inputs = RolloutInputs(consumption, *learner, false);
			for (const auto& [name, tensor] : ConsumptionOutputs(consumption)) {
				if (tensor.defined())
					result.outputs[name] = tensor.clone();
			}
		};

		Learner run(MakeEnvFn(), config);
		learner = &run;
		at::set_num_threads(1);
		run.Start();
		return result;
	}

	/** The critic runs over the whole rollout at once, and a row's value can move by an ulp with the batch's size and row order. */
	constexpr Tolerance CRITIC_BATCH_ROUNDING = { 1e-6, 1e-6 };

	/** Each row's index among the truncated rows, or -1. */
	std::vector<int64_t> TruncationIndices(const torch::Tensor& terminals) {
		std::vector<int64_t> indices(terminals.size(0), -1);
		int64_t next = 0;
		for (int64_t row = 0; row < terminals.size(0); row++) {
			if (terminals[row].item<int8_t>() == RLGC::TerminalType::TRUNCATED)
				indices[row] = next++;
		}
		return indices;
	}

	const char* GoldenRoot() {
		return std::getenv("FORGE_ROLLOUT_GOLDEN_DIR");
	}

	bool RecordsCase(const std::string& label) {
		const char* record = std::getenv("FORGE_ROLLOUT_GOLDEN_RECORD");
		if (!record || std::string(record) != "1")
			return false;

		const char* cases = std::getenv("FORGE_ROLLOUT_GOLDEN_CASES");
		if (!cases || !*cases)
			return true;

		std::stringstream list(cases);
		std::string listed;
		while (std::getline(list, listed, ',')) {
			if (listed == label)
				return true;
		}
		return false;
	}

	struct ThreadCountRestorer {
		int threads = at::get_num_threads();
		~ThreadCountRestorer() { at::set_num_threads(threads); }
	};
}

TEST(GoldenRecording, ArchivedRolloutsKeepInputsExactExceptForBoundedLogProbabilityDrift) {
	const auto folder = RocketForgeTests::TestTempDir();
	const auto expected = folder / "expected.pt";
	const auto actual = folder / "actual.pt";
	const Tolerance archived{.rounding = CpuRounding::Archived};

	struct Change {
		const char* name;
		float delta;
		bool matchesArchive;
	};

	for (const Change change : {
			 Change{"values", 1.5e-6f, true},
			 Change{"values", 3e-6f, false},
			 Change{"log_probs", 4.8e-7f, true},
			 Change{"log_probs", 6e-7f, false},
			 Change{"states", 1e-8f, false},
			 Change{"rewards", 1e-8f, false},
			 Change{"returns", 1e-8f, false},
			 Change{"actions", 1.f, false},
		 }) {
		SCOPED_TRACE(change.name);
		SaveTensors({{change.name, torch::zeros({1})}}, expected);
		SaveTensors({{change.name, torch::tensor({change.delta})}}, actual);

		std::vector<std::string> exactDifferences, archiveDifferences;
		CompareTensorFiles(expected, actual, {}, exactDifferences);
		CompareTensorFiles(expected, actual, archived, archiveDifferences);
		EXPECT_FALSE(exactDifferences.empty());
		EXPECT_EQ(archiveDifferences.empty(), change.matchesArchive);
	}
}

TEST(GoldenRecording, OldRolloutMetadataCanOmitTheVersionButMustMatchTheStepCount) {
	const auto expected = RocketForgeTests::TestTempDir("expected") / "meta.json";
	const auto actual = RocketForgeTests::TestTempDir("actual") / "meta.json";
	WriteJson({{"steps_taken", 45}}, expected);
	WriteJson({{"steps_taken", 45}, {"libtorch_version", TORCH_VERSION}}, actual);
	std::vector<std::string> differences;
	CompareJsonFiles(expected, actual, differences);
	EXPECT_TRUE(differences.empty());

	WriteJson({{"steps_taken", 46}, {"libtorch_version", TORCH_VERSION}}, actual);
	CompareJsonFiles(expected, actual, differences);
	EXPECT_EQ(differences.size(), 1u);
}

// Runs without recordings: records every case into a temp folder and checks it against a second run and the revaluation,
// so the harness itself can't rot while the recordings sit unused.
TEST(RolloutGolden, FreshRecordingReplaysExactlyOnCpu) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ThreadCountRestorer restorer;

	for (const RolloutCase& rolloutCase : FixedStepCases()) {
		SCOPED_TRACE(rolloutCase.label);
		const fs::path caseFolder = RocketForgeTests::TestTempDir(TempName("rollout_golden_record_", rolloutCase.label));
		RunCase(rolloutCase, caseFolder);
		EXPECT_EQ(ReadJson(IterationFolder(caseFolder, 1) / "meta.json").at("libtorch_version"), TORCH_VERSION);
		ExpectEveryEnding(rolloutCase, caseFolder);

		const std::vector<std::string> rerun = CheckRun(rolloutCase, caseFolder);
		EXPECT_TRUE(rerun.empty()) << "a second run differs:" << JoinMismatches(rerun);

		const std::vector<std::string> revalued = CheckRevalue(rolloutCase, caseFolder, torch::kCPU, {});
		EXPECT_TRUE(revalued.empty()) << "the revaluation differs:" << JoinMismatches(revalued);
	}
}

TEST(RolloutGolden, CpuMatchesRecordingExactly) {
	if (!GoldenRoot())
		GTEST_SKIP() << "FORGE_ROLLOUT_GOLDEN_DIR is not set";
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ThreadCountRestorer restorer;
	at::set_num_threads(1);

	for (const RolloutCase& rolloutCase : AllCases()) {
		SCOPED_TRACE(rolloutCase.label);
		const fs::path caseFolder = fs::path(GoldenRoot()) / rolloutCase.label;

		if (rolloutCase.CanCollect() && RecordsCase(rolloutCase.label))
			RunCase(rolloutCase, caseFolder);

		ASSERT_TRUE(fs::exists(IterationFolder(caseFolder, ITERATIONS) / "consumed.pt")) << "no recording at " << caseFolder;
		ExpectEveryEnding(rolloutCase, caseFolder);

		if (rolloutCase.CanCollect()) {
			const std::vector<std::string> mismatches = CheckRun(rolloutCase, caseFolder);
			EXPECT_TRUE(mismatches.empty()) << mismatches.size() << " difference(s) from the recording:" << JoinMismatches(mismatches);
		}

		const std::vector<std::string> revalued = CheckRevalue(rolloutCase, caseFolder, torch::kCPU, {});
		EXPECT_TRUE(revalued.empty()) << "the revaluation differs from the recording:" << JoinMismatches(revalued);
	}
}

// Fixed-T collection with T equal to the old collector's first iteration plays the same steps,
// so every trajectory the old collector finished inside the cut must come out the same:
// its inputs exactly apart from version-dependent log probability rounding,
// and what consumption computes from them within the rounding of a critic batch of another size and row order.
// Arena 2's trajectories may end in a cut instead, so only arena 0 (normal terminals) and arena 1 (no-touch truncations) are compared.
// PopArt's critic targets and loss weights depend on every row, so they aren't compared.
TEST(RolloutGolden, FixedStepsMatchLegacyIterationOne) {
	if (!GoldenRoot())
		GTEST_SKIP() << "FORGE_ROLLOUT_GOLDEN_DIR is not set";
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ThreadCountRestorer restorer;

	for (const RolloutCase& rolloutCase : LegacyCases()) {
		SCOPED_TRACE(rolloutCase.label);
		const fs::path folder = IterationFolder(fs::path(GoldenRoot()) / rolloutCase.label, 1);
		ASSERT_TRUE(fs::exists(folder / "consumed.pt")) << "no recording at " << folder;
		const TensorMap legacyInputs = LoadTensors(folder / "rollout.pt");
		const TensorMap legacyOutputs = LoadTensors(folder / "consumed.pt");
		const auto metadata = ReadJson(folder / "meta.json");
		const int64_t stepsTaken = metadata.at("steps_taken").get<int64_t>();
		const Tolerance inputTolerance{.rounding = RoundingFor(rolloutCase.label, metadata)};
		const FixedIterationOne fixed = RunFixedIterationOne(rolloutCase, stepsTaken);

		// The archived first iteration is in raw reward units, while the learner scales its first rollout by that rollout's returns.
		// Whatever depends on the scale is compared after revaluing the learner's rows in raw units.
		const fs::path rawFolder = RocketForgeTests::TestTempDir(TempName("rollout_golden_fixed_raw_", rolloutCase.label));
		fs::copy(folder / "before", rawFolder / "before", fs::copy_options::recursive);
		SaveTensors(fixed.inputs, rawFolder / "rollout.pt");
		Revalue(rolloutCase, rawFolder, torch::kCPU, rawFolder / "consumed.pt");
		const TensorMap rawOutputs = LoadTensors(rawFolder / "consumed.pt");

		std::map<std::pair<int64_t, int>, int64_t> fixedRows;
		const torch::Tensor& fixedSteps = fixed.inputs.at("row_steps");
		const torch::Tensor& fixedPlayers = fixed.inputs.at("row_players");
		for (int64_t row = 0; row < fixedSteps.size(0); row++)
			fixedRows[{ fixedSteps[row].item<int64_t>(), fixedPlayers[row].item<int>() }] = row;

		const std::vector<int64_t> legacyTruncations = TruncationIndices(legacyInputs.at("terminals"));
		const std::vector<int64_t> fixedTruncations = TruncationIndices(fixed.inputs.at("terminals"));

		std::vector<std::string> trajectoryOutputs = { "advantages", "target_values", "returns" };
		for (const char* name : { "head_targets", "head_advantages", "value_predictions" }) {
			if (legacyOutputs.contains(name))
				trajectoryOutputs.push_back(name);
		}
		if (!rolloutCase.decomposedCritic)
			trajectoryOutputs.push_back("critic_targets");

		int64_t comparedRows = 0, comparedBootstraps = 0;
		const torch::Tensor& legacySteps = legacyInputs.at("row_steps");
		const torch::Tensor& legacyPlayers = legacyInputs.at("row_players");
		const torch::Tensor& endings = legacyInputs.at("trajectory_endings");
		for (int64_t row = 0; row < legacySteps.size(0); row++) {
			const int64_t step = legacySteps[row].item<int64_t>();
			const int player = legacyPlayers[row].item<int>();
			const int arena = player / PLAYERS_PER_ARENA;
			const int8_t ending = endings[row].item<int8_t>();
			const bool noTouchTrajectory = arena == 1 && ending == RLGC::TerminalType::TRUNCATED;
			if (!(arena == 0 && ending == RLGC::TerminalType::NORMAL) && !noTouchTrajectory)
				continue;

			const auto found = fixedRows.find({ step, player });
			ASSERT_NE(found, fixedRows.end()) << "no fixed-T row for step " << step << ", player " << player;
			const int64_t fixedRow = found->second;
			auto expectSame = [&](const TensorMap& legacy, const TensorMap& current, const std::string& name, int64_t legacyIndex, int64_t currentIndex) {
				const torch::Tensor expected = legacy.at(name)[legacyIndex];
				const torch::Tensor actual = current.at(name)[currentIndex];
				const Tolerance& tolerance = &legacy == &legacyOutputs ? CRITIC_BATCH_ROUNDING : inputTolerance;
				const double absolute = tolerance.AbsoluteFor(name);
				ASSERT_EQ(expected.scalar_type(), actual.scalar_type()) << name;
				ASSERT_EQ(expected.sizes(), actual.sizes()) << name;
				const bool matches = absolute > 0 && expected.is_floating_point()
					? torch::allclose(actual.to(torch::kDouble), expected.to(torch::kDouble), tolerance.relative, absolute)
					: torch::equal(expected, actual);
				EXPECT_TRUE(matches) << name << " at step " << step << ", player " << player
					<< " (max abs difference " << (expected.to(torch::kDouble) - actual.to(torch::kDouble)).abs().max().item<double>() << ")";
			};

			for (const char* name : { "states", "action_masks", "actions", "log_probs", "rewards", "terminals" })
				expectSame(legacyInputs, fixed.inputs, name, row, fixedRow);
			expectSame(legacyOutputs, fixed.outputs, "values", row, fixedRow);
			for (const std::string& name : trajectoryOutputs)
				expectSame(legacyOutputs, rawOutputs, name, row, fixedRow);
			comparedRows++;

			if (legacyTruncations[row] < 0)
				continue;

			const int64_t legacyIndex = legacyTruncations[row];
			const int64_t fixedIndex = fixedTruncations[fixedRow];
			ASSERT_GE(fixedIndex, 0) << "step " << step << ", player " << player << " isn't truncated on fixed-T collection";
			expectSame(legacyInputs, fixed.inputs, "bootstrap_states", legacyIndex, fixedIndex);
			expectSame(legacyOutputs, fixed.outputs, "bootstrap_values", legacyIndex, fixedIndex);
			comparedBootstraps++;
		}

		EXPECT_GT(comparedRows, 0);
		EXPECT_GT(comparedBootstraps, 0);
	}
}

// The GPU samples actions from slightly different logits, so a GPU rollout would diverge from the recording.
// It revalues the recorded CPU rollout instead: the critic forward and GAE on the GPU path, within tolerance.
TEST(RolloutGolden, GpuRevaluesRecordingWithinTolerance) {
	ROCKETFORGE_REQUIRE_CUDA();
	if (!GoldenRoot())
		GTEST_SKIP() << "FORGE_ROLLOUT_GOLDEN_DIR is not set";

	const Tolerance fp32 = { 1e-4, 1e-5 };
	for (const RolloutCase& rolloutCase : AllCases()) {
		SCOPED_TRACE(rolloutCase.label);
		const fs::path caseFolder = fs::path(GoldenRoot()) / rolloutCase.label;
		ASSERT_TRUE(fs::exists(IterationFolder(caseFolder, ITERATIONS) / "consumed.pt")) << "no recording at " << caseFolder;

		const std::vector<std::string> mismatches = CheckRevalue(rolloutCase, caseFolder, torch::kCUDA, fp32);
		EXPECT_TRUE(mismatches.empty()) << mismatches.size() << " difference(s) from the recording:" << JoinMismatches(mismatches);
	}
}
