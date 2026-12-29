#include "TestSupport.h"
#include "TrainingAddOn/CuriosityReward.h"
#include "TrainingAddOn/GoalValueCritic.h"
#include "TrainingAddOn/OwnValueCritic.h"
#include <Commands/Commands.h>
#include <RocketForgeLearner/Advantages/GAE.h>
#include <RocketForgeLearner/Training/TrainableNetworks.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/Learner.h>
#include <RocketForgeLearner/LearnerIteration.h>
#include <RocketForgeLearner/Opponents/OpponentArenas.h>
#include <RocketForgeLearner/AddOns/GoalCritic/GoalCritic.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOLearner.h>
#include <RocketForgeLearner/Versions/PolicyVersionManager.h>
#include <RocketForgeLearner/Rollout/RolloutGrid.h>
#include <RocketForgeLearner/Util/WelfordStat.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentSetupSnapshot.h>
#include <RocketForgeInference/Inference/ModelManager.h>
#include <RocketForgeInference/Inference/PolicyProbsFromLogits.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>
#include <RLGymCPP/ObsBuilders/DefaultObsPadded.h>
#include <RLGymCPP/Rewards/CommonRewards.h>
#include <RLGymCPP/StateSetters/KickoffState.h>
#include <TrainingStage.h>

#include <torch/cuda.h>

#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <set>

#include <nlohmann/json.hpp>

using namespace RocketForge;
using namespace RLGC;

using RocketForge::RolloutTrajectory;

namespace {
	class StepLimit final : public TerminalCondition {
	public:
		explicit StepLimit(int limit) : _limit(limit) {}
		void Reset(const GameState&) override { _steps = 0; }
		bool IsTerminal(const GameState&) override { return ++_steps >= _limit; }
		bool IsTruncation() override { return false; }

	private:
		int _limit;
		int _steps = 0;
	};

	/** Seeds each arena's kickoffs from its index, so runs with the same options see the same kickoffs. */
	constexpr int NO_FOCUS_RESET = -1;

	/** Stands in for the focus setter a mixed setter picked, which is what the env checks a named focus car against. */
	struct FocusDeclaration final : StateSetter {
		bool UsesFocusCar() const override { return true; }

		void ResetArena(RocketSim::Arena*) override {}
	};

	class SeededKickoff final : public KickoffState {
	public:
		/** Names the arena's first car its focus car at reset number focusReset, counting the env's first reset as 0. */
		explicit SeededKickoff(int arena, int focusReset = NO_FOCUS_RESET) : _seed(arena * 1000), _focusReset(focusReset) {}

		const StateSetter& LastResetSetter() const override {
			if (trainingFocusCarId >= 0)
				return _focusDeclaration;
			return *this;
		}

		void ResetArena(RocketSim::Arena* arena) override {
			arena->ResetToRandomKickoff(_seed++);
			const bool focus = _resets++ == _focusReset;
			trainingFocusCarId = focus ? static_cast<int>((*arena->GetCars().begin())->id) : -1;
		}

	private:
		int _seed;
		int _focusReset;
		int _resets = 0;
		FocusDeclaration _focusDeclaration;
	};

	struct RunOptions {
		int arenas = 3;
		int timesteps = 48;
		int iterations = 2;

		/** Steps after which every episode ends; 0 leaves no terminal condition. */
		int stepLimit = 0;

		/** An arena whose first car becomes its focus car at its first reset after the env's own, or -1 for none. */
		int focusArena = -1;

		bool cuda = false;
		bool deterministic = false;

		/** Overrides the learner's default action delay. */
		std::optional<int> actionDelay;

		/** Rows per microbatch; 0 trains each batch as one microbatch. */
		int microBatchSize = 0;

		/** Trains at a negligible learning rate, so every iteration's losses come from the starting networks. */
		bool holdNetworks = false;

		bool twinCritic = false;

		/** Trains without a critic network. */
		bool noCritic = false;

		/** Adds the histogram head to a scalar PPO critic. */
		bool histogram = true;
		bool decomposed = false;
		bool selfImitation = false;
		bool standardizeObs = false;
		bool goalCritic = false;

		// Splits the critic into a trunk and heads without the goal critic.
		bool criticTrunk = false;

		/** Trains with PPG instead of PPO, which has no self-imitation, goal critic, reachability or entropy controller. */
		bool ppg = false;

		/** Adds the entropy controller, which tags every row with its arena. */
		bool entropyControl = false;

		/** Turns on reachability and gates the velocity reward with it, so rollouts carry reach goals. */
		bool reachGate = false;

		/** Puts HL-Gauss live from the first update, so the rollout's values come from the histogram. */
		bool hlGaussLive = false;

		bool fisher = false;

		/** Trains toward the starting policy of a learner built with the same options. */
		bool guidingPolicy = false;

		/** Above 0, trains against recent versions; addVersion fills the pool before the first iteration, saveVersions after it. */
		float recentPercent = 0;
		std::optional<int> recentCohortSize;
		bool addVersion = false;
		bool saveVersions = false;

		/** Above 0, trains against the opponents SaveStaticOpponents saves in this share of arenas. */
		float staticPercent = 0;

		/** The static opponent's native action delay, in ticks of its own 16-tick decisions. */
		int staticActionDelay = 7;

		/** How many static opponents the registry holds, each with its own weights, and how many can be drawn at a time. */
		int staticOpponents = 1;
		std::optional<int> staticCohortSize;

		/** Learner timesteps between swaps of one static opponent for another. */
		std::optional<uint64_t> staticRotationTimesteps;

		/** False collects without CUDA graphs, so every step infers eagerly in lockstep. */
		bool rolloutGraphs = true;

		/** Re-runs the policy over each consumed rollout's rows, to compare with the entropies and log probs collection recorded. */
		bool rerunPolicy = false;

		// The bot's own add-ons of the PPO stage.
		std::vector<TrainingAddOnConfig> addOns;

		// Called with the built learner before its first iteration.
		std::function<void(Learner&)> onBuilt;

		std::function<void(Learner&)> onStep;
	};

	struct ConsumedRollout {
		RolloutTrajectory steps;
		torch::Tensor values, bootstraps, advantages, targets, goalValues, goalBootstraps, goalTargets;

		/** The training rows' entropies collection recorded, and the same rows' entropies from re-running the policy. */
		torch::Tensor entropies, rerunEntropies;

		/** The log probabilities of the same rows' chosen actions, recorded and re-run. */
		torch::Tensor logProbs, rerunLogProbs;

		int64_t goalTruncValues = 0;
		bool goalTargetsFinite = false;

		// What the stage's add-ons returned for the rollout's rows and bootstraps, and the columns they set.
		std::vector<torch::Tensor> addOnValues, addOnBootstraps, addOnColumns;
	};

	struct RunResult {
		/** Each iteration's rollout as collected, with every car's rows, before consumption keeps only the valid ones. */
		std::vector<RolloutTrajectory> collected;
		std::vector<double> collectedTimesteps;
		std::vector<ConsumedRollout> rollouts;
		/** Each iteration's "Gameplay/Episode Length", or nothing when the iteration reported none. */
		std::vector<std::optional<double>> episodeLengths;
		std::vector<double> stepsPerColumn;
		std::vector<double> staggeredSteps;
		std::vector<double> recentRowRatios;
		std::vector<double> staticInferenceCalls, staticRuntimeRebuilds;

		/** Each iteration's "Goal Critic/Loss", for iterations that reported one. */
		std::vector<double> goalLosses, policyLosses;
	};

	/**
	 * Saves an untrained policy with the sizes RunLearner's 1v1 arenas give, for the guiding-policy loss.
	 * Its weights come from a fixed seed, so every run trains toward the same guide.
	 */
	void SaveGuidingPolicy(const RocketForge::LearnerConfig& config, const std::filesystem::path& folder) {
		RocketSim::ArenaConfig arenaConfig = {};
		arenaConfig.engine = config.engine;
		std::unique_ptr<RocketSim::Arena> arena(RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR, arenaConfig));
		arena->AddCar(Team::BLUE);
		arena->AddCar(Team::ORANGE);

		const GameState state(arena.get());
		DefaultObsPadded obs(1);
		DefaultAction actions;
		const int obsSize = (int)obs.BuildObs(state.players[0], state).size();
		std::filesystem::create_directories(folder);

		const uint64_t guideSeed = 11;
		torch::manual_seed(guideSeed);
		RocketForge::NetworkSet(config.networks, {obsSize, actions.GetActionAmount()}, torch::kCPU).Save(folder);
	}

	/**
	 * Saves count untrained static opponents with fixed weights, registered under their own agent name.
	 * They decide every second learner step and act actionDelay ticks after deciding.
	 */
	std::filesystem::path SaveStaticOpponents(const std::filesystem::path& root, int actionDelay, int count) {
		// The default delay keeps the agent name the existing recordings were made with.
		const int defaultDelay = 7;
		const std::string agentName =
			"fixed-step-static-opponent" + (actionDelay == defaultDelay ? std::string{} : "-delay-" + std::to_string(actionDelay));
		const auto make = [agentName, actionDelay] {
			auto agent = std::make_unique<Agent>();
			agent->agentName = agentName;
			agent->tickSkip = 16;
			agent->actionDelay = actionDelay;
			agent->maxTeamSize = 1;
			agent->sharedHead.layerSizes = {8};
			agent->policy.layerSizes = {8};

			// The activation the static-opponent recordings were made with.
			agent->modelActivationType = RocketForge::ModelActivationType::SWIGLU;
			return agent;
		};
		AgentRegistry::RegisterOrReplace(agentName, make);

		const std::unique_ptr<Agent> agent = make();
		const std::unique_ptr<ActionParser> parser(agent->MakeActionParser());
		nlohmann::json entries = nlohmann::json::array();

		for (int index = 0; index < count; ++index) {
			const std::string name = "static" + (index ? std::to_string(index) : std::string{});
			const auto folder = root / name;
			std::filesystem::create_directories(folder);
			const uint64_t weightSeed = 11 + index;
			torch::manual_seed(weightSeed);
			agent->MakeInferenceNetworks(agent->GetObsSize(), parser->GetActionAmount(), torch::kCPU)->Save(folder);

			entries.push_back({
				{"source_agent", agentName},
				{"source_stage", "test"},
				{"source_version_id", name},
				{"display_name", name},
				{"checkpoint_path", folder.string()},
				{"agent_setup", AgentSetupSnapshotToJson(CaptureAgentSetupSnapshot(*agent))},
			});
		}

		const nlohmann::json registry = {{"schema_version", 2}, {"static_opponents", entries}};
		const auto path = root / "static_opponents.json";
		std::ofstream(path) << registry.dump(2);
		return path;
	}

	/** Trains a small seeded learner on arenas of 1v1 and keeps every consumed rollout and its iteration's metrics. */
	RunResult RunLearner(const RunOptions& options) {
		const auto root = RocketForgeTests::TestTempDir("fixed-step-collection");
		const int stepLimit = options.stepLimit;
		const bool reachGate = options.reachGate;
		const int focusArena = options.focusArena;
		auto create = [stepLimit, reachGate, focusArena](int arenaIndex, const EnvCreateConfig& createConfig) {
			RocketSim::ArenaConfig arenaConfig = {};
			arenaConfig.engine = createConfig.engine;

			EnvCreateResult env{};
			env.arena = RocketSim::Arena::Create(createConfig.mode, arenaConfig);
			env.arena->AddCar(Team::BLUE);
			env.arena->AddCar(Team::ORANGE);
			const int firstStepReset = 1;
			env.stateSetter = new SeededKickoff(arenaIndex, arenaIndex == focusArena ? firstStepReset : NO_FOCUS_RESET);
			env.obsBuilder = new DefaultObsPadded(1);
			env.actionParser = new DefaultAction;
			if (stepLimit > 0)
				env.terminalConditions = { new StepLimit(stepLimit) };
			env.rewards = {{new VelocityPlayerToBallReward, 1}, {new GoalReward, 1}};
			env.rewards[0].reachGated = reachGate;
			return env;
		};

		RocketForge::LearnerConfig config;
		config.numGames = options.arenas;
		config.randomSeed = 7;
		config.engine = RocketSim::EngineId::V2;
		config.sendMetrics = false;
		config.compute.deviceType = options.cuda ? RocketForge::LearnerDeviceType::GPU_CUDA : RocketForge::LearnerDeviceType::CPU;
		config.networks.inference.deterministic = options.deterministic;
		if (options.actionDelay)
			config.actionDelay = *options.actionDelay;
		config.skillTracker.enabled = false;

		if (options.ppg) {
			RocketForge::PPGConfig& ppg = config.UsePPG();
			ppg.policyEpochs = 1;
			ppg.criticEpochs = 1;
			ppg.auxiliary.phaseInterval = 1;
			ppg.auxiliary.epochs = 1;
			ppg.auxiliary.batchSize = 4;
		} else {
			config.PPO().useEntropyController.reset();

			if (options.entropyControl) {
				auto& controller = config.PPO().useEntropyController.emplace();
				controller.mode = RocketForge::EntropyControlMode::Adaptive;
				controller.arenaGroups = RocketForge::EntropyControllerConfig::MIN_ARENA_GROUPS;
			}

			config.PPO().useReachability.emplace().gateEnabled = options.reachGate;

			if (options.selfImitation) {
				auto& imitation = config.PPO().useSelfImitation.emplace();
				imitation.returnWarmupUpdates = 0;
				imitation.scoringWarmupUpdates = 0;
			} else {
				config.PPO().useSelfImitation.reset();
			}

			if (!options.goalCritic)
				config.PPO().useGoalCritic.reset();

			config.PPO().shareCriticTrunk = options.criticTrunk;
			config.PPO().addOns = options.addOns;
			config.PPO().epochs = 1;
		}

		config.critic.decomposed.enabled = options.decomposed;
		config.policyUpdate.normalizeAdvantages = options.decomposed;
		config.critic.networkCount = options.noCritic ? 0 : options.twinCritic ? 2 : 1;
		config.policyUpdate.useFisherPenalty.reset();
		config.obsStandardization.enabled = options.standardizeObs;

		if (options.fisher) {
			RocketForge::FisherPenaltyConfig& fisher = config.policyUpdate.useFisherPenalty.emplace();
			fisher.rowsPerBatch = 24;
			fisher.rowsPerChunk = 16;
		}

		// The scalar PPO reference rollouts were recorded with a histogram head, including its warm-up phase.
		if (!options.histogram || options.noCritic)
			config.critic.useHlGauss.reset();
		else if (!options.ppg && !options.decomposed) {
			auto& histogram = config.critic.useHlGauss.emplace();
			if (options.hlGaussLive)
				histogram.warmPasses = 0;
		}

		config.opponents.trainAgainstRecentVersions = options.recentPercent > 0;
		config.opponents.trainAgainstRecentPercent = options.recentPercent;

		if (options.recentCohortSize) {
			config.opponents.recentOpponentCohortSize = *options.recentCohortSize;
			config.maxRecentVersions = *options.recentCohortSize + 1;
		}
		config.savePolicyVersions = options.saveVersions;

		if (options.staticPercent > 0) {
			config.opponents.trainAgainstStaticOpponents = true;
			config.opponents.trainAgainstStaticPercent = options.staticPercent;
			config.runtime.staticOpponentsRegistryPath = SaveStaticOpponents(root, options.staticActionDelay, options.staticOpponents);
			if (options.staticCohortSize)
				config.opponents.staticOpponentCohortSize = *options.staticCohortSize;
			if (options.staticRotationTimesteps)
				config.opponents.staticOpponentRotationTimesteps = *options.staticRotationTimesteps;
			config.runtime.staticOpponentAgentFactory = [](const std::string& name) { return AgentRegistry::Create(name); };
		}

		if (options.holdNetworks) {
			constexpr float NEGLIGIBLE_RATE = 1e-12f;
			config.training.policy.learningRate = NEGLIGIBLE_RATE;
			config.training.critic.learningRate = NEGLIGIBLE_RATE;
		}

		config.runtime.checkpointFolder.clear();
		config.runtime.recentPolicyVersionsFolder = root / "versions";
		config.runtime.stopAfterIterations = options.iterations;

		config.rollout.timestepsPerIteration = config.rollout.batchSize = options.timesteps;
		config.rollout.microBatchSize = options.microBatchSize ? options.microBatchSize : options.timesteps;
		config.rollout.useCudaGraphs = options.rolloutGraphs;
		config.networks.policy.layerSizes = config.networks.critic.layerSizes = { 8 };

		if (!options.ppg) {
			config.networks.sharedHead.layerSizes = {8};
			config.networks.sharedHead.addOutputLayer = false;
		}

		if (options.guidingPolicy) {
			const auto guideFolder = root / "guide";
			SaveGuidingPolicy(config, guideFolder);

			RocketForge::GuidingPolicyConfig& guiding = config.policyUpdate.guidingPolicy.emplace();
			guiding.path = guideFolder;
			guiding.strength = 0.5f;
		}

		RunResult result;
		Learner* running = nullptr;
		config.runtime.onRolloutConsumed = [&](const RolloutConsumption& consumption) {
			EXPECT_EQ(consumption.tensors.states.size(0), consumption.tensors.length);
			EXPECT_FALSE(consumption.tensors.validMask.defined());
			EXPECT_FALSE(consumption.tensors.validIndices.defined());
			EXPECT_FALSE(consumption.tensors.trainingIndices.defined());

			ConsumedRollout rollout;
			rollout.steps = consumption.steps;
			rollout.values = consumption.values.values.clone();
			rollout.bootstraps = consumption.values.truncValues;
			rollout.advantages = consumption.advantages.advantages.clone();
			rollout.targets = consumption.targets.targets.clone();

			if (consumption.values.goalValues.defined()) {
				rollout.goalValues = consumption.values.goalValues.clone();
				rollout.goalBootstraps = consumption.values.goalTruncValues;
				rollout.goalTargets = consumption.advantages.goalTargets.clone();
			}
			if (consumption.values.goalTruncValues.defined())
				rollout.goalTruncValues = consumption.values.goalTruncValues.numel();
			if (consumption.advantages.goalTargets.defined())
				rollout.goalTargetsFinite = torch::isfinite(consumption.advantages.goalTargets).all().item<bool>();

			rollout.addOnValues = consumption.values.addOnValues;
			rollout.addOnBootstraps = consumption.values.addOnTruncValues;
			rollout.addOnColumns = consumption.advantages.addOnColumns;

			// The update hasn't run yet, so the policy still has the weights that chose these actions.
			if (options.rerunPolicy) {
				torch::NoGradGuard noGrad;
				const RolloutTensors& rows = consumption.tensors;
				const NetworkInferenceSettings& inference = running->Config().networks.inference;
				const torch::Device device = running->TrainingAlgorithm().device;
				const torch::Tensor probs = ModelManager::InferPolicyProbsFromModels(
					running->TrainingAlgorithm().Networks(),
					rows.states.to(device),
					rows.actionMasks.to(device),
					inference.temperature,
					inference.minActionProbability
				);
				rollout.entropies = rows.entropies;
				rollout.rerunEntropies = PolicyEntropy(probs).cpu();

				const int64_t actionDimension = 1;
				const torch::Tensor actions = rows.actions.to(device).to(torch::kInt64).unsqueeze(actionDimension);
				rollout.logProbs = rows.logProbs.cpu();
				rollout.rerunLogProbs = probs.gather(actionDimension, actions).squeeze(actionDimension).log().cpu();
			}

			result.rollouts.push_back(std::move(rollout));
		};
		config.runtime.onRolloutCollected = [&](const RolloutTrajectory& steps) { result.collected.push_back(steps); };
		config.runtime.onIterationReport = [&](const Report& report) {
			result.collectedTimesteps.push_back(report["Progress/Collected Timesteps"]);
			if (report.Has("Goal Critic/Loss"))
				result.goalLosses.push_back(report["Goal Critic/Loss"]);
			if (report.Has("Policy/Loss"))
				result.policyLosses.push_back(report["Policy/Loss"]);
			result.episodeLengths.push_back(
				report.Has("Gameplay/Episode Length") ? std::optional<double>(report["Gameplay/Episode Length"]) : std::nullopt
			);
			result.stepsPerColumn.push_back(report["Debug/Rollout Steps Per Column"]);
			result.staggeredSteps.push_back(
				report.Has("Debug/Policy Inference Staggered Steps") ? report["Debug/Policy Inference Staggered Steps"] : 0
			);
			if (report.Has("Debug/Static Opponents Inference Calls"))
				result.staticInferenceCalls.push_back(report["Debug/Static Opponents Inference Calls"]);
			if (report.Has("Debug/Static Opponents Runtime Rebuilds"))
				result.staticRuntimeRebuilds.push_back(report["Debug/Static Opponents Runtime Rebuilds"]);
			if (report.Has("Debug/Recent Opponents Ensemble Evaluated Rows Per Actual Row"))
				result.recentRowRatios.push_back(report["Debug/Recent Opponents Ensemble Evaluated Rows Per Actual Row"]);
		};

		StepCallbackFn stepCallback = nullptr;
		if (options.onStep)
			stepCallback = [&](Learner* learner, const std::vector<GameState>&, Report&) { options.onStep(*learner); };

		Learner learner(create, config, stepCallback);
		running = &learner;
		if (options.onBuilt)
			options.onBuilt(learner);

		if (options.addVersion)
			learner.Versions()->AddVersion(learner.TrainingAlgorithm().ClonePolicy(), 0).sourceVersionId = "v1";
		learner.Start();
		return result;
	}

	/** Each player's rows, in row order. */
	std::map<int, std::vector<size_t>> RowsByPlayer(const RolloutTrajectory& steps) {
		std::map<int, std::vector<size_t>> rows;
		for (size_t row = 0; row < steps.Length(); row++)
			rows[steps.rowPlayers[row]].push_back(row);
		return rows;
	}

	size_t CountTerminals(const RolloutTrajectory& steps, int8_t terminal) {
		return (size_t)std::count(steps.terminals.begin(), steps.terminals.end(), terminal);
	}

	/** Six arenas of 1v1, some against a recent version, with the add-ons that a plain PPO stage starts with. */
	RunOptions MixedOwnershipOptions(bool cuda, bool decomposed) {
		RunOptions options;
		options.cuda = cuda;
		options.iterations = 2;
		options.arenas = 6;

		options.recentPercent = 0.3f;
		options.addVersion = true;
		options.twinCritic = true;
		options.decomposed = decomposed;
		options.goalCritic = !decomposed;

		options.standardizeObs = true;
		options.selfImitation = true;
		return options;
	}

	using TensorMap = std::map<std::string, torch::Tensor>;

	template <typename T>
	torch::Tensor ListTensor(const std::vector<T>& values) {
		return torch::tensor(values);
	}

	/**
	 * Everything the parity checks compare, per iteration: the rollout as collected, the rows consumption kept, and its values and targets.
	 * Undefined tensors are left out.
	 */
	TensorMap ParityTensors(const RunResult& run) {
		TensorMap tensors = {
			{"collected_timesteps", torch::tensor(run.collectedTimesteps, torch::kFloat64)},
			{"steps_per_column", torch::tensor(run.stepsPerColumn, torch::kFloat64)},
		};

		for (size_t iteration = 0; iteration < run.rollouts.size(); ++iteration) {
			const std::string prefix = std::to_string(iteration) + "/";
			const RolloutTrajectory& all = run.collected[iteration];
			const ConsumedRollout& consumed = run.rollouts[iteration];
			const RolloutTrajectory& kept = consumed.steps;

			const TensorMap fields = {
				{"collected/valid", ListTensor(all.valid)},
				{"collected/states", ListTensor(all.states)},
				{"collected/action_masks", ListTensor(all.actionMasks)},
				{"collected/actions", ListTensor(all.actions)},
				{"collected/log_probs", ListTensor(all.logProbs)},
				{"collected/row_steps", ListTensor(all.rowSteps)},
				{"collected/terminals", ListTensor(all.terminals)},
				{"collected/cuts", ListTensor(all.cuts)},
				{"kept/next_states", ListTensor(kept.nextStates)},
				{"kept/row_players", ListTensor(kept.rowPlayers)},
				{"kept/arena_indices", ListTensor(kept.arenaIndices)},
				{"kept/reach_goals", ListTensor(kept.reachGoals)},
				{"kept/reach_moved", ListTensor(kept.reachMoved)},
				{"kept/positive_marked", ListTensor(kept.positiveMarked)},
				{"kept/head_rewards", ListTensor(kept.headRewards)},
				{"values", consumed.values},
				{"bootstraps", consumed.bootstraps},
				{"advantages", consumed.advantages},
				{"targets", consumed.targets},
				{"goal_values", consumed.goalValues},
				{"goal_bootstraps", consumed.goalBootstraps},
				{"goal_targets", consumed.goalTargets},
			};

			for (const auto& [name, tensor] : fields) {
				if (tensor.defined())
					tensors[prefix + name] = tensor.cpu();
			}
		}

		return tensors;
	}

	void ExpectSameTensors(const TensorMap& expected, const TensorMap& actual) {
		for (const auto& [name, tensor] : expected) {
			const auto found = actual.find(name);
			if (found == actual.end()) {
				ADD_FAILURE() << name << " is missing";
				continue;
			}

			EXPECT_TRUE(torch::equal(tensor, found->second)) << name << " differs";
		}

		for (const auto& [name, tensor] : actual)
			EXPECT_TRUE(expected.contains(name)) << name << " is new";
	}

	void SaveTensors(const TensorMap& tensors, const std::filesystem::path& path) {
		torch::serialize::OutputArchive archive;
		for (const auto& [name, tensor] : tensors)
			archive.write(name, tensor);
		archive.save_to(path.string());
	}

	/**
	 * The grid parity recordings are local files in FORGE_GRID_PARITY_DIR, one per test.
	 * Each was recorded from a grid run that matched the vector collector's run exactly, before the vector collector was removed.
	 * FORGE_GRID_PARITY_RECORD=1 writes them instead of checking them.
	 */
	std::optional<std::filesystem::path> ParityRecordingPath(std::string_view name) {
		const char* root = std::getenv("FORGE_GRID_PARITY_DIR");
		if (!root)
			return std::nullopt;

		const auto* test = ::testing::UnitTest::GetInstance()->current_test_info();
		return std::filesystem::path(root) / (std::string(name.empty() ? test->name() : name) + ".pt");
	}

	bool RecordsParity() {
		const char* record = std::getenv("FORGE_GRID_PARITY_RECORD");
		return record && std::string(record) == "1";
	}

	TensorMap LoadTensors(const std::filesystem::path& path) {
		torch::serialize::InputArchive archive;
		archive.load_from(path.string(), torch::kCPU);

		TensorMap tensors;
		for (const std::string& key : archive.keys())
			archive.read(key, tensors[key]);
		return tensors;
	}

	/**
	 * Compares run with this test's recording, or writes it when recording; skips the test without the recordings folder.
	 * A test named otherTest checks against that test's recording and never writes it.
	 */
	void ExpectMatchesRecording(const RunResult& run, std::string_view otherTest = {}) {
		const std::optional<std::filesystem::path> recording = ParityRecordingPath(otherTest);
		if (!recording)
			GTEST_SKIP() << "FORGE_GRID_PARITY_DIR is not set";

		if (RecordsParity() && !otherTest.empty())
			GTEST_SKIP() << "checks the recording of " << otherTest;

		if (RecordsParity()) {
			std::filesystem::create_directories(recording->parent_path());
			SaveTensors(ParityTensors(run), *recording);
			return;
		}

		ASSERT_TRUE(std::filesystem::exists(*recording)) << *recording << " is missing";
		ExpectSameTensors(LoadTensors(*recording), ParityTensors(run));
	}

	/** Checks what every run of these options must hold: one rollout per iteration, dropped opponent rows, and the critic outputs it trains. */
	void ExpectRunShape(const RunOptions& options, const RunResult& run) {
		EXPECT_EQ(run.rollouts.size(), options.iterations);
		EXPECT_EQ(run.collected.size(), options.iterations);
		const bool mixedOwnership = options.recentPercent > 0 && options.addVersion;

		for (size_t iteration = 0; iteration < run.rollouts.size(); ++iteration) {
			SCOPED_TRACE(iteration);
			const auto& result = run.rollouts[iteration];
			if (mixedOwnership)
				EXPECT_LT(result.steps.Length(), run.collected[iteration].Length());

			if (options.decomposed) {
				EXPECT_EQ(result.values.dim(), 2);
				EXPECT_GT(result.values.size(-1), 1);
				EXPECT_FALSE(result.goalTargets.defined());
			} else if (options.goalCritic) {
				EXPECT_TRUE(result.goalTargets.defined());
				EXPECT_TRUE(result.goalTargetsFinite);
			}
		}
	}

	/** Runs the seeded learner and checks its rollouts, values and targets against the test's recording. */
	void CheckGridAgainstRecording(const RunOptions& options) {
		const RunResult run = RunLearner(options);
		ExpectRunShape(options, run);
		ExpectMatchesRecording(run);
	}
}

TEST(FixedStepCollection, ReportsFirstInvalidObservationBeforeStandardization) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	RunOptions options;
	options.standardizeObs = true;
	options.onStep = [](Learner& learner) {
		// Row 3 is the second car in arena 1 of this 1v1 fixture.
		auto& obs = learner.Envs().state.obs;
		obs.At(3, 9) = std::numeric_limits<float>::infinity();
		obs.At(3, 10) = std::numeric_limits<float>::quiet_NaN();
	};

	try {
		RunLearner(options);
		FAIL() << "Expected the rollout to reject a nonfinite observation";
	} catch (const std::runtime_error& error) {
		EXPECT_NE(std::string(error.what()).find("arena 1, player 1, feature 9"), std::string::npos) << error.what();
	}
}

TEST(FixedStepCollection, GridMatchesMixedOwnershipReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const bool useCuda = false;
	const bool decomposed = false;
	CheckGridAgainstRecording(MixedOwnershipOptions(useCuda, decomposed));
}

TEST(FixedStepCollection, CudaGridMatchesMixedOwnershipReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	const bool useCuda = true;
	const bool decomposed = false;
	CheckGridAgainstRecording(MixedOwnershipOptions(useCuda, decomposed));
}

namespace {
	/** Episodes end every three steps, so arenas in both groups reset mid-rollout and the rollout ends mid-episode. */
	void CheckStaggeredGroups(std::optional<int> actionDelay) {
		RunOptions options;
		options.actionDelay = actionDelay;
		options.cuda = true;
		options.arenas = 6;
		options.timesteps = 96;
		options.stepLimit = 3;
		options.goalCritic = true;
		options.reachGate = true;
		options.entropyControl = true;
		int completedSteps = 0;
		options.onStep = [&](Learner& learner) {
			++completedSteps;
			const EnvSet& env = learner.Envs();

			for (size_t arena = 0; arena < env.arenas.size(); ++arena) {
				const GameState& state = env.state.gameStates[arena];
				EXPECT_EQ(state.lastTickCount, env.arenas[arena]->tickCount);
				EXPECT_EQ(env.state.terminals[arena] != TerminalType::NOT_TERMINAL, completedSteps % options.stepLimit == 0);
				ASSERT_NE(state.prev, nullptr);
				EXPECT_EQ(state.prev->lastTickCount + learner.Config().tickSkip, state.lastTickCount);
			}
		};
		CheckGridAgainstRecording(options);
		EXPECT_GT(completedSteps, options.stepLimit);
	}
}

TEST(FixedStepCollection, CudaGridMatchesStaggeredGroupsReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	CheckStaggeredGroups(std::nullopt);
}

TEST(FixedStepCollection, CudaGridMatchesStaggeredGroupsWithoutDelayReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	const int noDelay = 0;
	CheckStaggeredGroups(noDelay);
}

namespace {
	/**
	 * Half the arenas play recent versions, whose episodes end every three steps, so opponents change in both groups mid-rollout.
	 * The first iteration saves a second version, so later rollouts play two versions from separate ensemble slots.
	 * Staggered collection must match lockstep collection, which the recording comes from, exactly.
	 */
	RunOptions StaggeredRecentOpponentsOptions(std::optional<int> actionDelay) {
		RunOptions options;
		options.actionDelay = actionDelay;
		options.cuda = true;
		options.arenas = 8;
		options.timesteps = 128;
		options.iterations = 3;
		options.stepLimit = 3;
		options.goalCritic = true;
		options.reachGate = true;
		options.recentPercent = 0.5f;
		options.addVersion = true;
		options.saveVersions = true;
		return options;
	}

	void CheckStaggeredRecentOpponents(std::optional<int> actionDelay) {
		const RunOptions options = StaggeredRecentOpponentsOptions(actionDelay);
		const RunResult run = RunLearner(options);
		ExpectRunShape(options, run);
		ExpectMatchesRecording(run);

		if (RecordsParity())
			return;

		ASSERT_EQ(run.recentRowRatios.size(), options.iterations);
		for (double ratio : run.recentRowRatios)
			EXPECT_GE(ratio, 1.);

		for (size_t iteration = 0; iteration < run.staggeredSteps.size(); ++iteration)
			EXPECT_EQ(run.staggeredSteps[iteration], run.stepsPerColumn[iteration]) << "iteration " << iteration;
	}
}

TEST(FixedStepCollection, CudaGridMatchesStaggeredRecentOpponentsReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	CheckStaggeredRecentOpponents(std::nullopt);
}

TEST(FixedStepCollection, CudaGridMatchesStaggeredRecentOpponentsWithoutDelayReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	const int noDelay = 0;
	CheckStaggeredRecentOpponents(noDelay);
}

TEST(FixedStepCollection, CudaLargeRecentCohortUsesWholeBatchOpponentInference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	RunOptions options = StaggeredRecentOpponentsOptions(std::nullopt);

	// The draining version needs a thirty-third slot.
	options.recentCohortSize = 32;
	options.iterations = 1;
	const RunResult run = RunLearner(options);
	ExpectRunShape(options, run);
	ASSERT_EQ(run.staggeredSteps.size(), 1u);
	EXPECT_EQ(run.staggeredSteps.front(), 0);
	ASSERT_EQ(run.recentRowRatios.size(), 1u);
	EXPECT_GE(run.recentRowRatios.front(), 1.);
}

TEST(FixedStepCollection, CudaEagerGridMatchesStaggeredRecentOpponents) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	// Without graphs every step infers in lockstep, running each group's opponents after its learners as the step graphs do.
	RunOptions options = StaggeredRecentOpponentsOptions(std::nullopt);
	options.rolloutGraphs = false;

	const RunResult run = RunLearner(options);
	ExpectRunShape(options, run);
	ExpectMatchesRecording(run, "CudaGridMatchesStaggeredRecentOpponentsReference");

	for (double steps : run.staggeredSteps)
		EXPECT_EQ(steps, 0);
}

namespace {
	/** Expects every step of every iteration to have been collected staggered. */
	void ExpectStaggeredThroughout(const RunResult& run) {
		ASSERT_FALSE(run.staggeredSteps.empty());
		for (size_t iteration = 0; iteration < run.staggeredSteps.size(); ++iteration)
			EXPECT_EQ(run.staggeredSteps[iteration], run.stepsPerColumn[iteration]) << "iteration " << iteration;
	}

	/**
	 * Half the arenas can play a static opponent that decides every second step, and episodes end every three steps,
	 * so both groups start static episodes partway through each rollout.
	 * When the opponent's action lands after the learner's, its cars also hold their previous action until then.
	 * When it lands inside the learner's delay, those arenas' delay ticks wait for it.
	 * Staggered collection must match lockstep collection without graphs exactly.
	 */
	void CheckStaggeredStaticOpponents(std::optional<int> actionDelay, int staticActionDelay = 7) {
		RunOptions options;
		options.actionDelay = actionDelay;
		options.staticActionDelay = staticActionDelay;
		options.cuda = true;
		options.arenas = 8;
		options.timesteps = 128;
		options.iterations = 2;
		options.stepLimit = 3;
		options.goalCritic = true;
		options.staticPercent = 0.5f;

		const RunResult staggered = RunLearner(options);
		ExpectRunShape(options, staggered);
		options.rolloutGraphs = false;
		const RunResult lockstep = RunLearner(options);
		ExpectSameTensors(ParityTensors(lockstep), ParityTensors(staggered));

		ASSERT_EQ(staggered.staggeredSteps.size(), options.iterations);
		for (size_t iteration = 0; iteration < staggered.staggeredSteps.size(); ++iteration) {
			EXPECT_EQ(staggered.staggeredSteps[iteration], staggered.stepsPerColumn[iteration]) << "iteration " << iteration;
			EXPECT_EQ(lockstep.staggeredSteps[iteration], 0) << "iteration " << iteration;
		}

		ASSERT_EQ(staggered.staticInferenceCalls.size(), options.iterations);
		for (double calls : staggered.staticInferenceCalls)
			EXPECT_GT(calls, 0);
	}
}

TEST(FixedStepCollection, CudaStaggeredStaticOpponentsMatchLockstep) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	CheckStaggeredStaticOpponents(std::nullopt);
}

TEST(FixedStepCollection, CudaStaggeredLateStaticOpponentsMatchLockstep) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	const int noDelay = 0;
	CheckStaggeredStaticOpponents(noDelay);
}

TEST(FixedStepCollection, CudaStaggeredEarlyStaticOpponentsMatchLockstep) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	// The learner's default delay is 7 ticks, and the opponent acts at tick 3 of the step it decides on.
	const int earlyTick = 3;
	CheckStaggeredStaticOpponents(std::nullopt, earlyTick);
}

namespace {
	/** Static opponents in half of eight arenas, with episodes that end every three steps. */
	RunOptions ManyStaticOpponentsOptions(int staticOpponents, int cohortSize) {
		RunOptions options;
		options.arenas = 8;
		options.timesteps = 128;
		options.stepLimit = 3;
		options.staticPercent = 0.5f;
		options.staticOpponents = staticOpponents;
		options.staticCohortSize = cohortSize;
		return options;
	}
}

TEST(FixedStepCollection, EachEpisodeDrawsItsStaticOpponentAnew) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const int opponents = 2;
	const RunResult run = RunLearner(ManyStaticOpponentsOptions(opponents, opponents));
	ASSERT_EQ(run.staticRuntimeRebuilds.size(), 2u);

	// Every arena has an opponent after the first iteration, so a rebuilt runtime means that a later episode drew the other one.
	EXPECT_GT(run.staticRuntimeRebuilds.back(), 0);
}

TEST(FixedStepCollection, CudaStaticOpponentsThatLeftTheCohortStopRunning) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	const int opponents = 4, cohortSize = 1;
	RunOptions options = ManyStaticOpponentsOptions(opponents, cohortSize);
	options.cuda = true;
	options.iterations = 8;
	options.staticRotationTimesteps = 1;

	const RunResult run = RunLearner(options);
	ExpectStaggeredThroughout(run);
	ASSERT_EQ(run.staticInferenceCalls.size(), options.iterations);

	// By the last iteration the cohort has moved through several opponents, but only its current one and the one it is replacing can run.
	const int groups = 2, versionsInPlay = cohortSize + 1;
	EXPECT_LE(run.staticInferenceCalls.back(), run.stepsPerColumn.back() * groups * versionsInPlay);
	EXPECT_GT(run.staticInferenceCalls.back(), 0);
}

namespace {
	/**
	 * Checks that step hooks see which players trained in the episode the step belongs to, even when the step ended it,
	 * and that the player charts average only those players.
	 */
	void CheckHooksSeeTrainedPlayers(bool cuda) {
		RunOptions options;
		options.cuda = cuda;
		options.arenas = 6;
		options.timesteps = 96;
		options.stepLimit = 3;
		options.recentPercent = 0.5f;
		options.addVersion = true;

		const StepCallbackFn stageMetrics = TrainingStage(std::make_unique<Agent>()).MakeStepCallback();
		std::vector<uint8_t> previous, previousTerminals;
		int changes = 0, untrained = 0, chartedSteps = 0;

		options.onStep = [&](Learner& learner) {
			const EnvState& state = learner.Envs().state;
			ASSERT_EQ(state.trainedPlayers.size(), static_cast<size_t>(state.numPlayers));
			double trainedSpeed = 0;
			int trainedCount = 0;

			for (int arena = 0; arena < options.arenas; ++arena) {
				for (int i = 0; i < static_cast<int>(state.gameStates[arena].players.size()); ++i) {
					const int player = state.arenaPlayerStartIdx[arena] + i;

					if (state.IsTrained(player)) {
						trainedSpeed += state.gameStates[arena].players[i].vel.Length();
						++trainedCount;
					} else {
						++untrained;
					}

					// Opponents change only between episodes.
					if (!previous.empty() && state.trainedPlayers[player] != previous[player]) {
						++changes;
						EXPECT_NE(previousTerminals[arena], TerminalType::NOT_TERMINAL) << "arena " << arena;
					}
				}
			}

			previous = state.trainedPlayers;
			previousTerminals = state.terminals;

			Report report;
			stageMetrics(&learner, state.gameStates, report);
			report.Finish();

			if (report.Has("Player1v1/Speed")) {
				++chartedSteps;
				EXPECT_NEAR(report["Player1v1/Speed"], trainedSpeed / trainedCount, 1e-3);
			}
		};

		// The stage charts a step in four, drawn from the C library's generator.
		const unsigned chartSeed = 1;
		std::srand(chartSeed);

		// Lockstep collection resets arenas after the hooks, so only a staggered run covers an ended episode's swapped state.
		const RunResult run = RunLearner(options);
		if (cuda)
			ExpectStaggeredThroughout(run);

		EXPECT_GT(untrained, 0);
		EXPECT_GT(changes, 0);
		EXPECT_GT(chartedSteps, 0);
	}
}

TEST(FixedStepCollection, HooksSeeTheTrainedPlayers) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const bool cuda = false;
	CheckHooksSeeTrainedPlayers(cuda);
}

TEST(FixedStepCollection, CudaHooksSeeAnEndedEpisodesTrainedPlayers) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	const bool cuda = true;
	CheckHooksSeeTrainedPlayers(cuda);
}

namespace {
	/**
	 * Each group schedules its early static actions from its own inference, so both CUDA collectors share that code.
	 * On CPU, InferEarlyStaticActions infers them for the whole batch before any arena steps.
	 * With deterministic policies the draw order doesn't matter, so all three must step the arenas identically.
	 */
	void CheckEarlyStaticOpponentsMatchCpu(int staticActionDelay) {
		RunOptions options;
		options.arenas = 8;
		options.timesteps = 128;
		options.iterations = 1;
		options.stepLimit = 3;
		options.deterministic = true;
		options.staticPercent = 0.5f;
		options.staticActionDelay = staticActionDelay;
		const TensorMap cpu = ParityTensors(RunLearner(options));

		options.cuda = true;
		const RunResult staggered = RunLearner(options);
		ExpectStaggeredThroughout(staggered);
		options.rolloutGraphs = false;
		const TensorMap lockstep = ParityTensors(RunLearner(options));

		// The policies run on different devices, so only what physics and the chosen actions produce is compared.
		for (const char* field : {"0/collected/actions", "0/collected/states", "0/collected/terminals", "0/collected/valid"}) {
			EXPECT_TRUE(torch::equal(cpu.at(field), lockstep.at(field))) << field << " differs from CPU in lockstep";
			EXPECT_TRUE(torch::equal(cpu.at(field), ParityTensors(staggered).at(field))) << field << " differs from CPU staggered";
		}
	}
}

TEST(FixedStepCollection, CudaEarlyStaticOpponentsMatchCpuWholeBatch) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	// Tick 3 of the step the opponent decides on, and tick 3 of the next, both inside the learner's 7-tick delay.
	const int earlyTick = 3, nextStepEarlyTick = 11;
	for (const int staticActionDelay : {earlyTick, nextStepEarlyTick}) {
		SCOPED_TRACE(testing::Message() << "static action delay " << staticActionDelay);
		CheckEarlyStaticOpponentsMatchCpu(staticActionDelay);
	}
}

TEST(FixedStepCollection, CudaStaggeredNextStepEarlyStaticOpponentsMatchLockstep) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	// The opponent decides on one step and acts at tick 3 of the next, inside the learner's 7-tick delay.
	const int nextStepEarlyTick = 11;
	CheckStaggeredStaticOpponents(std::nullopt, nextStepEarlyTick);
}

namespace {
	/**
	 * A focus car appears at a reset partway through the first rollout, so only some of the learner's rows train from then on.
	 * Collection must keep staggering through the whole rollout and still match lockstep collection exactly.
	 */
	void CheckStaggeredFocusSwitch(int focusArena) {
		RunOptions options;
		options.cuda = true;
		options.arenas = 6;
		options.timesteps = 96;
		options.stepLimit = 3;
		options.goalCritic = true;
		options.reachGate = true;
		options.entropyControl = true;
		options.focusArena = focusArena;

		const RunResult run = RunLearner(options);
		ExpectRunShape(options, run);
		ExpectMatchesRecording(run);

		// The recording comes from lockstep collection, which doesn't stagger at all.
		if (RecordsParity())
			return;

		ExpectStaggeredThroughout(run);
	}
}

TEST(FixedStepCollection, CudaGridMatchesLeadFocusSwitchReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	// Arena 0 resets once more while the env measures its observations, so its focus car would already be there.
	const int leadArena = 1;
	CheckStaggeredFocusSwitch(leadArena);
}

TEST(FixedStepCollection, CudaGridMatchesTrailFocusSwitchReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	const int trailArena = 5;
	CheckStaggeredFocusSwitch(trailArena);
}

TEST(FixedStepCollection, CudaGridMatchesRecentOpponentsFocusSwitchReference) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	// The focus car's arena plays recent versions too, so its reset must keep every group's opponent rows and owners.
	RunOptions options;
	options.cuda = true;
	options.arenas = 6;
	options.timesteps = 96;
	options.iterations = 3;
	options.stepLimit = 3;
	options.focusArena = 1;
	options.recentPercent = 0.5f;
	options.addVersion = true;
	options.saveVersions = true;

	const RunResult run = RunLearner(options);
	ExpectRunShape(options, run);
	ExpectMatchesRecording(run);

	if (RecordsParity())
		return;

	ExpectStaggeredThroughout(run);
}

TEST(FixedStepCollection, GridMatchesMixedOwnershipDecomposedCritic) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const bool useCuda = false;
	const bool decomposed = true;
	CheckGridAgainstRecording(MixedOwnershipOptions(useCuda, decomposed));
}

TEST(FixedStepCollection, GridMatchesMixedOwnershipWithReachGateAndEntropyControl) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const bool useCuda = false;
	const bool decomposed = false;
	RunOptions options = MixedOwnershipOptions(useCuda, decomposed);
	options.reachGate = true;
	options.entropyControl = true;
	CheckGridAgainstRecording(options);
}

TEST(FixedStepCollection, GridMatchesMixedOwnershipWithPpg) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const bool useCuda = false;
	const bool decomposed = false;
	RunOptions options = MixedOwnershipOptions(useCuda, decomposed);
	options.ppg = true;
	options.twinCritic = false;
	options.goalCritic = false;
	options.selfImitation = false;
	CheckGridAgainstRecording(options);
}

TEST(FixedStepCollection, GridMatchesWithLiveHlGaussAndFisher) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const bool useCuda = false;
	const bool decomposed = false;
	RunOptions options = MixedOwnershipOptions(useCuda, decomposed);
	options.hlGaussLive = true;
	options.fisher = true;
	CheckGridAgainstRecording(options);
}

TEST(FixedStepCollection, GridMatchesWithGuidingPolicy) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const bool useCuda = false;
	const bool decomposed = false;
	RunOptions options = MixedOwnershipOptions(useCuda, decomposed);
	options.guidingPolicy = true;
	CheckGridAgainstRecording(options);
}

namespace {
	// 4 arenas of 1v1 at 24 steps: 8 self-play columns give 3 steps each;
	// once the first saved version fills the pool, 2 opponent arenas train 1 car each, so 6 columns give 4.
	RunOptions RisingStepCountOptions() {
		RunOptions options;
		options.arenas = 4;
		options.timesteps = 24;
		options.iterations = 3;
		options.stepLimit = 3;
		options.recentPercent = 0.3f;
		options.saveVersions = true;
		return options;
	}
}

TEST(FixedStepCollection, GridMatchesWhenTheStepCountRises) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	CheckGridAgainstRecording(RisingStepCountOptions());
}

TEST(FixedStepCollection, DeterministicCollectorsKeepChosenPolicyLogProbabilities) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RunOptions options;
	options.deterministic = true;
	options.iterations = 1;

	const RunResult grid = RunLearner(options);
	ExpectRunShape(options, grid);
	ExpectMatchesRecording(grid);
	ASSERT_EQ(grid.rollouts.size(), 1u);
	const RolloutTrajectory& actual = grid.rollouts.front().steps;
	EXPECT_TRUE(std::any_of(actual.logProbs.begin(), actual.logProbs.end(), [](float value) { return value < 0.f; }));
}

namespace {
	/** The largest difference between the rows' recorded values and re-run ones, all of which must be finite. */
	float LargestDifference(const torch::Tensor& recorded, const torch::Tensor& rerun) {
		EXPECT_EQ(recorded.sizes(), rerun.sizes());
		const torch::Tensor differences = (recorded - rerun).abs();
		EXPECT_TRUE(differences.isfinite().all().item<bool>());
		return differences.max().item<float>();
	}

	/** The largest difference between the entropies each rollout recorded and those re-running the policy gives. */
	float LargestEntropyDifference(const RunResult& run) {
		float largest = 0;

		for (const ConsumedRollout& rollout : run.rollouts) {
			EXPECT_TRUE(rollout.entropies.defined());
			if (!rollout.entropies.defined())
				continue;

			largest = std::max(largest, LargestDifference(rollout.entropies, rollout.rerunEntropies));
		}

		return largest;
	}

	/**
	 * The largest difference between the chosen actions' recorded log probabilities and those re-running the policy gives.
	 * It is large when a row holds another row's action or probability, which leaves the row's entropy right.
	 */
	float LargestLogProbDifference(const RunResult& run) {
		float largest = 0;

		for (const ConsumedRollout& rollout : run.rollouts)
			largest = std::max(largest, LargestDifference(rollout.logProbs, rollout.rerunLogProbs));

		return largest;
	}

	// Each row's entropy in nats sums about a hundred terms, so float rounding moves it by about 1e-6.
	constexpr float ENTROPY_ROUNDING = 1e-5f;

	// A log probability carries the relative rounding of one softmax output.
	constexpr float LOG_PROB_ROUNDING = 1e-4f;
}

TEST(FixedStepCollection, RecordedProbabilitiesMatchThePolicy) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	const bool useCuda = false;
	const bool decomposed = false;
	RunOptions options = MixedOwnershipOptions(useCuda, decomposed);
	options.rerunPolicy = true;

	const RunResult run = RunLearner(options);

	ASSERT_EQ(run.rollouts.size(), static_cast<size_t>(options.iterations));
	EXPECT_LT(LargestEntropyDifference(run), ENTROPY_ROUNDING);
	EXPECT_LT(LargestLogProbDifference(run), LOG_PROB_ROUNDING);
}

TEST(FixedStepCollection, CudaRecordedProbabilitiesMatchThePolicy) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	// Staggered group graphs, then the eager lockstep path, both with recent opponents' rows left out of training.
	for (const bool rolloutGraphs : {true, false}) {
		SCOPED_TRACE(rolloutGraphs ? "group step graphs" : "eager lockstep");
		RunOptions options = StaggeredRecentOpponentsOptions(std::nullopt);
		options.rolloutGraphs = rolloutGraphs;
		options.rerunPolicy = true;

		const RunResult run = RunLearner(options);

		const bool staggered = std::any_of(run.staggeredSteps.begin(), run.staggeredSteps.end(), [](double steps) { return steps > 0; });
		ASSERT_EQ(run.rollouts.size(), static_cast<size_t>(options.iterations));
		EXPECT_EQ(staggered, rolloutGraphs);
		EXPECT_LT(LargestEntropyDifference(run), ENTROPY_ROUNDING);
		EXPECT_LT(LargestLogProbDifference(run), LOG_PROB_ROUNDING);
	}
}

TEST(RolloutTrajectory, CompactsTouchLabelsAndRemapsOpponentRows) {
	RolloutTrajectory rows;
	rows.actions = {0, 1, 2, 3};
	rows.valid = {0, 1, 1, 1};
	rows.opponentRows = {1, 0, 3, 2};
	rows.touches = {{false, false, true}, {true, false, true}, {false, true, true}, {true, true, true}};
	rows.CompactToValidRows();

	EXPECT_EQ(rows.opponentRows, (std::vector<int64_t>{-1, 2, 1}));
	ASSERT_EQ(rows.touches.size(), 3u);
	EXPECT_TRUE(rows.touches[0].self);
	EXPECT_FALSE(rows.touches[0].opponent);
	EXPECT_TRUE(rows.touches[0].hasOpponent);
	EXPECT_FALSE(rows.touches[1].self);
	EXPECT_TRUE(rows.touches[1].opponent);
}

TEST(OpponentSlots, StepsPerColumnFromTrainedColumns) {
	const OpponentSides none = {}, both = { true, true };
	const std::vector<ArenaFormat> selfPlay(3, ArenaFormat{ 1, 1, false });
	EXPECT_EQ(CountTrainedColumns(selfPlay, { none, none, none }), 6);
	EXPECT_EQ(StepsForColumns(256, CountTrainedColumns(selfPlay, { none, none, none })), 43);

	// An opponent arena trains only the learner's team.
	EXPECT_EQ(CountTrainedColumns(selfPlay, { none, both, none }), 5);
	EXPECT_EQ(StepsForColumns(256, CountTrainedColumns(selfPlay, { none, both, none })), 52);

	EXPECT_EQ(CountTrainedColumns({ { 1, 2, false } }, { both }), 1.5);

	// A focus arena trains its focus car alone, whoever drives the other cars.
	EXPECT_EQ(CountTrainedColumns({ { 2, 2, true } }, { none }), 1);
	EXPECT_EQ(CountTrainedColumns({ { 2, 2, true } }, { both }), 1);

	// An arena with one team empty has no opponent to face.
	EXPECT_EQ(CountTrainedColumns({ { 2, 0, false } }, { both }), 2);

	EXPECT_EQ(StepsForColumns(4, 1000), 1);
}

TEST(OpponentSlots, StepsPerColumnRisesWhenPoolAppears) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const std::vector<double> stepsPerColumn = RunLearner(RisingStepCountOptions()).stepsPerColumn;
	ASSERT_EQ(stepsPerColumn.size(), 3u);
	EXPECT_EQ(stepsPerColumn[0], 3);
	EXPECT_EQ(stepsPerColumn[1], 4);
	EXPECT_EQ(stepsPerColumn[2], 4);
}

TEST(FixedStepCollection, CutsEveryColumnAtT) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RunOptions options;
	options.iterations = 1;
	const RunResult run = RunLearner(options);
	ASSERT_EQ(run.rollouts.size(), 1u);
	const RolloutTrajectory& steps = run.rollouts[0].steps;

	// 3 arenas of 1v1 at 48 steps: 6 columns of T = 8.
	ASSERT_EQ(steps.Length(), 48u);
	ASSERT_EQ(steps.cuts.size(), steps.Length());
	const std::map<int, std::vector<size_t>> rowsByPlayer = RowsByPlayer(steps);
	ASSERT_EQ(rowsByPlayer.size(), 6u);
	for (const auto& [player, rows] : rowsByPlayer) {
		SCOPED_TRACE(player);
		ASSERT_EQ(rows.size(), 8u);
		EXPECT_EQ(rows.back() - rows.front(), rows.size() - 1);
		for (size_t i = 0; i < rows.size(); i++) {
			EXPECT_EQ(steps.rowSteps[rows[i]], (int64_t)i);
			EXPECT_EQ(steps.cuts[rows[i]], i + 1 == rows.size());
		}
		EXPECT_EQ(steps.terminals[rows.back()], TerminalType::TRUNCATED);
	}

	const size_t obsSize = steps.states.size() / steps.Length();
	EXPECT_EQ(steps.nextStates.size(), CountTerminals(steps, TerminalType::TRUNCATED) * obsSize);
}

TEST(FixedStepCollection, NoRowsCarryOver) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const RunResult run = RunLearner(RunOptions{});
	ASSERT_EQ(run.rollouts.size(), 2u);
	const std::vector<int64_t>& first = run.rollouts[0].steps.rowSteps;
	const std::vector<int64_t>& second = run.rollouts[1].steps.rowSteps;
	EXPECT_EQ(*std::max_element(first.begin(), first.end()), 7);
	EXPECT_EQ(*std::min_element(second.begin(), second.end()), 8);
}

TEST(FixedStepCollection, NoEpisodeCapOnFixedSteps) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	// With no terminal condition, 3 iterations of T = 8 run each episode for 24 steps, and only the cuts at T truncate it.
	RunOptions options;
	options.iterations = 3;
	const RunResult run = RunLearner(options);
	ASSERT_EQ(run.rollouts.size(), 3u);
	for (const ConsumedRollout& rollout : run.rollouts) {
		for (size_t row = 0; row < rollout.steps.Length(); row++)
			EXPECT_FALSE(rollout.steps.terminals[row] == TerminalType::TRUNCATED && !rollout.steps.cuts[row]) << "row " << row;
	}
}

TEST(FixedStepCollection, EpisodeLengthAbsentWithoutEpisodeEnds) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RunOptions options;
	options.iterations = 2;
	const RunResult run = RunLearner(options);
	ASSERT_EQ(run.episodeLengths.size(), 2u);
	for (const std::optional<double>& length : run.episodeLengths)
		EXPECT_FALSE(length.has_value());
}

TEST(FixedStepCollection, DenseNetworksStandardizeTheirOwnInputs) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	// The step callback runs after the env step, so it sees each step's next obs as the env built them.
	std::vector<std::vector<float>> stepObs;
	torch::Tensor inputAffine;
	size_t statWidth = 0;

	RunOptions options;
	options.standardizeObs = true;
	options.iterations = 3;
	options.onStep = [&](Learner& learner) {
		stepObs.push_back(learner.Envs().state.obs.data);
		const RocketForge::NetworkSet& networks = learner.TrainingAlgorithm().Networks();
		const torch::Tensor& affine = (networks.SharedHead() ? *networks.SharedHead() : networks.Policy()).GetInputAffine();
		inputAffine = affine.defined() ? affine.clone() : torch::Tensor{};
		statWidth = learner.ObsStats()->GetMean().size();
	};
	const RunResult run = RunLearner(options);

	size_t checked = 0;
	for (const ConsumedRollout& rollout : run.rollouts) {
		const RolloutTrajectory& steps = rollout.steps;
		const size_t obsSize = steps.states.size() / steps.Length();
		size_t truncation = 0;
		for (size_t row = 0; row < steps.Length(); row++) {
			if (steps.terminals[row] != TerminalType::TRUNCATED)
				continue;

			// Rows keep the observations as built; the networks standardize them.
			const std::vector<float>& obs = stepObs[steps.rowSteps[row]];
			for (size_t j = 0; j < obsSize; j++)
				ASSERT_EQ(steps.nextStates[truncation * obsSize + j], obs[steps.rowPlayers[row] * obsSize + j])
					<< "row " << row << ", obs " << j;
			truncation++;
			checked++;
		}
	}

	// With no terminal condition, the truncations are the cuts: 6 columns in each of 3 iterations.
	EXPECT_EQ(checked, 18u);

	// The network reading the observations covers the whole dense row with the statistics frozen at the last iteration's start.
	ASSERT_TRUE(inputAffine.defined());
	ASSERT_EQ(inputAffine.size(1), (int64_t)statWidth);
	for (size_t j = 0; j < statWidth; j++)
		EXPECT_GT(inputAffine[1][j].item<float>(), 0) << "obs " << j;
}

TEST(FixedStepCollection, EpisodeLengthIgnoresCuts) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	// T = 6 with 4-step episodes: each column ends one episode and is cut in the next.
	RunOptions options;
	options.timesteps = 36;
	options.stepLimit = 4;
	options.iterations = 1;
	const RunResult run = RunLearner(options);
	ASSERT_EQ(run.rollouts.size(), 1u);
	const RolloutTrajectory& steps = run.rollouts[0].steps;

	size_t episodeEnds = 0, cuts = 0;
	for (size_t row = 0; row < steps.Length(); row++) {
		episodeEnds += steps.terminals[row] != 0 && !steps.cuts[row];
		cuts += steps.cuts[row];
	}

	ASSERT_GT(cuts, 0u);
	ASSERT_GT(episodeEnds, 0u);
	ASSERT_TRUE(run.episodeLengths[0].has_value());
	EXPECT_NEAR(*run.episodeLengths[0], (double)steps.Length() / episodeEnds, 1e-4);
}

TEST(FixedStepCollection, OpponentArenaColumnsHaveGaps) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	// 3 arenas at 0.2 recent: 2·0.2·3/1.2 = 1 opponent arena, so 5 columns, and T = 8 at 40 steps.
	RunOptions options;
	options.timesteps = 40;
	options.stepLimit = 3;
	options.iterations = 3;
	options.recentPercent = 0.2f;
	options.addVersion = true;
	const RunResult run = RunLearner(options);
	ASSERT_EQ(run.rollouts.size(), 3u);

	bool sawGap = false;
	for (const ConsumedRollout& rollout : run.rollouts) {
		const RolloutTrajectory& steps = rollout.steps;
		const std::map<int, std::vector<size_t>> rowsByPlayer = RowsByPlayer(steps);
		const int64_t lastStep = *std::max_element(steps.rowSteps.begin(), steps.rowSteps.end());

		// The opponent arena trains one car per step, so its two columns hold T rows between them.
		std::vector<int> opponentArenas;
		for (int arena = 0; arena < 3; arena++) {
			size_t rows = 0;
			for (int player : { arena * 2, arena * 2 + 1 })
				rows += rowsByPlayer.count(player) ? rowsByPlayer.at(player).size() : 0;
			if (rows == 8)
				opponentArenas.push_back(arena);
			else
				EXPECT_EQ(rows, 16u);
		}
		ASSERT_EQ(opponentArenas.size(), 1u);

		for (int player : { opponentArenas[0] * 2, opponentArenas[0] * 2 + 1 }) {
			if (!rowsByPlayer.count(player))
				continue;

			const std::vector<size_t>& rows = rowsByPlayer.at(player);
			for (size_t i = 1; i < rows.size(); i++) {
				EXPECT_EQ(rows[i], rows[i - 1] + 1);
				EXPECT_GT(steps.rowSteps[rows[i]], steps.rowSteps[rows[i - 1]]);
				sawGap |= steps.rowSteps[rows[i]] > steps.rowSteps[rows[i - 1]] + 1;
			}

			// A column whose last episode ended before the iteration did isn't cut.
			if (steps.rowSteps[rows.back()] < lastStep) {
				EXPECT_EQ(steps.terminals[rows.back()], TerminalType::NORMAL);
				for (size_t row : rows)
					EXPECT_EQ(steps.cuts[row], 0);
			}
		}
	}

	EXPECT_TRUE(sawGap);
}

TEST(FixedStepCollection, HeldGoalLabelsBothTeamsOnceAcrossCuts) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	// Holding the ball inside orange's goal scores on each arena's first step, which must label each player's row once.
	RunOptions options;
	options.goalCritic = true;
	options.onStep = [](Learner& learner) {
		for (auto* arena : learner.Envs().arenas) {
			RocketSim::BallState ball = {};
			ball.pos = {0.f, 5500.f, 110.f};
			arena->ball->SetState(ball);
		}
	};

	const auto run = RunLearner(options);
	int scoredRows = 0;

	for (const auto& rollout : run.rollouts) {
		const auto& steps = rollout.steps;

		for (size_t row = 0; row < steps.goalRows.size(); ++row) {
			const auto& goal = steps.goalRows[row];
			const bool scored = steps.rowSteps[row] == 1;
			EXPECT_EQ(goal.reward, scored ? (goal.orange ? -1.f : 1.f) : 0.f);
			scoredRows += goal.reward != 0.f;
		}
	}

	EXPECT_EQ(scoredRows, options.arenas * 2);
}

namespace {
	// The rows one rollout's PrepareRollout was shown.
	struct RecordedRows {
		torch::Tensor outcomes, terminals, arenaSteps, orange, values, truncValues;
		torch::Tensor rewards, obs, truncObs, actions, actionMasks, logProbs, policyProbs;
		float returnScale = 0;
	};

	std::vector<RecordedRows> g_recordedRows;

	// Declares a label that tells the scoring team from the conceding one, and records each rollout it is shown.
	class LabelRecorder : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestLabelRecorder";
		static constexpr const char* LABEL = "outcome";
		static constexpr float SCORED = 2.5f, CONCEDED = -1.5f;

		explicit LabelRecorder(const TrainingAddOnBuild& build) {
			g_recordedRows.clear();
			build.addLabel(LABEL, [](const Player& player, const GameState&, std::optional<Team> concedingTeam) {
				return concedingTeam ? (player.team == *concedingTeam ? CONCEDED : SCORED) : 0.f;
			});
		}

		torch::Tensor RolloutValues(const RolloutValueRows& rows) override { return rows.obs.sum(1); }

		void PrepareRollout(RolloutRows& rows) override {
			g_recordedRows.push_back(
				{rows.labels.at(LABEL),
				 rows.terminals.clone(),
				 rows.arenaSteps,
				 rows.orange,
				 rows.values,
				 rows.truncValues,
				 rows.rewards.clone(),
				 rows.obs().cpu().clone(),
				 rows.truncObs().defined() ? rows.truncObs().cpu().clone() : torch::Tensor(),
				 rows.actions().cpu().clone(),
				 rows.actionMasks().cpu().clone(),
				 rows.logProbs().cpu().clone(),
				 rows.policyProbs().cpu(),
				 rows.returnScale}
			);
		}

		torch::Tensor Loss(const TrainingRows&) override { return {}; }
	};

	REGISTER_TRAINING_ADDON("TestLabelRecorder", LabelRecorder)

	std::vector<std::pair<double, double>> g_trainedRows;

	// Trains on every other row of each rollout, and records how many kept and left-out rows its loss was shown.
	class EveryOtherRow : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestEveryOtherRow";
		static constexpr const char* KEPT = "kept";

		explicit EveryOtherRow(const TrainingAddOnBuild& build) :
				_kept(torch::zeros({}, torch::TensorOptions().device(build.device))),
				_leftOut(torch::zeros_like(_kept)) {
			g_trainedRows.clear();
		}

		bool SupportsCapture() const override { return true; }

		void PrepareRollout(RolloutRows& rows) override {
			rows.trains = torch::arange(rows.advantages.size(0)) % 2 == 0;
			rows.columns[KEPT] = rows.trains.to(torch::kFloat32);
		}

		torch::Tensor Loss(const TrainingRows& rows) override {
			const torch::Tensor& kept = rows.columns.at(KEPT);
			_kept.add_((kept * rows.valid).sum());
			_leftOut.add_(((1 - kept) * rows.valid).sum());

			return {};
		}

		void FinishUpdate(Report&) override {
			g_trainedRows.emplace_back(_kept.item<double>(), _leftOut.item<double>());
			_kept.zero_();
			_leftOut.zero_();
		}

	private:
		torch::Tensor _kept, _leftOut;
	};

	REGISTER_TRAINING_ADDON("TestEveryOtherRow", EveryOtherRow)

	// A head whose target changes sides every rollout, held in a tensor or, when "frozen", in a float that a graph records once.
	// It counts its loss calls in the same way, so a frozen count misses the replays.
	class RolloutScale : public TrainingAddOn {
	public:
		static constexpr const char* NAME = "TestRolloutScale";
		static constexpr const char* HEAD_NAME = "head";
		static constexpr const char* CALLS_METRIC = "Add-Ons/Loss Calls";

		explicit RolloutScale(const TrainingAddOnBuild& build) :
				_frozen(build.settings.value("frozen", false)),
				_head(build.addHead(
					HEAD_NAME,
					{.inputs = build.obsWidth, .outputs = 1, .layerSizes = {8}, .learningRate = 1e-3f, .readsObservations = true}
				)),
				_target(torch::zeros({}, torch::TensorOptions().device(build.device))),
				_calls(torch::zeros_like(_target)) {}

		bool SupportsCapture() const override { return true; }

		void PrepareRollout(RolloutRows&) override {
			const float distance = 10.f;
			_hostTarget = _hostTarget > 0 ? -distance : distance;
			_target.fill_(_hostTarget);
		}

		torch::Tensor Loss(const TrainingRows& rows) override {
			const torch::Tensor predicted = _head.Forward(rows.obs).flatten().to(torch::kFloat);
			const torch::Tensor error = _frozen ? predicted - _hostTarget : predicted - _target;
			++_hostCalls;
			_calls.add_(1);

			return (error.square() * rows.valid).sum() / rows.validCount;
		}

		void FinishUpdate(Report& report) override {
			report[CALLS_METRIC] = _frozen ? _hostCalls : _calls.item<float>();
			_hostCalls = 0;
			_calls.zero_();
		}

	private:
		bool _frozen;
		Model& _head;
		torch::Tensor _target, _calls;
		float _hostTarget = 0, _hostCalls = 0;
	};

	REGISTER_TRAINING_ADDON("TestRolloutScale", RolloutScale)

	// Holds the ball inside orange's goal, so blue scores on each arena's first step.
	void HoldBallInOrangeGoal(Learner& learner) {
		for (auto* arena : learner.Envs().arenas) {
			RocketSim::BallState ball = {};
			ball.pos = {0.f, 5500.f, 110.f};
			arena->ball->SetState(ball);
		}
	}

	// Trains RocketForge's goal critic and the goal critic add-on side by side for three iterations.
	// The add-on's head starts from the built-in head's weights and adds no advantage of its own,
	// so as long as its values, targets and loss are the built-in ones, the two heads stay equal through every update.
	// same compares a tensor of the add-on's with the built-in one's.
	void ExpectGoalAddOnFollowsBuiltIn(bool cuda, const std::function<bool(const torch::Tensor&, const torch::Tensor&)>& same) {
		RunOptions options;
		options.cuda = cuda;
		options.goalCritic = true;
		options.iterations = 3;
		options.addOns = {{ForgeTests::GoalValueCritic::NAME, {{"layers", nlohmann::json::array()}, {"beta", 0}}}};
		options.onStep = HoldBallInOrangeGoal;
		options.onBuilt = [](Learner& learner) {
			const PPOLearner& ppo = learner.TrainingAlgorithm();
			const std::string head =
				std::string("addon_") + ForgeTests::GoalValueCritic::NAME + "_" + ForgeTests::GoalValueCritic::HEAD_NAME;
			ppo.FindModel(head)->CopyWeightsFrom(*ppo.GoalHead());
		};

		const auto run = RunLearner(options);
		ASSERT_EQ(run.rollouts.size(), static_cast<size_t>(options.iterations));

		for (size_t index = 0; index < run.rollouts.size(); ++index) {
			SCOPED_TRACE("rollout " + std::to_string(index));
			const ConsumedRollout& rollout = run.rollouts[index];
			ASSERT_EQ(rollout.addOnValues.size(), 1u);
			ASSERT_EQ(rollout.addOnColumns.size(), 1u);
			EXPECT_TRUE(same(rollout.addOnValues[0], rollout.goalValues));
			EXPECT_TRUE(same(rollout.addOnColumns[0], rollout.goalTargets));

			ASSERT_EQ(rollout.addOnBootstraps.at(0).defined(), rollout.goalBootstraps.defined());
			if (rollout.goalBootstraps.defined())
				EXPECT_TRUE(same(rollout.addOnBootstraps[0], rollout.goalBootstraps));
		}

		// The values move between rollouts only if the first updates trained the head.
		EXPECT_FALSE(run.rollouts.back().goalValues.equal(run.rollouts.front().goalValues));
	}
}

TEST(FixedStepCollection, AnAddOnsLabelAndRowKeysFollowTheGoalCriticsRows) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RunOptions options;
	options.goalCritic = true;
	options.addOns = {{LabelRecorder::NAME}};
	options.onStep = HoldBallInOrangeGoal;

	const auto run = RunLearner(options);
	ASSERT_EQ(g_recordedRows.size(), run.rollouts.size());
	int scoredRows = 0;

	for (size_t index = 0; index < run.rollouts.size(); ++index) {
		SCOPED_TRACE("rollout " + std::to_string(index));
		const auto& steps = run.rollouts[index].steps;
		const RecordedRows& recorded = g_recordedRows[index];
		const int64_t rows = static_cast<int64_t>(steps.goalRows.size());
		ASSERT_EQ(recorded.outcomes.numel(), rows);
		ASSERT_EQ(recorded.arenaSteps.numel(), rows);
		ASSERT_EQ(recorded.orange.numel(), rows);
		EXPECT_EQ(recorded.values.numel(), rows);
		EXPECT_EQ(
			recorded.truncValues.defined() ? recorded.truncValues.numel() : 0,
			static_cast<int64_t>(CountTerminals(steps, TerminalType::TRUNCATED))
		);

		for (int64_t row = 0; row < rows; ++row) {
			const auto& goal = steps.goalRows[row];
			const float expected = goal.reward > 0 ? LabelRecorder::SCORED : goal.reward < 0 ? LabelRecorder::CONCEDED : 0.f;
			EXPECT_EQ(recorded.outcomes[row].item<float>(), expected);
			EXPECT_EQ(static_cast<uint64_t>(recorded.arenaSteps[row].item<int64_t>()), goal.arenaStep);
			EXPECT_EQ(recorded.orange[row].item<uint8_t>() != 0, goal.orange);
			EXPECT_EQ(recorded.terminals[row].item<int8_t>(), steps.terminals[row]);
			scoredRows += expected != 0.f;
		}
	}

	EXPECT_EQ(scoredRows, options.arenas * 2);
}

// Some cars are played by an older version, so the grid holds rows that don't train and an add-on must not see.
TEST(FixedStepCollection, AnAddOnReadsTheRolloutsOwnRowsAndOnlyThoseThatTrain) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	constexpr bool CUDA = false, DECOMPOSED = false;
	RunOptions options = MixedOwnershipOptions(CUDA, DECOMPOSED);
	options.addOns = {{LabelRecorder::NAME}};

	const auto run = RunLearner(options);
	ASSERT_EQ(g_recordedRows.size(), run.rollouts.size());
	bool sawOtherRows = false;

	for (size_t index = 0; index < run.rollouts.size(); ++index) {
		SCOPED_TRACE("rollout " + std::to_string(index));
		const RolloutTrajectory& steps = run.rollouts[index].steps;
		const RecordedRows& recorded = g_recordedRows[index];
		sawOtherRows |= run.collected[index].Length() > steps.Length();

		const auto equalsRows = [](const torch::Tensor& tensor, const auto& expected) {
			using Value = std::decay_t<decltype(expected[0])>;
			const torch::Tensor flat = tensor.contiguous().flatten();
			const Value* first = flat.data_ptr<Value>();

			return std::equal(first, first + flat.numel(), expected.begin(), expected.end());
		};
		EXPECT_TRUE(equalsRows(recorded.obs, steps.states));
		EXPECT_TRUE(equalsRows(recorded.actions, steps.actions));
		EXPECT_TRUE(equalsRows(recorded.actionMasks, steps.actionMasks));
		EXPECT_TRUE(equalsRows(recorded.logProbs, steps.logProbs));
		EXPECT_TRUE(equalsRows(recorded.rewards, steps.rewards));
		EXPECT_TRUE(recorded.values.allclose(recorded.obs.sum(1)));

		// The policy still has the weights that chose the actions.
		const torch::Tensor chosen = recorded.policyProbs.gather(1, recorded.actions.to(torch::kInt64).reshape({-1, 1})).flatten();
		constexpr double RELATIVE_TOLERANCE = 1e-3, ABSOLUTE_TOLERANCE = 1e-4;
		EXPECT_TRUE(torch::allclose(chosen.log(), recorded.logProbs.flatten(), RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE));

		ASSERT_EQ(recorded.truncObs.defined(), recorded.truncValues.defined());

		if (recorded.truncObs.defined()) {
			EXPECT_TRUE(equalsRows(recorded.truncObs, steps.nextStates));
			EXPECT_TRUE(recorded.truncValues.allclose(recorded.truncObs.sum(1)));
		}
	}

	EXPECT_TRUE(sawOtherRows);
}

// Some cars are played by an older version, so the add-on's choice has to land on the right rows of the grid.
TEST(FixedStepCollection, TheUpdateTrainsOnlyOnTheRowsAnAddOnKeeps) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	constexpr bool DECOMPOSED = false;

	for (const bool cuda : {false, true}) {
		if (cuda && !torch::cuda::is_available())
			continue;

		SCOPED_TRACE(cuda ? "CUDA" : "CPU");
		RunOptions options = MixedOwnershipOptions(cuda, DECOMPOSED);
		options.addOns = {{EveryOtherRow::NAME}};
		int epochs = 0;
		options.onBuilt = [&](Learner& learner) { epochs = learner.Config().PPO().epochs; };

		const auto run = RunLearner(options);
		ASSERT_EQ(g_trainedRows.size(), run.rollouts.size());
		ASSERT_GT(epochs, 0);
		bool sawOtherRows = false;

		for (size_t index = 0; index < run.rollouts.size(); ++index) {
			SCOPED_TRACE("rollout " + std::to_string(index));
			const auto [kept, leftOut] = g_trainedRows[index];
			const int64_t rows = static_cast<int64_t>(run.rollouts[index].steps.Length());
			sawOtherRows |= run.collected[index].Length() > run.rollouts[index].steps.Length();
			EXPECT_EQ(kept, epochs * ((rows + 1) / 2));
			EXPECT_EQ(leftOut, 0);
		}

		EXPECT_TRUE(sawOtherRows);
	}
}

TEST(FixedStepCollection, TheGraphComparisonFindsTheNetworkThatGraphsTrainDifferently) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	constexpr int ROLLOUTS = 6;

	for (const bool frozen : {false, true}) {
		SCOPED_TRACE(frozen ? "a value that graphs freeze" : "graph-safe");
		TrainingGraphComparison comparison;
		RunOptions options;
		options.cuda = true;
		options.standardizeObs = true;
		options.iterations = 1;
		options.addOns = {{RolloutScale::NAME, {{"frozen", frozen}}}};
		options.onBuilt = [&](Learner& learner) {
			comparison = learner.CompareTrainingGraphs(ROLLOUTS, RocketForgeTests::TestTempDir("graph-comparison"));

			// The add-on's head reads the observations as the learner's own networks do.
			const PPOLearner& algorithm = learner.TrainingAlgorithm();
			const Model* head = algorithm.FindModel(std::string("addon_") + RolloutScale::NAME + "_" + RolloutScale::HEAD_NAME);
			ASSERT_NE(head, nullptr);
			ASSERT_TRUE(head->GetInputAffine().defined());
			EXPECT_TRUE(head->GetInputAffine().equal(algorithm.Networks().SharedHead()->GetInputAffine()));
		};
		RunLearner(options);

		EXPECT_GT(comparison.replays, 0);
		ASSERT_FALSE(comparison.networks.empty());

		for (const TrainingGraphComparison::Difference& network : comparison.networks) {
			SCOPED_TRACE(network.name);
			const bool addOnHead = network.name.starts_with("addon_");
			EXPECT_EQ(Cli::GraphsAgree(network), !(frozen && addOnHead)) << network.graphDifference << ", " << network.repeatDifference;
		}

		const auto isCalls = [](const auto& metric) { return metric.name == RolloutScale::CALLS_METRIC; };
		const auto calls = std::find_if(comparison.metrics.begin(), comparison.metrics.end(), isCalls);
		ASSERT_NE(calls, comparison.metrics.end());
		EXPECT_EQ(Cli::GraphsAgree(*calls), !frozen);
	}
}

TEST(FixedStepCollection, TheGraphComparisonTrainsOnTheSameGatedRewardsEveryRun) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();
	constexpr int ROLLOUTS = 2;
	TrainingGraphComparison comparison;
	RunOptions options;
	options.cuda = true;
	options.decomposed = true;
	options.reachGate = true;
	options.iterations = 1;
	options.onBuilt = [&](Learner& learner) {
		comparison = learner.CompareTrainingGraphs(ROLLOUTS, RocketForgeTests::TestTempDir("graph-comparison-gated"));
	};
	RunLearner(options);
	ASSERT_FALSE(comparison.networks.empty());

	for (const TrainingGraphComparison::Difference& network : comparison.networks)
		EXPECT_TRUE(Cli::GraphsAgree(network)) << network.name << ": " << network.graphDifference << ", " << network.repeatDifference;
}

TEST(FixedStepCollection, AGoalCriticAddOnFollowsTheBuiltInGoalCriticThroughWholeIterations) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	constexpr bool CUDA = false;
	ExpectGoalAddOnFollowsBuiltIn(CUDA, [](const torch::Tensor& addOn, const torch::Tensor& builtIn) { return addOn.equal(builtIn); });
}

TEST(FixedStepCollection, AGoalCriticAddOnFollowsTheBuiltInGoalCriticOnCuda) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	constexpr bool CUDA = true;
	constexpr double RELATIVE_TOLERANCE = 1e-3, ABSOLUTE_TOLERANCE = 1e-5;
	ExpectGoalAddOnFollowsBuiltIn(CUDA, [](const torch::Tensor& addOn, const torch::Tensor& builtIn) {
		return torch::allclose(addOn, builtIn, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE);
	});
}

// One run trains with RocketForge's goal critic, the other with the add-on on a critic trunk of the stage's own.
// Both start from the same weights, so every iteration's goal values, targets and advantages must agree.
TEST(FixedStepCollection, AGoalCriticAddOnOnItsOwnCriticTrunkTrainsAsTheBuiltInGoalCriticDoes) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	constexpr double RELATIVE_TOLERANCE = 1e-4, ABSOLUTE_TOLERANCE = 1e-6;
	const std::string addOnHead = std::string("addon_") + ForgeTests::GoalValueCritic::NAME + "_" + ForgeTests::GoalValueCritic::HEAD_NAME;
	std::map<std::string, std::vector<torch::Tensor>> builtWeights;

	RunOptions builtIn;
	builtIn.goalCritic = true;
	builtIn.iterations = 3;
	builtIn.onStep = HoldBallInOrangeGoal;
	builtIn.onBuilt = [&](Learner& learner) {
		for (Model* model : learner.TrainingAlgorithm().Models()) {
			for (const torch::Tensor& parameter : model->parameters())
				builtWeights[model->modelName].push_back(parameter.detach().clone());
		}
	};

	RunOptions own = builtIn;
	own.goalCritic = false;
	own.criticTrunk = true;
	own.addOns = {{ForgeTests::GoalValueCritic::NAME, {{"layers", nlohmann::json::array()}}}};
	own.onBuilt = [&](Learner& learner) {
		torch::NoGradGuard noGrad;

		for (Model* model : learner.TrainingAlgorithm().Models()) {
			const std::string source = model->modelName == addOnHead ? RocketForge::GOAL_CRITIC_MODEL_NAME : model->modelName;
			const std::vector<torch::Tensor>& weights = builtWeights.at(source);
			const std::vector<torch::Tensor> parameters = model->parameters();
			ASSERT_EQ(parameters.size(), weights.size()) << model->modelName;

			for (size_t index = 0; index < parameters.size(); ++index)
				parameters[index].copy_(weights[index]);
		}
	};

	const auto builtInRun = RunLearner(builtIn);
	const auto ownRun = RunLearner(own);
	ASSERT_EQ(builtInRun.rollouts.size(), static_cast<size_t>(builtIn.iterations));
	ASSERT_EQ(ownRun.rollouts.size(), builtInRun.rollouts.size());
	const auto same = [&](const torch::Tensor& ours, const torch::Tensor& theirs) {
		return ours.sizes() == theirs.sizes() && torch::allclose(ours, theirs, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE);
	};

	for (size_t index = 0; index < ownRun.rollouts.size(); ++index) {
		SCOPED_TRACE("rollout " + std::to_string(index));
		const ConsumedRollout& ours = ownRun.rollouts[index];
		const ConsumedRollout& theirs = builtInRun.rollouts[index];
		ASSERT_EQ(ours.addOnValues.size(), 1u);
		ASSERT_EQ(ours.addOnColumns.size(), 1u);
		EXPECT_FALSE(ours.goalValues.defined());
		EXPECT_TRUE(same(ours.addOnValues[0], theirs.goalValues));
		EXPECT_TRUE(same(ours.addOnColumns[0], theirs.goalTargets));
		EXPECT_TRUE(same(ours.values, theirs.values));
		EXPECT_TRUE(same(ours.advantages, theirs.advantages));
	}

	// The values move between rollouts only if the updates trained the add-on's head and the trunk under it.
	EXPECT_FALSE(ownRun.rollouts.back().addOnValues[0].equal(ownRun.rollouts.front().addOnValues[0]));
}

// One run trains with RocketForge's scalar critic, the other with none and the add-on's in its place.
// Both start from the same weights, so every iteration's values, targets and advantages must agree.
TEST(FixedStepCollection, ACriticAddOnInAStageWithoutACriticTrainsAsTheBuiltInCriticDoes) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	constexpr double RELATIVE_TOLERANCE = 1e-4, ABSOLUTE_TOLERANCE = 1e-6;
	constexpr uint64_t SAMPLING_SEED = 5;
	const std::string addOnHead = std::string("addon_") + ForgeTests::OwnValueCritic::NAME + "_" + ForgeTests::OwnValueCritic::HEAD_NAME;
	std::map<std::string, std::vector<torch::Tensor>> builtWeights;
	float criticRate = 0;

	RunOptions builtIn;
	builtIn.histogram = false;
	builtIn.iterations = 3;
	builtIn.stepLimit = 5;
	builtIn.onBuilt = [&](Learner& learner) {
		criticRate = learner.TrainingAlgorithm().Training().CriticGroup().LearningRate();

		for (Model* model : learner.TrainingAlgorithm().Models()) {
			for (const torch::Tensor& parameter : model->parameters())
				builtWeights[model->modelName].push_back(parameter.detach().clone());
		}

		torch::manual_seed(SAMPLING_SEED);
	};
	const auto builtInRun = RunLearner(builtIn);

	RunOptions own = builtIn;
	own.noCritic = true;
	own.addOns = {{ForgeTests::OwnValueCritic::NAME, {{"layers", {8}}, {"learningRate", criticRate}}}};
	own.onBuilt = [&](Learner& learner) {
		torch::NoGradGuard noGrad;
		EXPECT_EQ(learner.TrainingAlgorithm().Networks().Critic(), nullptr);

		for (Model* model : learner.TrainingAlgorithm().Models()) {
			const std::string source = model->modelName == addOnHead ? "critic" : model->modelName;
			const std::vector<torch::Tensor>& weights = builtWeights.at(source);
			const std::vector<torch::Tensor> parameters = model->parameters();
			ASSERT_EQ(parameters.size(), weights.size()) << model->modelName;

			for (size_t index = 0; index < parameters.size(); ++index)
				parameters[index].copy_(weights[index]);
		}

		torch::manual_seed(SAMPLING_SEED);
	};
	const auto ownRun = RunLearner(own);

	ASSERT_EQ(ownRun.rollouts.size(), builtInRun.rollouts.size());
	const auto same = [&](const torch::Tensor& ours, const torch::Tensor& theirs) {
		return ours.sizes() == theirs.sizes() && torch::allclose(ours, theirs, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE);
	};

	for (size_t index = 0; index < ownRun.rollouts.size(); ++index) {
		SCOPED_TRACE("rollout " + std::to_string(index));
		const ConsumedRollout& ours = ownRun.rollouts[index];
		const ConsumedRollout& theirs = builtInRun.rollouts[index];
		ASSERT_EQ(ours.steps.actions, theirs.steps.actions);
		EXPECT_EQ(ours.values.count_nonzero().item<int64_t>(), 0);
		EXPECT_TRUE(same(ours.addOnValues.at(0), theirs.values));
		EXPECT_TRUE(same(ours.addOnColumns.at(0), theirs.targets));
		EXPECT_TRUE(same(ours.advantages, theirs.advantages));
	}

	// The values move between rollouts only if the updates trained the add-on's head.
	EXPECT_FALSE(ownRun.rollouts.back().addOnValues[0].equal(ownRun.rollouts.front().addOnValues[0]));
}

TEST(FixedStepCollection, TheCriticAndTheAdvantagesTrainOnTheRewardsAnAddOnAdds) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RunOptions options;
	options.histogram = false;
	options.stepLimit = 5;
	options.addOns = {{ForgeTests::CuriosityReward::NAME, {{"weight", 0.5f}}}, {LabelRecorder::NAME}};
	float gamma = 0, lambda = 0, clipRange = 0;
	options.onBuilt = [&](Learner& learner) {
		const auto& advantages = learner.Config().advantages;
		gamma = advantages.gamma;
		lambda = advantages.lambda;
		clipRange = advantages.rewardClipRange;
	};
	const auto run = RunLearner(options);
	ASSERT_EQ(g_recordedRows.size(), run.rollouts.size());

	for (size_t index = 0; index < run.rollouts.size(); ++index) {
		SCOPED_TRACE("rollout " + std::to_string(index));
		const ConsumedRollout& rollout = run.rollouts[index];
		const RecordedRows& recorded = g_recordedRows[index];
		const torch::Tensor added = recorded.rewards - torch::tensor(rollout.steps.rewards);
		EXPECT_GT(added.min().item<float>(), 0);

		torch::Tensor advantages, targets, returns;
		float clipped;
		GAE::Compute(
			recorded.rewards,
			recorded.terminals,
			rollout.values,
			rollout.bootstraps,
			advantages,
			targets,
			returns,
			clipped,
			gamma,
			lambda,
			recorded.returnScale,
			clipRange
		);
		EXPECT_TRUE(advantages.equal(rollout.advantages.flatten()));
		EXPECT_TRUE(targets.equal(rollout.targets.flatten()));
	}
}

TEST(GoalCritic, LabelsBothTeamsFromThePostStepGoal) {
	const RocketForge::RolloutLabel label = RocketForge::GoalCritic::Label();
	EXPECT_EQ(label.name, "goal");

	Player bluePlayer = {};
	bluePlayer.team = Team::BLUE;
	Player orangePlayer = {};
	orangePlayer.team = Team::ORANGE;
	const GameState state = {};

	// The conceding team's players are labelled -1 and the scoring team's +1.
	EXPECT_EQ(label.read(bluePlayer, state, Team::BLUE), -1.f);
	EXPECT_EQ(label.read(orangePlayer, state, Team::BLUE), 1.f);
	EXPECT_EQ(label.read(bluePlayer, state, Team::ORANGE), 1.f);
	EXPECT_EQ(label.read(orangePlayer, state, Team::ORANGE), -1.f);

	// A step without a goal labels everyone 0.
	EXPECT_EQ(label.read(bluePlayer, state, std::nullopt), 0.f);
	EXPECT_EQ(label.read(orangePlayer, state, std::nullopt), 0.f);
}

TEST(FixedStepCollection, GoalCriticBootstrapsAtCuts) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RunOptions options;
	options.goalCritic = true;
	options.iterations = 2;
	const RunResult run = RunLearner(options);
	ASSERT_EQ(run.rollouts.size(), 2u);

	for (const ConsumedRollout& rollout : run.rollouts) {
		const RolloutTrajectory& steps = rollout.steps;
		ASSERT_EQ(steps.goalRows.size(), steps.Length());
		for (size_t row = 0; row < steps.Length(); row++)
			EXPECT_EQ(steps.goalRows[row].arenaStep, (uint64_t)steps.rowSteps[row] * 3 + steps.rowPlayers[row] / 2);

		const size_t truncations = CountTerminals(steps, TerminalType::TRUNCATED);
		ASSERT_GT(truncations, 0u);
		EXPECT_EQ(rollout.goalTruncValues, (int64_t)truncations);
		EXPECT_TRUE(rollout.goalTargetsFinite);
	}
}

namespace {
	/** The run of OpponentArenaColumnsHaveGaps: 3 arenas of 1v1, one of them against a recent version, so 5 columns train and T = 8. */
	RunResult RunWithOneOpponentArena() {
		RunOptions options;
		options.timesteps = 40;
		options.stepLimit = 3;
		options.iterations = 3;
		options.recentPercent = 0.2f;
		options.addVersion = true;
		return RunLearner(options);
	}
}

TEST(FixedStepCollection, EveryCarHasTRowsPerIteration) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	RunOptions options;
	options.stepLimit = 5;
	const RunResult run = RunLearner(options);
	ASSERT_EQ(run.collected.size(), 2u);
	for (const RolloutTrajectory& steps : run.collected) {
		ASSERT_EQ(steps.valid.size(), steps.Length());
		EXPECT_TRUE(std::all_of(steps.valid.begin(), steps.valid.end(), [](uint8_t valid) { return valid == 1; }));

		const std::map<int, std::vector<size_t>> rowsByPlayer = RowsByPlayer(steps);
		ASSERT_EQ(rowsByPlayer.size(), 6u);
		for (const auto& [player, rows] : rowsByPlayer) {
			ASSERT_EQ(rows.size(), 8u) << "player " << player;
			for (size_t i = 1; i < rows.size(); i++)
				EXPECT_EQ(steps.rowSteps[rows[i]], steps.rowSteps[rows[i - 1]] + 1);
		}
	}
}

TEST(FixedStepCollection, OpponentColumnsAreInvalidAndHaveNoBootstraps) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const RunResult run = RunWithOneOpponentArena();
	ASSERT_EQ(run.collected.size(), 3u);
	for (const RolloutTrajectory& steps : run.collected) {
		const std::map<int, std::vector<size_t>> rowsByPlayer = RowsByPlayer(steps);
		ASSERT_EQ(rowsByPlayer.size(), 6u);

		// Each step of the opponent arena trains exactly one of its two cars; the self-play arenas train both.
		std::map<std::pair<int64_t, int>, int> validCarsByStepAndArena;
		size_t invalidRows = 0, validTruncations = 0;
		for (size_t row = 0; row < steps.Length(); row++) {
			validCarsByStepAndArena[{ steps.rowSteps[row], steps.rowPlayers[row] / 2 }] += steps.valid[row];
			if (!steps.valid[row]) {
				invalidRows++;
				EXPECT_EQ(steps.logProbs[row], 0.f) << "row " << row;
			} else {
				validTruncations += steps.terminals[row] == TerminalType::TRUNCATED;
			}
		}
		EXPECT_EQ(invalidRows, 8u);

		int opponentArenaSteps = 0;
		for (const auto& [key, validCars] : validCarsByStepAndArena) {
			EXPECT_GE(validCars, 1);
			opponentArenaSteps += validCars == 1;
		}
		EXPECT_EQ(opponentArenaSteps, 8);

		const size_t obsSize = steps.states.size() / steps.Length();
		EXPECT_EQ(steps.nextStates.size(), validTruncations * obsSize);
	}
}

TEST(FixedStepCollection, ValidityChangesOnlyAtEpisodeEnds) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const RunResult run = RunWithOneOpponentArena();
	bool sawChange = false;
	for (const RolloutTrajectory& steps : run.collected) {
		for (const auto& [player, rows] : RowsByPlayer(steps)) {
			for (size_t i = 1; i < rows.size(); i++) {
				if (steps.valid[rows[i]] == steps.valid[rows[i - 1]])
					continue;

				sawChange = true;
				EXPECT_NE(steps.terminals[rows[i - 1]], 0) << "player " << player << ", step " << steps.rowSteps[rows[i]];
			}
		}
	}
	EXPECT_TRUE(sawChange);
}

TEST(FixedStepCollection, CompactionKeepsOnlyValidRows) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();

	const RunResult run = RunWithOneOpponentArena();
	ASSERT_EQ(run.collected.size(), run.rollouts.size());
	for (size_t iteration = 0; iteration < run.collected.size(); iteration++) {
		SCOPED_TRACE(iteration);
		const RolloutTrajectory& collected = run.collected[iteration];
		const RolloutTrajectory& consumed = run.rollouts[iteration].steps;

		std::vector<int64_t> steps, actions;
		std::vector<int32_t> players;
		std::vector<int8_t> terminals;
		FList rewards, logProbs;
		for (size_t row = 0; row < collected.Length(); row++) {
			if (!collected.valid[row])
				continue;

			steps.push_back(collected.rowSteps[row]);
			players.push_back(collected.rowPlayers[row]);
			actions.push_back(collected.actions[row]);
			terminals.push_back(collected.terminals[row]);
			rewards.push_back(collected.rewards[row]);
			logProbs.push_back(collected.logProbs[row]);
		}

		EXPECT_EQ(consumed.rowSteps, steps);
		EXPECT_EQ(consumed.rowPlayers, players);
		EXPECT_EQ(consumed.actions, actions);
		EXPECT_EQ(consumed.terminals, terminals);
		EXPECT_EQ(consumed.rewards, rewards);
		EXPECT_EQ(consumed.logProbs, logProbs);
		EXPECT_EQ(consumed.nextStates, collected.nextStates);
		EXPECT_EQ(run.collectedTimesteps[iteration], (double)steps.size());
	}
}

TEST(FixedStepCollection, EndedArenasLinkPlayersToTheShownPreviousState) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	RunOptions options;
	options.cuda = true;
	options.arenas = 6;
	options.timesteps = 96;
	options.stepLimit = 3;
	options.goalCritic = options.reachGate = options.entropyControl = true;

	int endedPlayers = 0, endedMismatches = 0, livePlayers = 0, liveMismatches = 0;
	options.onStep = [&](Learner& learner) {
		const EnvSet& envs = learner.Envs();

		for (size_t arena = 0; arena < envs.arenas.size(); ++arena) {
			const GameState& state = envs.state.gameStates[arena];
			ASSERT_NE(state.prev, nullptr);
			ASSERT_EQ(state.prev->players.size(), state.players.size());

			const bool ended = envs.state.terminals[arena] != TerminalType::NOT_TERMINAL;

			for (size_t i = 0; i < state.players.size(); ++i) {
				const bool mismatch = state.players[i].prev != &state.prev->players[i];
				(ended ? endedPlayers : livePlayers)++;
				(ended ? endedMismatches : liveMismatches) += mismatch;
			}
		}
	};

	// Staggered CUDA steps show ended arenas through copies, whose links must point at the copied previous state.
	const RunResult result = RunLearner(options);
	double staggeredSteps = 0;
	for (double steps : result.staggeredSteps)
		staggeredSteps += steps;

	EXPECT_GT(staggeredSteps, 0);
	EXPECT_GT(endedPlayers, 0);
	EXPECT_EQ(endedMismatches, 0);
	EXPECT_EQ(liveMismatches, 0);
}

TEST(FixedStepCollection, LossMetricsIgnoreMicrobatchSize) {
	ROCKETFORGE_REQUIRE_ROCKETSIM();
	ROCKETFORGE_REQUIRE_CUDA();

	RunOptions options;
	options.cuda = true;
	options.goalCritic = true;
	options.stepLimit = 3;
	options.onStep = HoldBallInOrangeGoal;

	// An update turns the two runs' rounding into different networks, whose later losses differ by up to a few percent.
	options.holdNetworks = true;
	const RunResult whole = RunLearner(options);

	// 48 rows split 20, 20 and 8, so the partly filled last microbatch must count for only its rows.
	constexpr int UNEVEN_MICROBATCH = 20;
	options.microBatchSize = UNEVEN_MICROBATCH;
	const RunResult split = RunLearner(options);

	ASSERT_FALSE(whole.goalLosses.empty());
	ASSERT_EQ(whole.goalLosses.size(), split.goalLosses.size());
	for (size_t i = 0; i < whole.goalLosses.size(); ++i)
		EXPECT_NEAR(whole.goalLosses[i], split.goalLosses[i], 1e-3 * whole.goalLosses[i]) << "iteration " << i;

	ASSERT_FALSE(whole.policyLosses.empty());
	ASSERT_EQ(whole.policyLosses.size(), split.policyLosses.size());
	for (size_t i = 0; i < whole.policyLosses.size(); ++i)
		EXPECT_NEAR(whole.policyLosses[i], split.policyLosses[i], 1e-3 * std::abs(whole.policyLosses[i])) << "iteration " << i;
}
