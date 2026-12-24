#pragma once
#include <RLGymCPP/BasicTypes/Lists.h>
#include <RLGymCPP/Framework.h>
#include <RocketSim/Engine.h>
#include <RocketForgeInference/Networks/NetworkSetConfig.h>
#include <RocketForgeLearner/Training/TrainableGroup.h>
#include <RocketForgeLearner/Critic/DecomposedCriticConfig.h>
#include <RocketForgeLearner/AddOns/Fisher/FisherPenaltyConfig.h>
#include <RocketForgeLearner/GoalReplay/GoalReplayConfig.h>
#include <RocketForgeLearner/Critic/HlGauss/HlGaussConfig.h>
#include <RocketForgeLearner/Training/PolicyObjectiveConfig.h>
#include <RocketForgeLearner/Algorithms/PPO/PPOConfig.h>
#include <RocketForgeLearner/Algorithms/PPG/PPGConfig.h>
#include <RocketForgeLearner/Training/ScheduledValue.h>
#include "LearnerRuntimeConfig.h"
#include <RocketForgeLearner/Ratings/SkillTrackerConfig.h>
#include <RocketForgeLearner/Opponents/RecentOpponentSampling.h>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <RocketForgeLearner/Training/OptionalFeature.h>
#include <string>
#include <utility>
#include <variant>

namespace RocketForge {

	enum class TrainingPrecision { FP32, BF16, FP16 };

	inline const EnumNames<TrainingPrecision> TRAINING_PRECISION_NAMES = {{
		{TrainingPrecision::FP32, "FP32"},
		{TrainingPrecision::BF16, "BF16"},
		{TrainingPrecision::FP16, "FP16"},
	}};

	/**
	 * The format a learner trains in.
	 * FP16 needs CUDA autocast and PPO's loss scaling, so on the CPU or in PPG it falls back to FP32.
	 */
	inline TrainingPrecision ResolveTrainingPrecision(TrainingPrecision requested, bool cuda, bool ppo) {
		return requested == TrainingPrecision::FP16 && !(cuda && ppo) ? TrainingPrecision::FP32 : requested;
	}
}

namespace RocketForge {
	enum class LearnerDeviceType {
		AUTO,
		CPU,
		GPU_CUDA
	};

	enum class LearnerAlgorithm {
		PPO,

		/** Experimental policy and value training with an auxiliary distillation phase. */
		PPG
	};

	inline const RocketForge::EnumNames<LearnerAlgorithm> LEARNER_ALGORITHM_NAMES = {{
		{LearnerAlgorithm::PPO, "PPO"},
		{LearnerAlgorithm::PPG, "PPG"},
	}};

	/** Where training runs, and the precision trade-offs it makes there. */
	struct ComputeConfig {
		/** AUTO uses a CUDA GPU when one is available. */
		LearnerDeviceType deviceType = LearnerDeviceType::AUTO;

		/**
		 * Lets fp32 matmuls run on tensor cores with TF32 (10-bit mantissa), trading precision for speed on Ampere and newer GPUs.
		 * Process-wide: applied when a learner is constructed, and ignored on CPU.
		 */
		bool useTF32Matmul = false;

		/** Replays eligible policy updates in CUDA graphs. */
		bool useTrainingGraphs = true;

		/**
		 * On CUDA, lowers the PPO microbatch below the configured size when the first update measures that it would not fit in free memory.
		 * Splitting a batch into more microbatches accumulates the same gradient,
		 * so this changes speed and floating-point rounding, not the update itself.
		 */
		bool fitMicroBatchToMemory = true;

		/** Format for PPO training and the PPG policy phase; see RocketForge::ResolveTrainingPrecision for FP16's fallback. */
		RocketForge::TrainingPrecision trainingPrecision = RocketForge::TrainingPrecision::FP16;

		/**
		 * Waits for the GPU at the edges of each timed phase of the training step, so the "Timing/Phase " metrics show each phase's own GPU time.
		 * The waits slow training, so it is for benchmarks. Metrics only: it never changes a result.
		 */
		bool syncPhaseTimers = false;
	};

	/** How one network group trains, for a group whose learning rate comes from the others (the shared head). */
	struct GroupTrainingConfig {
		/** Max gradient norm of the group's parameters. */
		float gradClipNorm = 0.5f;

		/** Absent uses the algorithm's default for the group; see ResolveGroupOptimizer. */
		std::optional<RocketForge::ModelOptimType> optimizer;

		/**
		 * An optimizer registered with REGISTER_OPTIMIZER, which replaces the choice above and the shared optimizer settings.
		 * Every network that follows the critic's optimizer, such as the goal critic, follows this one too.
		 */
		std::optional<CustomOptimizerConfig> customOptimizer;
	};

	/** How one network group with its own learning rate trains. */
	struct TrainableGroupConfig : GroupTrainingConfig {
		/**
		 * Set from TrainingStage::learningRate.
		 * Only Learner::config carries a schedule; the running learner's copy holds the applied value as a plain number.
		 */
		RocketForge::ScheduledFloat learningRate = 3e-4f;
	};

	/**
	 * Lowers the policy's learning rate for the first iterations of a new segment that starts from a checkpoint,
	 * to avoid destabilizing updates.
	 * Resuming a segment uses it only when the policy's optimizer state couldn't be restored.
	 */
	struct WarmStartConfig {
		bool enabled = true;
		int iterations = 20;
		float policyLRMultiplier = 0.1f;
	};

	/**
	 * Settings of the networks' training groups.
	 * The shared head trains at min(policy rate, critic rate), or at the policy's without a critic.
	 */
	struct TrainableGroupConfigs {
		/** With policyUpdate.normalizeAdvantages on, a gradClipNorm of 0.5 / (pre-normalization advantage std) keeps the previous clip frequency. */
		TrainableGroupConfig policy;
		TrainableGroupConfig critic;
		GroupTrainingConfig sharedHead;

		/** Optimizer of every group that doesn't choose its own. */
		RocketForge::ModelOptimType defaultOptimizer = RocketForge::ModelOptimType::ADAM;

		/** PPO's policy trains with Wiener Adam when it chooses no optimizer and the default is plain Adam. */
		bool wienerPolicyForPPO = true;

		/** Settings for the optimizer of every group. */
		RocketForge::ModelOptimizerSettings optimizer = {};

		WarmStartConfig warmStart;
	};

	/** How much experience each iteration collects, and the batches the update splits it into. */
	struct RolloutConfig {
		/** Set from TrainingStage::timestepsPerIteration. */
		int64_t timestepsPerIteration = 50'000;

		/**
		 * Target optimizer batch size for each update, in rows that train; each epoch splits its rows evenly into the nearest whole number of batches.
		 * Set from TrainingStage::timestepsPerIteration.
		 */
		int64_t batchSize = 50'000;

		/**
		 * Most rows per microbatch on GPU and for entity-attention or HL-Gauss updates on CPU.
		 * Zero uses batchSize.
		 * Splits each batch into the fewest equal forward/backward passes of at most this many rows, to reduce peak memory usage,
		 * accumulating gradients into one optimizer step.
		 */
		int64_t microBatchSize = 0;

		/** The stage's own microBatchSize while a machine's value replaces it; unset otherwise. */
		std::optional<int64_t> stageMicroBatchSize;

		/** Rows per optimizer step for an add-on that steps once per microbatch. A machine's microBatchSize never changes it. */
		int64_t OptimizerStepRows() const {
			const int64_t rows = stageMicroBatchSize.value_or(microBatchSize);
			return rows == 0 ? batchSize : rows;
		}

		/** Uses CUDA graph replay for graph-safe GPU inference paths. */
		bool useCudaGraphs = true;

		/** Restarts some episodes from states saved shortly before goals; absent, every reset runs the stage's state setter. */
		OptionalFeature<RocketForge::GoalReplayConfig> useGoalReplay;
	};

	/** How rewards become advantages and critic targets. */
	struct AdvantageConfig {
		/**
		 * Discount factor: how far into the future rewards are credited, about 1 / (1 - gamma) actions.
		 * At 15 actions a second, 0.998 credits a goal to the plays up to ~30 seconds before it.
		 */
		float gamma = 0.998f;
		float lambda = 0.95f;

		/**
		 * Clip range for normalized rewards; 0 disables.
		 * At 20, a goal worth 150 is clipped only while the returns' standard deviation is below 7.5, early in training.
		 * Ignored with standardizeReturns off, where rewards keep their own scale.
		 * Ignored with the decomposed critic, whose per-head GAE must stay unclipped to combine linearly.
		 */
		float rewardClipRange = 20;

		/**
		 * Standardizes returns to help the critic; leave on unless you know why not.
		 * Ignored with the decomposed critic, whose PopArt stats scale each value head's targets instead.
		 */
		bool standardizeReturns = true;
		int maxReturnSamples = 150;

		/** PPO's scalar critic only: the lambda of the critic's targets, when it differs from the policy's. */
		std::optional<float> criticTargetLambda;

		/** The clip range that applies: 0, no clipping, when returns aren't standardized. */
		float ActiveRewardClipRange() const { return standardizeReturns ? rewardClipRange : 0.f; }
	};

	struct CriticConfig {
		/**
		 * Main critic networks, each fitting its own slice of every shuffled optimizer batch; their mean values the rollout.
		 * Absent trains one main critic.
		 * Zero trains a PPO stage without one, for a training add-on that supplies the advantages:
		 * every value is then zero, so the advantages it is given are the sums of each step's scaled reward and those that follow,
		 * discounted by gamma times lambda.
		 */
		std::optional<int> networkCount;

		/** Experimental; see DecomposedCriticConfig. */
		RocketForge::DecomposedCriticConfig decomposed = {};

		/** PPO's scalar critic only; absent, or a decomposed critic, trains without the histogram head. */
		OptionalFeature<RocketForge::HlGaussConfig> useHlGauss;
	};

	/** Standardizes observation values (hasn't helped much in testing). */
	struct ObsStandardizerConfig {
		bool enabled = false;
		float minStd = 1 / 10.f;
		float maxMeanRange = 3;
		int maxSamples = 100;
	};

	/** Pulls the policy towards a fixed, previously trained policy. */
	struct GuidingPolicyConfig {
		std::filesystem::path path = "guiding_policy/";
		float strength = 0.03f;
	};

	/**
	 * Settings of the policy update, kept beside the algorithm so a stage can switch algorithm without losing them.
	 * PPG uses the clipped objective and the same advantage normalization as PPO.
	 */
	struct PolicyUpdateConfig {
		float clipRange = RocketForge::DEFAULT_PPO_CLIP_RANGE;
		RocketForge::PolicyObjectiveConfig policyObjective;

		/** Scale of the normalized entropy bonus; higher keeps the policy exploring longer. */
		RocketForge::ScheduledFloat entropyScale = 0.018f;

		/**
		 * True computes entropy only over the actions available in each state.
		 * False gives unavailable actions zero entropy, which caps a state's entropy at its fraction of available actions.
		 */
		bool maskEntropy = true;

		/**
		 * Optional entropy coefficients for the rows of 1v1, 2v2 and 3v3 arenas.
		 * An uneven matchup uses its larger team's, so 1v2 uses 2v2's and 2v3 uses 3v3's.
		 * A team size without one uses entropyScale.
		 * With the entropy controller, each is only where that team size's coefficient starts.
		 * One policy trains every team size, and team modes settle at higher entropy than 1v1 under the same coefficient.
		 */
		std::optional<float> entropyScale1v1, entropyScale2v2, entropyScale3v3;

		/** Whether any team size has its own entropy coefficient. */
		bool HasTeamEntropyScales() const { return entropyScale1v1 || entropyScale2v2 || entropyScale3v3; }

		/**
		 * Normalizes policy-loss advantages to zero mean and unit std over each optimizer batch.
		 * Critic targets are unaffected.
		 * Advantages grow by 1 / (pre-normalization advantage std),
		 * so settings such as entropyScale and the guiding strength may need adjusting when switching.
		 */
		bool normalizeAdvantages = false;

		/** Added to the advantage std when normalizeAdvantages is on. */
		float advantageNormEpsilon = 1e-8f;

		/** Absent trains without a guiding policy. */
		std::optional<GuidingPolicyConfig> guidingPolicy;

		/**
		 * Regularizes sensitivity to hidden channel ablations during policy updates and student transfer.
		 * An empty setting disables it.
		 */
		OptionalFeature<RocketForge::FisherPenaltyConfig> useFisherPenalty = RocketForge::FisherPenaltyConfig{};
	};

	/** Who the learner trains against besides itself: recent versions of its policy and static opponents. */
	struct OpponentConfig {
		/** Observe records goal shares with uniform selection. Hard uses those shares when filling cohort slots. */
		RocketForge::RecentOpponentSampling recentSampling = RocketForge::RecentOpponentSampling::Uniform;

		/** Restricts PFSP evidence to kickoff-started episodes played by policies without runtime action overrides. */
		bool pfspKickoffOnly = true;

		/** Self-play against saved older versions of this policy (turns savePolicyVersions on automatically). */
		bool trainAgainstRecentVersions = false;

		/** Target fraction (0-1) of learner samples collected against recent versions. */
		float trainAgainstRecentPercent = 0.15f;

		/** Recent versions that can be chosen to train against; one more draining version may remain active. */
		int recentOpponentCohortSize = 3;

		/** Learner timesteps between random one-policy cohort rotations. */
		uint64_t recentOpponentRotationTimesteps = 10'000'000;

		/** Trains against the models in the static-opponent registry. */
		bool trainAgainstStaticOpponents = false;

		/** Target fraction (0-1) of learner samples collected against static opponents. */
		float trainAgainstStaticPercent = 0.1f;

		/** Static versions selectable at once; one more draining version may remain active. */
		int staticOpponentCohortSize = 4;

		/** Learner timesteps between random one-policy cohort rotations. */
		uint64_t staticOpponentRotationTimesteps = 10'000'000;

		/** Empty permits every model in the static-opponent registry. */
		std::string staticOpponentSelectionKey = {};

		/**
		 * Static opponents build observations with the learner's ball predictor by default, so collection steps only one predictor engine.
		 * True uses each opponent's own saved predictor: closer to what it trained on, but slower when that engine differs.
		 */
		bool staticOpponentsUseOwnBallPrediction = false;
	};

	/**
	 * Training run settings, with each component's own settings in a member named after it.
	 * The TrainingStage constructor sets its own defaults for some of these, which differ from the ones below.
	 */
	struct LearnerConfig {
		/**************** Commonly tuned ****************/

		/** Arenas simulated in parallel. Training speed is usually limited by CPU clock, so this is the main speed lever. */
		int numGames = 300;

		/** Timesteps between checkpoint saves; 0 saves every iteration. */
		int64_t tsPerSave = 1'000'000;

		/** Checkpoints kept before the oldest are deleted; any negative count (usually -1) keeps all, and a save always keeps the checkpoint it wrote. */
		int checkpointsToKeep = 8;

		/** Saves a copy of the policy every tsPerVersion timesteps, for self-play. */
		bool savePolicyVersions = false;
		int64_t tsPerVersion = 25'000'000;
		int maxRecentVersions = 32;

		OpponentConfig opponents = {};

		RocketForge::SkillTrackerConfig skillTracker = {};

		/** Sends metrics to the Python metrics receiver, which logs them to wandb. */
		bool sendMetrics = true;

		/** Also sends the "Debug/" metrics, which the console and dashboard never show either way. */
		bool sendDebugMetrics = false;

		/**************** Owners' settings ****************/

		ComputeConfig compute;
		NetworkSetConfig networks;

		/** Activation of the auxiliary networks (self-imitation, reachability) whose own config leaves it unset. Set from the Agent. */
		RocketForge::ModelActivationType auxiliaryActivation = RocketForge::ModelActivationType::SWIGLU;

		TrainableGroupConfigs training;
		RolloutConfig rollout;
		AdvantageConfig advantages;
		CriticConfig critic;
		ObsStandardizerConfig obsStandardization;
		PolicyUpdateConfig policyUpdate;

		/**************** Less commonly changed ****************/

		/** Game mode to learn; see RocketSim::GameMode. */
		uint8_t gameMode = 0;

		/** -1 seeds from the current time. A run that resumes from a checkpoint mixes the checkpoint's timesteps into it. */
		int64_t randomSeed = -1;

		/** Adds each reward to the metrics automatically. */
		bool addRewardsToMetrics = true;

		/** Maximum reward samples per step for reward metrics. */
		int maxRewardSamples = 50;

		/** Randomized interval range, in steps, between reward samples. */
		int rewardSampleRandInterval = 8;

		/**************** Set by TrainingStage ****************/

		/** Copied from the Agent in the TrainingStage constructor. */
		int tickSkip = 8;
		int actionDelay = 7;

		/** Physics engine of the training arenas. Set from Agent::trainingEngineVersion. */
		RocketSim::EngineId engine = RocketSim::EngineId::V2;

		/** Ball predictor engine of the learner's observations, which can differ from engine. Set from the Agent. */
		RocketSim::EngineId ballPredictionEngine = RocketSim::EngineId::V2;

		/** Names for the Python metrics receiver; set from the agent name, stage name and run name. */
		std::string metricsProjectName = "rocketforge";
		std::string metricsGroupName = "unnamed-runs";
		std::string metricsRunName = "rocketforge-run";

		/** Filled in by the trainer and orchestration layer; stages never set these. */
		RocketForge::LearnerRuntimeConfig runtime = {};

		/**************** Algorithm ****************/

		LearnerAlgorithm Algorithm() const;

		/** True for PPO with critic.useHlGauss set and a critic that isn't decomposed. */
		bool UsesHlGauss() const { return Algorithm() == LearnerAlgorithm::PPO && critic.useHlGauss && !critic.decomposed.enabled; }

		bool UsesReachability() const { return Algorithm() == LearnerAlgorithm::PPO && PPO().useReachability.has_value(); }

		/** Queue validation uses the configured critic layout while the learner also checks the resolved output count. */
		const char* PPOHeadValidationError(int criticOutputs = 1) const {
			if (Algorithm() != LearnerAlgorithm::PPO)
				return nullptr;
			const auto& ppo = PPO();
			if (UsesReachability() && !ppo.useReachability->IsValid())
				return "Reach LR and loss weight must be positive and the diagnostic interval must be nonnegative";
			if (UsesReachability() && ppo.useReachability->encoderCoupling &&
				(networks.policy.layerSizes.empty() || networks.critic.layerSizes.empty()))
				return "Reach encoder coupling needs a hidden layer in both the policy and the critic";
			if (ppo.useGoalCritic && !ppo.useGoalCritic->IsValid())
				return "Invalid goal critic beta, learning rate or discount";
			if (UsesHlGauss() && !critic.useHlGauss->IsValid())
				return "Invalid HL-Gauss bins, support, sigma, warm passes, tolerance, learning rate or fresh start";
			const std::optional<float>& targetLambda = advantages.criticTargetLambda;
			if (targetLambda && !(*targetLambda >= 0 && *targetLambda <= 1))
				return "Critic target lambda must be in [0, 1]";

			if ((critic.decomposed.enabled || criticOutputs != 1) && (UsesHlGauss() || targetLambda))
				return "HL-Gauss and critic target lambda require a scalar PPO critic";
			return nullptr;
		}

		/** These stop with a message naming the stage's algorithm when it isn't the one asked for. */
		PPOConfig& PPO();
		const PPOConfig& PPO() const;
		PPGConfig& PPG();
		const PPGConfig& PPG() const;

		/**
		 * Switch the algorithm, replacing its config with a default one when the algorithm changes.
		 * Nothing outside the algorithm's config changes, so these can be called before or after any other setting.
		 */
		PPOConfig& UsePPO();
		PPGConfig& UsePPG();

	private:
		friend void ApplyVersion1Defaults(LearnerConfig& config);

		/** What UsePPO switches to, which depends on the bot's behaviour version. */
		PPOConfig _ppoDefaults;

		std::variant<PPOConfig, PPGConfig> _algorithm;
	};

	/**
	 * The optimizer a group trains with: its own choice, else the stage's default,
	 * except that PPO's policy runs WienerAdam where the default is plain Adam and wienerPolicyForPPO is on.
	 * Reads only settings, never their order, so a stage can switch algorithm before or after choosing optimizers.
	 * A group with a customOptimizer trains with that one instead.
	 */
	RocketForge::ModelOptimType ResolveGroupOptimizer(const LearnerConfig& config, TrainableGroup::Kind group);

	/** The settings of the networks in a group. */
	const GroupTrainingConfig& GroupConfig(const LearnerConfig& config, TrainableGroup::Kind group);
	GroupTrainingConfig& GroupConfig(LearnerConfig& config, TrainableGroup::Kind group);

	/** Whether the group trains with WienerAdam, by its own choice or the stage's default. */
	bool UsesWienerAdam(const LearnerConfig& config, TrainableGroup::Kind group);

	/** Main critic networks a stage trains: its own choice, else one. */
	int ResolveCriticNetworkCount(const LearnerConfig& config);

	/** The goal critic's settings when a PPO stage turns it on, else null. */
	const GoalCriticConfig* FindGoalCritic(const LearnerConfig& config);

	/** Whether PPO shares an encoder or hidden layers across the critic heads. A purely linear critic has no trunk. */
	bool UsesCriticTrunk(const LearnerConfig& config);

	struct EffectiveLearningRates {
		float policy = 0.f;
		float critic = 0.f;
	};

	/** Advances both groups' rate schedules to totalTimesteps; the warm-start multiplier applies to the policy only. */
	inline EffectiveLearningRates UpdateLearningRates(TrainableGroupConfigs& training, uint64_t totalTimesteps, float policyWarmStartMultiplier) {
		EffectiveLearningRates rates = {};
		rates.policy = training.policy.learningRate.Update(totalTimesteps) * policyWarmStartMultiplier;
		rates.critic = training.critic.learningRate.Update(totalTimesteps);
		return rates;
	}
	inline LearnerAlgorithm LearnerConfig::Algorithm() const {
		return std::holds_alternative<PPOConfig>(_algorithm) ? LearnerAlgorithm::PPO : LearnerAlgorithm::PPG;
	}

	inline PPOConfig& LearnerConfig::PPO() {
		return const_cast<PPOConfig&>(std::as_const(*this).PPO());
	}

	inline const PPOConfig& LearnerConfig::PPO() const {
		if (const PPOConfig* config = std::get_if<PPOConfig>(&_algorithm))
			return *config;
		RG_ERR_CLOSE("PPO settings were asked for, but this stage trains with " << LEARNER_ALGORITHM_NAMES.NameOf(Algorithm()));
	}

	inline PPGConfig& LearnerConfig::PPG() {
		return const_cast<PPGConfig&>(std::as_const(*this).PPG());
	}

	inline const PPGConfig& LearnerConfig::PPG() const {
		if (const PPGConfig* config = std::get_if<PPGConfig>(&_algorithm))
			return *config;
		RG_ERR_CLOSE("PPG settings were asked for, but this stage trains with " << LEARNER_ALGORITHM_NAMES.NameOf(Algorithm()));
	}

	inline PPOConfig& LearnerConfig::UsePPO() {
		if (!std::holds_alternative<PPOConfig>(_algorithm))
			_algorithm = _ppoDefaults;
		return std::get<PPOConfig>(_algorithm);
	}

	inline PPGConfig& LearnerConfig::UsePPG() {
		if (!std::holds_alternative<PPGConfig>(_algorithm))
			_algorithm = PPGConfig{};
		return std::get<PPGConfig>(_algorithm);
	}

	inline const GroupTrainingConfig& GroupConfig(const LearnerConfig& config, TrainableGroup::Kind group) {
		if (group == TrainableGroup::Kind::POLICY)
			return config.training.policy;
		if (group == TrainableGroup::Kind::CRITIC)
			return config.training.critic;

		return config.training.sharedHead;
	}

	inline GroupTrainingConfig& GroupConfig(LearnerConfig& config, TrainableGroup::Kind group) {
		return const_cast<GroupTrainingConfig&>(GroupConfig(std::as_const(config), group));
	}

	inline bool UsesWienerAdam(const LearnerConfig& config, TrainableGroup::Kind group) {
		return !GroupConfig(config, group).customOptimizer &&
			ResolveGroupOptimizer(config, group) == RocketForge::ModelOptimType::WIENER_ADAM;
	}

	inline RocketForge::ModelOptimType ResolveGroupOptimizer(const LearnerConfig& config, TrainableGroup::Kind group) {
		const TrainableGroupConfigs& training = config.training;
		const GroupTrainingConfig& groupConfig = GroupConfig(config, group);
		if (groupConfig.optimizer)
			return *groupConfig.optimizer;

		if (group == TrainableGroup::Kind::POLICY && config.Algorithm() == LearnerAlgorithm::PPO && training.wienerPolicyForPPO &&
			training.defaultOptimizer == RocketForge::ModelOptimType::ADAM)
			return RocketForge::ModelOptimType::WIENER_ADAM;

		return training.defaultOptimizer;
	}

	inline int ResolveCriticNetworkCount(const LearnerConfig& config) {
		return config.critic.networkCount.value_or(1);
	}

	inline const GoalCriticConfig* FindGoalCritic(const LearnerConfig& config) {
		if (config.Algorithm() != LearnerAlgorithm::PPO || !config.PPO().useGoalCritic)
			return nullptr;
		return &*config.PPO().useGoalCritic;
	}

	inline bool UsesCriticTrunk(const LearnerConfig& config) {
		return config.Algorithm() == LearnerAlgorithm::PPO && config.networks.critic.IsValid() &&
			(config.PPO().useGoalCritic || config.PPO().shareCriticTrunk);
	}

	/** The first release's AdvantageConfig::rewardClipRange. */
	inline constexpr float VERSION_1_REWARD_CLIP_RANGE = 10;

	/**
	 * Puts back the first release's learner defaults, for a bot at behaviour version 1 (see BehaviorVersion.h).
	 * A training stage applies them before its own settings, so the stage's explicit choices still win.
	 */
	inline void ApplyVersion1Defaults(LearnerConfig& config) {
		config.compute.trainingPrecision = RocketForge::TrainingPrecision::FP32;
		config.training.wienerPolicyForPPO = false;
		config.policyUpdate.policyObjective.ppoDefault = RocketForge::PolicyObjective::ClippedPPO;
		config.policyUpdate.useFisherPenalty = false;
		config.policyUpdate.maskEntropy = false;
		config.advantages.gamma = 0.99f;
		config.advantages.rewardClipRange = VERSION_1_REWARD_CLIP_RANGE;
		config.networks.inference.minActionProbability = 0.0001f;

		const auto applyToPPO = [](PPOConfig& ppo) {
			ppo.useGoalCritic = false;
		};

		applyToPPO(config._ppoDefaults);
		if (config.Algorithm() == LearnerAlgorithm::PPO)
			applyToPPO(config.PPO());
	}
}
