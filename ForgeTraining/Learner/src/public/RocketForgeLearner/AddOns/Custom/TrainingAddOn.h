#pragma once

#include "TrainingAddOnConfig.h"
#include <RLGymCPP/Gamestates/GameState.h>
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeInference/Networks/NetworkSet.h>
#include <RocketForgeLearner/CustomParts/TunableSetting.h>
#include <RocketForgeLearner/Metrics/Report.h>
#include <RocketForgeLearner/Optimizers/CustomOptimizerConfig.h>

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace RocketForge {
	class TrainingUpdate;

	/** A network that an add-on trains beside the policy and the critic. */
	struct TrainingHeadConfig {
		int inputs = 0, outputs = 0;

		/** Hidden layer widths between the input and the output layer. */
		std::vector<int> layerSizes;

		/** Unset uses LearnerConfig::auxiliaryActivation. */
		std::optional<ModelActivationType> activation;

		/** The head's own rate, which the policy and critic schedules don't change. */
		float learningRate = 1e-4f;

		/** Max gradient norm of the head, applied before each optimizer step. */
		float gradClipNorm = 0.5f;

		/** An optimizer registered with REGISTER_OPTIMIZER. Unset trains the head with Adam. */
		std::optional<CustomOptimizerConfig> customOptimizer;

		/**
		 * True for a head that is fed observations, such as TrainingRows::obs, whose width must then be its input width.
		 * It standardizes them inside itself as the policy does.
		 */
		bool readsObservations = false;

		/** An encoder in front of the hidden layers, for a head that reads observations; set at most one of the two. */
		std::optional<Entity::EncoderPlan> encoder;
		std::optional<CustomEncoderConfig> customEncoder;
	};

	/** How an add-on's own torch module trains. */
	struct TrainingModuleConfig {
		/** The module's own rate, which the policy and critic schedules don't change. Zero keeps the module as it is built. */
		float learningRate = 1e-4f;

		/** Max gradient norm of the module, applied before each optimizer step. */
		float gradClipNorm = 0.5f;

		/** An optimizer registered with REGISTER_OPTIMIZER. Unset trains the module with Adam. */
		std::optional<CustomOptimizerConfig> customOptimizer;
	};

	/**
	 * A number read from each player on every step of collection.
	 * concedingTeam is set only on the step a goal is recorded, and names the team that conceded it.
	 * Collection threads call it for different arenas at the same time, so it changes nothing outside its own result.
	 */
	using StepLabel =
		std::function<float(const RLGC::Player& player, const RLGC::GameState& state, std::optional<RocketSim::Team> concedingTeam)>;

	/** What a registered add-on's constructor receives. The references are valid only during that call, so copy what the add-on keeps. */
	struct TrainingAddOnBuild {
		/** The add-on's own settings, as the stage set them, with the default of each setting it lists that the stage leaves out. */
		const nlohmann::json& settings;

		/** The widths of TrainingRows::obs, TrainingRows::features and TrainingRows::valueFeatures, and the number of actions. */
		int obsWidth, featureWidth, valueFeatureWidth, actions;

		/**
		 * Whether the stage's critic has a shared trunk, which makes valueFeatures the trunk's output.
		 * An add-on whose head must share the critic's trunk refuses a stage without one here.
		 */
		bool criticTrunk;

		/** Simulation ticks per decision, for an add-on that computes returns of its own. */
		int tickSkip;

		/**
		 * The stage's discount per decision and GAE lambda, and the range its scaled rewards are clipped to.
		 * A range of 0 clips nothing.
		 */
		float gaeGamma, gaeLambda, rewardClipRange;

		torch::Device device;

		/**
		 * Creates a head on the learner's device and returns it; the reference stays valid for the add-on's lifetime.
		 * The learner steps it with each update, in the training precision,
		 * and saves it with every checkpoint as the model `addon_<add-on>_<name>`, in the file `ADDON_<ADD-ON>_<NAME>.lt`.
		 * Loading a checkpoint that has no file for the head leaves the head's weights as they are.
		 * A checkpoint whose file has another layout can't be loaded, so give a head a new name when its layout changes.
		 * The add-on's name and the head's go into that file name, so both keep to letters, digits, '_' and '-'.
		 * Throws std::invalid_argument when either name can't name a file, the head's name ends in "_optim",
		 * another model's file has the same name, which is compared without regard to case,
		 * or a head that reads observations has another input width, standardizes more of them than the stage does,
		 * or has the big-pad token in a stage that standardizes.
		 */
		std::function<Model&(const std::string& name, const TrainingHeadConfig& head)> addHead;

		/**
		 * Trains a torch module of the add-on's own, for a network that addHead can't describe, and moves it to the learner's device.
		 * The add-on keeps the module and runs it itself.
		 * The learner steps and saves it as it does a head, buffers included, under the same naming rules,
		 * and throws std::invalid_argument for a name that breaks them or a module without parameters.
		 */
		std::function<void(const std::string& name, std::shared_ptr<torch::nn::Module> module, const TrainingModuleConfig& training)>
			addModule;

		/**
		 * Saves a tensor with every checkpoint, for state such as a counter or a running average.
		 * Loading a checkpoint writes the saved values into this same tensor, so change it in place and don't replace it.
		 * A checkpoint without the state leaves the tensor as it is; one that saved another shape or type can't be loaded.
		 * Throws std::invalid_argument for an empty name, one this add-on already used, or a tensor that is undefined or records gradients.
		 */
		std::function<void(const std::string& name, torch::Tensor state)> addState;

		/**
		 * Declares a number that collection reads from each player on every step.
		 * Each rollout's values of it reach PrepareRollout as RolloutRows::labels[name].
		 * Throws std::invalid_argument for an empty name, a name this add-on already declared, or an empty function.
		 */
		std::function<void(const std::string& name, StepLabel read)> addLabel;
	};

	/** The observations one RolloutValues call covers. The references are valid only during that call. */
	struct RolloutValueRows {
		/** The observations as TrainingRows::obs holds them, [rows, obsWidth]. */
		const torch::Tensor& obs;

		/** What TrainingRows::valueFeatures holds for the same observations. */
		const torch::Tensor& valueFeatures;
	};

	/**
	 * One finished rollout, as an add-on sees it before the learner computes advantages from it.
	 * There is one entry per training row, in the order the advantages are computed in:
	 * each player's steps together and in time order, so a backward scan that restarts at each terminal follows one trajectory.
	 * The tensors are on the CPU.
	 * The functions gather theirs on the learner's device when called, so an add-on that doesn't need one doesn't pay for it.
	 * The references are valid only during the call that receives them.
	 * A tensor can be the learner's own storage, which the next rollout overwrites, so clone one before changing or keeping it.
	 */
	struct RolloutRewardRows {
		/** Each label this add-on declared, as float [rows]. */
		const std::map<std::string, torch::Tensor>& labels;

		/** Each row's RLGC::TerminalType, as int8 [rows]. */
		const torch::Tensor& terminals;

		/** A number that the rows of one arena on one step share with each other and with no other row, as int64 [rows]. */
		const torch::Tensor& arenaSteps;

		/** 1 for a row of the orange team and 0 for one of the blue team, as uint8 [rows]. */
		const torch::Tensor& orange;

		/** Each row's total weighted reward, before any scaling and with what add-ons have added so far, as float [rows]. */
		const torch::Tensor& rewards;

		/** The observations, as float [rows, obsWidth]. */
		const std::function<torch::Tensor()>& obs;

		/** The observation that follows each truncated row, in row order; undefined when no row was truncated. */
		const std::function<torch::Tensor()>& truncObs;

		/** The actions taken, as int64 [rows], the actions that were available, and the policy's log probability of each taken action. */
		const std::function<torch::Tensor()>& actions;
		const std::function<torch::Tensor()>& actionMasks;
		const std::function<torch::Tensor()>& logProbs;

		/**
		 * The policy's probability of every action, as float [rows, actions], with the weights the update starts from.
		 * Each call runs the policy over the whole rollout, so keep the result instead of calling it twice.
		 */
		const std::function<torch::Tensor()>& policyProbs;

		/**
		 * What this add-on's RolloutValues returned for each row, as float,
		 * and for the observation that follows each truncated row, in row order.
		 * values is undefined when RolloutValues returned nothing; truncValues is also undefined when no row was truncated.
		 */
		const torch::Tensor& values;
		const torch::Tensor& truncValues;

		Report& report;
	};

	/** The same rollout once its advantages are known, which is the last an add-on sees of it before the update trains on it. */
	struct RolloutRows : RolloutRewardRows {
		/**
		 * What the learner divided each reward by before clipping it, which puts the critic's values and the advantages in one scale.
		 * It is 1 with a decomposed critic, and when the stage doesn't standardize returns.
		 */
		float returnScale;

		/** The policy's advantages, as float [rows]. Assigning a tensor of the same shape changes what the policy trains on. */
		torch::Tensor& advantages;

		/**
		 * Per-row tensors for this add-on's Loss, which finds the rows of each one as TrainingRows::columns[name].
		 * Each has the rows as its first dimension.
		 * Set the same names, shapes and types every rollout, since a change makes the update record its CUDA graphs again.
		 */
		std::map<std::string, torch::Tensor>& columns;

		/**
		 * Which rows the update trains on, as bool [rows]; undefined, as it starts, trains every row.
		 * A row left out trains nothing: not the policy, the entropy bonus or the critics, and it reaches no add-on's Loss.
		 * The update has that many fewer rows to go through, so it also takes less time.
		 * An add-on is given what those before it chose, and can only leave out more: a row trains when every add-on keeps it.
		 * At least one row must be left to train on.
		 */
		torch::Tensor& trains;
	};

	/**
	 * One microbatch of an update, as an add-on's loss sees it.
	 * Every tensor's first dimension is the microbatch's rows, padding rows included.
	 * The references are valid only during the call that receives them.
	 * In a batch that a custom update made itself, a tensor it left out is undefined.
	 */
	struct TrainingRows {
		/**
		 * The observations the networks are given, [rows, obsWidth].
		 * A network with an encoder standardizes its prefix inside itself,
		 * so a head that reads these directly sees that prefix unstandardized.
		 */
		const torch::Tensor& obs;

		/** The actions the rollout took, and the mask of the actions that were available. */
		const torch::Tensor& actions;
		const torch::Tensor& actionMasks;

		/** The rollout's advantages, as the policy loss reads them. */
		const torch::Tensor& advantages;

		/** The value targets, as the critic's loss reads them: one per row, or one per value head for a decomposed critic. */
		const torch::Tensor& returns;

		/** 1 for a row that trains and 0 for padding, as float [rows]. */
		const torch::Tensor& valid;

		/**
		 * The valid rows of the whole optimizer batch, as a 0-dim float.
		 * A mean loss divides its valid rows' sum by this, so the microbatches of a batch add up to the batch's mean.
		 */
		const torch::Tensor& validCount;

		/**
		 * What the policy reads: the shared head's output, or the FP32 observations when the networks have no shared head.
		 * The shared head's output is in the training precision and carries its graph,
		 * so a loss on it trains the shared head, at the shared head's own rate.
		 */
		const torch::Tensor& features;

		/**
		 * The policy's FP32 action probabilities and the log probability of each taken action.
		 * Both are undefined while the policy doesn't train, and in a custom update's step without UpdateStep::policy.
		 */
		const torch::Tensor& probs;
		const torch::Tensor& logProbs;

		/** The policy's entropy on each row, normalized to at most 1 as the entropy bonus counts it; undefined when probs is. */
		const torch::Tensor& entropies;

		/** Each row's entropy coefficient in this iteration: its team size's own, or the stage's or the entropy controller's. */
		const torch::Tensor& entropyScale;

		/** The log probability each taken action had when the rollout took it, as float [rows]. */
		const torch::Tensor& rolloutLogProbs;

		/**
		 * What the critic's value heads read: the output of the critic's shared trunk,
		 * which a stage has with PPOConfig::shareCriticTrunk or the goal critic,
		 * and otherwise what the critic itself reads, which is features.
		 * It is in the training precision and carries its graph, so a loss on it trains the trunk, at the critic's rate.
		 * Undefined unless an add-on of the stage returns true from ReadsValueFeatures, and always in PolicyLoss.
		 * In a custom update's step, UpdateStep::valueFeatures asks for it instead.
		 */
		const torch::Tensor& valueFeatures;

		/** What this add-on's PrepareRollout put in RolloutRows::columns, narrowed to these rows; empty when it set none. */
		const std::map<std::string, torch::Tensor>& columns;

		/** The networks being trained, for a loss that runs part of one itself. */
		NetworkSet& networks;
	};

	/**
	 * A bot's own addition to PPO training: a loss term with any networks it trains,
	 * and optionally labels read during collection, rewards from its networks, a say in each rollout's advantages,
	 * a policy loss in place of the stage's, and a training algorithm in place of PPO's update.
	 * A bot derives from this in its training plan and registers the class with REGISTER_TRAINING_ADDON;
	 * a stage turns it on by adding its name and settings to PPOConfig::addOns.
	 * The constructor takes a `const TrainingAddOnBuild&`.
	 * A public static `std::vector<TunableSetting> Settings()` lists the settings that stage overrides can change.
	 */
	class TrainingAddOn {
	public:
		virtual ~TrainingAddOn() = default;

		/**
		 * True lets the update keep replaying its CUDA graphs with this add-on in them.
		 * A recorded Loss or PolicyLoss runs its host code once for each recording and replays only its device work,
		 * so it may not read a tensor's values on the host, branch on them, or keep running totals in host variables.
		 * False, the default, runs every update that has this add-on without graphs, which is slower.
		 */
		virtual bool SupportsCapture() const { return false; }

		/** True makes the update compute TrainingRows::valueFeatures, for every add-on of the stage. */
		virtual bool ReadsValueFeatures() const { return false; }

		/**
		 * Returns what this add-on wants to know about each row of a finished rollout, as [rows] or [rows, k],
		 * or an undefined tensor for nothing, which is the default.
		 * Runs without gradients during the rollout's value inference, under autocast when the stage trains in FP16 or BF16:
		 * once for each chunk of the rollout's rows, then for the observations that follow truncated rows.
		 * Every call of one rollout returns a tensor, or none does.
		 */
		virtual torch::Tensor RolloutValues(const RolloutValueRows& rows) { return {}; }

		/**
		 * True makes the learner call RolloutRewards.
		 * A stage with a decomposed critic, whose rewards are split by head, refuses the add-on.
		 */
		virtual bool AddsRewards() const { return false; }

		/**
		 * Returns a reward to add to each row of a finished rollout, as [rows] on any device and in the units of the stage's own rewards,
		 * or an undefined tensor for none.
		 * Runs once for each rollout, without gradients, after RolloutValues and before the critic's targets and the advantages,
		 * so both the critic and the policy train on the sum.
		 * Add-ons run in the stage's order, each one seeing the rewards that those before it added.
		 */
		virtual torch::Tensor RolloutRewards(const RolloutRewardRows& rows) { return {}; }

		/**
		 * Runs once for each rollout, on the CPU, after the critic's targets are fixed and before the rows go to the training device.
		 * It is the place to turn labels and RolloutValues into targets for Loss, to change or replace the policy's advantages,
		 * and to choose which rows train.
		 * Add-ons run in the stage's order, after RocketForge's own changes to the advantages.
		 */
		virtual void PrepareRollout(RolloutRows& rows) {}

		/**
		 * True trains the policy on PolicyLoss in place of the stage's policy objective.
		 * One add-on of a stage can, and only without the entropy controller, which measures the built-in objective's gradients.
		 */
		virtual bool ReplacesPolicyLoss() const { return false; }

		/**
		 * Returns each row's policy loss term, as [rows]; the update takes the mean over the rows that train.
		 * Runs once for each microbatch while the policy trains, under autocast when the stage trains in FP16 or BF16.
		 * The entropy bonus and the learner's other policy terms are still added, so set entropyScale to zero for a loss that has its own.
		 */
		virtual torch::Tensor PolicyLoss(const TrainingRows& rows) { return {}; }

		/**
		 * True trains the stage with Update in place of PPO's epochs and losses.
		 * Collection, opponents, ratings, checkpoints and the add-ons' other hooks stay as they are, with two exceptions:
		 * no add-on's PolicyLoss runs, and their Loss, this add-on's included, runs only in steps with UpdateStep::addOnLosses.
		 * One add-on of a stage can, and only without the built-in features that are part of PPO's update,
		 * such as the entropy controller and the goal critic.
		 */
		virtual bool ReplacesUpdate() const { return false; }

		/**
		 * Trains on one finished rollout, once for each iteration.
		 * Experimental: TrainingUpdate, in AddOns/Custom/TrainingUpdate.h, can still change between releases.
		 */
		virtual void Update(TrainingUpdate& update) {}

		/**
		 * Returns the term these rows add to the loss the update backpropagates, as a 0-dim tensor,
		 * or an undefined tensor for none, which is the default.
		 * Runs once for each microbatch, under autocast when the stage trains in FP16 or BF16;
		 * the scale of the term is the add-on's own, so apply any coefficient here.
		 */
		virtual torch::Tensor Loss(const TrainingRows& rows) { return {}; }

		/**
		 * Runs after each update's last optimizer step, outside any recording.
		 * It is the place to read metrics off the device and report them.
		 */
		virtual void FinishUpdate(Report& report) {}

		/**
		 * Runs after a checkpoint has replaced the weights of every network and the tensors given to addState.
		 * An add-on that keeps anything else from earlier rollouts must drop it here, because it belongs to the networks before the load.
		 */
		virtual void OnCheckpointLoaded() {}
	};
}
