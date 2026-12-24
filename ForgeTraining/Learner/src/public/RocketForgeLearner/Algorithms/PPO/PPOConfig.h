#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnConfig.h>
#include <RocketForgeLearner/AddOns/EntropyControl/EntropyControllerConfig.h>

#include <RocketForgeLearner/AddOns/Reachability/ReachabilityConfig.h>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>
#include <RocketForgeLearner/Training/OptionalFeature.h>

namespace RocketForge {

	/** Settings of self-imitation, an add-on that trains the policy towards its own better-than-expected actions. */
	struct SelfImitationConfig {
		/** Scale of the self-imitation loss added to the policy loss. */
		float coefficient = 0.05f;

		/** Return-predictor updates before its predictions start admitting rows. */
		int returnWarmupUpdates = 5;

		/** Scoring-predictor updates before its headroom also gates admission. */
		int scoringWarmupUpdates = 300;

		/** A row is admitted when its excess return, and its scoring headroom once in use, rank above this fraction of the rollout. */
		double admissionQuantile = 0.70;

		/** Expectile the return predictor fits, so it predicts returns above the mean. */
		float returnExpectile = 0.8f;

		/** Expectile the two optimistic scoring predictors fit. */
		float scoringExpectile = 0.75f;

		/** Unset uses LearnerConfig::auxiliaryActivation. */
		std::optional<RocketForge::ModelActivationType> returnActivation;

		/** Learning rate of the return predictor; the scoring predictors use the critic group's rate. */
		float returnLearningRate = 1e-4f;

		/** Rows of each rollout the return predictor fits on. */
		int64_t maxReturnRows = 98304;

		/** Max gradient norm of the scoring predictors. */
		float scoringGradClipNorm = 0.5f;
	};

	/** Settings of the goal critic, an add-on that values the zero-sum goal reward with its own head and discount and adds its advantage to the policy's. */
	struct GoalCriticConfig {
		/** Scale of the goal advantage, relative to the main advantage's std, added to the policy advantages. */
		float beta = 0.25f;

		/** Learning rate of the goal head; the shared value trunk trains at the critic group's rate. */
		float learningRate = 4.5e-5f;

		/** Discount per eight simulation ticks, rescaled to the learner's decision interval. */
		float gammaAtEightTicks = 0.9994f;

		bool IsValid() const {
			return std::isfinite(beta) && beta >= 0 && std::isfinite(learningRate) && learningRate >= 0 && gammaAtEightTicks > 0 &&
				gammaAtEightTicks <= 1;
		}

		float Gamma(int tickSkip) const {
			return static_cast<float>(std::pow(static_cast<double>(gammaAtEightTicks), tickSkip / 8.0));
		}
	};

	/** PPO's own settings; held by LearnerConfig, reached through LearnerConfig::PPO(). */
	struct PPOConfig {
		/** Passes over each iteration's experience. */
		int epochs = 2;

		/**
		 * Adapts the entropy coefficient during training; absent, the default, keeps Entropy Scale as set.
		 * Its measurement needs far more timesteps per update than most stages collect;
		 * with fewer, it mostly holds the coefficient still.
		 */
		OptionalFeature<RocketForge::EntropyControllerConfig> useEntropyController;

		/** Adds return-weighted self-imitation on successful rollout actions; absent turns it off. */
		OptionalFeature<SelfImitationConfig> useSelfImitation;

		/** Absent trains without the goal critic. */
		OptionalFeature<GoalCriticConfig> useGoalCritic = GoalCriticConfig{};

		/**
		 * True splits each critic network into a trunk the networks share and a head of its own:
		 * the trunk takes the critic's encoder and the first half of its layers, rounded up.
		 * A critic without an encoder or hidden layers stays linear and has no trunk.
		 * The goal critic splits the critic this way whether or not this is set.
		 * On its own it gives a training add-on's head the trunk to read, as TrainingRows::valueFeatures.
		 */
		bool shareCriticTrunk = false;

		/**
		 * Heads that learn which ball states the bot can reach; absent trains without them.
		 * An agent without a shared head needs encoderCoupling for them to train its policy and critic, or gateEnabled to gate its rewards;
		 * both are off by default, and without either the heads never affect the policy.
		 */
		OptionalFeature<RocketForge::ReachabilityConfig> useReachability;

		/**
		 * The bot's own add-ons, registered with REGISTER_TRAINING_ADDON, in the order their losses are added.
		 * Each name and its settings are saved with the training setup.
		 */
		std::vector<TrainingAddOnConfig> addOns;
	};
}
