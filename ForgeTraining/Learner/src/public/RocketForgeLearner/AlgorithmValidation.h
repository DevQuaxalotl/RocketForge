#pragma once

#include "LearnerConfig.h"
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/Optimizers/CustomOptimizer.h>

#include <climits>
#include <cmath>

namespace RocketForge {
	/** What a PPO stage without a critic network still turns on that needs one, or null when nothing does. */
	inline const char* NoCriticValidationError(const LearnerConfig& config) {
		const PPOConfig& ppo = config.PPO();

		if (config.critic.decomposed.enabled)
			return "The decomposed critic needs a critic network. Set Critic Networks to 1 or more.";
		if (ppo.useGoalCritic)
			return "Goal Critic needs a critic network. Turn it off to train without a critic.";
		if (config.UsesHlGauss())
			return "HL-Gauss needs a critic network. Turn it off to train without a critic.";
		if (ppo.useSelfImitation)
			return "Self Imitation needs a critic network. Turn it off to train without a critic.";
		if (ppo.shareCriticTrunk)
			return "shareCriticTrunk needs a critic network. Turn it off to train without a critic.";
		if (config.UsesReachability() && ppo.useReachability->encoderCoupling)
			return "Reach encoder coupling needs a critic network. Turn it off to train without a critic.";
		if (config.advantages.criticTargetLambda)
			return "Critic Target Lambda needs a critic network. Leave it unset to train without a critic.";

		return nullptr;
	}

	/**
	 * Checks that this program holds every add-on and optimizer the stage names, and that each takes its listed settings,
	 * without building any of them. Throws std::invalid_argument for the first that it doesn't.
	 */
	inline void RequireRegisteredParts(const LearnerConfig& config) {
		const GroupTrainingConfig* const groups[] = {&config.training.policy, &config.training.critic, &config.training.sharedHead};

		for (const GroupTrainingConfig* group : groups)
			if (group->customOptimizer)
				CustomOptimizerRegistry::ResolveSettings(group->customOptimizer->name, group->customOptimizer->settings);

		if (config.Algorithm() == LearnerAlgorithm::PPO)
			for (const TrainingAddOnConfig& addOn : config.PPO().addOns)
				TrainingAddOnRegistry::ResolveSettings(addOn.name, addOn.settings);
	}

	/** Checks the effective settings before any device or model allocation. */
	inline const char* AlgorithmValidationError(const LearnerConfig& config, int criticOutputs = 1) {
		if (config.rollout.batchSize <= 0 || config.rollout.microBatchSize < 0)
			return "PPO batch and effective microbatch sizes must be positive";
		if (ResolveCriticNetworkCount(config) < 0)
			return "Critic Networks can't be negative";

		const ScheduledFloat* schedules[] =
			{&config.policyUpdate.entropyScale, &config.training.policy.learningRate, &config.training.critic.learningRate};

		for (const ScheduledFloat* schedule : schedules) {
			if (const char* error = schedule->ValidationError())
				return error;
			if (schedule->MinValue() < 0)
				return "Learning rates and the entropy scale can't be negative, also at the lowest point of a schedule";
		}

		// Written so that NaN fails too.
		const auto isFraction = [](float value) { return value >= 0 && value <= 1; };
		if (!isFraction(config.advantages.gamma))
			return "GAE Gamma must be between 0 and 1";
		if (!isFraction(config.advantages.lambda))
			return "GAE Lambda must be between 0 and 1";
		if (!isFraction(config.advantages.criticTargetLambda.value_or(config.advantages.lambda)))
			return "Critic Target Lambda must be between 0 and 1";

		if (config.policyUpdate.useFisherPenalty) {
			if (const char* error = config.policyUpdate.useFisherPenalty->ValidationError())
				return error;
		}

		if (const auto& goalReplay = config.rollout.useGoalReplay) {
			const auto gameMode = static_cast<RocketSim::GameMode>(config.gameMode);
			if (const char* error = goalReplay->ValidationError(config.engine, gameMode, config.tickSkip))
				return error;
		}

		for (auto group : {TrainableGroup::Kind::CRITIC, TrainableGroup::Kind::SHARED_HEAD}) {
			if (UsesWienerAdam(config, group))
				return "WIENER_ADAM is only for the policy group; choose another optimizer for the critic and shared head.";
		}

		const auto& update = config.policyUpdate;

		for (const std::optional<float>& scale : {update.entropyScale1v1, update.entropyScale2v2, update.entropyScale3v3}) {
			if (scale && (!std::isfinite(*scale) || *scale < 0))
				return "1v1, 2v2 and 3v3 Entropy Scale must be finite and at least 0";
		}

		auto objective = config.policyUpdate.policyObjective;

		if (config.Algorithm() == LearnerAlgorithm::PPO) {
			if (config.PPO().epochs < 1)
				return "PPO epochs must be at least 1";

			if (const auto& controller = config.PPO().useEntropyController) {
				if (const char* error = controller->ValidationError(config.policyUpdate.entropyScale))
					return error;

				// Each team size's own Entropy Scale is where the controller starts that team size's coefficient.
				for (const std::optional<float>& scale : {update.entropyScale1v1, update.entropyScale2v2, update.entropyScale3v3}) {
					if (scale && !(*scale >= controller->minCoefficient && *scale <= controller->maxCoefficient))
						return "1v1, 2v2 and 3v3 Entropy Scale must be within the controller bounds";
				}

				// A shorter window never holds enough updates to decide, so the controller would never act.
				if (controller->windowTimesteps < EntropyControllerConfig::MIN_WINDOW_UPDATES * config.rollout.timestepsPerIteration)
					return "Entropy Window Timesteps must be at least four times Timesteps / Iteration";
			}

			if (ResolveCriticNetworkCount(config) == 0) {
				if (const char* error = NoCriticValidationError(config))
					return error;
			}

			if (const char* error = config.PPOHeadValidationError(criticOutputs))
				return error;
		} else {
			const auto& ppg = config.PPG();
			if (const char* error = ppg.ValidationError())
				return error;
			if (config.networks.sharedHead.IsValid())
				return "PPG needs independent policy and critic networks. Remove the shared head.";
			if (config.critic.decomposed.enabled || criticOutputs != 1)
				return "PPG requires a scalar critic";
			if (ResolveCriticNetworkCount(config) != 1)
				return "PPG trains one critic network. Choose PPO or set Critic Networks to 1 for PPG.";
			if (objective.mode == RocketForge::PolicyObjective::CispoPositive)
				return "CISPO-positive requires the PPO learner.";
			if (UsesWienerAdam(config, TrainableGroup::Kind::POLICY))
				return "WIENER_ADAM requires PPO. Choose PPO or another Policy Optimizer for PPG.";
			objective.mode = RocketForge::PolicyObjective::ClippedPPO;
		}

		return objective.ClipValidationError(config.policyUpdate.clipRange);
	}

	/** Checks the shares, cohort sizes and rotations of the enabled opponent pools; disabled pools aren't checked. */
	inline const char* OpponentConfigValidationError(const OpponentConfig& opponents) {
		const float recentPercent = opponents.trainAgainstRecentVersions ? opponents.trainAgainstRecentPercent : 0.0f;
		const float staticPercent = opponents.trainAgainstStaticOpponents ? opponents.trainAgainstStaticPercent : 0.0f;

		if (recentPercent < 0 || recentPercent > 1)
			return "trainAgainstRecentPercent must be between 0 and 1 when enabled";

		if (opponents.trainAgainstRecentVersions) {
			if (opponents.recentOpponentCohortSize <= 0 || opponents.recentOpponentCohortSize == INT_MAX)
				return "recentOpponentCohortSize must be positive and leave room for one draining version";
			if (opponents.recentOpponentRotationTimesteps == 0)
				return "recentOpponentRotationTimesteps must be positive when training against recent versions";
		}

		if (staticPercent < 0 || staticPercent > 1)
			return "trainAgainstStaticPercent must be between 0 and 1 when enabled";

		if (opponents.trainAgainstStaticOpponents) {
			if (opponents.staticOpponentCohortSize <= 0)
				return "staticOpponentCohortSize must be positive when training against static opponents";
			if (opponents.staticOpponentRotationTimesteps == 0)
				return "staticOpponentRotationTimesteps must be positive when training against static opponents";
		}

		if (recentPercent + staticPercent > 1)
			return "Enabled trainAgainstRecentPercent + trainAgainstStaticPercent must be <= 1";

		return nullptr;
	}

	/**
	 * The checks a stage's settings must pass before training: preflight and the learner both run them.
	 * Arena capacity is known for a queue or a benchmark, including before a device has been selected.
	 */
	inline const char* StageAlgorithmValidationError(const LearnerConfig& config) {
		if (const char* error = AlgorithmValidationError(config))
			return error;
		if (config.compute.deviceType == LearnerDeviceType::CPU && config.compute.trainingPrecision == RocketForge::TrainingPrecision::BF16)
			return "BF16 training requires CUDA";
		if (config.Algorithm() == LearnerAlgorithm::PPO && config.PPO().useEntropyController &&
			config.numGames < config.PPO().useEntropyController->arenaGroups)
			return "Entropy control requires at least one arena per configured group";

		if (config.obsStandardization.enabled) {
			// The big-pad token is measured from the car's position and rotation, which standardization would distort.
			for (const PartialModelConfig* network : {&config.networks.sharedHead, &config.networks.policy, &config.networks.critic})
				if (network->encoder && network->encoder->input.bigPadTokens)
					return "Standardize Obs can't be used with an encoder's bigPadTokens; turn one of them off";
		}

		// Training requirements, so a stage checks them; a bare PPO update runs without them.
		if (config.tickSkip < 1)
			return "Tick Skip must be at least 1";
		if (config.actionDelay < 0 || config.actionDelay > config.tickSkip)
			return "Action Delay must be between 0 and Tick Skip";
		if (const char* error = OpponentConfigValidationError(config.opponents))
			return error;
		if ((config.savePolicyVersions || config.opponents.trainAgainstRecentVersions) && config.tsPerVersion < 1)
			return "Timesteps / Version must be at least 1 when policy versions are saved";

		// The cohort's versions are never pruned, so a pool no larger than the cohort would drop each new version instead of an old one.
		const bool limitsVersions = config.maxRecentVersions >= 0;
		if (config.opponents.trainAgainstRecentVersions && limitsVersions &&
			config.maxRecentVersions <= config.opponents.recentOpponentCohortSize)
			return "Max Recent Versions must be larger than Recent Opponent Cohort Size, or -1 for no limit";

		if (config.critic.decomposed.enabled) {
			// Per-head GAE runs in raw reward units, so the policy needs its advantages normalized to a fixed scale.
			if (!config.policyUpdate.normalizeAdvantages)
				return "The decomposed critic requires Normalize Advantages";
			if (!(config.critic.decomposed.popArtSigmaFloor > 0.f))
				return "The decomposed critic requires popArtSigmaFloor > 0";
			if (!(config.critic.decomposed.popArtBeta > 0.f && config.critic.decomposed.popArtBeta <= 1.f))
				return "The decomposed critic requires popArtBeta in (0, 1]";
		}

		return nullptr;
	}
}
