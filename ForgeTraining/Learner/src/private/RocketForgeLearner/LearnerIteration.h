#pragma once

#include <RocketForgeLearner/Advantages/DecomposedGAE.h>
#include <RocketForgeInference/Core/FrameworkTorch.h>

#include <cstdint>

namespace RocketForge {
	struct RolloutTrajectory;
}

namespace RocketForge {
	/**
	 * Policy fields view all physical rows on the learner device for grid collection.
	 * GAE reads length valid rows of host metadata.
	 * The collector owns the storage until the update finishes.
	 */
	struct RolloutTensors {
		int64_t length = 0;
		torch::Tensor states, actionMasks, actions, logProbs, rewards, terminals, playerCounts;

		/** [length] uint8, 1 on a row truncated only because the iteration ended (RocketForge::RolloutTrajectory::cuts). */
		torch::Tensor cuts;

		/** Obs after each truncated step; undefined when no step was truncated. */
		torch::Tensor nextTruncStates;

		/** [length] each row's policy entropy in nats, from the forward that chose its action (see RocketForge::PolicyEntropy). */
		torch::Tensor entropies;

		/** Training-device copies that value inference makes and the upload reuses; undefined when training on the CPU. */
		torch::Tensor deviceStates, deviceActionMasks, deviceNextTruncStates;

		torch::Tensor headRewards, arenaIndices, reachGoals, reachMoved;

		/** The physical row of each training row, on the CPU and on the learner device; both undefined when every row trains. */
		torch::Tensor validIndices, trainingIndices;

		/** [length] uint8, the collector's per-row valid flags; undefined when every row trains. */
		torch::Tensor validMask;
	};

	/** The critic's values in reward units: every step's, and the bootstrap values of truncated steps' next obs. */
	struct RolloutValues {
		torch::Tensor values, truncValues;

		/** The goal critic's raw values of the same rows; undefined without it. */
		torch::Tensor goalValues, goalTruncValues;

		/** What each of a bot's add-ons returned for the same rows, on the CPU; an add-on with none leaves its tensor undefined. */
		std::vector<torch::Tensor> addOnValues, addOnTruncValues;
	};

	struct RolloutAdvantages {
		torch::Tensor advantages, targetValues, returns, combinedValues, scaledRewards;
		bool returnScaleReady = false;

		/** What each reward was divided by before clipping; 1 when the rewards weren't scaled. */
		float returnScale = 1;

		/** The goal critic's raw targets; undefined without it. */
		torch::Tensor goalTargets;

		/** The per-row columns a bot's add-ons set for their losses, in TrainingAddOnSet::PrepareRollout's order. */
		std::vector<torch::Tensor> addOnColumns;

		/** [length] bool, the rows a bot's add-ons chose to train on; undefined when they left that to the learner. */
		torch::Tensor trains;

		/** The decomposed critic's per-head results; empty otherwise. */
		DecomposedGAEResult headGAE;

		/** [steps, heads] each step's arena's head weights and head presence; undefined without the decomposed critic. */
		torch::Tensor sampleWeights, samplePresence;
	};

	struct CriticTargets {
		torch::Tensor targets;

		/** Per-head loss weights; undefined without the decomposed critic. */
		torch::Tensor lossWeights;
	};

	/** One rollout's consumption, as LearnerRuntimeConfig::onRolloutConsumed sees it. */
	struct RolloutConsumption {
		const RocketForge::RolloutTrajectory& steps;
		const RolloutTensors& tensors;
		const RolloutValues& values;
		const RolloutAdvantages& advantages;
		const CriticTargets& targets;
	};
}
