#pragma once

#include "TrainingAddOn.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace RocketForge {
	struct LearnerConfig;

	/**
	 * Rows for a custom update to train on. Every tensor has the rows as its first dimension.
	 * The fields hold what the ones of the same names in TrainingRows do.
	 */
	struct UpdateRows {
		torch::Tensor obs, actions, actionMasks;

		/** The log probability each action had when it was taken, and the advantages and value targets the learner computed. */
		torch::Tensor rolloutLogProbs, advantages, returns;

		/** Each row's entropy coefficient. Undefined stands for the stage's own in the iteration that trains on the rows. */
		torch::Tensor entropyScale;

		/** What the add-on's PrepareRollout set, for rows of the rollout, or what the update put there itself. */
		std::map<std::string, torch::Tensor> columns;

		/**
		 * True for rows that no step has trained on yet.
		 * Wiener Adam estimates the gradient's noise from such batches alone, and HL-Gauss compares its value heads on them,
		 * so rows that are marked wrongly skew both.
		 */
		bool fresh = false;
	};

	/** One optimizer batch, from TrainingUpdate::Shuffle or MakeBatch. Copies share its tensors. It lasts until Update returns. */
	class UpdateBatch {
	public:
		struct Content;

		/** Only the learner makes batches; Content is defined in its private code. */
		explicit UpdateBatch(std::shared_ptr<const Content> content);

		/** The batch's rows, without the padding that fills its last microbatch. */
		int64_t Rows() const;

		/** The learner's own view of the batch. */
		const Content& Get() const { return *_content; }

	private:
		std::shared_ptr<const Content> _content;
	};

	/** What one kind of optimizer step of a custom update computes besides the update's own loss. */
	struct UpdateStep {
		/**
		 * Tells an update's kinds of steps apart. Each loss function needs a name of its own, which always goes with the same flags.
		 * The learner keeps memory and CUDA graphs for every name it has seen, so use a few fixed ones.
		 */
		std::string name = "main";

		/** Fills TrainingRows::probs, logProbs and entropies, also while the policy's learning rate is zero. */
		bool policy = true;

		/** Fills TrainingRows::valueFeatures. */
		bool valueFeatures = false;

		/** Adds the stage's own critic loss, unless the stage has no critic or its rate is zero. */
		bool criticLoss = false;

		/** Adds the Loss of every add-on of the stage. Only for batches from Shuffle, whose columns they read. */
		bool addOnLosses = false;

		bool operator==(const UpdateStep&) const = default;
	};

	/**
	 * What a custom update trains with: one rollout, the networks, and optimizer steps that run as fast as the learner's own.
	 * Experimental, as TrainingAddOn::Update is.
	 */
	class TrainingUpdate {
	public:
		/**
		 * Returns the loss of one microbatch, as a 0-dim tensor.
		 * Divide sums over the rows that train by TrainingRows::validCount, so a batch's microbatches add up to its mean.
		 */
		using LossFunction = std::function<torch::Tensor(const TrainingRows& rows)>;

		virtual ~TrainingUpdate() = default;

		/**
		 * The stage's settings, with this iteration's scheduled values.
		 * A loss that runs in a CUDA graph can't read a value that changes between iterations from here;
		 * TrainingRows::entropyScale holds the entropy coefficients as a tensor.
		 */
		virtual const LearnerConfig& Config() const = 0;

		/** The policy, critic and shared head. An add-on keeps the heads and modules it made itself. */
		virtual NetworkSet& Networks() = 0;

		/** Where the networks and every batch are. */
		virtual torch::Device Device() const = 0;

		/** This iteration's metrics, which go to the log and W&B. */
		virtual Report& Metrics() = 0;

		/** True while the model hasn't trained on any timesteps. */
		virtual bool IsFirstIteration() const = 0;

		/** A copy of the rollout's training rows on the learner's device, in no useful order, to keep for later iterations. */
		virtual UpdateRows Rollout() const = 0;

		/**
		 * Starts a pass over the rollout and returns its rows shuffled into batches of about batchRows rows.
		 * 0 takes the stage's batch size.
		 * The advantages are normalized over each batch when the stage normalizes them.
		 * The first pass of an update has fresh rows, and later ones don't.
		 */
		virtual std::vector<UpdateBatch> Shuffle(int64_t batchRows = 0) = 0;

		/**
		 * Makes a batch of any other rows, such as ones kept from earlier rollouts or a pick of Rollout()'s, and moves them to the device.
		 * It shuffles the rows, so what belongs to a row has to be in one of its fields or columns.
		 * Only obs, actions and actionMasks are always needed; another field that the step doesn't read can be undefined.
		 * It trains on the advantages as they are, without normalizing them.
		 * Steps on batches of the same number of rows can replay one graph.
		 * Throws c10::Error when a field is missing or its rows don't match obs's.
		 */
		virtual UpdateBatch MakeBatch(const UpdateRows& rows) = 0;

		/**
		 * Takes one optimizer step on a batch: runs loss on each of its microbatches in the training precision,
		 * adds what step asks for, backpropagates the sum,
		 * clips each network's gradients to its own limit, and steps every network that the loss reached at its own rate.
		 * Returns false when a gradient wasn't finite, which leaves every network unchanged.
		 * When the stage's CUDA graphs are on and every add-on supports them, the first steps under a name run loss's host code
		 * and record its GPU work, and later ones only replay that work on the new batch.
		 * So under one name, loss is always the same code, reads what changes from tensors that keep their storage, and reads nothing back.
		 * Throws c10::Error when step's flags differ from those its name was first used with, when the loss isn't one number,
		 * or when the update's own backward passes left gradients on a weight.
		 */
		virtual bool Step(const UpdateBatch& batch, const UpdateStep& step, const LossFunction& loss) = 0;

		/**
		 * Clips and steps from gradients that the update's own backward passes left on the weights, then releases them.
		 * It is for an update that Step can't express. It never runs in a CUDA graph, and it expects gradients without a loss scale.
		 * fresh says whether they came from rows that no step has trained on yet, as UpdateRows::fresh does.
		 * Returns false when a gradient wasn't finite, which leaves every network unchanged.
		 */
		virtual bool ApplyGradients(bool fresh = false) = 0;

		/** The current policy's probability of every action, as float [rows, actions], without gradients. */
		virtual torch::Tensor PolicyProbs(const torch::Tensor& obs, const torch::Tensor& actionMasks) = 0;
	};
}
