#pragma once
#include <RocketForgeInference/Core/FrameworkTorch.h>

namespace RocketForge {

	/** The metric for the time an update spends shuffling the rollout into batches. */
	inline constexpr const char* SHUFFLE_PHASE = "Timing/Phase Learn Shuffle";

	struct ExperienceTensors {
		torch::Tensor
			states, actions, logProbs, targetValues, actionMasks, criticLossWeights, silWeights, scoringReturns, advantages;

		torch::Tensor goalTargets;

		/** The per-row columns a bot's add-ons set for their losses, in TrainingAddOnSet::PrepareRollout's order. */
		std::vector<torch::Tensor> addOnColumns;

		/** Future goals [row, goal space, six coordinates] and segment-level ball movement. */
		torch::Tensor reachGoals, reachBallMoved;

		/** Allocated only for rollouts containing a non-finite terminal state. */
		torch::Tensor reachValid;

		/** Present for the entropy probe once the rollout reward scale is initialized. */
		torch::Tensor arenaIndices;

		/** Each row's entropy coefficient, from its arena's team size; undefined when every row uses Entropy Scale. */
		torch::Tensor entropyCoefficients;

		/** Each row's arena player count, which the entropy controller uses to measure each team size apart. */
		torch::Tensor playerCounts;

		/** In a packed entropy-probe batch, maps each shuffled row back to the rollout without copying its observations. */
		torch::Tensor sourceRows;

		/**
		 * 1 for a row that trains, 0 for one that doesn't, as float [rows].
		 * In the buffer's data, undefined means every row trains; a packed batch always has it, and its padding rows are 0.
		 */
		torch::Tensor valid;

		/** In a packed batch, valid.sum() as a 0-dim float on the batch's device, so losses divide by it without a sync. */
		torch::Tensor validCount;

		/** In a packed batch, the same count on the host. */
		int64_t validRows = 0;

		/** In a packed batch, the rows of each of its equal chunks; the batch is a whole number of them. */
		int64_t chunkRows = 0;

		/** In a packed batch, all its rows, padding included. */
		int64_t paddedRows = 0;

		/** A packed batch's valid rows alone; its padding is always at the end. */
		ExperienceTensors ValidPrefix() const;
	};

	// https://github.com/AechPro/rlgym-ppo/blob/main/rlgym_ppo/ppo/experience_buffer.py
	class ExperienceBuffer {
	public:

		torch::Device device;
		int seed;

		ExperienceTensors data;

		/** CPU indices of the rows every shuffle of this rollout takes: those of the collector's validity mask, less what TrainOnly leaves out. */
		torch::Tensor validRowIndices;

		std::default_random_engine rng;

		ExperienceBuffer(int seed, torch::Device device);

		/**
		 * Leaves the rows that trains marks false out of every shuffle of this rollout.
		 * trains is CPU bool, with one entry for each row that would otherwise train, in row order.
		 * Set data and validRowIndices first.
		 */
		void TrainOnly(const torch::Tensor& trains);

		/** Gathers the given rows of every defined data field. */
		ExperienceTensors _GetSamples(const torch::Tensor& indices) const;

		/**
		 * Shuffles the valid rows with rng and splits them evenly into the whole number of batches nearest to batchSize rows each.
		 * Batches differ by at most one valid row, so no batch is a small remainder; a batch can hold up to half a batch more than batchSize.
		 * Every batch is the same number of equal chunks of chunkRows, the fewest that hold the largest batch with at most maxChunkRows each,
		 * so the update runs fixed shapes; padding rows have a valid of 0.
		 * chunkRows rounds up to a coarse step (about 1/64 of a chunk) and the last shuffle's layout is kept while it holds the rows
		 * with little extra padding, so rollouts a few hundred rows apart reuse the same captured update.
		 * Not const because it uses our random engine.
		 */
		std::vector<ExperienceTensors> GetPackedBatches(int64_t batchSize, int64_t maxChunkRows);

		/** Packs like GetPackedBatches, into exactly batchCount batches, or one batch per valid row when there are fewer rows than that. */
		std::vector<ExperienceTensors> SplitIntoBatches(int64_t batchCount, int64_t maxChunkRows);

	private:
		/** The rows that train, in rollout order. */
		std::vector<int64_t> TrainingRows() const;

		/** Shuffles the rows at indices, which must not be empty, and packs them into batchCount batches of equal chunks. */
		std::vector<ExperienceTensors> PackBatches(std::vector<int64_t> indices, int64_t batchCount, int64_t maxChunkRows);

		/** The chunk layout of the last shuffle, which the next keeps while it fits; 0 before the first. */
		int64_t _chunkCount = 0, _chunkRows = 0;
	};
}
