#pragma once
#include "RolloutTrajectory.h"

#include <map>

namespace RocketForge {
	struct RolloutTensors;
}

namespace RocketForge {

	/**
	 * Persistent fixed-T storage. Each step writes one row per player.
	 * Columns are contiguous so the backward advantage scan keeps its trajectory order.
	 */
	struct RolloutGrid {
		struct Fields {
			int rewardHeads;
			bool arenaIndices, reachGate, positiveMarked, rowKeys;
		};

		/** Host fields, indexed by Row; the sparse fields (nextStates and the reach targets) are appended column by column. */
		RolloutTrajectory rows;
		const int columns;

		/** steps is the iteration's length; step is the one being written. */
		int64_t steps = 0, step = 0;
		torch::Tensor states, masks, actions, logProbs, cutStates;

		/** Each learner row's policy entropy in nats, from the forward that chose its action; rows that don't train hold no meaning. */
		torch::Tensor entropies;

		/** The valid rows, in row order; undefined when every row is valid. */
		torch::Tensor validIndices, deviceValidIndices;

		struct LabelStorage {
			RocketForge::RolloutLabel declaration;
			torch::Tensor values;
			float* data = nullptr;
		};

		std::map<std::string, LabelStorage> labels;

		/** Each column's team and arena, recorded when the grid is built. */
		std::vector<RocketSim::Team> columnTeam;
		std::vector<int> columnArena;

		/** The run-wide step count when this iteration's first step was taken; with arenaCount it builds goal-row keys. */
		uint64_t firstStep = 0;
		int arenaCount = 0;


		/** Adds a label stored each step from the next Begin on. Throws when the label is incomplete or its name is already declared. */
		void DeclareLabel(RocketForge::RolloutLabel label);

		/**
		 * The goal critic's rows for the given flat row indices, or for every row when indices is undefined.
		 * Empty without the goal label.
		 */
		std::vector<RocketForge::GoalCriticRow> GoalRows(const torch::Tensor& indices = {}) const;

		/**
		 * A declared label's values for the given flat row indices, or for every row when indices is undefined, as CPU float [rows].
		 * Throws when no label has this name.
		 */
		torch::Tensor LabelValues(const std::string& name, const torch::Tensor& indices = {}) const;

		/**
		 * For the same rows, writes the arena-step key GoalRows gives each row as int64 [rows],
		 * and 1 for a row whose column plays orange as uint8 [rows].
		 */
		void RowKeys(const torch::Tensor& indices, torch::Tensor& arenaSteps, torch::Tensor& orange) const;

		RolloutGrid(int players, int obsSize, int actionCount, const torch::Device& device);

		/** Sizes the storage for length steps and clears the previous iteration's rows. Fields picks the optional host columns. */
		void Begin(int64_t length, const Fields& fields);

		int64_t Row(int player) const { return player * steps + step; }

		/**
		 * Ends the iteration: copies the host actions and cut states to the device and builds the valid-row indices.
		 * Returns the valid row count.
		 */
		int64_t Finish();

		/** Keeps the valid rows of a flat per-row tensor, or returns it as is when every row is valid. */
		torch::Tensor Select(const torch::Tensor& flat) const;

		/** An owning CPU copy of the rows with the full observations, masks and log probabilities. */
		RolloutTrajectory Snapshot() const;

		/** A CPU copy of tensors holding only the valid learner rows, in contiguous order. */
		RocketForge::RolloutTensors DiagnosticTensors(const RocketForge::RolloutTensors& tensors) const;
	};

	/** One iteration's finished steps. */
	struct CollectedRollout {
		/** Borrowed until the next collection. */
		RolloutGrid& grid;

		/** Number of valid learner rows in this iteration. */
		int stepsCollected = 0;
	};

}
