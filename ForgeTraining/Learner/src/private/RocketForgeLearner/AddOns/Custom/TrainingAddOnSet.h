#pragma once

#include <RocketForgeLearner/AddOns/Custom/TrainingAddOn.h>
#include <RocketForgeLearner/Rollout/RolloutLabel.h>
#include <RocketForgeLearner/Training/TrainableGroup.h>

#include <memory>
#include <string>
#include <vector>

namespace RocketForge {
	struct LearnerConfig;
	class TrainableNetworks;

	/** One finished rollout's rows, as the learner hands them to the add-ons' RolloutRewards and PrepareRollout. */
	struct AddOnRolloutSource {
		/** Returns the rollout's values of a label from TrainingAddOnSet::Labels, as CPU float [rows]. */
		std::function<torch::Tensor(const std::string& gridName)> label;

		/** The fields of these names in RolloutRows. */
		torch::Tensor terminals, arenaSteps, orange, rewards;
		std::function<torch::Tensor()> obs, truncObs, actions, actionMasks, logProbs, policyProbs;

		/** What TrainingAddOnSet::RolloutValues returned for the rows and for the truncated rows' next observations, on the CPU. */
		const std::vector<torch::Tensor>& values;
		const std::vector<torch::Tensor>& truncValues;
	};

	/** The add-ons a PPO stage names, built from the registry in the stage's order, with the networks and state they asked for. */
	class TrainingAddOnSet {
	public:
		/**
		 * Builds every add-on in addOns and registers their networks with `training`, which must outlive this set.
		 * Throws std::invalid_argument for a name that isn't registered or is listed twice, settings the add-on doesn't accept,
		 * a network whose name can't name a file of its own, a second add-on that replaces the policy loss or the update,
		 * or an add-on whose hooks the stage's critic or built-in update features can't work with.
		 */
		TrainingAddOnSet(
			const std::vector<TrainingAddOnConfig>& addOns,
			const LearnerConfig& config,
			TrainableNetworks& training,
			int obsWidth,
			int actions,
			torch::Device device
		);

		/** Sets every network's rate to its own setting; the learner calls it whenever it sets the other groups' rates. */
		void ApplyLearningRates();

		/**
		 * Gives each head that reads observations the learner's standardization, as NetworkSet::SetInputAffine does for its networks.
		 * Undefined clears it.
		 */
		void SetInputAffine(const torch::Tensor& affine);

		/** The first add-on that can't run inside the update's CUDA graphs, or empty when they all can. */
		std::string CaptureBlocker() const;

		/** Whether an add-on trains the stage with its own update. */
		bool ReplacesUpdate() const;

		/** Runs that add-on's Update. */
		void RunUpdate(TrainingUpdate& update);

		/** The columns that add-on's last PrepareRollout set, each with its place among all the add-ons' columns. */
		std::vector<std::pair<std::string, size_t>> UpdateColumns() const;

		/** Whether any add-on asks for TrainingRows::valueFeatures. */
		bool ReadsValueFeatures() const;

		/** Every label the add-ons declared, named "<add-on>/<label>" so that two add-ons' labels can't collide on the grid. */
		std::vector<RolloutLabel> Labels() const;

		/**
		 * Asks each add-on for its values of these rows, without gradients, and returns one FP32 tensor per add-on, in the stage's order;
		 * an add-on that has none leaves its tensor undefined.
		 */
		std::vector<torch::Tensor> RolloutValues(const RolloutValueRows& rows);

		/** Whether any add-on has rewards to add to a rollout. */
		bool AddsRewards() const;

		/**
		 * Replaces rewards, a CPU float [rows], with its sum with every add-on's RolloutRewards, and reports each one's mean.
		 * Throws c10::Error for rewards that don't have one finite number per row.
		 */
		void AddRewards(const AddOnRolloutSource& source, torch::Tensor& rewards, Report& report);

		/**
		 * Runs each add-on's PrepareRollout, which may replace advantages, and returns every column they set:
		 * the add-ons in the stage's order, each one's columns in name order.
		 * trains receives the rows that every add-on kept, as CPU bool [rows], or stays undefined when none of them chose.
		 * AddLosses expects the columns of the last rollout prepared here.
		 * Throws c10::Error for a column or an advantage tensor that doesn't have one entry per row,
		 * and for a choice of rows that isn't one bool per row or leaves none to train on.
		 */
		std::vector<torch::Tensor> PrepareRollout(
			const AddOnRolloutSource& source,
			float returnScale,
			torch::Tensor& advantages,
			torch::Tensor& trains,
			Report& report
		);

		/** Each add-on's ordered column names, including empty lists, so a graph binds the right inputs across rollouts. */
		std::vector<std::vector<std::string>> ColumnLayout() const;

		/**
		 * The [rows] policy loss terms of the add-on that replaces the policy loss, or an undefined tensor when none does.
		 * The arguments are AddLosses'. Throws c10::Error for terms that aren't one number per row.
		 */
		torch::Tensor PolicyLossTerms(
			const TrainingRows& shared,
			const std::vector<torch::Tensor>& columns,
			int64_t start,
			int64_t stop
		) const;

		/**
		 * Adds each add-on's term for these rows to loss, which may start undefined.
		 * shared holds what every add-on sees; its columns are replaced by each add-on's own,
		 * which are rows [start, stop) of columns, the batch's copy of what PrepareRollout returned.
		 * Throws c10::Error for a term that isn't one number, or when columns isn't the last prepared rollout's layout.
		 */
		void AddLosses(
			const TrainingRows& shared,
			const std::vector<torch::Tensor>& columns,
			int64_t start,
			int64_t stop,
			torch::Tensor& loss
		);

		/** Clips the gradients of every network to its own limit. */
		void ClipGradients();

		/** Lets every add-on report its metrics for the update that just ended. */
		void FinishUpdate(Report& report);

		/** Writes every tensor the add-ons gave addState into the checkpoint folder; writes nothing when they gave none. */
		void SaveState(const std::filesystem::path& folder) const;

		/**
		 * Restores those tensors in place, leaving any that the checkpoint doesn't hold as they are.
		 * Throws c10::Error for one that was saved with another shape or type.
		 */
		void LoadState(const std::filesystem::path& folder);

		/** Runs every add-on's OnCheckpointLoaded. Call it once the networks and LoadState are done. */
		void OnCheckpointLoaded();

	private:
		struct Network {
			std::unique_ptr<Model> model;
			TrainableGroup group;
			float learningRate;
		};

		struct Entry {
			std::string name;
			std::unique_ptr<TrainingAddOn> addOn;

			/** The labels it declared, by its own names. */
			std::vector<std::pair<std::string, StepLabel>> labels;

			/** The tensors it saves with checkpoints, by its own names. */
			std::vector<std::pair<std::string, torch::Tensor>> states;

			/** The names of the columns its last PrepareRollout set, in the order PrepareRollout returned them. */
			std::vector<std::string> columns;
		};

		/** What an add-on's labels read over the rollout, by its own names. */
		static std::map<std::string, torch::Tensor> ReadLabels(const Entry& entry, const AddOnRolloutSource& source);

		/** The add-on at index's view of the rollout, which holds references to every argument. */
		static RolloutRewardRows RowsFor(
			size_t index,
			const AddOnRolloutSource& source,
			const std::map<std::string, torch::Tensor>& labels,
			const torch::Tensor& rewards,
			Report& report
		);

		/**
		 * Calls visit(entry, rows) for each add-on, with rows holding its own columns for [start, stop).
		 * Throws c10::Error when columns isn't the last prepared rollout's layout.
		 */
		template <typename Visit>
		void ForEachWithColumns(
			const TrainingRows& shared,
			const std::vector<torch::Tensor>& columns,
			int64_t start,
			int64_t stop,
			Visit&& visit
		) const;

		// Networks stay at one address, because the training groups and the add-ons hold references to them.
		std::vector<std::unique_ptr<Network>> _networks;
		std::vector<Entry> _addOns;
	};
}
