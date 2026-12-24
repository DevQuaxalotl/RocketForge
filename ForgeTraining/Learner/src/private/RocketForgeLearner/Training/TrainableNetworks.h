#pragma once

#include <RocketForgeLearner/LearnerConfig.h>
#include <RocketForgeInference/Networks/NetworkSet.h>

#include <map>

namespace RocketForge {
	/** Joins the inference networks to their training groups and enumerates learner-owned auxiliary groups for stepping and saves. */
	class TrainableNetworks {
	public:
		/** Builds one optimizer group per network, using the optimizer and gradient clip that config selects for its role. */
		TrainableNetworks(NetworkSet networks, const LearnerConfig& config);
		TrainableNetworks(const TrainableNetworks&) = delete;
		TrainableNetworks& operator=(const TrainableNetworks&) = delete;

		NetworkSet& Networks() { return _networks; }

		const NetworkSet& Networks() const { return _networks; }

		/** Registers an auxiliary model with its group. Throws if their names differ or the name is already registered. */
		void IncludeAuxiliary(RocketForge::Model& model, TrainableGroup& group);

		/** Every registered model, core and auxiliary, ordered by name. */
		std::vector<RocketForge::Model*> Models() const;

		/** Returns nullptr when no registered model has this name. */
		RocketForge::Model* Find(std::string_view name) const;

		/** Throws if this exact model isn't the one registered under its name. */
		TrainableGroup& GroupFor(const RocketForge::Model& model) const;
		TrainableGroup& PolicyGroup() const;
		TrainableGroup& CriticGroup(int index = 0) const;
		int CriticGroupCount() const;

		/** Null when the networks have no value trunk. */
		TrainableGroup* ValueTrunkGroup() const;

		/** Null when the networks have no shared head. */
		TrainableGroup* SharedHeadGroup() const;

		/** The shared head takes the smaller of the two rates, or the policy's when there is no critic. */
		void SetLearningRates(float policy, float critic);

		/** Frees every optimizer, so ResetOptimizers or Load must run before the next step. */
		void ReleaseOptimizerState();

		/** Replaces every optimizer with a fresh one at the current learning rate. */
		void ResetOptimizers();

		/** Tells every optimizer which pass over the current batch is starting, where 0 is the first. */
		void BeginPass(int passIndex);

		/** Adds every optimizer's metrics to the report. */
		void ReportMetrics(RocketForge::Report& report) const;

		/** Every group, one per trainable network. */
		std::vector<TrainableGroup*> Groups() const;

		/**
		 * Steps every group without graph capture, then zeroes its gradients.
		 * Unless a caller already checked them, a nonfinite gradient in any group skips every group's step.
		 * Returns whether the groups stepped.
		 */
		bool StepAll(GradientCheck check = GradientCheck::Check);

		/** Writes every model, plus its optimizer state when includeOptimizer is set. */
		void Save(const std::filesystem::path& folder, bool includeOptimizer = true) const;

		/** Loads the networks, then each optimizer. A missing or incompatible optimizer file resets that optimizer with a warning. */
		void Load(const std::filesystem::path& folder, torch::Device device);

		/** Deletes saved files for optional models this learner lacks, and for critic ensemble members past the current count. */
		void RemoveObsoleteModelFiles(const std::filesystem::path& folder) const;

	private:
		struct Entry {
			RocketForge::Model* model;
			TrainableGroup* group;
		};

		NetworkSet _networks;
		std::vector<std::unique_ptr<TrainableGroup>> _coreGroups;
		std::map<std::string, Entry, std::less<>> _byName;
	};
}
