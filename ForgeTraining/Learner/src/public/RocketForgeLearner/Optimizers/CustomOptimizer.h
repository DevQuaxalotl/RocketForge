#pragma once

#include "CustomOptimizerConfig.h"
#include <RocketForgeInference/Networks/Model.h>
#include <RocketForgeLearner/CustomParts/CustomPartRegistry.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace RocketForge {
	struct Report;

	/**
	 * What a registered optimizer's constructor receives.
	 * The references are valid only during that call, so copy what the optimizer keeps.
	 */
	struct CustomOptimizerBuild {
		/** The settings the stage or the add-on gave the optimizer, with the default of each listed one it left out. */
		const nlohmann::json& settings;

		/** The name of the network this optimizer trains, such as "policy", to tell its metrics from those of the others. */
		const std::string& network;

		/** The weights of that network, each with its place in it. A copy shares the live weights, so stepping one trains the network. */
		const std::vector<ModelParameter>& parameters;

		/**
		 * The rate to step with, as a 0-dim float64 tensor on the weights' device.
		 * It is still zero while the constructor runs.
		 * The learner writes each new rate into this same tensor, so keep it and read it in every Step as a tensor, not through item().
		 */
		const torch::Tensor& learningRate;

		/**
		 * Saves a tensor with the network's checkpoints, for state such as a running average.
		 * Loading a checkpoint writes the saved values into this same tensor, so change it in place and don't replace it.
		 * A checkpoint that holds other names, shapes or types, or another optimizer's state, starts the optimizer over.
		 * Throws std::invalid_argument for an empty or repeated name, or a tensor that isn't on the weights' device.
		 */
		std::function<void(const std::string& name, torch::Tensor state)> addState;
	};

	/**
	 * A bot's own optimizer. The learner builds one for each network that trains with it,
	 * and a fresh one whenever that network's optimizer state is reset or loaded.
	 * The constructor takes a `const CustomOptimizerBuild&`.
	 * A public static `std::vector<TunableSetting> Settings()` lists the settings that stage overrides can change.
	 */
	class CustomOptimizer {
	public:
		virtual ~CustomOptimizer() = default;

		/**
		 * True when Step may be recorded into a CUDA graph, which the update needs of every network it steps.
		 * A recorded Step runs its host code once, and each replay repeats only its GPU work on the same tensors.
		 * So it reads nothing back to the CPU, keeps its step count and other changing values in tensors it changes in place,
		 * and branches only on what holds for every step.
		 * `ForgeConsoleTrainer check-graphs` compares a stage's training with and without graphs.
		 */
		virtual bool SupportsCapture() const { return false; }

		/**
		 * Called at the start of each pass over a rollout with the pass's index from 0. It isn't recorded into a graph.
		 * An add-on's own update gives 0 before steps on rows that are trained on for the first time, and 1 before any others.
		 */
		virtual void BeginPass(int pass) {}

		/**
		 * Steps the weights once from their gradients, which are already clipped, and leaves the gradients in place.
		 * Runs without gradients. A weight that no loss reached has an undefined grad().
		 * Scale every change by the rate, weight decay included: a network whose rate is zero is still stepped and must stay as it is.
		 */
		virtual void Step() = 0;

		/** Adds metrics once per iteration. Every network's optimizer adds its own, so put CustomOptimizerBuild::network in their names. */
		virtual void ReportMetrics(Report& report) const {}
	};

	/** The optimizers that stages and add-ons name, by the name each passed to REGISTER_OPTIMIZER. */
	class CustomOptimizerRegistry : public CustomPartRegistry<CustomOptimizerRegistry, CustomOptimizer, CustomOptimizerBuild> {
	public:
		static constexpr const char* KIND = "optimizer";
	};
}

/**
 * Registers TYPE, a RocketForge::CustomOptimizer with a constructor taking `const RocketForge::CustomOptimizerBuild&`, under NAME.
 * Write it in the optimizer's own .cpp file in the bot's training plan.
 * NAME is persisted: renaming it starts the optimizer's saved state over,
 * and starts a new segment for a stage whose network group trains with it.
 */
#define REGISTER_OPTIMIZER(NAME, TYPE)                                                                                                     \
	ROCKETFORGE_REGISTER_NAMED(RocketForge::CustomOptimizerRegistry, NAME, RocketForge::CustomOptimizerRegistry::MakeFactory<TYPE>())
