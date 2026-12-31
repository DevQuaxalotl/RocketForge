# Custom optimizers

A bot can train its networks with an optimizer of its own, written in the bot's training plan and registered by name.
For the optimizers RocketForge ships with, see [Optimizer type](LearnerConfiguration.md#optimizer-type).

`ForgeTrainingTests/CustomOptimizer/PlainAdam` is a complete working example.
The tests check that it trains the same weights as the built-in Adam, within rounding.

## Write the optimizer

An optimizer derives from `RocketForge::CustomOptimizer` (`RocketForgeLearner/Optimizers/CustomOptimizer.h`)
and has a constructor that takes a `const RocketForge::CustomOptimizerBuild&`.
Put it in `<Name>TrainingPlan/src/`.

```cpp
#include <RocketForgeLearner/Optimizers/CustomOptimizer.h>

namespace Example {
	/** Gradient descent with momentum. */
	class Momentum : public RocketForge::CustomOptimizer {
	public:
		static std::vector<RocketForge::TunableSetting> Settings() {
			return {{.name = "decay", .defaultValue = 0.9f, .minimum = 0, .maximum = 1}};
		}

		explicit Momentum(const RocketForge::CustomOptimizerBuild& build) :
				_decay(build.settings.at("decay")),
				_rate(build.learningRate) {
			for (const RocketForge::ModelParameter& parameter : build.parameters) {
				_weights.push_back(parameter.tensor);
				_velocity.push_back(torch::zeros_like(parameter.tensor));
				build.addState("velocity" + std::to_string(_velocity.size()), _velocity.back());
			}
		}

		bool SupportsCapture() const override { return true; }

		void Step() override {
			for (size_t i = 0; i < _weights.size(); ++i) {
				if (!_weights[i].grad().defined())
					continue;

				_velocity[i].mul_(_decay).add_(_weights[i].grad());
				_weights[i].sub_(_velocity[i] * _rate);
			}
		}

	private:
		double _decay;
		torch::Tensor _rate;
		std::vector<torch::Tensor> _weights, _velocity;
	};
}

REGISTER_OPTIMIZER("ExampleMomentum", Example::Momentum)
```

| Field of the build | What it holds |
|---|---|
| `settings` | The optimizer's own settings, a JSON object, with the default of each [listed setting](#settings) the stage leaves out. |
| `network` | The name of the network the optimizer trains, such as `policy`. Put it in the names of the metrics you report. |
| `parameters` | The weights of that network, in order, each with its `role`: the input layer, a hidden layer, or the output. |
| `learningRate` | The rate as a 0-dim float64 tensor, still zero in the constructor. The learner writes each new rate into it, so keep it and use it in every `Step`. |
| `addState(name, tensor)` | Saves a tensor with the network's checkpoints. Change it in place; loading writes into the same tensor. |

The learner builds one optimizer per network, clips the gradients before each `Step`, and skips the step when a gradient isn't finite.
A network whose learning rate is zero is still stepped and has to stay as it is, so scale every change by the rate, weight decay included.
`BeginPass` runs at the start of each pass over a rollout, and `ReportMetrics` once per iteration.

## Turn it on

Name it for a network group in the stage:

```cpp
learnerConfig.training.policy.customOptimizer = RocketForge::CustomOptimizerConfig{"ExampleMomentum", {{"decay", 0.95}}};
```

`training.policy`, `training.critic`, and `training.sharedHead` each choose their own.
It takes the place of the group's `optimizer`, and `training.optimizer`'s settings don't apply to it.
The critic's choice also trains every network that follows the critic's optimizer:
extra critic networks, the critic trunk, the goal critic, the HL-Gauss head, self-imitation's scoring heads, and PPG's auxiliary critic.
Self-imitation's return predictor and the reachability heads always train with Adam, and so does [transfer learning](TransferLearning.md),
after which the custom optimizer starts from fresh state.
A [training add-on](TrainingAddOns.md#networks) names one for a head or a module in `customOptimizer`.

The `Training / Policy Optimizer` override replaces the policy's custom optimizer with the one it names, so a param test can compare the two.

## Settings

A public static `Settings()` on the optimizer's class lists the settings that can change without editing the stage,
with the same types, ranges, and choices as [an add-on's](TrainingAddOns.md#settings).

Each listed setting is a parameter override of the stages that train a network group with the optimizer,
in the group `Custom Optimizers`, named `<network group>/<optimizer>/<setting>`.
The network groups are `Policy`, `Critic`, and `Shared Head`, so each can try its own value.
The GUI's override picker shows it for those stages only, with the value the stage uses.
On the command line it is `--override "Custom Optimizers/Policy/ExampleMomentum/decay=0.95"`.

An optimizer that an add-on picks for its own networks takes its settings from the add-on, so it isn't in the picker.

## CUDA graphs

The update records its steps into CUDA graphs only when every optimizer it runs supports that, and `SupportsCapture()` is false by default.
A network whose optimizer returns false makes the stage train without graphs, which is slower, and the log names the network once.

A recorded `Step` runs its C++ once, and every replay repeats only its device work.
So one that returns true keeps to these rules:

- Read nothing back to the CPU: no `item()`, no `cpu()`, no printing.
- Keep a step count, and anything else that changes between steps, in tensors changed in place.
- Use `learningRate` as a tensor; its value as a C++ number stays what it was when the graph was recorded.

Check it with [`check-graphs`](../CLI/ConsoleTrainer.md#check-graphs), which trains a stage with and without graphs and names what ends up different.

## What is saved

- The training setup records the name and settings as `Policy Custom Optimizer` and `Policy Custom Optimizer Settings`, and likewise for the critic and the shared head.
  They are part of the segment's setup hash, so changing them starts a new segment.
  An optimizer that an add-on picks for its own networks isn't recorded, unless the add-on makes the choice one of its settings.
- Checkpoints hold the tensors passed to `addState`, in the network's usual optimizer file.
  A file from another optimizer, or with other names, shapes, or types, starts the optimizer over with a warning and keeps the weights.
- The optimizer's code isn't saved: a program that trains the stage must be built with it. Playing the bot needs none of this.
