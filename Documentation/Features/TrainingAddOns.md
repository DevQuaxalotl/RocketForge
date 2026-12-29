# Training add-ons

A training add-on is a bot's own addition to PPO training.
You write it as a C++ class in the bot's training plan, register it by name, and turn it on in a stage.
With one, you can try a training method that belongs to one bot without changing RocketForge itself.

The simplest add-on is an extra loss term, often with a small network that the add-on trains for it.
An add-on can also do more, through functions called *hooks* that the learner calls at fixed points of training:

| To do this | Read |
|---|---|
| Add a loss term. | [Write the add-on](#write-the-add-on) |
| Train networks for it. | [Networks](#networks) |
| Record a number for each player on every step. | [Labels](#labels) |
| Add rewards that come from a network. | [Rewards](#rewards) |
| Change the advantages before the update. | [Prepare the rollout](#prepare-the-rollout) |
| Train on only some of the rows. | [Choose which rows train](#choose-which-rows-train) |
| Use your own policy loss. | [Replace the policy loss](#replace-the-policy-loss) |
| Use your own critic. | [Replace the critic](#replace-the-critic) |
| Use your own training algorithm. | [Custom training algorithms](CustomAlgorithms.md) |

`ForgeTrainingTests/TrainingAddOn/` holds complete working examples, which the test suite trains with:

| Example | What it shows |
|---|---|
| `ReturnProbe` | An auxiliary loss. |
| `GoalValueCritic` | A goal critic written as an add-on. |
| `ClippedPolicyLoss` | PPO's policy loss, written as a replacement for the built-in one. |
| `OwnValueCritic` | A critic in place of the built-in one. |
| `CuriosityReward` | A reward that comes from a network. |

## Write the add-on

This example adds a small network, called a *head*, that learns to predict each row's value target.
A *row* is one car's step in the collected data.

1. Create a `.cpp` file in the bot's `<Name>TrainingPlan/src/` folder.
   The trainer builds that folder and the RLBot runner doesn't.
1. Write a class that derives from `RocketForge::TrainingAddOn` (`RocketForgeLearner/AddOns/Custom/TrainingAddOn.h`),
   with a constructor that takes a `const RocketForge::TrainingAddOnBuild&`.
1. Override `Loss`, and register the class with `REGISTER_TRAINING_ADDON`.
1. Configure CMake again so that it finds the new file, and build.

```cpp
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>

namespace Example {
	/** Predicts each row's value target from what the policy reads. */
	class ReturnProbe : public RocketForge::TrainingAddOn {
	public:
		static std::vector<RocketForge::TunableSetting> Settings() {
			return {{.name = "coefficient", .defaultValue = 0.5f, .minimum = 0}};
		}

		explicit ReturnProbe(const RocketForge::TrainingAddOnBuild& build) :
				_coefficient(build.settings.at("coefficient")),
				_head(build.addHead("head", {.inputs = build.featureWidth, .outputs = 1, .layerSizes = {64}})) {}

		torch::Tensor Loss(const RocketForge::TrainingRows& rows) override {
			const torch::Tensor predicted = _head.Forward(rows.features).flatten().to(torch::kFloat);
			const torch::Tensor error = (predicted - rows.returns.flatten().to(torch::kFloat)).square() * rows.valid;
			return error.sum() / rows.validCount * _coefficient;
		}

	private:
		float _coefficient;
		RocketForge::Model& _head;
	};
}

REGISTER_TRAINING_ADDON("ExampleReturnProbe", Example::ReturnProbe)
```

The example assumes the usual critic with one value head.
With a decomposed critic, `returns` has a column for each value head.

The registered name is persisted: saved setups name the add-on by it, and so do the files of its heads.
If you rename the add-on, existing models start a new segment with new heads.

RocketForge's Git repository ignores `Bots/*/`, so your add-on stays private unless you publish the bot.

### The constructor

The constructor reads the add-on's settings and asks for its heads.
If it can't use a setting, throw `std::invalid_argument`.
A setting read as the wrong type is reported the same way.

The references in `build` are valid only during the constructor, so copy what the add-on keeps.

### The loss

The learner calls `Loss` once for each pass of the update.
Return the term that those rows add to the loss, as a single number (a 0-dim tensor).
To add nothing, return an undefined tensor.

The learner adds the term to the policy and critic losses and backpropagates them together.
The term therefore trains whatever it was computed from:

- the add-on's own heads;
- the shared head, through `features`;
- the policy, through `probs`.

The learner doesn't scale the term, so apply any coefficient inside `Loss`.

To save memory, the learner can split a batch into several passes, whose gradients accumulate before one optimizer step.
For the passes to add up to the batch's mean, compute the term as the example does:

1. Multiply each row's term by `valid`, which is 0 for padding rows.
1. Sum the terms.
1. Divide by `validCount`, which counts the valid rows of the whole batch.

The tensors belong to the update, so use them only inside `Loss` and don't keep references to them.
For the full list of them, see [What the loss receives](#what-the-loss-receives).

## Turn it on in a stage

A stage lists the add-ons it trains with.
Each one has a JSON object of settings, which only that add-on reads.

```cpp
learnerConfig.PPO().addOns = {
	{"ExampleReturnProbe", {{"coefficient", 0.25}}},
};
```

The learner adds the losses in the order listed, after RocketForge's own.
It refuses a name that's listed twice, and a name that isn't registered.
The error for an unregistered name lists the names that the program has.

## Settings

An add-on can list settings that people change without editing the stage, for example to compare values in a param test.
Return them from a public static `Settings()` on the add-on's class.

```cpp
static std::vector<RocketForge::TunableSetting> Settings() {
	return {
		{.name = "coefficient", .defaultValue = 0.5f, .minimum = 0},
		{.name = "hidden", .defaultValue = 64, .minimum = 1},
		{.name = "target", .defaultValue = "returns", .choices = {"returns", "advantages"}},
	};
}
```

Each listed setting becomes a parameter override in the group `Add-Ons`, named `<add-on>/<setting>`:

- In the GUI, the override picker shows it for the stages that train with the add-on, with the value the stage uses.
- On the command line, use `--override "Add-Ons/ExampleReturnProbe/coefficient=0.25"`.

The fields of a listed setting work as follows:

- `defaultValue` also sets the type: `true` or `false`, an integer, a number, or text.
  Write a number that can have a fraction with a decimal point, because `1` lists an integer.
- `minimum` and `maximum` bound a number, ends included.
- `choices` holds the values that a text setting can take.

The learner checks the values in the stage's code against the same limits.
It fills in the default of each listed setting that the stage leaves out,
so the constructor can always read a listed setting with `build.settings.at(name)`.

An override to a value that the stage doesn't already use starts a new segment.

A setting that isn't listed still works from the stage's code, but the add-on has to check it itself.
List only the few settings worth comparing, which keeps the picker short.

## Metrics

To report a metric, collect it in two steps:

1. In `Loss`, add to running totals held in device tensors.
1. In `FinishUpdate`, read the totals and write them to the report.
   The learner calls it after the update's last optimizer step.

```cpp
torch::Tensor Loss(const RocketForge::TrainingRows& rows) override {
	// ...
	_errorTotal.add_(error.detach().sum());
	_rowTotal.add_(rows.valid.sum());
	return error.sum() / rows.validCount * _coefficient;
}

void FinishUpdate(RocketForge::Report& report) override {
	report["Add-Ons/Return Probe Loss"] = (_errorTotal / _rowTotal.clamp_min(1)).item<double>();
	_errorTotal.zero_();
	_rowTotal.zero_();
}
```

Don't read the totals in `Loss`, because reading a tensor's value there breaks [CUDA graphs](#cuda-graphs).
Metrics in the report go to W&B with the trainer's own.

## Reduced precision

When the stage trains in FP16 or BF16, `Loss` runs under CUDA autocast.
A head's layers then run in 16 bits, and a shared head's `features` are 16-bit too.
Without a shared head, `features` are the 32-bit observations.

Convert a head's output with `.to(torch::kFloat)` before you square or sum it, as the example does.
A 16-bit square overflows long before a 32-bit one.

The learner scales the FP16 loss and unscales the heads' gradients itself.

## CUDA graphs

On CUDA, the update normally records its work once as CUDA graphs and then replays them, which is much of its speed.
An add-on takes part only if its `SupportsCapture()` returns true.
The default is false, and one add-on that returns false makes every update of the stage run without graphs.
The log names that add-on once.

Get the add-on working first, and then turn on support:

1. Make `Loss`, and `PolicyLoss` if the add-on has one, follow the rules in this section.
1. Return true from `SupportsCapture()`.
1. Check the result:

   ```text
   ForgeConsoleTrainer check-graphs --agent <agent> --stage <stage>
   ```

[`check-graphs`](../CLI/ConsoleTrainer.md#check-graphs) trains the stage on the same rollouts with and without graphs,
and names each network and each metric that ends up different.
Don't skip the check: an add-on that breaks a rule can train on stale numbers without any error.

The rules exist because the C++ in a recorded function runs only while a graph is being recorded.
That happens a few times at the start of training, and again whenever the batch layout changes.
Every other pass replays only the device work.
Inside `Loss` and `PolicyLoss`:

- Don't read a tensor's values on the host: no `item()`, no `cpu()`, no printing.
- Don't branch on a tensor's values, and don't change what the loss does from one call to the next.
- Keep running totals in device tensors updated in place, not in C++ variables.

`RolloutValues`, `RolloutRewards`, `PrepareRollout`, and `FinishUpdate` are never recorded, so the rules don't apply to them.

A recorded add-on runs the way RocketForge's own losses do, so it costs only what its device work costs.

## Networks

`build.addHead(name, head)` creates a network that the add-on trains.
It returns a reference that stays valid for the add-on's lifetime.
`TrainingHeadConfig` sets the head's input and output widths, hidden layers, activation, learning rate, and gradient clip.

The learner steps the head after every batch, at the head's own learning rate.
The policy and critic schedules, and warm start, don't change that rate.
The optimizer is Adam, unless `customOptimizer` names an [optimizer of the bot's own](CustomOptimizers.md).

### What a head reads

A head usually reads `rows.features`, which is what the policy reads.
With a shared head, those are the shared head's output.
Without one, they are the raw observations.

A head can also read the observations directly.
Set `readsObservations` and give the head `build.obsWidth` inputs.
It then standardizes the observations inside itself, as the policy does.

A head can have an encoder in front of its layers: the stock one in `encoder`, or a bot's own in `customEncoder` ([Custom encoders](CustomEncoders.md)).

If a loss needs the policy's own hidden features and there's no shared head,
run the policy's trunk in the loss with `rows.networks.Policy().ForwardTrunk(rows.obs)`.
This costs a second pass through those layers.

### Modules

When layers and an encoder can't describe a network, write it as a torch module:

```cpp
_forward = std::make_shared<ForwardModel>(build.obsWidth, build.actions);
build.addModule("forward", _forward, {.learningRate = 3e-4f});
```

The learner moves the module to its device, trains it, and saves it as it does a head, buffers included.
The add-on runs the module itself.

The rest of this section applies to heads and modules alike.

### Frozen networks

A learning rate of zero keeps a head or module as it was built, which is how to hold a fixed random network.

The shared head trains at the lower of the policy's and the critic's learning rates, or at the policy's in a stage without a critic.
On a model whose policy and critic rates are both zero, an add-on therefore trains only its own heads.
The update still runs the shared head for the add-on.

### Names and checkpoints

Every checkpoint saves a head as `ADDON_<ADD-ON>_<NAME>.lt`, in upper case.
Its optimizer state is beside it in `ADDON_<ADD-ON>_<NAME>_OPTIM.lt`.

Because both names are part of the file name:

- The add-on's name and the head's name can hold only letters, digits, `_`, and `-`.
- The learner refuses a head whose file name another model already has, ignoring case.
- The learner refuses a head name that ends in `_optim`.

A checkpoint saved before the add-on was turned on has no file for the head.
Loading it leaves the head's weights as they are, which on a new run are its initial weights.

A checkpoint can't be loaded into a head with a different layout.
When a head's widths or layers change, in the code or through a setting, give the head a new name so that it starts fresh.

## Saved state

An add-on can learn something outside its networks, such as a running average or a step counter.
To save such a tensor with every checkpoint, pass it to `build.addState(name, tensor)`.

```cpp
_rewardScale = torch::ones({}, torch::TensorOptions().device(build.device));
build.addState("reward_scale", _rewardScale);
```

Loading a checkpoint writes the saved values into the same tensor.
Update the tensor in place (`copy_`, `lerp_`, `add_`), and never assign another tensor to it.

A checkpoint without the state leaves the tensor as it is.
A state saved with another shape or type can't be loaded, so give the state a new name when either changes.

If the add-on keeps anything else from earlier rollouts, such as the rows of the last few, drop it in `OnCheckpointLoaded()`.
The learner calls that function after every load.
`check-graphs` loads a checkpoint before each of its runs, so anything you don't drop leaks from one run into the next.

## Rollout hooks

A *rollout* is the data that one iteration collects.
When a loss needs more than a rollout already stores, use the rollout hooks.
All of them are optional, and they run in this order in each iteration:

1. **Collection** reads the add-on's [labels](#labels) on every step.
1. **`RolloutValues`** computes [values](#values) for the finished rollout, usually with a head.
1. **`RolloutRewards`** adds [rewards](#rewards).
1. The learner computes the critic's targets and the advantages, and then makes RocketForge's own changes to the advantages.
1. **`PrepareRollout`** [reads the whole rollout](#prepare-the-rollout), and can change the advantages, choose which rows train, and store columns for the loss.
1. The update calls `Loss` for each pass, and `FinishUpdate` at the end.

For the fields that `RolloutRewards` and `PrepareRollout` receive, see [What the rollout hooks receive](#what-the-rollout-hooks-receive).

### Labels

A label is a number that collection reads from each player on every step.
Declare it in the constructor with `build.addLabel(name, read)`:

```cpp
build.addLabel("goal_value", [](const RLGC::Player& player, const RLGC::GameState& state, std::optional<RocketSim::Team> concedingTeam) {
	if (!concedingTeam)
		return 0.f;

	const float value = GoalValue(state);
	return player.team == *concedingTeam ? -value : value;
});
```

- `concedingTeam` is set only on the step a goal is recorded, and the state is the one after that step.
- Collection threads call the function for different arenas at the same time, so it must not change anything outside its own result.
- The learner refuses a label without a name or a function, and a name that the add-on declares twice.
  Two add-ons can use the same label name.

An add-on that declares no label adds no work to collection's steps.

### Values

`RolloutValues(rows)` returns what the add-on needs to know about each row of a finished rollout, usually a head's prediction.
Return a tensor shaped `[rows]` or `[rows, k]`, which the learner converts to FP32.

The learner calls the function while it computes the critic's own values, without gradients.
It calls it several times for one rollout: once for each chunk of rows, and again for the observations that follow truncated rows.
Return values from all of those calls, or from none.

- `rows.valueFeatures` holds the features that the critic already computed, so a head that reads them costs no second pass.
  See [The critic's features](#the-critics-features).
- `rows.obs` holds the observations, for a network of the add-on's own.

### Rewards

An add-on that returns true from `AddsRewards()` can add to the rollout's rewards.
The critic and the policy then both train on the sum.

`RolloutRewards(rows)` runs once per rollout.
Return one finite number per row, in the units of the stage's own weighted rewards.
The learner scales the sum as it scales any reward.

For example, a curiosity reward pays the bot for reaching situations that a network can't predict yet.
In `CuriosityReward`, `RolloutValues` returns the network's prediction error on each observation, and `RolloutRewards` turns those errors into rewards.

- When a stage has several such add-ons, `rows.rewards` includes what the earlier ones in the stage's list added.
- The learner reports the mean of what each add-on added as `Add-Ons/<add-on> Reward`.
  Reward metrics and reward analysis cover only the stage's own rewards.
- A stage with a [decomposed critic](../Concepts/CriticNetworks.md#the-decomposed-per-reward-critic) refuses such an add-on, because that critic splits the rewards by value head.

### Prepare the rollout

`PrepareRollout(rows)` runs once per rollout, on the CPU, before the update.
Use it for three things:

- **Change the advantages.** Replace `rows.advantages` with a tensor of the same shape.
- **Choose which rows train.** Set `rows.trains`. See [Choose which rows train](#choose-which-rows-train).
- **Store columns for the loss.** Set a tensor with one entry per row in `rows.columns`, under any name.
  `Loss` finds the pass's rows of it in `TrainingRows::columns`.

The learner refuses a column that doesn't have one entry per row, and advantages whose shape changed.
The error names the add-on.

Columns exist for one rollout: they aren't saved, and the next rollout's columns replace them.
Keep their names, shapes, and types the same between rollouts.
Changing any of them makes the update record its CUDA graphs again.

### Choose which rows train

To leave rows out of the update, set `rows.trains` in `PrepareRollout` to a tensor with one bool per row.
For example, an advantage filter trains only on the rows with the largest advantages.

A row marked false trains nothing: not the policy, the critics, or any add-on's `Loss`.
The batch size stays the same, so fewer rows make the update faster, and can also mean fewer optimizer steps.

- When several add-ons choose rows, a row trains only if all of them keep it.
- The choice doesn't change the value targets or advantages of the rows that are kept.
  If the stage turns on `policyUpdate.normalizeAdvantages`, each batch normalizes over its kept rows only.
- Metrics that the update measures, such as `Policy/Entropy`, describe the kept rows only.
- In a [custom training algorithm](CustomAlgorithms.md), `update.Shuffle()` and `update.Rollout()` return only the kept rows.

Keep about the same number of rows in each rollout, because a large change makes the update record its CUDA graphs again.
The learner refuses a `trains` that isn't one bool per row, or that leaves no row to train on.

### The critic's features

A head can read what the critic's own heads read, called the *value features*.
In a critic with a [trunk](LearnerConfiguration.md#critic-trunk), those are the output of the layers that its heads share.
In any other critic, they are the critic's own input, which is `features`.

To use them in a loss:

1. If the head should share the trunk with the critic, set `learnerConfig.PPO().shareCriticTrunk = true` in the stage.
   A stage with a goal critic already has a trunk.
1. Return true from `ReadsValueFeatures()`.
1. Give the head `build.valueFeatureWidth` inputs.
1. Read `rows.valueFeatures` in `Loss`.

The features carry their graph, so the head's loss also trains the trunk, at the critic's learning rate.
`RolloutValues` reads the same features, without gradients.

If the add-on can't work without a trunk, check `build.criticTrunk` in the constructor and refuse to run when it's false.

## Write your own goal critic

An add-on can do everything RocketForge's goal critic does, with goals worth what the add-on says.
`GoalValueCritic` in `ForgeTrainingTests/TrainingAddOn/` is the full example.
It combines the rollout hooks:

1. A label records the value of each goal.
   The two teams' values of one goal must sum to zero, because the goal advantage is made zero-sum between the teams.
1. A head reads the value features, and `RolloutValues` returns its predictions.
1. `PrepareRollout` turns the predictions into the head's targets, and adds the goal advantage.
1. `Loss` trains the head on those targets.

To use it in place of RocketForge's goal critic, turn that one off and keep the critic's trunk:

```cpp
auto& ppo = learnerConfig.PPO();
ppo.useGoalCritic = false;
ppo.shareCriticTrunk = true;
ppo.addOns = {{"ExampleGoalValue", {{"goalValue", 2.0}}}};
```

The add-on's head then sits where RocketForge's goal head sat, and the tests check that it trains the same.
Without `shareCriticTrunk` the critic has no trunk, so the head reads what the critic reads and needs hidden layers of its own.

You don't have to write the math yourself, because RocketForge's own is public:

- `RocketForge::GoalCriticRows` and `RocketForge::PrepareGoalCritic` (`RocketForgeLearner/AddOns/GoalCritic/GoalAdvantages.h`) are the goal critic's rollout step.
  `PrepareGoalCritic` writes its metrics as `Goal Critic/...`.
  Pass it a scratch `Report` and copy them under your own names, as the example does.
- `RocketForge::GAE::Compute` (`RocketForgeLearner/Advantages/GAE.h`) computes advantages, for an add-on that needs its own targets.

Both functions accept predictions shaped `[rows]` or `[rows, 1]`, including the predictions for truncated rows.
Both produce one target per row as a flat `[rows]` tensor.

## Replace the policy loss

An add-on that returns true from `ReplacesPolicyLoss()` trains the policy on its own `PolicyLoss(rows)` instead of the stage's objective.
This example is PPO's clipped objective:

```cpp
bool ReplacesPolicyLoss() const override { return true; }

torch::Tensor PolicyLoss(const RocketForge::TrainingRows& rows) override {
	const torch::Tensor ratio = (rows.logProbs - rows.rolloutLogProbs).exp();
	const torch::Tensor clipped = ratio.clamp(1 - _clipRange, 1 + _clipRange);

	return -torch::min(ratio * rows.advantages, clipped * rows.advantages);
}
```

Return one term per row, shaped `[rows]`.
Unlike in `Loss`, don't multiply by `valid`: the learner leaves out the padding rows and takes the mean itself.
`rows` holds the same fields as in `Loss`, except that `valueFeatures` is undefined.

- The learner still adds the entropy bonus, the Fisher penalty, and the other policy terms that the stage turns on.
  For a loss with its own entropy term, set `policyUpdate.entropyScale` to zero.
- The learner doesn't call `PolicyLoss` while the policy's learning rate is zero.
- Only one add-on of a stage can replace the policy loss.
- Leave the entropy controller off, as it is by default, because it measures the built-in objective's gradients.

A penalty on the full KL divergence needs the policy's probabilities from before the update.
Store them in `PrepareRollout` with `rows.columns["old_probs"] = rows.policyProbs()`,
and compare them with `rows.probs` in `PolicyLoss`.

`ClippedPolicyLoss` is the full example.
The tests check that it trains exactly the same weights as the built-in loss, on the CPU and in CUDA graphs, in every training precision.

## Replace the critic

An add-on can train its own value network and supply the advantages, in a stage without RocketForge's critic.
`OwnValueCritic` is the full example, and the tests check that it trains a stage as the built-in critic does.

1. Turn the built-in critic off in the stage by setting `critic.networkCount` to 0:

   ```cpp
   learnerConfig.critic.networkCount = 0;
   learnerConfig.PPO().useGoalCritic = false;
   learnerConfig.PPO().addOns = {{"ExampleValueCritic"}};
   ```

1. Value each rollout with the add-on's own network in `RolloutValues`.
1. Replace `rows.advantages` in `PrepareRollout`, and store the value network's targets:

   ```cpp
   void PrepareRollout(RocketForge::RolloutRows& rows) override {
   	torch::Tensor advantages, targets, returns;
   	float clippedShare;
   	RocketForge::GAE::Compute(
   		rows.rewards, rows.terminals, rows.values, rows.truncValues,
   		advantages, targets, returns, clippedShare,
   		_gamma, _lambda, rows.returnScale, _rewardClipRange
   	);
   	rows.advantages = advantages;
   	rows.columns["targets"] = targets;
   }
   ```

   `build.gaeGamma`, `build.gaeLambda`, and `build.rewardClipRange` hold the stage's settings for these arguments.
   A clip range of 0 means no clipping, and it's what you get when the stage doesn't standardize returns.
1. Train the network on `rows.columns` in `Loss`.

Features that build on the critic need the built-in one.
The learner refuses a stage without a critic that uses any of the following, and names the one to turn off:

- the goal critic
- HL-Gauss
- the decomposed critic
- self-imitation
- the critic trunk
- reach encoder coupling
- the critic's own target lambda

Without a critic, every built-in value is zero.
If no add-on replaces the advantages, each one is a plain sum:
the step's scaled reward plus the rewards that follow, discounted by gamma times lambda.
The log says so once when training starts.

The learner measures its `Critic/` return, advantage, and value target metrics before it calls `PrepareRollout`.
In a stage without a critic they describe those plain sums, so report the add-on's own metrics under `Add-Ons/`.

## What is saved

The training setup records each add-on in the `Add-Ons` group, with its name and the settings that the stage gives it.
Both are part of the segment's setup hash, so a new segment starts when you add an add-on, remove one, or change a setting in the stage or with an override.
A stage without add-ons records nothing for them, so existing segments keep their hashes.

The setup doesn't record what the code chooses by itself.
Changing a default in `Settings()`, or a head's `customOptimizer`, doesn't start a new segment.
If you mean to vary something, make it a setting and give its value in the stage.

Checkpoints hold the add-on's networks, and its `addState` tensors in the file `ADDON_STATE.lt`.
Everything else that the add-on keeps, labels and columns included, isn't saved.

The add-on's code isn't saved either, so a program that trains the stage must be built with it.
The policy doesn't need the add-on to play: it loads without it in Model Benchmark and in RLBot.
An imported model doesn't include an add-on's networks or state.

## Limits

- Add-ons run only in PPO's update.
  A PPG stage has none.
- The hooks work inside PPO's loop over epochs and batches.
  To change the loop itself, [replace the update](CustomAlgorithms.md).
- A label is one number per player per step.
- An add-on can read whether the critic has a trunk, but only the stage can turn the trunk on, with `PPO().shareCriticTrunk`.
- RocketForge's own goal critic, reachability, and self-imitation are built in and don't run through this interface.

## What the loss receives

`TrainingRows` holds one pass of the update, for `Loss` and `PolicyLoss`.
Every tensor's first dimension is the pass's rows, padding rows included.

| Field | What it holds |
|---|---|
| `obs` | The observations the networks are given, `[rows, obsWidth]`, before any observation standardization. |
| `actions`, `actionMasks` | The actions the rollout took, and which actions were available. |
| `advantages` | The rollout's advantages, as the policy loss reads them. |
| `returns` | The value targets, as the critic's loss reads them: one per row, or one per value head for a decomposed critic. |
| `valid` | 1 for a row that trains and 0 for padding, as a float per row. |
| `validCount` | The valid rows of the whole optimizer batch. |
| `features` | What the policy reads: the shared head's output with its graph, or the observations when there's no shared head. |
| `probs`, `logProbs` | The policy's action probabilities, and the log probability of each taken action. |
| `entropies` | The policy's entropy on each row, normalized to at most 1 as the entropy bonus counts it. |
| `entropyScale` | Each row's entropy coefficient in this iteration. |
| `rolloutLogProbs` | The log probability each taken action had when the rollout took it. |
| `valueFeatures` | What the critic's heads read, with its graph. See [The critic's features](#the-critics-features). |
| `columns` | The per-row tensors that this add-on's `PrepareRollout` set, by name, cut to the pass's rows. |
| `networks` | The networks being trained, for a loss that runs part of one itself. |

- The networks standardize observations inside themselves.
  A head that reads `obs` gets them unstandardized unless it sets `readsObservations`.
- `returns` is present even while the critic's learning rate is zero.
- `probs`, `logProbs`, and `entropies` are undefined while the policy's learning rate is zero.
- `valueFeatures` is undefined unless an add-on of the stage returns true from `ReadsValueFeatures()`.
- `(logProbs - rolloutLogProbs).exp()` is PPO's probability ratio.

## What the rollout hooks receive

`PrepareRollout` receives a `RolloutRows`, with every field in the following table.
`RolloutRewards` receives a `RolloutRewardRows`, which lacks `returnScale`, `advantages`, `trains`, and `columns` because they don't exist at that point.

Both hold one entry per training row, in the order of the advantages: each car's rows together and in time order.

| Field | What it holds |
|---|---|
| `labels` | This add-on's labels by name, as float `[rows]`. |
| `terminals` | Each row's `RLGC::TerminalType`, as int8. |
| `arenaSteps` | A number that the rows of one arena on one step share, as int64. It pairs the two teams' rows of a step. |
| `orange` | 1 for a row of an orange car, as uint8. |
| `rewards` | Each row's total weighted reward, before any scaling, with what add-ons have added, as float. |
| `returnScale` | What the learner divided each reward by before clipping it. |
| `obs()`, `actions()`, `actionMasks()` | The rows' observations, the actions taken, and the actions that were available. |
| `logProbs()` | The policy's log probability of each taken action. |
| `policyProbs()` | The policy's probability of every action, `[rows, actions]`, before the update changes it. |
| `truncObs()` | The observations that follow truncated rows, in row order. Undefined when no row was truncated. |
| `values`, `truncValues` | What `RolloutValues` returned for the rows, and for the observations that follow truncated rows. Undefined when it returned nothing. |
| `advantages` | The policy's advantages. Replace the tensor to change them. |
| `trains` | Which rows train, as bool, with what earlier add-ons chose. Undefined trains every row. See [Choose which rows train](#choose-which-rows-train). |
| `columns` | Empty. Set tensors here for `Loss` to read. |
| `report` | The iteration's metrics. |

- The fields with parentheses are functions that gather their tensor when called, on the learner's device.
  An add-on that doesn't need one doesn't pay for it.
- Each call of `policyProbs()` runs the policy over the whole rollout, so call it once.
- The other tensors are on the CPU.
- A tensor can be the learner's own storage.
  Clone it before you change it in place or keep it for a later rollout.
