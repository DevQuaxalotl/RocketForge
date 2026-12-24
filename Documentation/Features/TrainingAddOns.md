# Training add-ons

A training add-on is a bot's own addition to PPO training: a loss term, and any networks it trains for that loss.
It can also record a number of its own for each player on every step of collection,
value each finished rollout with its own head, add rewards that come from its networks, and change the advantages before the update.
And it can take the place of the policy loss, of the critic, or of [the whole update](CustomAlgorithms.md).
RocketForge ships several features of this kind, such as the goal critic and the reachability heads.
A bot can bring its own, written in the bot's training plan and registered by name,
so a training method that belongs to one bot never has to be added to RocketForge.

`ForgeTrainingTests/TrainingAddOn/` holds complete working examples, which the test suite trains with:

| Example | What it shows |
|---|---|
| `ReturnProbe` | An auxiliary loss. |
| `GoalValueCritic` | A goal critic written as an add-on. |
| `ClippedPolicyLoss` | PPO's policy loss, written as a replacement for the built-in one. |
| `OwnValueCritic` | A critic in place of the built-in one. |
| `CuriosityReward` | A reward that comes from a network. |

## Write the add-on

An add-on derives from `RocketForge::TrainingAddOn` (`RocketForgeLearner/AddOns/Custom/TrainingAddOn.h`)
and has a constructor that takes a `const RocketForge::TrainingAddOnBuild&`.
Put it in `<Name>TrainingPlan/src/`, which the trainer builds and the RLBot runner doesn't.
RocketForge's git repository ignores `Bots/*/`, so your add-on stays private unless you publish the bot.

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

- `Settings`, optional, lists the settings that overrides can change; see [Settings](#settings).
- The constructor reads the add-on's settings and asks for its heads.
  Throw `std::invalid_argument` for settings the add-on can't use;
  a setting read as the wrong type is reported the same way.
  The build's references are valid only during the constructor, so copy what the add-on keeps.
- `Loss` runs once for each pass of the update and returns the term those rows add to the loss:
  a single number (a 0-dim tensor), or an undefined tensor for none.
  The learner adds it to the policy and critic losses and backpropagates them together,
  so the term trains whatever it was computed from: the add-on's heads, the shared head through `features`, the policy through `probs`.
  The scale of the term is the add-on's own, so apply any coefficient inside `Loss`.
- `FinishUpdate`, optional, runs after the update's last optimizer step.
  Read metrics off the device there and write them to the report; see [Metrics](#metrics).

The example assumes the usual critic with one value head.
With a decomposed critic, `returns` has a column for each value head.

The registered name is persisted: saved setups name the add-on by it, and its heads' files carry it.
Renaming it starts a new segment for existing models, with new heads.

## Turn it on in a stage

A stage lists the add-ons it trains with, each with a JSON object of settings that only the add-on reads.

```cpp
learnerConfig.PPO().addOns = {
	{"ExampleReturnProbe", {{"coefficient", 0.25}}},
};
```

Losses are added in the order listed, after RocketForge's own.
The learner refuses a name that isn't registered, listing the ones the program holds, and a name listed twice.

## Settings

A public static `Settings()` on the add-on's class lists the settings that can change without editing the stage.

```cpp
static std::vector<RocketForge::TunableSetting> Settings() {
	return {
		{.name = "coefficient", .defaultValue = 0.5f, .minimum = 0},
		{.name = "hidden", .defaultValue = 64, .minimum = 1},
		{.name = "target", .defaultValue = "returns", .choices = {"returns", "advantages"}},
	};
}
```

Each listed setting is a parameter override of the stages that train with the add-on, in the group `Add-Ons`, named `<add-on>/<setting>`.
The GUI's override picker shows it for those stages only, with the value the stage uses, so a param test can compare several.
On the command line it is `--override "Add-Ons/ExampleReturnProbe/coefficient=0.25"`.

- The type of `defaultValue` is the setting's type: `true` or `false`, an integer, a number, or text.
  Write a number that isn't whole by nature with a decimal point, since `1` lists an integer.
- `minimum` and `maximum` bound a number, ends included, and `choices` holds the values a text setting takes.
- The learner checks a stage's own values the same way, and fills in the default of each listed setting the stage leaves out.
  So the constructor can read a listed setting with `build.settings.at(name)`.
- An override to the value the stage already uses changes nothing, and any other value starts a new segment.
- A setting that isn't listed still works from the stage's code, and the add-on checks it itself.
  List the few settings worth comparing and leave out the rest, which keeps the picker short.

## What the loss is shown

`TrainingRows` holds one pass of the update.
Every tensor's first dimension is the pass's rows, which include padding rows.

| Field | What it holds |
|---|---|
| `obs` | The observations the networks are given, `[rows, obsWidth]`. The networks apply observation standardization inside themselves, so a head that reads `obs` directly sees it unstandardized. |
| `actions`, `actionMasks` | The actions the rollout took, and which actions were available. |
| `advantages` | The rollout's advantages, as the policy loss reads them. |
| `returns` | The value targets, as the critic's loss reads them: one per row, or one per value head for a decomposed critic. Present even while the critic's learning rate is zero. |
| `valid` | 1 for a row that trains and 0 for padding, as a float per row. |
| `validCount` | The valid rows of the whole optimizer batch. |
| `features` | What the policy reads: the shared head's output, or the observations when the networks have no shared head. The shared head's output carries its graph. |
| `probs`, `logProbs` | The policy's action probabilities and the log probability of each taken action. Undefined while the policy's learning rate is zero. |
| `entropies` | The policy's entropy on each row, normalized to at most 1 as the entropy bonus counts it. Undefined when `probs` is. |
| `entropyScale` | Each row's entropy coefficient in this iteration. |
| `rolloutLogProbs` | The log probability each taken action had when the rollout took it. `(logProbs - rolloutLogProbs).exp()` is PPO's probability ratio. |
| `valueFeatures` | What the critic's heads read, carrying its graph. Undefined unless an add-on of the stage returns true from `ReadsValueFeatures()`. See [Rollout hooks](#rollout-hooks). |
| `columns` | The per-row tensors this add-on's `PrepareRollout` set for the rollout, by name, cut to the pass's rows. |
| `networks` | The networks being trained, for a loss that runs part of one itself. |

A batch can be split into several passes to save memory, and their gradients accumulate before one optimizer step.
Multiply each row's term by `valid`, sum, and divide by `validCount`, as the example does, so the passes of a batch add up to the batch's mean.

Without a shared head, `features` are the raw observations.
A loss that wants the policy's own hidden features then runs the policy's trunk itself, with `rows.networks.Policy().ForwardTrunk(rows.obs)`,
which costs a second pass through those layers.

With a shared head, the update runs it for the add-on even while the policy's and the critic's learning rates are both zero.
The shared head trains at the lower of those two rates, or at the policy's in a stage without a critic,
so an add-on on a frozen model trains only its own heads.

The tensors belong to the update, so use them inside `Loss` and don't keep references to them.

## Rollout hooks

An add-on whose loss needs more than a rollout already stores has more hooks.
All of them are optional, and an add-on that declares no label adds no work to collection's steps.

**A label on every step.**
`build.addLabel(name, read)` in the constructor declares a number that collection reads from each player on every step.

```cpp
build.addLabel("goal_value", [](const RLGC::Player& player, const RLGC::GameState& state, std::optional<RocketSim::Team> concedingTeam) {
	if (!concedingTeam)
		return 0.f;

	const float value = GoalValue(state);
	return player.team == *concedingTeam ? -value : value;
});
```

- `concedingTeam` is set only on the step a goal is recorded, and the state is the one after that step.
- Collection threads call the function for different arenas at the same time, so it changes nothing outside its own result.
- The learner refuses a label without a name or a function, and a name the add-on declares twice.
  Two add-ons can use the same label name.

**Values of each rollout.**
`RolloutValues(rows)` returns what the add-on wants to know about each row of a finished rollout, usually a head's prediction.
The learner calls it during the rollout's value inference.
`rows.valueFeatures` holds the features the critic's own forward just computed, so a head that reads them costs no second pass,
and `rows.obs` holds the observations, for a network of the add-on's own.
It runs without gradients, in chunks of rows, and once more for the observations that follow truncated rows.
Return `[rows]` or `[rows, k]`; the learner converts the result to FP32.

**Rewards of each rollout.**
An add-on that returns true from `AddsRewards()` can add to the rollout's rewards.
`RolloutRewards(rows)` runs once per rollout, after `RolloutValues` and before the critic's targets and the advantages, so the critic and the policy both train on the sum.
Return one finite number per row, in the units of the stage's own weighted rewards; the learner scales the sum as it scales any reward.
`rows` has the fields of the table below except `returnScale`, `advantages` and `columns`, which don't exist yet.
With several such add-ons, each one's `rows.rewards` includes what the ones before it in the stage's list added.
The learner reports the mean of what each one added as `Add-Ons/<add-on> Reward`.

A curiosity reward fits here: `RolloutValues` returns the error of a network that learns to predict something about each observation,
and `RolloutRewards` turns those errors into rewards, as `CuriosityReward` does.
Reward metrics and reward analysis cover the stage's own rewards only.
A stage with a [decomposed critic](../Concepts/CriticNetworks.md#the-decomposed-per-reward-critic) refuses such an add-on, because its rewards are split by value head.

**A step on each finished rollout.**
`PrepareRollout(rows)` runs once per rollout on the CPU, after the critic's advantages and RocketForge's own changes to them, and before the update.
`RolloutRows` holds one entry per training row, in the order of the advantages: each car's rows together and in time order.

| Field | What it holds |
|---|---|
| `labels` | This add-on's labels by name, as float `[rows]`. |
| `terminals` | Each row's `RLGC::TerminalType`, as int8. |
| `arenaSteps` | A number that the rows of one arena on one step share, as int64. It pairs the two teams' rows of a step. |
| `orange` | 1 for a row of an orange car, as uint8. |
| `rewards` | Each row's total weighted reward, before any scaling, with what add-ons have added, as float. |
| `returnScale` | What the learner divided each reward by before clipping it. |
| `obs()`, `actions()`, `actionMasks()`, `logProbs()` | The rows' observations, the actions taken, the actions that were available, and the policy's log probability of each taken action. |
| `policyProbs()` | The policy's probability of every action, `[rows, actions]`, before the update changes it. Each call runs the policy over the whole rollout, so call it once. |
| `truncObs()` | The observations that follow truncated rows, in row order. Undefined when no row was truncated. |
| `values`, `truncValues` | What `RolloutValues` returned for the rows, and for the observations that follow truncated rows. Undefined when it returned nothing. |
| `advantages` | The policy's advantages. Replace the tensor to change them, keeping its shape. |
| `columns` | Empty. Set a tensor with one entry per row under any name, and `Loss` finds the pass's rows of it in `TrainingRows::columns`. |
| `report` | The iteration's metrics. |

The fields with parentheses are functions that gather their tensor when called, on the learner's device, so an add-on that doesn't need one doesn't pay for it.
The other tensors are on the CPU.
A tensor can be the learner's own storage, so clone one before changing it in place or keeping it for a later rollout.

Columns exist for one rollout: they aren't saved, and the next rollout's replace them.
Keep the column names, shapes and types stable between rollouts to reuse CUDA graphs.
Changing any of them makes the update record its graphs again.
The learner refuses a column that doesn't have one entry per row, and advantages whose shape changed, naming the add-on.

**The critic's features.**
An add-on that returns true from `ReadsValueFeatures()` is given `TrainingRows::valueFeatures` in `Loss`: the same features `RolloutValues` reads, with their graph.
`build.valueFeatureWidth` is their width.
They are the output of the critic's trunk when the stage's critic has one, and otherwise what the critic itself reads, which is `features`.

A stage gives its critic a [trunk](LearnerConfiguration.md#critic-trunk) with `learnerConfig.PPO().shareCriticTrunk = true`, and the goal critic always does.
A head the add-on builds on `valueFeatures` then shares the trunk with the critic, and its loss trains the trunk at the critic's learning rate.
`build.criticTrunk` says whether the stage has one, for an add-on that refuses to run without it.

### A goal critic of the bot's own

`GoalValueCritic` in `ForgeTrainingTests/TrainingAddOn/` does every step RocketForge's goal critic does, with a goal worth what the add-on says:
the label above, a head on `valueFeatures`, `RolloutValues` from that head, and a `PrepareRollout` that turns the values into the head's targets and adds the goal advantage.
The two teams' values of one goal must sum to zero, since the goal advantage is made zero-sum between the teams.

The math is RocketForge's own, made public for this:

- `RocketForge::GoalCriticRows` and `RocketForge::PrepareGoalCritic` (`RocketForgeLearner/AddOns/GoalCritic/GoalAdvantages.h`) are the goal critic's rollout step.
  `PrepareGoalCritic` writes its metrics as `Goal Critic/...`, so hand it a scratch `Report` and copy them under your own names, as the example does.
- `RocketForge::GAE::Compute` (`RocketForgeLearner/Advantages/GAE.h`) is the advantage estimator, for an add-on that needs its own targets.

Both functions accept scalar predictions shaped `[rows]` or `[rows, 1]`, including the predictions for truncated rows.
Both produce one target per row as a flat `[rows]` tensor.

To train with the bot's goal value in place of RocketForge's, turn RocketForge's goal critic off and keep the critic's trunk:

```cpp
auto& ppo = learnerConfig.PPO();
ppo.useGoalCritic = false;
ppo.shareCriticTrunk = true;
ppo.addOns = {{"ExampleGoalValue", {{"goalValue", 2.0}}}};
```

The add-on's head then sits where RocketForge's goal head sat, and the tests check that it trains the same.
Without `shareCriticTrunk` the critic has no trunk, so the head reads what the critic reads and needs hidden layers of its own.

## Replacing the policy loss

An add-on that returns true from `ReplacesPolicyLoss()` trains the policy on its own `PolicyLoss(rows)` in place of the stage's objective.

```cpp
bool ReplacesPolicyLoss() const override { return true; }

torch::Tensor PolicyLoss(const RocketForge::TrainingRows& rows) override {
	const torch::Tensor ratio = (rows.logProbs - rows.rolloutLogProbs).exp();
	const torch::Tensor clipped = ratio.clamp(1 - _clipRange, 1 + _clipRange);

	return -torch::min(ratio * rows.advantages, clipped * rows.advantages);
}
```

- Return one term per row, `[rows]`.
  The learner leaves out the padding rows and takes the mean, so don't multiply by `valid` here.
- `rows` is what `Loss` is shown, except that `valueFeatures` is undefined.
- The entropy bonus, the Fisher penalty and the other policy terms a stage turns on are still added.
  Set `policyUpdate.entropyScale` to zero for a loss that brings its own entropy term.
- `PolicyLoss` isn't called while the policy's learning rate is zero.
- One add-on of a stage can replace the policy loss.
- The entropy controller measures the built-in objective's gradients, so the stage has to leave it off, as it is by default.

For a penalty on the full KL divergence, store the policy's probabilities in `PrepareRollout` with `rows.columns["old_probs"] = rows.policyProbs()`,
and compare them with `rows.probs` in `PolicyLoss`.

`ClippedPolicyLoss` is PPO's clipped objective written this way.
The tests check that it trains exactly the same weights as the built-in one, on the CPU and in CUDA graphs, in every training precision.

## Replacing the critic

A stage with `critic.networkCount = 0` trains without RocketForge's critic, and an add-on supplies the advantages:

```cpp
learnerConfig.critic.networkCount = 0;
learnerConfig.PPO().useGoalCritic = false;
learnerConfig.PPO().addOns = {{"ExampleValueCritic"}};
```

The add-on trains whatever value network it likes, values each rollout with it in `RolloutValues`, and replaces `rows.advantages` in `PrepareRollout`:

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

`build.gaeGamma`, `build.gaeLambda` and `build.rewardClipRange` are the stage's settings for it.
The clip range is 0, which means no clipping, when the stage doesn't standardize returns.
`OwnValueCritic` is the whole example, and the tests check that it trains a stage as the built-in critic does.

Without a critic every built-in value is zero.
If no add-on replaces the advantages, they are the sums of each step's scaled reward and those that follow, discounted by gamma times lambda,
and the log says so once when training starts.
The learner measures its `Critic/` return, advantage and value target metrics before the add-on's `PrepareRollout`,
so in such a stage they describe those sums; report the add-on's own under `Add-Ons/`.
The features that build on the critic need one, and the stage is refused with the name of the one to turn off:
the goal critic, HL-Gauss, the decomposed critic, self-imitation, the critic trunk, reach encoder coupling and the critic's own target lambda.

## Networks

`build.addHead(name, head)` creates a network that the add-on trains and returns a reference that stays valid for the add-on's lifetime.
`TrainingHeadConfig` sets its input and output widths, its hidden layers, its activation, its learning rate and its gradient clip.

A head can read the observations instead of the networks' features.
Set `readsObservations` and give it `build.obsWidth` inputs, and it standardizes them inside itself as the policy does.
It can also have an encoder of its own in front of its layers, the stock one in `encoder` or a bot's in `customEncoder` ([Custom encoders](CustomEncoders.md)).

A network that layers and an encoder can't describe is a torch module of the add-on's own:

```cpp
_forward = std::make_shared<ForwardModel>(build.obsWidth, build.actions);
build.addModule("forward", _forward, {.learningRate = 3e-4f});
```

The learner moves the module to its device, trains it and saves it as it does a head, buffers included, and the add-on runs it itself.
A learning rate of zero keeps a module or a head as it was built, which is how to hold a fixed random network.
The rules below hold for both.

- The learner steps the head after every batch, at the head's own rate, with Adam or with the [optimizer of the bot's own](CustomOptimizers.md) that `customOptimizer` names.
  The policy and critic schedules, and warm start, don't change that rate.
- The head is saved in every checkpoint as `ADDON_<ADD-ON>_<NAME>.lt`, in upper case, with its optimizer state beside it as `..._OPTIM.lt`.
  The add-on's name and the head's go into that file name, so both keep to letters, digits, `_` and `-`.
  The learner refuses a head whose file another model already has, which is compared without regard to case,
  and a head name that ends in `_optim`.
- A checkpoint saved before the add-on was turned on has no file for the head.
  Loading it leaves the head's weights as they are, which on a new run are its initial weights.
- A checkpoint can't be loaded into a head with a different layout.
  When a head's widths or layers change, in the code or through a setting, give the head a new name so it starts fresh.

## Saved state

`build.addState(name, tensor)` saves a tensor with every checkpoint, for what an add-on learns outside its networks, such as a running average or a step counter.

```cpp
_rewardScale = torch::ones({}, torch::TensorOptions().device(build.device));
build.addState("reward_scale", _rewardScale);
```

Loading a checkpoint writes the saved values into the same tensor, so update it in place (`copy_`, `lerp_`, `add_`) and never assign another to it.
A checkpoint without the state leaves the tensor as it is.
One saved with another shape or type can't be loaded, so give the state a new name when that changes.

An add-on that keeps anything else from earlier rollouts, such as the rows of the last few, drops it in `OnCheckpointLoaded()`.
That runs after every load, and `check-graphs` loads a checkpoint before each of its runs, so what is kept would leak from one run into the next.

## Reduced precision

When the stage trains in FP16 or BF16, `Loss` runs under CUDA autocast:
a shared head's `features` are 16-bit, and a head's layers run in 16 bits.
Without a shared head, `features` are the 32-bit observations.
Convert a head's output with `.to(torch::kFloat)` before squaring or summing it, as the example does,
because a 16-bit square overflows long before a 32-bit one.
The learner scales the FP16 loss and unscales the heads' gradients itself.

## CUDA graphs

On CUDA the update normally records its work as CUDA graphs once and replays them, which is much of its speed.
An add-on joins the recording only if its `SupportsCapture()` returns true; the default is false.
One add-on that returns false makes every update of the stage run without graphs, and the log names it once.
An add-on in the recording runs the way RocketForge's own losses do, so it costs what its device work costs.

A recorded `Loss` or `PolicyLoss` runs its C++ only while a graph is being recorded.
That happens a few times at the start of training and again whenever the batch layout changes;
every other pass replays only the device work.
So an add-on that supports capture must keep to these rules inside both:

- Don't read a tensor's values on the host: no `item()`, no `cpu()`, no printing.
- Don't branch on a tensor's values, and don't change what the loss does from one call to the next.
- Keep running totals in device tensors updated in place, not in C++ variables.

`RolloutValues`, `RolloutRewards` and `PrepareRollout` are never recorded, so these rules don't apply to them.
A column is copied into the recording's inputs before each replay, like the rollout's own rows.

An add-on that breaks one of them can train on stale numbers without any error, so check it once it returns true:

```text
ForgeConsoleTrainer check-graphs --agent <agent> --stage <stage>
```

[`check-graphs`](../CLI/ConsoleTrainer.md#check-graphs) trains the stage on the same rollouts with and without graphs,
and names each network and each metric that ends up different.

## Metrics

Accumulate what you want to report in device tensors inside `Loss`, and read them in `FinishUpdate`, which runs outside any recording.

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

Metrics in the report go to W&B with the trainer's own.

## What is saved

- The training setup records each add-on under the `Add-Ons` group, by its name, with its settings.
- The name and the settings are part of the segment's setup hash.
  Adding an add-on, removing one, or changing a setting starts a new segment.
  What the add-on's code chooses by itself, such as a head's `customOptimizer`, isn't recorded, so make it a setting if you mean to vary it.
- A stage without add-ons saves nothing for them, so existing segments keep their hashes.
- Checkpoints hold the add-on's networks and the tensors it passed to `addState`, which share the file `ADDON_STATE.lt`.
  Anything else it keeps starts again with each run.
- Labels and columns live for one rollout and are never saved.
- The add-on's code is not saved: a program that trains the stage must be built with it.

The policy an add-on helped train loads and plays without the add-on, in Model Benchmark and in RLBot.
An imported model copies a fixed list of files, which doesn't include an add-on's networks or state.

## Limits

- Add-ons run in PPO's update.
  A PPG stage has none.
- These hooks work inside PPO's update. An add-on that changes the loop over epochs and batches [replaces the update](CustomAlgorithms.md).
- A label is one number per player per step.
- The critic's trunk is the stage's setting (`PPO().shareCriticTrunk`); an add-on can read whether it is there, but can't turn it on.
- RocketForge's own goal critic, reachability and self-imitation are built in and don't run through this interface.
