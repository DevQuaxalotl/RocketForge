# Custom training algorithms

A [training add-on](TrainingAddOns.md) can replace PPO's whole update with a training algorithm of the bot's own.
RocketForge still collects the rollouts, picks opponents, rates the policy, and saves checkpoints;
the add-on chooses what the networks train on, in which order, and with which losses.

Use it for a method that changes the loop over epochs and batches, trains in phases, or keeps rollouts to train on again.
For a different policy loss, critic, reward, or auxiliary task, the add-on's [smaller hooks](TrainingAddOns.md) are simpler and keep PPO's other features.

**This interface is experimental.**
It can still change between releases, so a bot that uses it might need edits when it moves to a newer RocketForge.

`ForgeTrainingTests/TrainingAddOn/` holds two complete examples, which the test suite trains with:

| Example | What it shows |
|---|---|
| `OwnPpoUpdate` | PPO itself. On a stage with the clipped objective it trains the same weights as the built-in update. |
| `PhasedUpdate` | Two kinds of steps, a value head of its own, and a second phase on rollouts it kept. |

## Write the update

The add-on returns true from `ReplacesUpdate()` and trains in `Update`, which runs once for each rollout.
This is PPO:

```cpp
#include <RocketForgeLearner/AddOns/Custom/TrainingAddOnRegistry.h>
#include <RocketForgeLearner/AddOns/Custom/TrainingUpdate.h>

namespace Example {
	class OwnPpo : public RocketForge::TrainingAddOn {
	public:
		explicit OwnPpo(const RocketForge::TrainingAddOnBuild& build) {}

		bool SupportsCapture() const override { return true; }

		bool ReplacesUpdate() const override { return true; }

		void Update(RocketForge::TrainingUpdate& update) override {
			const auto loss = [](const RocketForge::TrainingRows& rows) {
				const torch::Tensor ratio = (rows.logProbs - rows.rolloutLogProbs).exp();
				const torch::Tensor clipped = ratio.clamp(0.8, 1.2);
				const torch::Tensor terms = -torch::min(ratio * rows.advantages, clipped * rows.advantages);
				const torch::Tensor bonus = rows.entropies * rows.entropyScale;

				return ((terms - bonus) * rows.valid).sum() / rows.validCount;
			};

			for (int epoch = 0; epoch < 2; ++epoch)
				for (const RocketForge::UpdateBatch& batch : update.Shuffle())
					update.Step(batch, {.criticLoss = true}, loss);
		}
	};
}

REGISTER_TRAINING_ADDON("ExampleOwnPpo", Example::OwnPpo)
```

Everything else about the add-on works as [Training add-ons](TrainingAddOns.md) describes:
its settings, networks, saved state, labels, network rewards, and `PrepareRollout`, whose columns reach the loss as `rows.columns`.

## Turn it on in a stage

The built-in features that are part of PPO's update don't run in another one, so the stage turns them off.
Two of them are on by default:

```cpp
learnerConfig.PPO().addOns = {{"ExampleOwnPpo"}};
learnerConfig.PPO().useGoalCritic = false;
learnerConfig.policyUpdate.useFisherPenalty = false;
```

A stage that leaves one on stops when it starts, and the message lists every setting to turn off.

One add-on of a stage can replace the update, and no other can then replace the policy loss.
PPO's epochs and clip range don't apply; the update reads whichever of the stage's settings it needs from `update.Config()`.

## Steps

`update.Step(batch, step, loss)` takes one optimizer step.
It splits the batch into microbatches that fit in memory, runs `loss` on each, backpropagates, clips each network's gradients to its own limit,
and steps every network the loss reached with its own optimizer and learning rate.
It handles FP16's loss scale, and returns false when a gradient wasn't finite, which leaves the networks as they were.

`loss` is shown the same `TrainingRows` as [`Loss`](TrainingAddOns.md#what-the-loss-receives) and returns one number.
Multiply each row's term by `valid`, sum, and divide by `validCount`.

`step` says what else the step computes:

| Field | Meaning |
|---|---|
| `name` | Tells kinds of steps apart; `"main"` by default. Give each loss function a name of its own, and use the same few names in every iteration. |
| `policy` | Runs the policy for `rows.probs`, `logProbs`, and `entropies`. On by default; turn it off for a step that doesn't need them. |
| `valueFeatures` | Fills `rows.valueFeatures`. |
| `criticLoss` | Adds the stage's own critic loss, whichever kind of critic the stage trains. With a decomposed critic, the batch must come from `Shuffle`. |
| `addOnLosses` | Adds the `Loss` of every add-on of the stage, on a batch from `Shuffle`. Without it, other add-ons only take part in the rollout. |

A step can't change its flags under one name: a second kind of step needs a second name.

## Batches

- `update.Shuffle()` returns the rollout's rows in shuffled batches of the stage's batch size, or of the size you pass.
  Call it once for each pass over the rollout.
  It normalizes the advantages over each batch when the stage does.
- `update.Rollout()` returns a copy of the rollout's rows, to keep for later iterations.
- `update.MakeBatch(rows)` makes a batch of any rows you give it, with columns of your own.
  Its rows are shuffled, so put anything that belongs to a row in a column.
  It uses the advantages as they are, without normalizing them.
- `update.PolicyProbs(obs, actionMasks)` returns the current policy's probabilities without gradients, for a loss that compares with an earlier policy.

Kept rows stay on the training device, where a few large rollouts can fill its memory.
Move them to the CPU for a long history; `MakeBatch` moves them back.
They aren't saved with checkpoints, and `OnCheckpointLoaded()` has to clear them, because after a load they come from other networks.

Wiener Adam, the default optimizer of the policy, estimates the gradient's noise from rows that are trained on for the first time, and HL-Gauss measures its handoff on them.
`Shuffle` marks its first pass as fresh and `MakeBatch` marks nothing, so set `rows.fresh = true` for a batch of new rows that you made yourself.
If your update takes a different number of steps on each batch than PPO's epochs, set `learnerConfig.training.optimizer.wiener.stepsPerMeasurement` to that number.

An update can also run its own backward passes on `update.Networks()` and then call `update.ApplyGradients()`, for a method that `Step` can't express.
Call it before the next `Step`, which refuses to start while such gradients are there.
Those steps never run in a CUDA graph.

## CUDA graphs

With `SupportsCapture()` returning true, the first step under a name runs normally, the second records its GPU work, and later ones replay it,
as in the built-in update.
The [rules for a recorded loss](TrainingAddOns.md#cuda-graphs) apply to every function you pass to `Step`, and two of them matter most here:

- Steps with one name replay one recording, so a different loss under the same name silently trains on the first one.
- A number that changes during training, such as a coefficient on a schedule, has to be a tensor that you update in place.
  `rows.entropyScale` already is one.

A step is recorded again when its batches change shape, so keep the batches of one name alike:
give steps on `Shuffle`'s batches and on `MakeBatch`'s different names, and make batches of a steady size.

Check the stage with [`check-graphs`](../CLI/ConsoleTrainer.md#check-graphs) once `SupportsCapture()` returns true.

## Metrics

RocketForge reports the policy's entropy and KL divergence, the critic's loss, how far each network moved, and skipped steps.
Add your own through `update.Metrics()`, or in `FinishUpdate`.

## Limits

- The policy is still one network that gives the probability of each action, with no memory between steps, because play and collection need it to be.
- Every iteration collects a new rollout. An update can train on it any number of times, including none.
- PPG stages can't use one.
