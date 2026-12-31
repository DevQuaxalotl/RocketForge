# Learner configuration

The *learner* is the part of RocketForge that trains the networks.
Each training stage configures it through `learnerConfig`, and sets only what differs from the defaults.

This page covers:

- [How the settings are organized](#how-the-settings-are-organized) and the [common settings](#common-settings).
- Each optional feature with its own settings, such as [recent opponents](#recent-opponents-and-pfsp),
  the [goal critic](#goal-critic), and [schedules](#scheduled-hyperparameters).

The settings of the policy update have [a page of their own](PolicyUpdateSettings.md).
For the rest of a stage, see [Training stages](TrainingStages.md).

## How the settings are organized

Each part of the learner keeps its settings in its own member of `learnerConfig`:

| Member | What it configures |
|---|---|
| `compute` | How the update runs on the hardware, such as its precision. |
| `networks` | The networks, and how the policy picks actions. |
| `training` | The network groups and their optimizers. |
| `rollout` | The size of an iteration and its batches. |
| `advantages` | How rewards become training targets. |
| `critic` | The critic networks. |
| `obsStandardization` | Standardizing the observations. |
| `policyUpdate` | The policy's loss. |
| `opponents` | Playing against earlier versions and static opponents. |
| `skillTracker` | Skill tests. |

Settings that belong to one algorithm are behind `learnerConfig.PPO()`.
If the stage calls `learnerConfig.UsePPG()`, they're behind `learnerConfig.PPG()` instead.
Asking for the settings of the other algorithm stops with a message that names the stage's algorithm.
`UsePPO()` and `UsePPG()` change only the algorithm's settings, so you can call them before or after you set anything else.

### Turn a feature on or off

Most optional features turn on or off by assigning `true` or `false`.
For example, this line turns on self-imitation learning:

```cpp
learnerConfig.PPO().useSelfImitation = true;
```

ExampleBot sets its features under **Popular Features** in
[ExampleTrainingPlan.cpp](../../Bots/ExampleBot/ExampleTrainingPlan/src/ExampleTrainingPlan.cpp).
If you made your bot from ExampleBot, change them in the same place in your bot's plan.

Many settings also have an *override*: a name such as `Training / Goal Critic`
that sets the value for one queue row or [param test](ParamTesting.md) arm, without editing code.
This page writes an override as its group, a slash, and its name.

### Turn on a critic head for an existing segment

The goal critic, HL-Gauss, and the reachability heads are extra critic heads that PPO can train.
A segment that was trained without one of them keeps it off when you continue the segment,
even if the stage's code now turns the head on.
The log says so when this happens.

To train an existing segment with the head, do one of the following:

- Set the head's override to true.
- When ForgeGUI says that the setup changed, choose **Overwrite** or **Start New Segment**.

## Common settings

These are the `learnerConfig` fields that stages change most often, grouped by purpose.
The defaults are those of a new bot.
A bot from the first release keeps [that release's defaults](../Concepts/BehaviorVersions.md#what-each-version-does).

### Saving and self-play

| Field | Purpose |
|---|---|
| `tsPerSave` | Timesteps between checkpoints. |
| `savePolicyVersions` | Saves earlier versions of the policy to play against. |
| `tsPerVersion` | Timesteps between those versions. At least 1 when versions are saved. |
| `opponents.trainAgainstRecentVersions` | Trains against the saved versions. See [Recent opponents and PFSP](#recent-opponents-and-pfsp). |
| `opponents.trainAgainstRecentPercent` | Fraction of samples played against them. |
| `opponents.trainAgainstStaticPercent` | Fraction of samples played against static opponents. |

The other opponent settings are in `opponents` too.

### Skill tests

| Field | Purpose |
|---|---|
| `skillTracker.enabled` | Rates the bot against its own older versions, which the tracker saves itself. Usually off for the first stages. |
| `skillTracker.maxArenas` | Games that a skill test plays at once. Unset uses the training arena count, within 128 and 500. |

### The update

| Field | Purpose |
|---|---|
| `PPO().epochs` | Passes over each iteration's experience. Must be at least 1. |
| `advantages.gamma` | How far ahead rewards matter, `0.998` by default. |
| `policyUpdate.entropyScale` | Starting strength of the bonus for trying a variety of actions. See [Adaptive PPO entropy coefficient](PolicyUpdateSettings.md#adaptive-ppo-entropy-coefficient). |
| `policyUpdate.maskEntropy` | Normalizes entropy over the actions available in each state, instead of over every action. On by default. |
| `policyUpdate.normalizeAdvantages` | Normalizes advantages per batch. If you turn it on, rescale `policyUpdate.entropyScale` and `training.policy.gradClipNorm`. |
| `policyUpdate.policyObjective.mode` | The policy's loss. PPO uses [CISPO-positive](PolicyUpdateSettings.md#cispo-positive) by default; PPG always uses clipped PPO. |
| `policyUpdate.useFisherPenalty` | The [Fisher policy penalty](PolicyUpdateSettings.md#fisher-policy-penalty), on by default. |
| `PPO().useSelfImitation` | [Self-imitation](PolicyUpdateSettings.md#ppo-self-imitation) from the rollout, off by default. |
| `PPO().addOns` | The bot's own losses and auxiliary tasks, each a name with a JSON object of settings. Empty by default. See [Training add-ons](TrainingAddOns.md). |

`gamma` is the discount factor: a reward counts `gamma` times as much for each step that it lies in the future.
Rewards matter over a horizon of about `1 / (1 - gamma)` steps,
so 0.998 looks about 500 steps ahead, and 0.99 about 100.

### Critics

| Field | Purpose |
|---|---|
| `critic.networkCount` | The number of main [critic networks](#critic-networks). Unset uses one. |
| `PPO().useGoalCritic` | The [goal critic](#goal-critic), a value head trained on goals. On by default. |
| `PPO().shareCriticTrunk` | Shares a [trunk](#critic-trunk) between the critic networks without the goal critic. Off by default. |
| `critic.useHlGauss` | A [histogram head](#hl-gauss-main-value) for PPO's scalar critic. Off by default. |
| `PPO().useReachability` | The [reachability heads](#reachability-heads). Off by default. |

### Networks and observations

| Field | Purpose |
|---|---|
| `networks.inference` | How the policy picks actions: `temperature`, `minActionProbability`, `deterministic`, and `fp16`, which runs the policy in FP16 on CUDA. |
| `obsStandardization.enabled` | Standardizes the observations with running statistics. |

For dense networks, standardization covers the whole observation.
For entity networks, it covers the encoder's prefix.
The networks apply the statistics themselves, so a checkpoint plays the same in skill tests, benchmarks, exports, and RLBot.
You can't combine it with an encoder that uses `bigPadTokens`, such as ExampleBot's.

### Optimizers

| Field | Purpose |
|---|---|
| `training.policy.gradClipNorm`, `training.critic.gradClipNorm`, `training.sharedHead.gradClipNorm` | Largest gradient norm of each network group, `0.5` by default. |
| `training.optimizer.adamEpsilon` | Epsilon of the Adam and AdamW updates, `1e-8` by default. A larger value damps updates for parameters with tiny gradients. |
| `training.optimizer.muon` | Settings of the `MUON` optimizer type. |

`adamEpsilon` also applies to the part of the network that `MUON` trains with AdamW.
The optimizer types without an Adam update ignore it.

`training.optimizer.muon` has these fields:

| Field | Default |
|---|---|
| `momentum` | `0.95` |
| `nesterov` | on |
| `newtonSchulzSteps` | `5` |
| `weightDecay` | `0`. Applies to both the Muon and the AdamW part. |

To choose the optimizers themselves, see [Optimizer type](#optimizer-type).

### Speed and memory

| Field | Purpose |
|---|---|
| `rollout.microBatchSize` | The most rows that go through the GPU in one pass. |
| `compute.fitMicroBatchToMemory` | Lowers the microbatch when it wouldn't fit in the GPU's memory. On by default. |
| `compute.useTrainingGraphs` | Replays the update as [CUDA graphs](../Concepts/Collection.md#captured-training-graphs), which is faster and trains the same. On by default. |
| `compute.trainingPrecision` | FP16 (the default), FP32, or BF16. See [Training precision](#training-precision). |
| `compute.useTF32Matmul` | Uses TF32 for matrix multiplication on Ampere and newer NVIDIA GPUs, which is faster but less precise. |
| `compute.syncPhaseTimers` | Makes the `Timing/Phase` metrics show each phase's own GPU time. Slows training, so use it only for benchmarks. |

**Microbatches.**
Each batch splits into the fewest equal passes of at most `microBatchSize` rows.
A smaller microbatch uses less GPU memory and changes the speed, not the results.

With `fitMicroBatchToMemory` on, the first CUDA updates measure the memory that they need, and lower the microbatch if it wouldn't fit.
The log prints the rows used (`Microbatch: N rows`), and `Progress/Micro Batch` reports them.

**Overrides.**
Three of these overrides are [execution settings](../Concepts/ModelVersioning.md#execution-settings), so they never start a new segment:
`Training / Micro Batch Size`, `Training / Fit Micro Batch To Memory`, and `Training / Training CUDA Graphs`.

**Graphs.**
Playing the games uses CUDA graphs of its own, which `useTrainingGraphs` doesn't affect.
Training on the CPU, with Adagrad or RMSprop, or in PPG's critic and auxiliary phases runs without graphs.

**Phase timers.**
`syncPhaseTimers` waits for the GPU around each timed phase of the training step.
`training-benchmark --phase-timers` turns it on for a benchmark.

### Random seed

`randomSeed` seeds the network initialization, the minibatch shuffles,
and the environment's randomness: state setters, kickoffs, observation builders, and rewards.
A stage uses `123` by default.
`-1` takes a seed from the clock, and is the default of a learner that no stage configures.

- Each arena has a random stream of its own, so thread scheduling doesn't change the results.
- A resumed run mixes its checkpoint's timesteps into the seed, so it doesn't repeat the last session's starts.
- Two runs with the same seed can still differ, because of GPU kernels and policy sampling.

## Training precision

PPO trains in FP16 on CUDA by default.
Weights and checkpoints stay in FP32 at every precision.

| Precision | Where it works |
|---|---|
| FP16 | PPO on CUDA. On the CPU and in PPG's policy phase, the learner trains in FP32 instead, and logs that it fell back. |
| FP32 | Everywhere. |
| BF16 | CUDA with compute capability 8 or newer. Selecting it elsewhere is an error at startup. |

You can switch between FP16 and FP32 without starting a new segment.

The training precision doesn't affect how the policy picks actions.
During training, it does so in FP32 unless `networks.inference.fp16` is on, and deployed inference always uses FP32.

### Skipped batches

If a batch's gradients aren't finite, the learner skips the whole batch.
No network takes a step, and the weights and optimizer state stay as they were.

In FP16, some skipped batches are normal.
FP16 can't hold very small gradients, so the learner multiplies the loss by a *loss scale* and divides it out again before the step.
The scale adjusts itself: a skipped batch halves it, and 32 finite batches in a row double it, between 1 and 65,536.

| Metric | Precision | Meaning |
|---|---|---|
| `Optimizer/AMP Loss Scale` | FP16 | The current loss scale. |
| `Optimizer/AMP Skipped Steps` | FP16 | The skipped batches. |
| `Optimizer/Skipped Steps` | FP32, BF16 | The skipped batches. The log mentions each one. |

To compare precisions on your stage,
use the [training benchmark](../CLI/ConsoleTrainer.md#training-benchmark) with `--fp16-train` or `--bf16-train`.

## Phasic Policy Gradient (PPG)

PPG is the alternative to PPO.
It trains a separate policy and one scalar critic, and periodically runs an auxiliary phase.
For how the phases work and the `learnerConfig.PPG()` settings, see [Phasic Policy Gradient](../Concepts/PPGAlgorithm.md).

Leave the agent's shared-head layers empty for PPG.
A configured shared head is an error at startup.

- The policy epochs use clipped PPO, with the stage's entropy scale, advantage normalization, policy gradient clip norm, and Fisher penalty.
- The critic epochs and the auxiliary phase train in FP32.
- A checkpoint saved partway through a cycle stores the rows still waiting for the auxiliary phase in `PPG_AUX_BUFFER.lt`.
  Near the end of a cycle, this file can reach gigabytes.
- A new segment that starts from another one's checkpoint starts a fresh cycle.

## Recent opponents and PFSP

A bot that only plays against its current self can forget how to beat older strategies.
With recent opponents, it also trains against frozen earlier versions of itself.
For the ideas behind them, see [Opponents and MMR](../Concepts/OpponentsAndMMR.md).

To turn them on, set `opponents.trainAgainstRecentVersions`.
The learner then spends `opponents.trainAgainstRecentPercent` of its samples on games against those versions.

### Opponent arenas

Opponents play in fixed arenas.
The trainer logs how many at startup, for example `Opponent arenas: 7 of 16`.

- A team size whose share is more than zero gets at least one opponent arena, so a small percentage still meets opponents.
- Static opponents count toward a team size only when one of them can play its smaller team.

### Which versions play

The versions in play at one time are called the *cohort*.
By default, it has three slots, and one slot changes every 10 million learner timesteps.
Keep `maxRecentVersions` larger than the cohort, or set it to `-1` for no limit; otherwise the stage fails validation.

To choose how versions are drawn, set `learnerConfig.opponents.recentSampling` in the stage,
or the `Saving / Recent Opponent Sampling` override:

| Mode | How it draws versions |
|---|---|
| `Uniform` (default) | Gives every version the same chance. The versions in play are always distinct. |
| `Observe` | Draws as `Uniform` does, and records the goal shares and chances that PFSP would use. |
| `Hard` | Uses prioritized fictitious self-play (PFSP) to favor the versions that are harder to beat. |

A version's *goal share* is the learner's share of the goals in their games.
By default, only goals from episodes that a kickoff setter started count, including fuzzed kickoffs.
To count goals from every episode against recent versions, set `learnerConfig.opponents.pfspKickoffOnly`,
or the `Saving / PFSP Kickoff Only` override, to false.

`Observe` and `Hard` save their goal shares in checkpoints.
Every stage of a build that counts goals the same way continues with them.

### Metrics

| Metric | Meaning |
|---|---|
| `Opponents/Recent Sample Fraction` | The fraction of learner samples from games against recent versions. |
| `Opponents/Recent Active Versions` | How many recent versions were in play. |
| `Opponents/PFSP Goal Share <matchup>` | The learner's share of this iteration's goals against recent versions. |
| `Opponents/PFSP Worst Goal Share <matchup>` | Its estimated share against the version that beats it most, of those that can be drawn. |
| `Opponents/PFSP Largest Target Share` | The largest chance that PFSP gave one version. |
| `Opponents/PFSP Versions Faced` | The number of versions played. |

The reported goal shares are the measured ones.
`Hard` draws from [shares pulled toward 50%](../Concepts/OpponentsAndMMR.md#recent-opponent-selection-with-pfsp), so that a few goals can't decide a version's chance.

With [debug metrics](TrainingDashboard.md#weights--biases) on, `Debug/PFSP` and `Debug/Recent Opponents` break these values down by version.

## Recent-opponent inference

`learnerConfig.networks.inference.perSlotOpponentInference` chooses how recent opponents compute their actions.
You rarely need to set it.

| Value | Behavior |
|---|---|
| Unset (default) | One inference per slot if the policy or shared head has an entity encoder. Otherwise, the slots' weights are batched into one inference. |
| `true` | One inference per slot, for a dense policy too. |
| `false` | Batched. With an attention policy, this is an error when the networks are built. |

The setting isn't part of the setup hash, so changing it doesn't start a new segment.

## Goal critic

The main critic predicts the stage's rewards, which only approximate what wins games.
The *goal critic* is a second value head that predicts goals.
PPO adds a small share of its advantage to the main one, so that the policy also learns from goals directly.
For how it works, see [Goal critic and reachability](../Concepts/GoalCriticAndReachability.md).

The goal critic is on by default for PPO.
To turn it off, set `learnerConfig.PPO().useGoalCritic = false`, or set the `Training / Goal Critic` override to false.
To add it to a segment that was trained without it, see [Turn on a critic head for an existing segment](#turn-on-a-critic-head-for-an-existing-segment).

Goals must end the episode in a stage that uses it.

| Training override | Default | What it controls |
|---|---:|---|
| `Goal Critic Beta` | 0.25 | Spread of the goal advantage, as a fraction of the main advantage's spread. |
| `Goal Gamma At Eight Ticks` | 0.9994 | Goal discount per eight ticks. |
| `Goal Critic LR` | 0.000045 | Learning rate of the goal head. The shared trunk uses the main critic's learning rate. |

- **Beta.** At zero, the goal advantage no longer affects the policy, but the head still trains the value features that it shares with the main critic.
- **Goal gamma.** The learner converts it to your tick skip.
  At tick skip 4, for example, the discount for each decision is about 0.9997.
  At any tick skip, a goal counts half as much when it's about 77 seconds of play away.
- **Lambda.** The goal advantage uses the stage's `GAE Lambda` as it is, whatever the tick skip.
  To keep the decay of a lambda of 0.95 at eight ticks, set `GAE Lambda` to `0.95^(tickSkip / 8)`, which is about 0.9746794 at tick skip 4.

The `Goal Critic/` metrics report the head's loss, its blend, and its correlations with the goals that followed.
`Goal Critic/Blend Beta` is the beta in use,
and `Goal Critic/Blend Scale` is the factor that it gives the goal advantages in this iteration.

### Change an existing model

Turning the goal critic on for an existing model has these effects:

- The first critic network provides the shared trunk.
- The goal head starts fresh, and the critics' optimizers restart.
- With several critic networks, the others start as copies of the first, so their predictions can change at first.

Turning it off puts the trunk back into each critic, unless `shareCriticTrunk` keeps it.
The critics keep their predictions.

### Critic trunk

The goal critic splits each main critic network in two:
a *trunk* that the networks share, and a head for each network.
The trunk takes the critic's encoder and the first half of its layers, rounded up.
Each head keeps the rest.
For example, a critic with five layers gets a trunk of three and heads of two.

To make the same split without the goal critic, set `learnerConfig.PPO().shareCriticTrunk = true`.
This is for a [training add-on](TrainingAddOns.md#rollout-hooks) whose head shares the critic's trunk, as the goal head does.

- With the goal critic on, the setting changes nothing.
- A PPG stage ignores it, and it has no override.
- A critic without an encoder or hidden layers has no trunk to share.

The trunk trains at the main critic's learning rate, from the critic's loss and from any add-on loss on its features.
Checkpoints store it as `CRITIC_TRUNK.lt`, with its optimizer.

Turning the setting on or off converts an existing model as [turning the goal critic on or off](#change-an-existing-model) does.
It starts a new segment when the layout changes.

## HL-Gauss main value

Normally, the critic predicts one number for each state.
With HL-Gauss, it predicts a *histogram*: a probability for each of a row of value ranges, called bins.
For how this works, see [Critic networks and HL-Gauss](../Concepts/CriticNetworks.md#hl-gauss).

HL-Gauss is off by default, and PPG and decomposed critics can't use it.
To turn it on, set `learnerConfig.critic.useHlGauss = true`, or set the `Training / HL-Gauss` override to true.
To add it to a segment that was trained without it, see [Turn on a critic head for an existing segment](#turn-on-a-critic-head-for-an-existing-segment).

At first, the histogram only trains, while the scalar critic keeps providing the values.
Once it has trained enough and predicts about as well as the scalar critic, it takes over, which is called the *handoff*.

The fields of `useHlGauss` hold the same settings as these overrides:

| Training override | Default | What it controls |
|---|---:|---|
| `HL-Gauss Bins` | 101 | Number of equal-width bins, from 2 to 4096. |
| `HL-Gauss Support` | 8 | The largest value that the bins cover. They run from minus this value to plus it, in the units of the critic loss. |
| `HL-Gauss Sigma Ratio` | 0.75 | Gaussian standard deviation, in bin widths. |
| `HL-Gauss Warm Passes` | 50 | PPO updates that must have trained the histogram before the handoff. |
| `HL-Gauss Tolerance` | 0.02 | How far the histogram's score can be below the scalar critic's at the handoff. |
| `HL-Gauss LR` | 0 | Learning rate of the histogram. Zero uses the critic's scheduled learning rate. |
| `HL-Gauss Fresh Start` | false | Allows zero warm passes when the checkpoint has no compatible histogram weights. Valid only with `HL-Gauss Warm Passes` at 0. |

- With zero warm passes, a new learner uses the histogram from the start.
- A critic learning rate of zero freezes the histogram.
- If returns aren't standardized, choose the support in the stage's reward units.
- In a new segment, changing the support, the bin count, or the trunk starts a new histogram.

`Critic/HL-Gauss Cross Entropy` reports the histogram's loss.
With [debug metrics](TrainingDashboard.md#weights--biases) on, the `Debug/Critic HL-Gauss` metrics add
the fraction of targets outside the support (`Clipped`), both critics' quality scores (`Explained Variance` and `Scalar Explained Variance`),
and whether the histogram is in use (`Live`).

### Critic target lambda

The `Training / Critic Target Lambda` override gives the critic's training targets a GAE lambda of their own.
It works for any scalar PPO critic, with or without HL-Gauss.
The field is `learnerConfig.advantages.criticTargetLambda`, and by default it's the same as the GAE lambda.
At 1, the targets are discounted returns, with the critic's prediction filling in where an episode was cut.

## Critic networks

PPO can train several main critics at once.
For why, see [Critic networks and HL-Gauss](../Concepts/CriticNetworks.md).

By default, it trains one.
To train another number, set `learnerConfig.critic.networkCount` in the stage, or the `Training / Critic Networks` override.
ExampleBot trains one, because a second [fit returns no better](../Internals/CriticArchitectureValidation.md#main-critic-count).

- **Zero** is for a PPO stage whose [training add-on brings its own critic](TrainingAddOns.md#replace-the-critic).
  Everything that needs a main critic must then be off, including the goal critic, which is on by default.
- **PPG** always trains one critic network and its auxiliary value head.
  Any other number on a PPG stage is an error.

With several networks, `Critic/Twin Disagreement` reports how far they are from their mean on average.
It's scaled so that, for two networks, it's the difference between them.

When you resume a checkpoint with a different number of networks:

- **More networks:** the new ones start from the first network's weights, with fresh optimizers.
- **Fewer networks:** the first ones are kept.
- **A checkpoint saved without a critic:** the critic starts from its initial weights.

## Optimizer type

The learner trains its networks in groups: the policy, the critic, and the shared head.
Each group has its own optimizer, which you choose in the stage's `learnerConfig.training`.

| Field | What it sets | Override |
|---|---|---|
| `training.defaultOptimizer` | The optimizer of every group that doesn't choose its own. | `Training / Optimizer Type` |
| `training.policy.optimizer` | The policy's own choice. | `Training / Policy Optimizer` |
| `training.critic.optimizer` | The critic's own choice. | |
| `training.sharedHead.optimizer` | The shared head's own choice. | |

The default optimizer is one of these types:

| Type | Notes |
|---|---|
| `ADAM` (default), `ADAMW`, `ADAGRAD`, `RMSPROP` | The standard optimizers. |
| `MAGSGD` | Normalizes the gradient across the group. Leaves the weights unchanged when the gradient's norm is zero. |
| `MUON` | Trains the hidden weight matrices with Muon and the rest with AdamW. |

A group can also train with an optimizer of the bot's own; see [Custom optimizers](CustomOptimizers.md).

### The policy's default

There's one exception to the default.
When the default is `ADAM`, PPO's policy trains with `WIENER_ADAM`, which is [Wiener-filtered Adam](PolicyUpdateSettings.md#wiener-filtered-policy-adam).
The policy uses the default itself in any of these cases:

- The default is another type.
- `training.wienerPolicyForPPO` is off.

A choice in `training.policy.optimizer` comes before both.

### Muon

Muon updates the two-dimensional weights of hidden dense layers.
These include the first dense layer after an entity encoder or shared head.
AdamW updates everything else: the input layer that reads the raw observation, or the entity encoder,
the output projection, biases, and normalization parameters.

Muon's update is scaled to match AdamW's, so learning rates that suit Adam work for it too.
Switching an existing build to or from `MUON` keeps the weights, but resets the optimizer state on the first load, with a warning.

## Scheduled hyperparameters

This feature is experimental.

A *schedule* changes a value as training goes on, such as a learning rate that shrinks over time.
A field of type `RocketForge::ScheduledFloat` can follow a schedule:

- `policyUpdate.entropyScale`.
- The learning rates, through the stage's `learningRate`,
  or separately through `training.policy.learningRate` and `training.critic.learningRate`.

The value changes between iterations and stays fixed during one.

### Shapes

| `RocketForge::ScheduleShape` | Behavior |
|---|---|
| `SINE` | Oscillates around a target. |
| `LINEAR` | Moves one way at a constant rate. |
| `COSINE` | Moves one way along a half cosine: slow at both ends, fastest in the middle. |
| `EXPONENTIAL` | Moves one way by a constant ratio, which suits learning rates. Both endpoints must be non-zero and have the same sign. |

`RocketForge::ScheduledFloat(target, amplitude, period)` builds a sine schedule.
`RocketForge::ScheduledFloat::Ramp(shape, startValue, endValue, startTimestep, endTimestep)` builds one of the others.
A ramp holds `startValue` before `startTimestep`, and `endValue` after `endTimestep`.
Timesteps are the build's total timesteps, not the stage's.

```cpp
// target 0.02, +/- 0.01, one full cycle per 10M timesteps; the entropy controller has to stay off
learnerConfig.policyUpdate.entropyScale = RocketForge::ScheduledFloat(0.02f, 0.01f, 10'000'000);

// Decay the learning rate from 1.5e-4 to 4e-5 between 3B and 5B build timesteps
learningRate = RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 1.5e-4f, 4e-5f, 3'000'000'000, 5'000'000'000);
```

To make a value constant again, assign a plain `float`.

### Validation

Before training starts, the queue rejects a schedule that can't run:

- Values that aren't finite.
- A learning rate or entropy scale that goes negative at the schedule's lowest point.
- A non-zero amplitude without a period, which includes a ramp that ends before it starts.
- An exponential ramp that crosses zero.

### Segments, overrides, and metrics

The training setup records a schedule's parameters in its `Schedules` group, so adding or changing a schedule starts a new segment.

Param test overrides in that group are named `<name> <parameter>`, for example `Schedules / PPO/Entropy Scale Target`:

- `<name>` is `PPO/Entropy Scale`, `PPO/Policy LR`, or `PPO/Critic LR`.
- `<parameter>` is `Shape` (`sine`, `linear`, `cosine`, or `exponential`), `Target`, `Amplitude`, `Period Timesteps`, or `Start Timestep`.

The entropy coefficient, `Policy/Learning Rate`, and `Critic/Learning Rate` report the values in use.
A warm start multiplies the scheduled policy learning rate, and `Policy/Learning Rate` includes it.

### Schedule entropy

Keep these effects in mind when you schedule entropy:

- **Play quality varies over a cycle.**
  The bot explores more near each peak, so skill ratings and the final checkpoint depend on where in the cycle they fall.
- **The right values depend on advantage normalization.**
  With `policyUpdate.normalizeAdvantages` on, divide the entropy scale by the stage's advantage standard deviation.
- **A sine schedule always swings back up.**
  To start high, decrease once, and stay there, use a ramp.

## Reachability heads

The reachability heads learn where a car's actions can bring the ball.
One head learns which future ball states the actions lead to, relative to the car.
The other learns the same in the attacking team's frame.
For why they exist and how they learn, see [Goal critic and reachability](../Concepts/GoalCriticAndReachability.md#the-reachability-heads).

They're off by default.
To turn them on in a PPO stage, set `learnerConfig.PPO().useReachability = true`, or set the `Training / Reachability` override to true.
To add them to a segment that was trained without them, see [Turn on a critic head for an existing segment](#turn-on-a-critic-head-for-an-existing-segment).

The heads can influence the bot in three ways:

| Way | When it applies |
|---|---|
| Their loss trains the shared head, so it reaches both the policy and the critic. | The agent has a shared head, and encoder coupling is off. |
| [Encoder coupling](#encoder-coupling) trains the policy's and the critic's own hidden layers. | You turn it on, for an agent without a shared head. |
| [Reward gating](Rewards.md#reachability-gating) scales down the shaping rewards that you mark. | You turn it on, for any agent. |

If none of these applies, the heads cost training time and have no effect on the policy.

| Training override | Default | What it controls |
|---|---:|---|
| `Reach LR` | 0.0003 | Learning rate of the heads. Must be positive. |
| `Reach Loss Weight` | 0.5 | Weight of the heads' loss. Must be positive. |
| `Reach Activation` | the agent's | Activation of the reachability networks. Unset uses `learnerConfig.auxiliaryActivation`. |
| `Reach Car State` | off | Adds a head that learns the car's own future state. |
| `Reach Diagnostic Interval` | 16 | Iterations between diagnostic scorings of the rollout. Zero turns them off. |
| `Reach Reward Gate` | off | Turns on [reward gating](Rewards.md#reachability-gating), which scores every row. |

Checkpoints save the heads.
Loading a checkpoint without them starts fresh heads.

On ExampleBot's attention policy at 128 arenas, the two heads without the gate cost about 2.5% of overall training speed.

### Encoder coupling

Encoder coupling lets the reachability heads train the policy and the critic of an agent without a shared head.
Turn it on in the stage, or set both `Training / Reachability` and `Training / Reach Encoder Coupling` to true:

```cpp
learnerConfig.PPO().useReachability = true;
learnerConfig.PPO().useReachability->encoderCoupling.emplace();
```

The policy and the critic then each get an action encoder of their own, which reads the network's middle hidden layer.
The reachability loss flows through it and shapes the features that the network acts on.
Both networks therefore need a hidden layer.

Turning coupling on or off starts a new segment with fresh encoders.

| Training override | Default | What it controls |
|---|---:|---|
| `Reach Grad Share` | 0.03 | The norm of the added gradient, as a share of the trunk's other gradient. |
| `Reach Detached Steps` | 100,000,000 | Timesteps that the encoders train alone, before they affect the networks. |
| `Reach Ramp Steps` | 200,000,000 | Timesteps over which the share then rises to its full value. |

With the defaults, the encoders train alone for the first 100 million timesteps,
and the share then rises until it reaches 0.03 at 300 million.
A resumed segment continues the ramp.

The share limits the reachability gradient, which would otherwise overwhelm PPO's:
on a trained dense agent, it was 15 to 300 times as large.
Raise the share carefully.
On that agent, a share of 0.1 raised the policy's entropy from 0.59 to 0.94 within 30 million steps, but 0.03 left it unchanged.

| Metric | Meaning |
|---|---|
| `Reach/Coupling` | How far the share has risen. |
| `Reach/Policy Grad Share`, `Reach/Critic Grad Share` | The share added to each network. |
| `Reach/Policy Full Grad Share`, `Reach/Critic Full Grad Share` | What the share would be without the limit. |
