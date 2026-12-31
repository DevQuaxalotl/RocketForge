# Policy update settings

This page is the reference for the settings that control how PPO updates the policy, and for the metrics that show what each feature does.
To learn why each feature exists and how it works, see [Policy updates](../Concepts/PolicyUpdates.md).

| Feature | Default | Turn it on or off |
|---|---|---|
| [CISPO-positive](#cispo-positive) | On | `Policy Objective` |
| [Fisher policy penalty](#fisher-policy-penalty) | On | `Fisher Penalty` |
| [Self-imitation](#ppo-self-imitation) | Off | `Self Imitation` |
| [Entropy controller](#adaptive-ppo-entropy-coefficient) | Off | `Entropy Controller` |
| [Wiener-filtered Adam](#wiener-filtered-policy-adam) | On | `Policy Optimizer` |

These are the defaults of a new bot.
A bot from the first release keeps [that release's defaults](../Concepts/BehaviorVersions.md#what-each-version-does).

You can change a setting in two places:

- **In the stage's code**, through a field of `learnerConfig`.
- **With an override**, such as in a queue or a preset.
  Every override on this page is in the `Training` group.

For the other learner settings, see [Learner configuration](LearnerConfiguration.md).

## CISPO-positive

CISPO-positive is the default policy objective for PPO stages.
To learn how it differs from PPO's clipped objective, see [CISPO-positive](../Concepts/PolicyUpdates.md#cispo-positive) in Policy updates.

To use the clipped objective instead, set the `Policy Objective` override to `clipped-ppo`, or set the field in the stage:

```cpp
learnerConfig.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;
```

The following fields are under `learnerConfig.policyUpdate`:

| Training override | Field | Default | What it controls |
|---|---|---:|---|
| `Policy Objective` | `policyObjective.mode` | `algorithm-default` | The objective: `cispo-positive`, `clipped-ppo`, or the algorithm's default. In code, these are `CispoPositive`, `ClippedPPO`, and `AlgorithmDefault`. |
| `CISPO Lower Clip` | `policyObjective.lowerClip` | 0.20 | How far below 1 the weight of a good action can fall. |
| `CISPO Upper Clip` | `policyObjective.upperClip` | 0.28 | How far above 1 the weight of a good action can rise. |
| `Clip Range` | `clipRange` | 0.2 | The clip for actions with a zero or negative advantage, and for every action under `clipped-ppo`. |

PPG always uses the clipped objective, and selecting `cispo-positive` on a PPG stage is an error.

With advantage normalization on, whether an action counts as good depends on its advantage after its optimizer batch is normalized.

You can switch objectives on a trained policy, because its weights and inference format fit both.
If the entropy controller is on, it keeps its coefficient and adapts from there.

## Fisher policy penalty

The Fisher penalty discourages the policy from depending on a few hidden channels.
To learn what it measures and how its coefficient adapts, see [The Fisher penalty](../Concepts/PolicyUpdates.md#the-fisher-penalty).

The penalty is on by default for PPO, PPG's policy phase, and transfer learning.
To turn it off, set the `Fisher Penalty` override to false, or set `learnerConfig.policyUpdate.useFisherPenalty = false` in the stage.
A policy without hidden layers has nothing to measure, so it needs the penalty off.

### Settings

The fields are under `learnerConfig.policyUpdate.useFisherPenalty`.
Setting any of them while the penalty is off is an error.

| Training override | Field | Default | What it controls |
|---|---|---:|---|
| `Fisher Coefficient` | `coefficient` | 0.0001 | The strength of the penalty. Adaptive control starts from it, and fixed control always uses it. Must be above zero. |
| `Fisher Control` | `control` | `adaptive` | Whether the coefficient adapts (`adaptive`) or stays the same (`fixed`). |
| `Fisher Estimator` | `estimator` | `action-projection` | How actions are covered: every legal action in one pass (`action-projection`), or one drawn per row (`sampled-action`). |
| `Fisher Rows Per Batch` | `rowsPerBatch` | 1024 | Rows measured in each optimizer batch, or all of them in a smaller batch. |
| `Fisher Rows Per Chunk` | `rowsPerChunk` | 1024 | Most rows in one pass. Lower it to save memory. It doesn't change the result. |
| `Fisher Gradient Probe` | `gradientProbe` | `true` | Measures the penalty's share of the gradient. Adaptive control needs it. |

More rows per batch cost proportionally more and rarely help.
The `sampled-action` estimator is noisier on a sharply trained policy.

The remaining settings apply only to adaptive control:

| Training override | Field | Default | What it controls |
|---|---|---:|---|
| `Fisher Target Channel KL` | `targetChannelKL` | 0.1 | The target for the most sensitive channel, in nats. |
| `Fisher Max Grad Share` | `maxGradShare` | 0.15 | The penalty's largest share of the gradient. Takes priority over every other limit. |
| `Fisher Min Grad Share` | `minGradShare` | 0.02 | The penalty's smallest share of the gradient. Must be below the maximum. |
| `Fisher Adapt Rate` | `adaptRate` | 0.05 | The largest change in the coefficient's logarithm per update. |
| `Fisher Smoothing Updates` | `smoothingUpdates` | 16 | Updates over which channel scores and the gradient share are averaged. |
| `Fisher Minimum Coefficient` | `minCoefficient` | 0.00001 | The lowest coefficient. |
| `Fisher Maximum Coefficient` | `maxCoefficient` | 0.01 | The highest coefficient. |

With a minimum share of zero, the coefficient can fall all the way to the minimum coefficient while the target is met.

### When you continue a checkpoint

Adaptive control saves its state with each checkpoint.
A run that continues a checkpoint of the same policy architecture restores that state, also in a new segment or stage.
If you changed the targets, the coefficient moves toward the new ones from there.

While the penalty is on, its settings are part of the [training setup identity](../Concepts/ModelVersioning.md).
The gradient probe and the rows per chunk are exceptions, so you can change them within a segment.

### Read the logs

| Metric | Meaning |
|---|---|
| `Optimizer/Fisher Penalty` | The penalty: the coefficient times the raw score, which is `Debug/Fisher P`. |
| `Optimizer/Fisher Coefficient` | The coefficient that this update used. `Debug/Fisher Next Coefficient` is the next one. |
| `Optimizer/Fisher Grad Share` | The size of the penalty's gradient, divided by the size of the rest of the policy's gradient, before clipping. |
| `Optimizer/Fisher Max Channel KL` | The estimated KL divergence from removing the most sensitive channel. |
| `Optimizer/Fisher Smoothed Channel KL` | The same after averaging. Adaptive control compares this value with the target. |
| `Debug/Fisher Peak Ratio` | The largest channel score divided by its layer's mean, in the layer where that is highest. |
| `Debug/Fisher Peak Site` | The number of that layer. |

The default target sits between healthy and over-sensitive policies in our measurements of the maximum channel KL:

| Policy | Maximum channel KL |
|---|---|
| Young policies | Under 0.01 nats |
| A dense policy at 2 billion steps | 0.02-0.03 nats |
| The same policy after 31 billion steps without the penalty | 0.2-0.47 nats |

## PPO self-imitation

Self-imitation (SIL) gives the best actions of each rollout extra training.
To learn how it selects and weights them, see [Self-imitation](../Concepts/PolicyUpdates.md#self-imitation) in Policy updates.

Self-imitation is off by default.
To turn it on, set the `Self Imitation` override to true, or set `learnerConfig.PPO().useSelfImitation = true` in the stage.

### Settings

The fields are under `learnerConfig.PPO().useSelfImitation`.
Setting one with self-imitation off, or on a PPG stage, is an error.

SIL trains two kinds of predictors.
The *strong-outcome predictor* is for the first check, and the three *scoring predictors* are for the second.

| Training override | Field | Default | What it controls |
|---|---|---:|---|
| `SIL Coefficient` | `coefficient` | 0.05 | Weight of the extra training term. |
| `SIL Admission Quantile` | `admissionQuantile` | 0.70 | The fraction of the rollout that an action must rank above on each check. |
| `SIL Return Warmup Updates` | `returnWarmupUpdates` | 5 | Updates that the strong-outcome predictor trains for before SIL selects any actions. |
| `SIL Scoring Warmup Updates` | `scoringWarmupUpdates` | 300 | Updates that the scoring predictors train for before the second check starts. |
| `SIL Return Expectile` | `returnExpectile` | 0.8 | How far above the average outcome the strong-outcome predictor aims. 0.5 is the average. |
| `SIL Scoring Expectile` | `scoringExpectile` | 0.75 | How far above the average the two optimistic scoring predictors aim. The third predicts the average. |
| `SIL Return LR` | `returnLearningRate` | 0.0001 | Learning rate of the strong-outcome predictor. The scoring predictors use the critic's. |
| `SIL Max Return Rows` | `maxReturnRows` | 98304 | Most rows of each rollout that the strong-outcome predictor trains on. |
| `SIL Scoring Grad Clip Norm` | `scoringGradClipNorm` | 0.5 | Largest gradient norm of each predictor, including the strong-outcome predictor. |
| `Self Imitation Return Activation` | `returnActivation` | the agent's | Activation of the strong-outcome predictor. The scoring predictors use the critic's. |

Checkpoints save the predictors.
If a checkpoint doesn't have them, they start fresh.

### Read the logs

| Metric | Meaning |
|---|---|
| `SIL/Frac` | The fraction of actions selected. |
| `SIL/Mean W` | The average weight of the selected actions. |
| `SIL/Loss` | The extra loss. |
| `SIL/Gate Uses Hpos` | 1 when the second check is active, and 0 before that. |

## Adaptive PPO entropy coefficient

The entropy coefficient sets how strongly PPO rewards the policy for trying a variety of actions.
By default, PPO uses the stage's `Entropy Scale` as it is.
The entropy controller can adjust it during training instead.
To learn what the controller measures and how it decides, see [The adaptive entropy controller](../Concepts/PolicyUpdates.md#the-adaptive-entropy-controller).

Leave the controller off unless your iterations are very large.
With fewer timesteps, it [can't measure enough to act](../Concepts/PolicyUpdates.md#why-its-off-by-default).

### Team sizes

Under one coefficient, team modes settle at higher entropy than 1v1.
You can therefore give each team size a coefficient of its own, with or without the controller:

| Training override | Field under `learnerConfig.policyUpdate` | ExampleBot's stages use |
|---|---|---:|
| `1v1 Entropy Scale` | `entropyScale1v1` | 0.02 |
| `2v2 Entropy Scale` | `entropyScale2v2` | 0.016 |
| `3v3 Entropy Scale` | `entropyScale3v3` | 0.008 |

A team size without its own value uses `Entropy Scale`.
Overriding `Entropy Scale` clears the values that the stage's code sets per team size, so the override applies to all of them.
To change one team size, override its own setting.

An uneven matchup uses its larger team's coefficient, as reward weights do.
For example, 1v2 uses the 2v2 value.
The exception is 1v3: arenas are told apart by player count, so it counts as 2v2.

### Turn on the controller

Before you turn it on, check that the stage meets these requirements:

- It trains with PPO. PPG always uses the stage's entropy scale directly.
- `Entropy Scale` is constant, not a [schedule](LearnerConfiguration.md#scheduled-hyperparameters).
- `Entropy Scale` and any values per team size are within the controller's minimum and maximum coefficient.
- It has at least five arenas.
  With five to seven, set `Entropy Arena Groups` to the arena count.
- If it mixes team sizes, every arena group has an arena of each size.
  Otherwise, the size that's missing from a group isn't measured.
- `Entropy Window Timesteps` is at least four times `Timesteps / Iteration`.

Then choose a mode:

| Mode | When to use it |
|---|---|
| `off` (default) | To use a fixed coefficient or your own schedule. |
| `adaptive` | To let the controller adjust the coefficient. |
| `shadow` | To keep a fixed coefficient, and log what the controller would have done. |

Set the mode with an override:

```json
{ "kind": "hyperparameter", "group": "Training", "name": "Entropy Controller", "value": "adaptive" }
```

In the stage's code, `learnerConfig.PPO().useEntropyController = true` turns on `adaptive`.

### Controller settings

The fields are under `learnerConfig.PPO().useEntropyController`.
Setting one with the controller off is an error.

| Training override | Field | Default | What it controls |
|---|---|---:|---|
| `Entropy Arena Groups` | `arenaGroups` | 8 | Groups of arenas that each measurement compares. At least five, with at least one arena each. |
| `Entropy Window Timesteps` | `windowTimesteps` | 200,000,000 | Timesteps of measurements averaged for each decision. |
| `Entropy Target Ratio` | `targetRatio` | 5 | The ratio of sharpening to shifting to aim for. |
| `Entropy Gain Per Million Steps` | `gainPerMillionSteps` | 0.003 | How fast the coefficient moves: the change in its logarithm per million timesteps, for each unit of log error from the target. |
| `Entropy Minimum Coefficient` | `minCoefficient` | 0.003 | The lowest coefficient the controller can use. |
| `Entropy Maximum Coefficient` | `maxCoefficient` | 0.3 | The highest coefficient the controller can use. |
| `Entropy Upper Gate` | `maxEntropy` | 0.84 | The coefficient isn't raised while entropy is above this. |
| `Entropy Lower Gate` | `minEntropy` | 0 | The coefficient isn't lowered while entropy is below this. 0 turns the gate off. |

The gates measure entropy as a share of the most that each state allows, which is the logarithm of the number of actions valid in it.
They use that scale whether or not `Mask Entropy` is on, so a gate means the same with any action parser.

### What to expect

The controller steers each team size on its own, from that team size's rows alone.
All the timesteps in this section are therefore the team size's own.
With three equal team sizes, everything takes three times as long.

- **It starts late.**
  Decisions start once a quarter of the window has filled.
  With the default window, a fresh run holds its starting coefficient for 50 million timesteps.
- **It moves slowly.**
  At the default gain, the coefficient changes by at most a factor of about 1.8 per 100 million timesteps, and only when it's far from the target.
- **It can overshoot.**
  The window lags the policy by about 100 million timesteps, so the coefficient can go too far by up to that factor before it turns.
- **Noise slows it down.**
  Noisy measurements delay decisions rather than mislead them.

### When you continue a checkpoint

In adaptive mode, continuing a checkpoint of the same policy architecture restores each team size's coefficient, also in a new segment or stage.

- A team size that the checkpoint didn't control starts at the configured coefficient.
- A checkpoint from before coefficients were saved per team size gives its one coefficient to every size.
- When a saved coefficient is discarded, the log gives the reason.

The window is restored only when you continue the same segment.
A new segment or stage starts with an empty one, because its rewards can differ.

Shadow mode always uses the configured coefficient, and passes none on to a later adaptive stage.

### Read the logs

Every controller metric ends in its team size, such as `Entropy Controller/Coefficient 3v3`, even when a stage has only one.

| Metric | Meaning |
|---|---|
| `Entropy Controller/Coefficient` | The coefficient in use. |
| `Entropy Controller/Next Coefficient` | The coefficient for the next update. |
| `Entropy Controller/Decision` | 1 to raise, 0 to hold, or -1 to lower. |
| `Entropy Controller/Gated` | 1 when a gate blocked the decision. For example, the ratio called for a higher coefficient, but entropy was already above the upper gate. |
| `Entropy Controller/Window Updates` | How many updates the window holds. |
| `Entropy Controller/Invalid Window` | 1 when the window gave no usable estimate, so the coefficient held. |

Other metrics report entropy with or without the controller:

| Metric | Meaning |
|---|---|
| `Policy/Entropy` | The policy's entropy over all rows, as training normalizes it. |
| `Policy/Entropy <mode>` | The same for one team size. Reported when a stage has several. |
| `Policy/Gate Entropy <mode>` | That team size's entropy on the gates' scale. Reported when a stage has several. |
| `Policy/Entropy Coefficient <mode>` | The coefficient in use while the controller is off. |

With [debug metrics](TrainingDashboard.md#weights--biases) on, `Debug/Entropy Controller Gate Entropy <mode>` is the value that the controller compares with the gates.
The other `Debug/Entropy Controller` metrics, such as `Perpendicular Squared` and `Net Refinement`, show the estimate behind a decision.
In their names, *refinement* is sharpening and *perpendicular* is shifting.

## Wiener-filtered policy Adam

By default, PPO filters the noise out of the policy's Adam update.
To learn how the filter works, see [Wiener-filtered Adam](../Concepts/PolicyUpdates.md#wiener-filtered-adam) in Policy updates.

To use plain Adam instead, set the `Policy Optimizer` override to `ADAM`, or set the field in the stage:

```cpp
learnerConfig.training.policy.optimizer = RocketForge::ModelOptimType::ADAM;
```

The filter applies to the policy only.
If the agent has a shared head, the filter covers the layers after it.
Choosing `WIENER_ADAM` on a PPG stage is an error.

### Settings

The fields are under `learnerConfig.training.optimizer.wiener`.
A *measurement* is the gradient of one optimizer batch in an update's first epoch.

| Training override | Field | Default | What it controls |
|---|---|---:|---|
| `Wiener Floor` | `floor` | 0.3 | The fraction of the plain Adam update that is always kept, from 0 to 1. A value of 1 gives plain Adam. |
| `Wiener Horizon` | `horizon` | 50 | How many measurements the moving averages span. At least 2. |
| `Wiener Lag` | `lag` | 10 | How many measurements are held back before they enter the statistics. Zero uses each one at once. |
| `Wiener Warmup` | `warmup` | 10 | Measurements that each history needs before its filter applies. At least 1. |
| `Wiener Steps Per Measurement` | `stepsPerMeasurement` | 0 | Adam steps taken for each measurement. Zero uses the number of PPO epochs. |

Change the steps per measurement only for a [custom algorithm](CustomAlgorithms.md#batches) that takes a different number of steps than PPO.

A weight matrix has two histories, which take turns, so its filter needs 20 measurements after the lag of 10.
With the defaults and one batch per epoch, it first applies at the 30th update.

### When you continue a checkpoint

Checkpoints store the filter's state.
Changing the policy optimizer, the horizon, or the lag restarts the policy's optimizer and keeps its weights.

### Read the logs

The gains are fractions from 0 to 1, before the floor is applied.

| Metric | Meaning |
|---|---|
| `Optimizer/Wiener Mean Gain` | The filters' mean gain. |
| `Optimizer/Wiener Max Gain` | The filters' largest gain. |
| `Optimizer/Wiener Gain EffRank` | The filters' effective rank: roughly how many directions they let through. |
| `Debug/Wiener Measurements` | How many measurements the optimizer has taken. |
| `Debug/Wiener Ready Matrices` | How many weight matrices have an active filter. |

### Cost

On ExampleBot's attention policy at 128 arenas, the filter made training about 5% slower overall than plain Adam.
To measure it on your stage, use the [training benchmark](../CLI/ConsoleTrainer.md#training-benchmark),
and warm up until `Debug/Wiener Ready Matrices` stops rising.
