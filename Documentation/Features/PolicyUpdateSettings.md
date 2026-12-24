# Policy update settings

The settings of the PPO policy update: the policy objective, the Fisher penalty, self-imitation, the entropy controller and Wiener-filtered Adam.
For why each exists and how it works, see [Policy updates](../Concepts/PolicyUpdates.md).
For the other learner settings, see [Learner configuration](LearnerConfiguration.md).
The defaults here are a new bot's; one from the first release keeps [that release's](../Concepts/BehaviorVersions.md#what-each-version-does).

## CISPO-positive

CISPO-positive is the default policy objective for PPO stages; see [how it works](../Concepts/PolicyUpdates.md#cispo-positive).
To use the classic clipped objective, set `learnerConfig.policyUpdate.policyObjective.mode = RocketForge::PolicyObjective::ClippedPPO;`
or select `clipped-ppo` under `Training / Policy Objective`.
`PolicyObjective::CispoPositive` or `cispo-positive` selects CISPO-positive the same way.
Its `lowerClip` and `upperClip` default to `0.20` and `0.28`; actions with zero or negative advantage use `clipRange`.
With advantage normalization on, the sign comes from the normalized optimizer batch.

You can switch objectives on a trained policy: its weights and inference format fit both,
and the entropy controller, if it is on, keeps its coefficient and adapts from there.

## Fisher policy penalty

For what the penalty measures and how its coefficient adapts, see [Policy updates](../Concepts/PolicyUpdates.md#the-fisher-penalty).

The penalty is on by default, for PPO, PPG's policy phase and transfer learning.
To turn it off, set `learnerConfig.policyUpdate.useFisherPenalty = false` or set `Training / Fisher Penalty` to false.
A purely linear actor has no hidden layers to measure, so it needs the penalty off.

| Training override | Stage field under `learnerConfig.policyUpdate.useFisherPenalty` | Default |
|---|---|---|
| Fisher Penalty | the optional itself | `true`. With it off, setting any of the others is an error. |
| Fisher Coefficient | `coefficient` | `0.0001`. The starting coefficient for a fresh adaptive calibration, or the coefficient for fixed control. Must be above zero. |
| Fisher Rows Per Batch | `rowsPerBatch` | `1024`, or every row of a smaller batch. More rows cost proportionally more and rarely help. |
| Fisher Rows Per Chunk | `rowsPerChunk` | `1024`. Lower it to reduce memory; it does not change the result or the training setup identity. |
| Fisher Gradient Probe | `gradientProbe` | `true`. Measures the penalty's share of the gradient, which adaptive control needs. |
| Fisher Estimator | `estimator` | `action-projection`, which covers every legal action in one pass, or `sampled-action`, which draws one per row and is noisier on a sharply trained policy. |
| Fisher Control | `control` | `adaptive`, or `fixed`, which uses `coefficient` throughout. |
| Fisher Target Channel KL | `targetChannelKL` | `0.1` nats. |
| Fisher Max Grad Share | `maxGradShare` | `0.15`. The cap takes priority over the floor and over the coefficient limits. |
| Fisher Min Grad Share | `minGradShare` | `0.02`. Must be below the maximum. Zero lets the coefficient fall to the minimum coefficient whenever the target is met. |
| Fisher Adapt Rate | `adaptRate` | `0.05`, the largest change in the log coefficient per update. |
| Fisher Smoothing Updates | `smoothingUpdates` | `16`, the averaging horizon for channel scores and the gradient share. |
| Fisher Minimum Coefficient | `minCoefficient` | `0.00001`. |
| Fisher Maximum Coefficient | `maxCoefficient` | `0.01`. |

Adaptive control saves its state with each checkpoint.
A run that continues a checkpoint of the same policy architecture restores it, also in a new segment or stage,
and steers toward any changed targets from there.
The settings are part of the training setup identity while the penalty is on, apart from the gradient probe and the chunk size.

| Metric | Meaning |
|---|---|
| `Optimizer/Fisher Penalty` | The coefficient times the raw score, which is `Debug/Fisher P`. |
| `Optimizer/Fisher Coefficient` | The coefficient this pass used. `Debug/Fisher Next Coefficient` is the next one. |
| `Optimizer/Fisher Grad Share` | The norm of the penalty's gradient over the norm of the rest of the actor's gradient, before clipping. |
| `Optimizer/Fisher Max Channel KL` | The estimated KL divergence from removing the most sensitive channel. |
| `Optimizer/Fisher Smoothed Channel KL` | The same after averaging, which adaptive control compares with the target. |
| `Debug/Fisher Peak Ratio` | How far the largest channel score stands above its layer's mean, in the layer `Debug/Fisher Peak Site` names. |

The default target sits between healthy and over-sensitive policies in our measurements:
young policies read under 0.01 nats of maximum channel KL, a dense policy at 2 billion steps 0.02–0.03,
and the same policy after 31 billion steps without the penalty 0.2–0.47.

## PPO self-imitation

For how self-imitation selects and weights actions, see [Policy updates](../Concepts/PolicyUpdates.md#self-imitation).

Self-imitation is off by default.
Enable it with `learnerConfig.PPO().useSelfImitation = true` or the `Training / Self Imitation` override.
Its settings are fields of `learnerConfig.PPO().useSelfImitation`, and each has an override:

| Training override | Field | Default | What it controls |
|---|---|---:|---|
| `SIL Coefficient` | `coefficient` | 0.05 | Weight of the extra training term. |
| `SIL Return Warmup Updates` | `returnWarmupUpdates` | 5 | Rounds of training the strong-outcome predictor gets before it selects actions. |
| `SIL Scoring Warmup Updates` | `scoringWarmupUpdates` | 300 | Updates to the scoring predictors before the second check starts. |
| `SIL Admission Quantile` | `admissionQuantile` | 0.70 | Percentile an action must beat on each check. |
| `SIL Return Expectile` | `returnExpectile` | 0.8 | How far above the average outcome the strong-outcome predictor aims. |
| `SIL Scoring Expectile` | `scoringExpectile` | 0.75 | How far above the average the two scoring predictors aim. |
| `SIL Return LR` | `returnLearningRate` | 1e-4 | Learning rate of the strong-outcome predictor. The scoring predictors use the critic's. |
| `SIL Max Return Rows` | `maxReturnRows` | 98304 | Steps of each rollout the strong-outcome predictor trains on. |
| `SIL Scoring Grad Clip Norm` | `scoringGradClipNorm` | 0.5 | Max gradient norm of the scoring predictors. |

Setting one of these with self-imitation off, or on a PPG stage, is an error.
The strong-outcome predictor uses the agent's default activation, or the one `Self Imitation Return Activation` names; the scoring predictors use the critic's.
Checkpoints save the predictors, and a checkpoint without them starts them fresh.

`SIL/Frac` is the fraction of actions selected, `SIL/Mean W` their average weight and `SIL/Loss` the extra loss.
`SIL/Gate Uses Hpos` tells whether the second check is active.

## Adaptive PPO entropy coefficient

For what the controller measures and how it decides, see [Policy updates](../Concepts/PolicyUpdates.md#the-adaptive-entropy-controller).

By default, PPO uses the stage's `Entropy Scale` as it is.
The controller adjusts it automatically from there, but only [with very large iterations](../Concepts/PolicyUpdates.md#why-it-is-off-by-default) can it measure enough to act.

| Mode | When to use it |
|---|---|
| `off` (default) | Use a fixed coefficient or your own [entropy schedule](LearnerConfiguration.md#scheduled-hyperparameters). |
| `adaptive` | Let the controller adjust the coefficient. |
| `shadow` | Keep a fixed coefficient and log what the controller would have done. |

Set the mode with `learnerConfig.PPO().useEntropyController`, where `true` is `adaptive`, or with an override:

```json
{ "kind": "hyperparameter", "group": "Training", "name": "Entropy Controller", "value": "adaptive" }
```

Adaptive and shadow modes need a constant starting coefficient within the limits below, and at least five arenas.
With five to seven arenas, set `Entropy Arena Groups` to the arena count.
PPG always uses the stage's entropy scale directly.

| Training override | Default | What it controls |
|---|---:|---|
| `Entropy Arena Groups` | 8 | Number of arena groups used to check agreement. At least five, with at least one arena each. |
| `Entropy Window Timesteps` | 200,000,000 | Timesteps of measurements averaged for each decision. Must be at least four times `Timesteps / Iteration`. |
| `Entropy Target Ratio` | 5 | Desired ratio of sharpening to shifting. |
| `Entropy Gain Per Million Steps` | 0.003 | Change in the coefficient's logarithm per million timesteps for each unit of log error from the target. |
| `Entropy Minimum Coefficient` / `Entropy Maximum Coefficient` | 0.003 / 0.3 | Lowest and highest coefficient the controller can use. |
| `Entropy Upper Gate` / `Entropy Lower Gate` | 0.84 / 0 | The coefficient isn't raised while entropy is above the upper gate, or lowered while it is below the lower one. |

The gates measure entropy as a share of each state's maximum, the log of the number of actions valid in it.
They use that scale whether or not `Mask Entropy` is on, so a gate means the same with any action parser.

### Team sizes

Under one coefficient, team modes settle at higher entropy than 1v1.
`1v1 Entropy Scale`, `2v2 Entropy Scale` and `3v3 Entropy Scale` give those team sizes their own; a mode without one uses `Entropy Scale`.
ExampleBot's stages use 0.02 in 1v1, 0.016 in 2v2 and 0.008 in 3v3.
An uneven matchup uses its larger team's coefficient, as reward weights do.
Arenas are told apart by player count, so 1v3 counts as 2v2.

The controller steers each team size on its own, from that team size's rows alone.
Each report ends in its team size, for example `Entropy Controller/Coefficient 3v3`, even when a stage has only one.
A team size's window counts only its own timesteps, so three equal team sizes each take three times as long to fill theirs.

### What to expect

Decisions start once a quarter of the window has filled, so a fresh run holds its starting coefficient for tens of millions of timesteps.
These counts are the team size's own timesteps, so a stage that splits its games across several takes longer for each.
After that the coefficient moves slowly: far from the target, by at most a factor of about 1.8 per 100 million timesteps at the default gain.
The window lags the policy by about 100 million timesteps, so the coefficient can overshoot by up to that factor before it turns.
Noisy measurements delay decisions rather than mislead them.

Continuing a checkpoint of the same policy architecture in adaptive mode restores each team size's coefficient, also in a new segment or stage.
A team size the checkpoint didn't control starts at the configured coefficient;
a checkpoint from before coefficients were saved with their team size gives its one coefficient to every size.
Continuing the same segment restores the window too; a new segment or stage starts with an empty one, because its rewards can differ.
Shadow mode always uses the configured coefficient, and passes none on to a later adaptive stage.
When a saved coefficient is discarded, the log says why.

### Reading the logs

| Metric | Meaning |
|---|---|
| `Entropy Controller/Coefficient`, `Next Coefficient` | The coefficient in use, and the one the controller chose for the next update. With the controller off, it is `Policy/Entropy Coefficient <mode>` instead. |
| `Entropy Controller/Decision` | +1 to raise, 0 to hold, −1 to lower. |
| `Entropy Controller/Gated` | 1 when a gate blocked the decision: the ratio called for more exploration, say, but entropy was already above the upper gate. |
| `Entropy Controller/Window Updates` | How many updates the window holds. |
| `Entropy Controller/Invalid Window` | 1 when the window gave no usable estimate, so the coefficient held. |
| `Policy/Entropy <mode>`, `Policy/Gate Entropy <mode>` | With several team sizes, each one's entropy, as training normalizes it and on the gates' scale. |

With one team size, `Policy/Entropy` is its entropy.
With [debug metrics](TrainingDashboard.md#weights--biases) on, `Debug/Entropy Controller Gate Entropy <mode>` is the value compared with the gates,
and the other `Debug/Entropy Controller` metrics, such as `Perpendicular Squared` and `Net Refinement`, show the estimate behind a decision.

## Wiener-filtered policy Adam

By default, PPO filters the policy's Adam update; see [how the filter works](../Concepts/PolicyUpdates.md#wiener-filtered-adam).
To opt out, set `learnerConfig.training.policy.optimizer = RocketForge::ModelOptimType::ADAM` in a stage, or `Training / Policy Optimizer` to `ADAM` in a preset.
It applies to the policy only, so with a shared head it covers the layers after it, and choosing `WIENER_ADAM` on a PPG stage is an error.

The filter's settings are `learnerConfig.training.optimizer.wiener`:

| Training override | Default | Meaning |
|---|---:|---|
| Wiener Floor | 0.3 | Fraction of the ordinary Adam update kept in every direction, from 0 to 1. A value of 1 gives the plain Adam update. |
| Wiener Horizon | 50 | How many measurements the moving averages span. Minimum 2. |
| Wiener Lag | 10 | Fresh gradient measurements held back before they enter the statistics. Zero uses the current measurement. |
| Wiener Warmup | 10 | Measurements each history needs before its filter applies. Minimum 1. |
| Wiener Steps Per Measurement | 0 (use PPO epochs) | Adam steps taken on each fresh measurement, for a [custom algorithm](CustomAlgorithms.md#batches) that takes another number than PPO. |

With one batch per epoch and the defaults, a filter first applies at the 30th update.
`Optimizer/Wiener Mean Gain`, `Max Gain` and `Gain EffRank` report the filters' mean and largest gain and effective rank, before the floor.
`Debug/Wiener` holds the measurement count and how many matrices have an active filter.

Checkpoints store the filter's state.
Switching the policy optimizer, the horizon or the lag restarts the policy's optimizer and keeps its weights.

On ExampleBot's attention policy at 128 arenas, the filter made training about 5% slower overall than plain Adam.
To measure it on your stage with the [training benchmark](../CLI/ConsoleTrainer.md#training-benchmark),
warm up until `Debug/Wiener Ready Matrices` stops rising.
