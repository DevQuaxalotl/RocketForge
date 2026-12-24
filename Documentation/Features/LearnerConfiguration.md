# Learner configuration

The settings of a stage's learner: the fields stages change most often, training precision, and the settings of each learner feature other than the policy update.
For the settings of the policy update itself, see [Policy update settings](PolicyUpdateSettings.md).
For the stage structure, see [Training stages](TrainingStages.md).

## Common settings

A stage sets only what differs from the defaults.
This page gives the defaults of a new bot; one from the first release keeps [that release's](../Concepts/BehaviorVersions.md#what-each-version-does).
ExampleBot does this under **Popular Features** in [ExampleTrainingPlan.cpp](../../Bots/ExampleBot/ExampleTrainingPlan/src/ExampleTrainingPlan.cpp),
which is also where a bot made from ExampleBot turns features on or off.
For example, `learnerConfig.PPO().useSelfImitation = true` enables SIL and `learnerConfig.PPO().useSelfImitation = false` disables it.

Each part of the learner keeps its settings in its own member of `learnerConfig`:
`compute`, `networks`, `training` (the network groups and their optimizers), `rollout`, `advantages`, `critic`, `obsStandardization` and `policyUpdate`.
The algorithm's own settings are behind `learnerConfig.PPO()` or, after `learnerConfig.UsePPG()`, `learnerConfig.PPG()`.
Asking for the other algorithm's settings stops with a message naming the stage's algorithm.
`UsePPO()` and `UsePPG()` change only the algorithm's settings, so they can come before or after any other setting.

The following table lists the `learnerConfig` fields that stages change most often.

| Field | Purpose |
|---|---|
| `tsPerSave` | Timesteps between checkpoints. |
| `tsPerVersion` | Timesteps between the versions saved for self-play; at least 1 when versions are saved. |
| `skillTracker.enabled` | Rates the bot against its own older versions, which it saves itself. Usually off for the first stages. |
| `skillTracker.maxArenas` | Games a skill test plays at once. Unset follows the training arena count, within 128 and 500. |
| `savePolicyVersions`, `opponents.trainAgainstRecentVersions`, `opponents.trainAgainstRecentPercent` | Self-play against saved older versions. |
| `opponents.trainAgainstStaticPercent` | Fraction of samples played against static opponents. The other opponent settings are in `opponents` too. |
| `randomSeed` | Seeds network initialization, minibatch shuffles and the env's randomness (state setters, kickoffs, obs builders and rewards), with one stream per arena so thread scheduling doesn't change it. A stage seeds with `123` by default; `-1`, the bare learner's default, takes a seed from the clock. A resumed run mixes its checkpoint's timesteps into the seed, so it doesn't repeat the last session's starts. GPU kernels and policy sampling can still make two runs with one seed differ. |
| `policyUpdate.entropyScale` | Starting strength of the bonus for trying a variety of actions. See [Adaptive PPO entropy coefficient](PolicyUpdateSettings.md#adaptive-ppo-entropy-coefficient). |
| `policyUpdate.maskEntropy` | Normalizes entropy over the actions available in each state instead of over every action. On by default. |
| `advantages.gamma` | How far ahead rewards matter: the default of 0.998 gives a horizon of about 500 steps, and 0.99 gives about 100. |
| `policyUpdate.policyObjective.mode` | The algorithm default uses [CISPO-positive](PolicyUpdateSettings.md#cispo-positive) for PPO. PPG always uses clipped PPO. |
| `PPO().epochs` | Passes over each iteration's experience; at least 1, or the stage fails validation. |
| `critic.networkCount` | Main critic networks. Unset uses one for both PPO and PPG, and 0 trains PPO without one. See [Critic networks](#critic-networks). |
| `PPO().useGoalCritic` | A value head trained on goal outcomes, on by default. Assigning `true` or `false` turns it on or off. See [Goal critic](#goal-critic). |
| `PPO().shareCriticTrunk` | Splits each critic network into a trunk the networks share and a head of its own, without the goal critic. Off by default. See [Critic trunk](#critic-trunk). |
| `critic.useHlGauss` | The optional histogram critic head for scalar PPO. Assigning `true` turns it on. See [HL-Gauss main value](#hl-gauss-main-value). |
| `PPO().useReachability` | The reachability heads, off by default. Assigning `true` turns them on. See [Reachability heads](#reachability-heads). |
| `policyUpdate.useFisherPenalty` | The Fisher policy penalty, on by default. Assigning `true` or `false` turns it on or off. See [Fisher policy penalty](PolicyUpdateSettings.md#fisher-policy-penalty). |
| `PPO().useSelfImitation` | Opt-in rollout-based self-imitation in PPO. Assigning `true` turns it on. See [PPO self-imitation](PolicyUpdateSettings.md#ppo-self-imitation). |
| `PPO().addOns` | The bot's own registered losses and auxiliary tasks, each a name with a JSON object of settings. Empty by default. See [Training add-ons](TrainingAddOns.md). |
| `policyUpdate.normalizeAdvantages` | Normalizes advantages per batch. With this on, `entropyScale` and `training.policy.gradClipNorm` need rescaling. |
| `rollout.microBatchSize` | Most rows per pass, to save GPU memory: each batch splits into the fewest equal passes of at most this size. The override is **Micro Batch Size**, an [execution setting](../Concepts/ModelVersioning.md#execution-settings). |
| `training.policy.gradClipNorm`, `training.critic.gradClipNorm`, `training.sharedHead.gradClipNorm` | Max gradient norm of each network group (default `0.5`). |
| `compute.useTF32Matmul` | Speeds up matrix multiplication on Ampere and newer NVIDIA GPUs by using TF32, which trades some precision for speed. |
| `compute.trainingPrecision` | FP16 (the default), FP32 or BF16. FP16 needs PPO on CUDA and falls back to FP32 on the CPU and in PPG's policy phase. |
| `compute.useTrainingGraphs` | Replays the update as [CUDA graphs](../Concepts/Collection.md#captured-training-graphs), which is faster and trains the same. On by default. The override is **Training CUDA Graphs**, an execution setting. |
| `compute.fitMicroBatchToMemory` | On by default. The first CUDA updates measure the memory they need and lower the microbatch when the configured size would not fit; the run log prints the rows used (`Microbatch: N rows`), and `Progress/Micro Batch` reports them. A smaller microbatch changes speed, not results. The override is **Fit Micro Batch To Memory**, an execution setting. |
| `compute.syncPhaseTimers` | Waits for the GPU around each timed phase of the training step, so the `Timing/Phase` metrics show each phase's own GPU time. The waits slow training, so use it for benchmarks (`training-benchmark --phase-timers`). |
| `obsStandardization.enabled` | Standardizes the observations with running statistics: the whole row for dense networks, an encoder's prefix for entity networks. The networks apply the statistics themselves, so a checkpoint plays the same in skill tests, benchmarks, exports and RLBot. An encoder with `bigPadTokens`, such as ExampleBot's, can't be combined with it. |
| `networks.inference` | How the policy picks actions: `temperature`, `minActionProbability`, `deterministic`, and `fp16`, which runs the policy in FP16 on CUDA. |
| `training.optimizer.adamEpsilon` | Epsilon of the Adam and AdamW updates (default `1e-8`). A larger value damps updates for parameters with tiny gradients. Other optimizer types ignore it. |
| `training.optimizer.muon` | Settings of the `MUON` optimizer type: `momentum` (default `0.95`), `nesterov` (default on), `newtonSchulzSteps` (default `5`), and `weightDecay` (default `0`, applied to both of its halves). |

Rollout inference has CUDA graphs of its own, which training graphs don't depend on.
CPU training, Adagrad, RMSprop and PPG's critic and auxiliary phases train without graphs.

## Training precision

Training defaults to FP16 with loss scaling, on CUDA with PPO.
On the CPU and in PPG's policy phase the learner trains in FP32 instead, and logs that it fell back.
BF16 needs CUDA compute capability 8 or newer, and selecting it elsewhere is an error at startup.
FP16 and FP32 share a segment's setup identity, so you can switch between them without starting a new segment.

Weights and checkpoints stay in FP32 at every precision.
The policy picks actions in FP32 unless `networks.inference.fp16` is on, and deployed inference always uses FP32.

A batch whose gradients aren't finite is skipped whole: no network steps, and the weights and optimizer state stay as they were.
In FP16 that is part of how the loss scale adjusts itself:
a skipped batch halves the scale, and 32 finite batches in a row double it, between 1 and 65,536.
`Optimizer/AMP Loss Scale` and `Optimizer/AMP Skipped Steps` report the scale and the skipped batches.
In BF16 and FP32, `Optimizer/Skipped Steps` counts skipped batches and the log mentions each.

To compare precisions on your stage, use the [training benchmark](../CLI/ConsoleTrainer.md#training-benchmark) with `--fp16-train` or `--bf16-train`.

## Phasic Policy Gradient (PPG)

PPG trains an independent policy and one scalar critic, and periodically runs an auxiliary phase.
For how the phases work and the `learnerConfig.PPG()` settings, see [Phasic Policy Gradient](../Concepts/PPGAlgorithm.md).
Leave the agent's shared-head layers empty for PPG; a configured shared head is an error at startup.

The policy epochs use clipped PPO with the stage's entropy scale, advantage normalization, policy gradient clip norm and Fisher penalty.
The critic epochs and auxiliary phase use FP32.
A checkpoint saved partway through a cycle stores its pending rows in `PPG_AUX_BUFFER.lt`, which can reach gigabytes near the end of a cycle.
A bootstrap load starts a fresh cycle.

## Recent opponents and PFSP

For the ideas behind opponent arenas, PFSP and the skill tracker, see [Opponents and MMR](../Concepts/OpponentsAndMMR.md).

Enable `opponents.trainAgainstRecentVersions` to spend `opponents.trainAgainstRecentPercent` of learner samples on games against frozen versions.

Opponents play in fixed arenas, and the trainer logs how many at startup, for example `Opponent arenas: 7 of 16`.
A team size whose share is above zero gets at least one opponent arena, so a small percentage still meets opponents.
Static opponents count toward a team size only when one is built for its smaller team.

The default cohort has three slots and rotates one slot every 10M learner timesteps.
Keep `maxRecentVersions` above the cohort size, or no new version could join it.

Set `learnerConfig.opponents.recentSampling` in the stage or choose **Saving / Recent Opponent Sampling** in the overrides.

| Mode | Cohort selection |
|---|---|
| `Uniform` (default) | Samples distinct recent versions uniformly. |
| `Observe` | Keeps uniform selection and records the goal shares and target probabilities that PFSP would use. |
| `Hard` | Fills and rotates individual slots using prioritized fictitious self-play (PFSP). |

By default `learnerConfig.opponents.pfspKickoffOnly` counts only goals in episodes that a kickoff setter started, fuzzed kickoffs included.
Set **Saving / PFSP Kickoff Only** to false to count goals from every recent-opponent episode.
Observe and Hard carry their estimates in checkpoints, across every stage of a build with the same goal filter.
The reported goal shares are raw, while Hard samples from [shares shrunk toward 50%](../Concepts/OpponentsAndMMR.md#choosing-recent-opponents-with-pfsp).

`Opponents/PFSP Goal Share <matchup>` reports the learner's share of this iteration's goals against the recent versions,
and `Opponents/PFSP Worst Goal Share <matchup>` its estimated share against the selectable version that beats it most.
`Opponents/PFSP Largest Target Share` is the largest draw share PFSP gave one version, and `Opponents/PFSP Versions Faced` counts the versions played.
`Opponents/Recent Sample Fraction` and `Opponents/Recent Active Versions` report the learner samples from recent versions and how many were in play.
With [debug metrics](TrainingDashboard.md#weights--biases) on, `Debug/PFSP` and `Debug/Recent Opponents` break these down by version.

## Goal critic

For why the goal critic exists and how it works, see [Goal critic and reachability](../Concepts/GoalCriticAndReachability.md).

By default, PPO trains a scalar goal critic on actual team outcomes and adds a small share of its advantage to the main one.
To turn it off for a stage, set `learnerConfig.PPO().useGoalCritic = false` or set the `Training / Goal Critic` override to false.
A continued segment whose saved setup had it off gets it from the override.
The stage's code turns it on there only if you choose **Overwrite** or **Start New Segment** when the GUI says the setup changed.
Goals should terminate the episode.

| Training override | Default | What it controls |
|---|---:|---|
| `Goal Critic Beta` | 0.25 | Spread of the goal advantage as a fraction of the main advantage's spread. Zero still trains the shared value features. |
| `Goal Gamma At Eight Ticks` | 0.9994 | Goal discount per eight ticks. The per-decision discount is about 0.9997 at tick skip 4; both give a half-life of about 77 seconds of play. |
| `Goal Critic LR` | 0.000045 | Learning rate of the goal head. The shared value trunk uses the main critic learning rate. |

Goal GAE uses the stage’s configured GAE lambda at every tick skip.
To preserve the decay of an eight-tick GAE lambda of 0.95, set `GAE Lambda` to `0.95^(tickSkip / 8)`, or about 0.9746794 at tick skip 4.

`Goal Critic/` metrics report the head's loss, its blend and its correlations with the goals that followed.
`Goal Critic/Blend Beta` is the blend weight, and `Goal Critic/Blend Scale` is the factor that weight gives the goal advantages this iteration.

Turning the goal critic on for an existing model takes the shared trunk from the first critic network and starts a fresh goal head, and the critics' optimizers restart.
With several critic networks, the others start as copies of the first, so what they first predict can change.
Turning it off folds the trunk back into each critic, unless `shareCriticTrunk` keeps it, and the critics keep their predictions.

### Critic trunk

The goal critic splits each main critic into a trunk the networks share and a head of its own.
The trunk takes the critic's encoder and the first half of its layers, rounded up; each head keeps the rest.
`learnerConfig.PPO().shareCriticTrunk = true` makes the same split without the goal critic,
for a [training add-on](TrainingAddOns.md#rollout-hooks) whose head should share the critic's trunk, as the goal head does.
With the goal critic on, it changes nothing.
A PPG stage ignores it, it has no override, and a critic without an encoder or hidden layers has no trunk to share.

The trunk trains at the main critic learning rate, from the critic's loss and from any add-on loss on its features.
Checkpoints hold it as `CRITIC_TRUNK.lt`, with its optimizer.
Turning the setting on or off converts an existing model as turning the goal critic on or off does, and starts a new segment when the layout changes.

## HL-Gauss main value

For how the histogram head works, see [Critic networks and HL-Gauss](../Concepts/CriticNetworks.md#hl-gauss).

HL-Gauss is off by default.
To turn it on, assign `true` to `learnerConfig.critic.useHlGauss`, whose fields hold the settings below, or set `Training / HL-Gauss` to true.
A continued segment whose saved setup had it off gets it from the override.
The stage's code turns it on there only if you choose **Overwrite** or **Start New Segment** when the GUI says the setup changed.
PPG and decomposed critics can't use it.

| Training override | Default | Unit or behavior |
|---|---:|---|
| HL-Gauss Bins | 101 | Number of equal-width bins, from 2 to 4096. |
| HL-Gauss Support | 8 | Positive endpoint of symmetric support in the units of the critic loss. |
| HL-Gauss Sigma Ratio | 0.75 | Gaussian standard deviation in bin widths. |
| HL-Gauss Warm Passes | 50 | Minimum completed PPO updates that trained the histogram. Zero starts a fresh learner live. |
| HL-Gauss Tolerance | 0.02 | Maximum allowed deficit relative to the scalar score at handoff. |
| HL-Gauss LR | 0 | Zero inherits the scheduled critic LR. Setting the critic LR to zero freezes the histogram. |
| HL-Gauss Fresh Start | false | Allows zero warm passes when seeding from a checkpoint without compatible histogram weights. |
| Critic Target Lambda | same as GAE lambda | Optional independent scalar PPO target lambda (`learnerConfig.advantages.criticTargetLambda`). Set to 1 for discounted returns with timeout bootstraps. |

The `Value/HLG` metrics report the loss, the fraction of targets outside the support, both critics' quality scores, and whether the histogram is live.
With unstandardized returns, choose the support in the stage's reward units.
In a new segment, changing the support, the bin count or the trunk starts a new histogram.

## Critic networks

For why the learner can train several critics, see [Critic networks and HL-Gauss](../Concepts/CriticNetworks.md).

PPO trains one main critic by default.
Set `learnerConfig.critic.networkCount` in the stage, or the `Training / Critic Networks` override, to train another number.
Zero is for a stage whose [training add-on brings its own critic](TrainingAddOns.md#replacing-the-critic).
ExampleBot trains one, because a second [fit returns no better](../Internals/CriticArchitectureValidation.md#main-critic-count).
PPG trains one critic network and its auxiliary value head; any other number on a PPG stage is an error.

With several networks, `Critic/Twin Disagreement` reports how far they are from their mean on average, scaled so that for two networks it is the difference between them.

Resuming with more networks than the checkpoint saved starts the new ones from the first network's weights, with fresh optimizers.
Resuming with fewer keeps the first ones.
A checkpoint saved without a critic starts it from its initial weights.

## Recent-opponent inference

`learnerConfig.networks.inference.perSlotOpponentInference` chooses how recent opponents run inference.
Unset, they run one inference per slot when their policy or shared head has an entity encoder,
and batch their model weights otherwise.
A dense policy can opt into per-slot inference with `true`.
`false` with an attention policy is a configuration error when the networks are built.
The setting isn't part of the setup hash.

## Optimizer type

Each network group trains with its own optimizer, chosen in the stage's `learnerConfig.training`.
`training.defaultOptimizer` is the one every group uses unless it chooses its own:
`ADAM` (the default), `ADAMW`, `ADAGRAD`, `RMSPROP`, `MAGSGD`, or `MUON`.
`training.policy.optimizer`, `training.critic.optimizer` and `training.sharedHead.optimizer` choose a group's own.
A PPO policy with no choice of its own trains with `WIENER_ADAM`, Wiener-filtered Adam, when the default is `ADAM`.
With any other default, or with `training.wienerPolicyForPPO` off, the policy uses that default too.
The `Training / Optimizer Type` override sets the default, and `Training / Policy Optimizer` the policy's own choice.
A group can also train with an optimizer of the bot's own; see [Custom optimizers](CustomOptimizers.md).
MagSGD normalizes the gradient across the group and leaves the weights unchanged when its norm is zero.
Muon updates the two-dimensional weights of hidden dense layers, including the first dense layer after an entity encoder or shared head.
AdamW updates the raw-observation input layer or entity encoder, the output projection, biases and normalization parameters.
Muon's update is scaled to match AdamW's, so Adam-range learning rates carry over.
Switching an existing build to or from `MUON` keeps the weights but resets the optimizer state, with a warning, on the first load.

## Scheduled hyperparameters

This feature is experimental.

A `RocketForge::ScheduledFloat` field can follow a schedule instead of staying constant.
Three fields accept one: `policyUpdate.entropyScale`, and the learning rates through the stage's `learningRate`
(or `training.policy.learningRate` and `training.critic.learningRate` separately).
The value is fixed during an iteration, updates between iterations,
and is logged with the other values in use: the entropy coefficient, and `Policy/Learning Rate` and `Critic/Learning Rate`.
Warm start multiplies the scheduled policy learning rate, and `Policy/Learning Rate` includes it.

A schedule has a `RocketForge::ScheduleShape`:

| Shape | Behavior |
|---|---|
| `SINE` | Oscillates around a target. Built with `RocketForge::ScheduledFloat(target, amplitude, period)`. |
| `LINEAR` | Ramps one way at a constant rate. |
| `COSINE` | Ramps one way along a half cosine: slow at both ends, fastest in the middle. |
| `EXPONENTIAL` | Ramps one way by a constant ratio, which suits learning rates. Both endpoints must be non-zero and share a sign. |

`RocketForge::ScheduledFloat::Ramp(shape, startValue, endValue, startTimestep, endTimestep)` builds a one-way ramp.
It holds `startValue` before `startTimestep` and `endValue` after `endTimestep`.
Timesteps are the build's total timesteps, not the stage's.
Any `ScheduledFloat`, entropy scale included, accepts a ramp.
Queue validation rejects a schedule that can't run before training starts:
non-finite values, a non-zero amplitude without a period (including a ramp that ends before it starts),
or an exponential ramp that crosses zero.

```cpp
// target 0.02, +/- 0.01, one full cycle per 10M timesteps; the entropy controller has to stay off
learnerConfig.policyUpdate.entropyScale = RocketForge::ScheduledFloat(0.02f, 0.01f, 10'000'000);

// Decay the learning rate from 1.5e-4 to 4e-5 between 3B and 5B build timesteps
learningRate = RocketForge::ScheduledFloat::Ramp(RocketForge::ScheduleShape::EXPONENTIAL, 1.5e-4f, 4e-5f, 3'000'000'000, 5'000'000'000);
```

Assigning a plain `float` makes the value constant again.
The training setup records a schedule's parameters in its `Schedules` group, so adding or changing one starts a new segment.
Param Testing overrides in that group take `<name> Shape` (`sine`, `linear`, `cosine`, or `exponential`), `Target`, `Amplitude`,
`Period Timesteps`, and `Start Timestep`, where `<name>` is `PPO/Entropy Scale`, `PPO/Policy LR`, or `PPO/Critic LR`.

Keep these effects in mind when you schedule entropy:

- **Play quality varies over a cycle.**
  The bot explores more near each peak, so skill ratings and the final checkpoint depend on where they fall in it.
- **The right values depend on advantage normalization.**
  With `policyUpdate.normalizeAdvantages` on, divide the entropy scale by the stage's advantage standard deviation.
- **A sine schedule always swings back up.**
  To start high, decrease once and stay there, use a ramp.

## Reachability heads

For why the reachability heads exist and how they learn, see [Goal critic and reachability](../Concepts/GoalCriticAndReachability.md#the-reachability-heads).

The reachability heads are off by default.
To turn them on in a PPO stage, set `learnerConfig.PPO().useReachability = true` or set `Training / Reachability` to true.
A continued segment whose saved setup had them off gets them from the override.
The stage's code turns them on there only if you choose **Overwrite** or **Start New Segment** when the GUI says the setup changed.
PPO then trains two heads:
one learns which future ball states the car's actions lead to relative to the car, and the other in the attacking team's frame.

The heads can influence the bot in three ways:
- With a shared head, their loss trains it, so it reaches both the policy and the critic. Encoder coupling replaces this.
- Without a shared head, [encoder coupling](#encoder-coupling) trains the policy's and the critic's own hidden layers instead. It's off by default.
- With or without one, [reward gating](Rewards.md#reachability-gating) scales down the shaping rewards you mark. It's off by default.

An agent with no shared head, coupling or gating pays for the heads in training time without any effect on the policy.

| Training override | Default | What it controls |
|---|---:|---|
| `Reach LR` | 0.0003 | Learning rate of the heads. Must be positive. |
| `Reach Loss Weight` | 0.5 | Weight of the heads' loss. Must be positive. |
| `Reach Activation` | the agent's | Activation of the reachability networks; unset, `learnerConfig.auxiliaryActivation`. |
| `Reach Car State` | off | An extra head that learns the car's own future state. |
| `Reach Diagnostic Interval` | 16 | Iterations between diagnostic scorings of the rollout. Zero turns them off. |
| `Reach Reward Gate` | off | Turns on [reward gating](Rewards.md#reachability-gating), which scores every row. |

Checkpoints save the heads, and loading one without them starts fresh heads.
On ExampleBot's attention policy at 128 arenas, the two heads without the gate cost about 2.5% of overall training speed.

### Encoder coupling

Encoder coupling lets reachability train the policy and the critic of an agent without a shared head.
Turn it on in the stage, or set both `Training / Reachability` and `Training / Reach Encoder Coupling` to true:

```cpp
learnerConfig.PPO().useReachability = true;
learnerConfig.PPO().useReachability->encoderCoupling.emplace();
```

Each network then gets an action encoder of its own that reads its middle hidden layer, so the loss shapes the features both networks act on.
Both networks need a hidden layer.
Turning coupling on or off starts a new segment with fresh encoders.

| Training override | Default | What it controls |
|---|---:|---|
| `Reach Grad Share` | 0.03 | The norm of the added gradient, as a share of the trunk's other gradient. |
| `Reach Detached Steps` | 100,000,000 | Timesteps the encoders train alone before they affect the networks. |
| `Reach Ramp Steps` | 200,000,000 | Timesteps over which the share then rises to its full value. |

The share exists because the whole reachability gradient would swamp PPO's: on a trained dense agent it was 15 to 300 times as large.
Raise it carefully: on that agent a share of 0.1 raised the policy's entropy from 0.59 to 0.94 within 30 million steps, while 0.03 left it unchanged.
A resumed segment continues the ramp.

`Reach/Coupling` reports how far the share has ramped in,
`Reach/Policy Grad Share` and `Reach/Critic Grad Share` the shares added,
and `Reach/Policy Full Grad Share` and `Reach/Critic Full Grad Share` what the whole gradient would have been.
