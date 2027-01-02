# Upgrade to the new learner

This release rebuilds RocketForge's learner.
Your saves need a one-time conversion, and bot code needs a few mechanical edits.
This page lists what to change when you come from the first release, in the order you'll meet it.

1. [Convert your saves](#convert-your-saves).
1. [Update your training plan and stages](#training-plans-and-stages).
1. [Update your agent and network code](#agents-and-networks), including the new include paths and namespace.
1. [Check your saved settings and presets](#saved-settings-presets-and-overrides).
1. [Read the behavior changes](#behavior-and-default-changes) that affect how a run trains.
   A bot you've already trained keeps its observations, action masks, and learner defaults; see [Behavior versions](Concepts/BehaviorVersions.md).
1. [See when a bot starts a new segment](#setup-hashes-and-segments).

For the build changes, see [Build and link](#build-and-link).

## Convert your saves

Training, the model benchmark, and RLBot refuse a Models folder saved by an older RocketForge.
Convert each agent's folder once, in ForgeGUI or on the command line.

The conversion first copies every file it changes into a backup folder beside the converted one.
Saves it can't keep move into the backup instead of being deleted.

To convert in ForgeGUI:

1. Stop any trainer that's using the agent's saves.
   The conversion refuses to run while a trainer holds one of the folder's builds.
1. Select the agent.
   The GUI offers to convert its old saves.
1. Click **Convert Saves**.
   When it's done, the GUI shows how many files it updated and where their originals are.

If you click **Not Now**, the GUI asks again when you do something that would write to those saves, such as **Start Training**, **New Build**, or **Import Model**.

To convert on the command line:

1. Stop any trainer that's using the agent's saves, and close the GUI.
1. Run `upgrade-saves` with the agent's Models folder.
   The error that refused the folder names the exact command to run.

   ```powershell
   .\out\build\forge\ForgeConsoleTrainer.exe upgrade-saves "Bots\ExampleBot\ExampleAgent\Models"
   ```

You can choose the folder in other ways:

- With no folder, the command converts the Models folder of `--agent`.
  Without `--agent`, it uses the agent that the GUI last selected, or `example-agent` if there's none.
- The folder can be a model folder outside an agent, such as a copied RLBot folder.
- The folder can't be a build or segment folder inside a Models folder.
  Pass the Models folder itself.

When the conversion finishes, it writes `save_format.json` into the folder.
Running it again on a converted folder changes nothing.
For all the options, see [`upgrade-saves`](CLI/ConsoleTrainer.md#upgrade-saves).

After you convert a folder, don't use its checkpoints with an older build.
The older build reads the new ratings in its old units.

### If the conversion stops

A conversion that stops leaves the folder unmarked, and the error names the file it couldn't convert.
Fix the cause and run the command again.
The second run finishes the first one's work.
Each run has its own backup folder, so the true originals are split between them, and the second run names both.

A training setup saved without its agent setup is filled from the agent's current code, so the program you run must have that agent built in.
Run `upgrade-saves` from the same build you train with.

### What isn't converted

- **Settings files**, such as presets, queues, the GUI's settings, and benchmark settings.
  They convert each time they're read, because they're copied and shared outside any Models folder.
  A file keeps its old keys until it's saved again.
- **Model benchmark libraries.**
  They upgrade themselves to schema 8 when opened for writing.
  A read-only open of an older library still reads its results.
- **Segments without a `training_setup.json`.**
  Their rewards and settings can't be rebuilt.
  Such a segment still runs as the agent's current setup on RocketSim v2, and the GUI still offers to assign the current setup to it.
- **Folders you import from.**
  An import converts its own copy, so you can import from an unconverted folder.

### What the conversion rewrites

You don't need to act on anything in this section.
It's a reference for when a converted file looks different from what you expect.

Checkpoints and policy versions:

- Checkpoint statistics move to their current field names.
- The compatibility records of recent policy versions move to the current schema.
  A recent version or skill benchmark without a record can't be checked against a current build, so it moves into the backup.
  Training used to delete such recent versions when it started.
- Recent policy versions and skill benchmarks drop their action parser's class name, because their policy key already says which policies fit them.
- Dense networks trained with "Standardize Obs" get the observation scaling they trained behind, which only the trainer used to apply.
  A recent version or benchmark takes it from the nearest checkpoint in the same segment.

Agent setups (`agent_setup.json`, and the copies in `training_setup.json` and `static_opponents.json`):

- An agent-wide activation becomes `default_activation`, and each head's training activation is written out.
  Where an old dense model's head activation differed from the agent's, the converter keeps the one that training used.
- A missing car or action delay is written.
- A setup with no recorded simulator is recorded as RocketSim v2.
- `decomposed_critic: true` becomes `critic_value_heads: "PerReward"`, and a false one is dropped.
- Each head's `add_layer_norm` is set to the agent's `add_layer_norm`, which is what every network trained with.
- Saves from the first release record no behavior version, so they stay at version 1.

Training setups (`training_setup.json`):

- A setup without an agent setup gets the agent's current one, at behavior version 1.
- It also gets its recorded simulator and one "Training Precision" setting, which is FP32 when none was saved.
- It gets the LeakyReLU auxiliary activations that an agent-wide setup implied.
- Retired settings are removed.
- A "Rating Drift Per 100M" setting becomes "MMR Drift Per 100M", multiplied by 1.3068 into MMR units.
- Each network's optimizer, which the agent setup used to record, becomes a "Policy Optimizer", "Critic Optimizer", or "Shared Head Optimizer" setting.
- Each segment's `setup_hash` is computed again from its converted setup, so converted segments keep matching their stages.

Segments and builds:

- Older segments get a `segment_id`, `last_trained_at`, a `main` branch, and their start timestep.
  They lose `segment_revision`, also in `rlbot_exports.json`.
- Segments with names such as `S1` and `S2` are renamed to version IDs after the build's newest, in their old order.
  Their folders are renamed too, and so are the references to them inside the build.
  A reference in a file outside the Models folder keeps the old name.
- Benchmarks get their IDs, stray `Skill Benchmarks` folders move into their build, and `benchmarks.json` is completed.
- Imported model manifests move to their current fields.

Ratings and opponents:

- Every stored skill rating moves to the MMR scale and is stamped with `mmr_scale_version`.
  That covers checkpoints, benchmarks, segment baselines, and the opponent and reference registries.
  A bare mean becomes an estimate with the tracker's default starting uncertainty.
- An opponent or skill reference entry without a saved setup gets its checkpoint's setup.
  If there's no setup to find, it plays with its source agent's current setup, as hand-written entries do.

## Training plans and stages

### Move each setting to its owner

`learnerConfig` used to hold most settings in the flat `ppo` and `ppg` groups.
Its settings are now grouped by what they control.
Move each line in your stages to its new place:

| Old | New |
|---|---|
| `learnerConfig.ppo.*` and `.ppg.*` batch sizes, `timestepsPerIteration`, CUDA graphs | `learnerConfig.rollout.*` |
| `gaeGamma` and `gaeLambda` (now `gamma` and `lambda`), reward clip, return standardization | `learnerConfig.advantages.*` |
| clip range, objective, entropy scale, mask entropy, advantage normalization, guiding policy | `learnerConfig.policyUpdate.*` (the guiding policy is an optional) |
| learning rates, clip norms, optimizer settings, warm start | `learnerConfig.training.*` |
| network configs, temperature, `minActionProbability`, `deterministic` | `learnerConfig.networks.*` (temperature is `networks.inference.temperature`) |
| device, TF32, bf16 | `learnerConfig.compute.*` |
| decomposed critic settings | `learnerConfig.critic.decomposed`; it is switched on from the agent (see [Agents and networks](#agent-and-model-code)) |
| observation standardization | `learnerConfig.obsStandardization` |
| `epochs` | `learnerConfig.PPO().epochs` |
| PPG's `aux*` settings | `learnerConfig.PPG().auxiliary.*` |
| `algorithm = PPG` | `learnerConfig.UsePPG()` |
| `GGL::LearnerConfig`, `PPOLearnerConfig` | `RocketForge::LearnerConfig` |
| `useHalfPrecisionTraining` | `learnerConfig.compute.trainingPrecision` |
| recent and static opponent settings | `learnerConfig.opponents.*` |

### Delete removed settings

Delete these lines, because their settings are gone:

- `ppo.useHalfPrecision`, the half-precision inference copy.
  `networks.inference.fp16` now runs the policy in FP16 on CUDA, and `compute.trainingPrecision` sets the training precision.
- `ppo.maxEpisodeDuration`, which cut a trajectory for the learner without resetting the game.
  Collection now cuts every episode the same way at the end of each iteration, so a bot you've already trained needs no replacement.
  A bot trained from scratch also gets a 120 s `TimeoutCondition` from the base stage, which does reset the game.
- `ppo.overbatching`.
  Each epoch now splits its rows evenly into the whole number of batches nearest to `batchSize`.
- `resampleStaticOpponentEveryEpisode`.
  An opponent arena now draws one of the static opponents in play for every episode.
- `otimType = ...` on the agent.
  Set `learnerConfig.training.defaultOptimizer` in the stage instead.

### Update stage and reward code

Check your code for each of the following:

- **An override of `TrainingStage::GetStateSetter`.**
  It's no longer virtual.
  Override `BuildStateSetter(blue, orange, filter, role)` instead.
- **An override of `GetFilteredRewards`, `CombineRewards`, `CombineRewardSpecs`, or `CombineStateSetters`.**
  These are no longer virtual either.
  Move what the override did into `GetRewards`, `GetRewardSpecs`, or `GetStateSetters`.
  An override that isn't marked `override` still compiles, but training no longer calls it.
- **A reward passed to `CombineRewards` that wraps a base reward with a weight of 0.**
  `CombineRewards` now deletes those base rewards, which used to leak.
  Wrap a new instance instead.
- **A `RewardWrapper` around a `ZeroSumReward`.**
  It now stops with an error unless it overrides `GetAllRewardsInto`.
  It used to drop the teammates' and opponents' shares without a message.
  Make the `ZeroSumReward` the outer one.
- **A focus state setter.**
  It must override `UsesFocusCar()`.
- **An action parser that overrides `GetActionMask` or `GetActionMaskInto`.**
  Its mask now applies in training, matches, and RLBot alike.
  Training used to ignore the mask unless the parser also overrode `UsesActionMask` and `GetActionMaskInto`.
  To train without the mask, return `false` from `UsesActionMask`.
- **Two stages, agents, observation builders, or action parsers registered under one name.**
  This is now an error when the program starts.
- **Skill tracker settings.**
  They're now in MMR units, so multiply the values your stage sets by 1.3068.
  This applies to `initialSigma` (now 392.04 by default), `beta` (196.02), `minSigma` (19.60), and `ratingDriftSigmaPer100MTimesteps`.
- **A Dropshot stage.**
  See [Dropshot](#dropshot).

### Dropshot

`GameState::GetXWall`, `GetYWall`, and `GetCeiling` now return Dropshot's own field.
They used to return Soccar's.

Dropshot has no goals, so `GetGoalPos` and `VelocityBallToGoalReward` now stop with an error there instead of using Soccar's nets.
The built-in default rewards include `VelocityBallToGoalReward`, so a Dropshot stage needs its own `GetRewards()`.

The Model Benchmark uses the same helpers to split the field into thirds.
Its offensive, neutral, and defensive shares for Dropshot don't compare with results saved before.

### Fix settings that are now refused

The trainer checks more settings before a run starts.
The console exits with code 2, and the GUI shows the same errors before training starts.

Values out of range:

- a gamma or lambda outside 0 to 1
- a negative learning rate or entropy scale
- an action delay longer than the tick skip
- a `maxRecentVersions` no larger than `recentOpponentCohortSize`, when training against recent versions
- a PPO stage with `epochs` below 1
- invalid auxiliary settings, or an epoch count outside the supported range

Settings that don't fit the stage or the build:

- an override for the other algorithm, or for an add-on or a head that's off
- goal-critic settings, or more than one critic network, on a PPG stage
- BF16 training on the CPU
- metrics turned on in a build configured without Python
- a stage whose rewards all have a weight of 0, unless it has [training add-ons](Features/TrainingAddOns.md).
  Such a stage used to train on the built-in rewards.

## Agents and networks

### Includes, targets, and namespace

The learner moved to `ForgeTraining/Learner/` and its inference half to `ForgeTraining/Learner/Inference/`.
Change each include and CMake target once:

| Old | New |
|---|---|
| `#include <GigaLearnCPP/...>` | `#include <RocketForgeLearner/...>`, in an area folder |
| `#include <GigaLearnInfer/...>` | `#include <RocketForgeInference/...>`, in an area folder |
| CMake target `GigaLearn` | `RocketForgeLearner` |
| CMake target `GigaLearnInfer` | `RocketForgeInference` |
| namespace `GGL` | namespace `RocketForge` |
| `GGL_COMPONENT_CONCAT` | `ROCKETFORGE_COMPONENT_CONCAT` |

The [include table](#include-paths) at the end of this page maps every public header.
For example, a bot's agent usually needs these:

```cpp
#include <RocketForgeInference/Agents/Agent.h>
#include <RocketForgeInference/Agents/AgentRegistry.h>
#include <RocketForgeInference/Agents/AgentComponentRegistry.h>
```

Replace `GGL::` with `RocketForge::`, and remove a `using namespace GGL;` line, or merge it with a `using namespace RocketForge;` already there.
The `RG_IMEXPORT`, `RG_EXPORTED`, `RG_IMPORTED`, `GIGALEARN_INFER_STATIC`, and `WITHIN_GGL` macros no longer exist; drop them.

### Agent and model code

- `Agent::MakeInferenceNetworks` returns `std::unique_ptr<RocketForge::NetworkSet>` and replaces `MakeInferenceModels` with its output argument.
  A scripted agent can pass its shared head and policy to the adopting `NetworkSet` constructor.
- `ModelSet` is `NetworkSet`.
  Use `ForwardTrunk`, `TrunkWidth`, and `ForwardWithActivations` in place of `ForwardFeatures`, `GetFeatureSize`, and `ForwardWithHidden`.
  A custom model with its own forward path implements `ForwardTrunk` and `ForwardHead`.
- `Model::Forward` and the `ModelManager` inference calls lost their `halfPrec` argument, so a custom model overrides `Forward(input)`.
- `Models.h` is `Networks/Model.h`; the class is still `Model`.
- Use `TrainableGroup::Kind::POLICY`, `CRITIC`, or `SHARED_HEAD` to pick training settings for a network.
- `Agent::decomposedCritic = true` is `Agent::criticValueHeads = RocketForge::CriticValueHeads::PerReward`.
- `PartialModelConfig::addLayerNorm` is gone; `Agent::addLayerNorm` switches layer norm for every network.
  Code that builds a `NetworkSetConfig` itself sets `NetworkSetConfig::addLayerNorm`.
- `obsBuilderName` is empty unless the agent sets it; `Agent::ObsBuilderName()` gives the builder the agent uses.
- An agent's network defaults are unchanged: ReLU, a 256-wide shared head, and 256x3 policy and critic heads.
  New bots made with `create-bot` set their own networks, and ExampleBot uses SwiGLU.
  An agent switched to SwiGLU can't load checkpoints trained with another activation.
  Old checkpoints and actor-only exports keep their saved activations.

### Metrics and the viewer

The standard trainer and GUI open W&B on their own when metrics are on.
A program that builds its own `Learner` with metrics on sets `config.runtime.openMetricSink` and returns a `RocketForge::MetricSink`.
To use the standard W&B adapter, link `ForgePython`, include `ForgePython/WandbMetricSink.h`, and set the factory to `RocketForge::OpenWandbMetricSink`.
A program that opens the viewer itself links `ForgePython` and calls `RocketForge::OpenRenderSender`.

## Saved settings, presets, and overrides

Saved settings convert when they're read, so you don't need to edit them by hand.
The new names are what the GUI and the console save from now on:

| Old name | New name |
|---|---|
| "Use Half Precision Training" | "Training Precision" |
| "Rating Drift Per 100M" | "MMR Drift Per 100M", in MMR units (values are multiplied by 1.3068) |
| `maxEloUncertaintyRange` | `maxMmrUncertaintyRange` |
| `eloRangeConfidence` | `mmrRangeConfidence` |
| `skillRating` in benchmark model lists | `skillMmr` |
| benchmark `includeOtherSimulatorResults`, `allMatchups`, `matchSavedConditions`, `ratingTargetsOnly` | removed |

The benchmark's early-stop width, `maxMmrUncertaintyRange`, is 50 MMR by default.
An old preset's `maxEloUncertaintyRange` keeps its number and is read as MMR.

Some old settings no longer do anything:

- The saved overrides "Use Half Precision", "Max Episode Duration", and "Overbatching" are dropped on load, because their settings are gone.
- `pruneSourceCheckpoints` in a settings file is ignored, and `train --prune-source` is rejected as an unknown option.
  Run [`prune`](CLI/ConsoleTrainer.md) on the source segment instead.

These override values are now errors:

- a negative number for a count that can't be negative
- `nan` or `inf`
- a comma that doesn't separate thousands, such as `0,5`

## Behavior and default changes

These changes affect how a run trains or what it reports.
Where you can get the old behavior back, the entry says how.

### Defaults for old and new bots

A bot you've already trained keeps the first release's defaults, and a bot trained from scratch gets new ones.
The two sets are called *behavior versions*:

| | Already trained (version 1) | From scratch (version 2) |
|---|---|---|
| Car slots | As in the first release. | Shuffled once per episode. |
| Demolished cars | Shown. | Hidden. |
| Action masks | As in the first release. | Corrected. |
| Policy optimizer | Adam | Wiener-filtered Adam |
| Policy objective | Clipped PPO | CISPO-positive |
| Masked entropy, Fisher penalty, goal critic | Off | On |
| Training precision | FP32 | Scaled FP16 on CUDA, and FP32 on the CPU |
| Gamma | 0.99 | 0.998 |
| Reward clip | 10 | 20 |
| Minimum action probability | 0.0001 | None |
| Episode timeout | None | 120 s |

[Behavior versions](Concepts/BehaviorVersions.md) lists every difference.

- A bot keeps its version when you continue a segment or branch a new one from it.
- A stage's own settings win over either version's defaults, so a version 1 bot can turn on any version 2 feature by setting it.
  A change to the effective setup starts a new segment from the previous checkpoint.
- The goal critic, HL-Gauss, and reachability are an exception.
  If a segment was saved without one of them, continuing the segment doesn't turn it on from the stage's code alone.
  Add its override, such as `Training / Goal Critic`, or confirm the changed setup in the GUI.
- Only the registered names of the stock classes follow a bot's version.
  Code that constructs `AdvancedObsPadded`, `DefaultObsPadded`, or `DefaultAction` itself, or derives from one, gets the new behavior for every bot.
  To keep a bot you've already trained as it was, use `AdvancedObsPaddedV1`, `DefaultObsPaddedV1`, or `DefaultActionV1` there.

### Action delay

An agent that doesn't set `actionDelay` now trains at 0.
The default used to be `tickSkip - 1`.
It also plays any model saved without its setup, such as imported weights, at 0.

To go on training or playing a bot as before, set `actionDelay = tickSkip - 1;` after `tickSkip` in its agent.

If you don't, the delay no longer matches the one in the builds you've already trained.
The GUI then asks which setup to continue with, and the console starts a new segment with the agent's.

### Simulator

- A build you've already trained keeps its simulator.
- ExampleBot now trains on RocketSim v3, which [needs Rust to build](Features/SimulationEngines.md#build-v3), with an action delay of 0.
- A new model benchmark setup, or a settings file that names no engine, plays on RocketSim v3 instead of v2.
- An agent that trains on v2 but predicts the ball with v3 gets its farthest prediction one tick earlier, the same as an agent that uses v3 for both.

### Rewards

These changes reach every bot.
A build you're already training picks them up without starting a new segment, because the rewards' names and weights are the same.

- `TouchBallReward` and `VelocityPlayerToBallReward` now pay a demolished car 0.
- `PickupBoostReward` and the event part of `BoostReward` no longer pay for the boost a car respawns with.

### Collection

What an iteration collects:

- Each iteration steps every arena the same number of steps, `T`, and cuts every episode still running.
  `T` is `timestepsPerIteration` divided by the number of cars that train, rounded up.
  A cut is a truncation, so it bootstraps like any other.
  [Collection and training graphs](Concepts/Collection.md) explains this.
- Every car's row is collected, but only the valid learner rows count toward timesteps, advantages, diagnostics, and minibatches.
- An iteration smaller than `batchSize` trains as one batch.
- Seeded runs don't reproduce older runs' sample order.
- A resumed run mixes its checkpoint's timesteps into the seed, so it no longer opens with the same kickoffs and starts as the last session.

Opponents and focus scenarios:

- Opponents play in fixed arenas, sized so the recent and static percentages hold.
  Self-play arenas never face opponents.
  A team size with an opponent share greater than zero gets at least one opponent arena.
- A focus state setter's weight is now a share of arena time rather than of episodes.
  Short focus scenarios get more training at the same weight, so retune their weights.

Game events:

- A goal counts once in the episode tally, the opponent statistics, and the goal critic's label.
- A ball that crosses the goal line and comes back out within one step now counts as a goal.
- When two cars touch the ball within one step, `lastTouchCarID` is the car that touched it last.
  It used to be the later one in the car list.
- `RandomState` marks the cars it starts in the air as airborne.
  Their first observation and action mask used to say they were on the ground.

Errors:

- An exception from a state setter, observation builder, action parser, or reward now always stops training.
  One thrown while arenas were created, reset, or stepped through the action delay used to be logged only, and training went on.

### Updates

- Resuming a segment no longer lowers the policy's learning rate for its first 20 iterations.
  This warm start now applies when a new segment starts from a checkpoint, or when the resumed segment's optimizer state can't be restored.
- A new bot's first update scales its rewards by that iteration's own returns.
  It used to train on unscaled rewards.
- Eligible CUDA policy updates replay through captured graphs.
  To measure a stage without them, use `training-benchmark --no-training-graphs`.
- In scaled FP16, an overflow skips the whole optimizer batch.
  BF16 is also available.
- MagSGD leaves a parameter unchanged on an all-zero gradient.
  It used to produce NaN.

PPG stages:

- PPG honors advantage normalization, the policy gradient clip norm, the full log ratio, and the Fisher penalty.
- PPG uses FP32 when scaled FP16 is requested, and refuses a shared head.
- A resumed partial auxiliary cycle reads `PPG_AUX_BUFFER.lt`.
  The file can reach gigabytes, and checkpoints, snapshots, and imports copy it.
- Resuming with a different Aux Phase Interval is an error.

### Ratings

Expect logged ratings to jump once, for two reasons:

- Skill tests and the model benchmark now rate on one Gaussian scale, reported as MMR (scale version 2).
  Ratings, anchors, and uncertainty widths are 1.3068 times the old Gaussian values.
  `Debug/Skill MMR Scale Version` reports 2.
- Skill tests choose and judge their games differently.
  Every pair of games gets a new kickoff, where a test used to share 32 among all of its games.
  Games are judged in whole groups instead of as they finish, so quick games no longer count for more.

Other changes to skill tests:

- A test plays as many games at once as training has arenas, but at least 128 and at most 500.
  It used to always play up to 500.
  To set the number yourself, use `skillTracker.maxArenas`.
- After a test that can't measure a game mode, that mode's rating keeps its value but gets less certain.
  It used to forget the training since the last test that could.
- One upset can move a rating further than before, because the update is no longer clamped.

The model benchmark fits the whole roster jointly, and its tables report MMR.
Recalculate old logistic Elo from the games themselves.

If a saved file has an `mmr_scale_version` that this build doesn't know, its ratings are skipped with a warning.
Resuming training from such stats stops with an error.

### Metrics

- `Timing/Inference Time` includes the CUDA readback waits, so it isn't comparable with older runs.
  On CUDA, two learner groups also make two inference calls where the old collector made one.
- `Gameplay/Episode Length` is missing from an iteration in which no episode ended.
- With a policy learning rate of 0, the policy's metrics from the update, such as its loss, entropy, and KL, are left out instead of reported as 0.
  With a critic learning rate of 0, `Critic/Loss` is too.

### RLBot

- The runner no longer looks for models in the parent of its working folder.
  If a model relied on that, move it or pass `--model-dir`.
  Without `--model-dir` or `ROCKETFORGE_MODEL_DIR`, the runner looks in these places, in order:
  1. a portable build's own folder
  1. the agent's model path
  1. a portable build's working folder
- A `--model-dir` or `ROCKETFORGE_MODEL_DIR` that holds no model is now an error.
  The runner used to fall back to another folder.
- Unknown options are rejected, and so are `--model-dir` and `--agent-setup` without a value.

### Training benchmark

- `--bf16-train` and `--fp16-train` choose the training precision of `training-benchmark`.
  `--half-train` is an older name for `--bf16-train`.
- Captured training graphs are on by default, separately from rollout graphs.
  To turn them off, use `--no-training-graphs`.

## Setup hashes and segments

A converted segment continues as the same segment, as long as its stage still sets up what it saved.
Two things make that work:

- The conversion writes the settings that this release records and the first release didn't, such as the precision and each network's optimizer.
- The bot keeps its behavior version, so its stage's defaults match what it trained with.

As before, a setting that your updated code changes, such as an override you add, starts a new segment from the last checkpoint.
For a changed setup, the GUI asks whether to go on in the same segment, and the console starts a new one.

Two settings that used to be ignored now apply.
A stage or queue row that has one gets a changed setup when it next trains:

- An `Entropy Scale` override also replaces the stage's own 1v1, 2v2, and 3v3 scales.
- A batch size or learning rate set in a stage's constructor is kept.

Converted segments that you don't train again still list, benchmark, and export as before.

## Build and link

- The learner (`RocketForgeLearner`) and the inference library (`RocketForgeInference`) are static libraries on Windows and Linux.
  RLBot links only `RocketForgeInference`.
- nlohmann/json is in `ForgeTraining/ThirdParty/nlohmann_json/`.
- The trainer and GUI link the Python runtime for W&B and the viewer.
  Configure with `-DROCKETFORGE_WITH_PYTHON=OFF` to build without Python; metrics are then refused.
- A submittal export packs the inference library under `ForgeTraining/Learner/Inference/` and the JSON header under `ForgeTraining/ThirdParty/`.

## Include paths

The following table lists every public header by its first-release include:

| Old include | New include |
|---|---|
| `<GigaLearnCPP/Eval/PolicyMatchRunner.h>` | `<RocketForgeLearner/Matches/PolicyMatchRunner.h>` |
| `<GigaLearnCPP/Learner.h>` | `<RocketForgeLearner/Learner.h>` |
| `<GigaLearnCPP/LearnerConfig.h>` | `<RocketForgeLearner/LearnerConfig.h>` |
| `<GigaLearnCPP/LearnerRuntimeConfig.h>` | `<RocketForgeLearner/LearnerRuntimeConfig.h>` |
| `<GigaLearnCPP/Optimizers/ModelOptimizerSettings.h>` | `<RocketForgeLearner/Optimizers/ModelOptimizerSettings.h>` |
| `<GigaLearnCPP/PPG/PPGLearnerConfig.h>` | `<RocketForgeLearner/Algorithms/PPG/PPGConfig.h>` |
| `<GigaLearnCPP/PPO/PPOLearnerConfig.h>` | `<RocketForgeLearner/LearnerConfig.h>`, with PPO's own settings in `<RocketForgeLearner/Algorithms/PPO/PPOConfig.h>` |
| `<GigaLearnCPP/PPO/DecomposedCriticConfig.h>` | `<RocketForgeLearner/Critic/DecomposedCriticConfig.h>` |
| `<GigaLearnCPP/PPO/TransferLearnConfig.h>` | `<RocketForgeLearner/Transfer/TransferLearnConfig.h>` |
| `<GigaLearnCPP/ScheduledValue.h>` | `<RocketForgeLearner/Training/ScheduledValue.h>` |
| `<GigaLearnCPP/SegmentVersioning.h>` | `<TrainingSetup/SegmentVersioning.h>` in ForgeTraining; `DEFAULT_BUILD_NAME` and `MakeStaticSelectionKey` are in `<RocketForgeLearner/Opponents/StaticSelectionKey.h>` |
| `<GigaLearnCPP/SkillBenchmarkRegistry.h>` | `<RocketForgeLearner/Ratings/SkillBenchmarkRegistry.h>` |
| `<GigaLearnCPP/SkillReferenceRatings.h>` | `<RocketForgeLearner/Ratings/SkillReferenceRatings.h>` |
| `<GigaLearnCPP/SkillTrackerConfig.h>` | `<RocketForgeLearner/Ratings/SkillTrackerConfig.h>` |
| `<GigaLearnCPP/TrainingStorage.h>` | `<RocketForgeLearner/Checkpoints/CheckpointFolders.h>`: its static checkpoint helpers are now functions in `RocketForge::CheckpointFolders`; the Build folder layout is `RocketForgeTraining::BuildStorage` |
| `<GigaLearnCPP/Util/KeyPressDetector.h>` | `<RocketForgeLearner/Util/KeyPressDetector.h>` |
| `<GigaLearnCPP/Util/MetricSender.h>` | `<RocketForgeLearner/Metrics/MetricSink.h>`; see [Metrics and the viewer](#metrics-and-the-viewer) |
| `<GigaLearnCPP/Util/RenderSender.h>` | `<ForgePython/RenderSender.h>` |
| `<GigaLearnCPP/Util/Report.h>` | `<RocketForgeLearner/Metrics/Report.h>` |
| `<GigaLearnCPP/Util/Timer.h>` | `<RocketForgeLearner/Util/Timer.h>` |
| `<GigaLearnCPP/Util/Utils.h>` | `<RocketForgeLearner/Util/Utils.h>` |
| `<GigaLearnInfer/Agent.h>` | `<RocketForgeInference/Agents/Agent.h>` |
| `<GigaLearnInfer/AgentComponentRegistry.h>` | `<RocketForgeInference/Agents/AgentComponentRegistry.h>` |
| `<GigaLearnInfer/AgentRegistry.h>` | `<RocketForgeInference/Agents/AgentRegistry.h>` |
| `<GigaLearnInfer/AgentSetupSnapshot.h>` | `<RocketForgeInference/Agents/AgentSetupSnapshot.h>` |
| `<GigaLearnInfer/Framework.h>` | `<RocketForgeInference/Core/Framework.h>` |
| `<GigaLearnInfer/FrameworkTorch.h>` | `<RocketForgeInference/Core/FrameworkTorch.h>` |
| `<GigaLearnInfer/InferUnit.h>` | `<RocketForgeInference/Inference/InferUnit.h>` |
| `<GigaLearnInfer/JsonArchive.h>` | `<RocketForgeInference/Core/JsonArchive.h>` |
| `<GigaLearnInfer/ModelConfig.h>` | `<RocketForgeInference/Networks/ModelConfig.h>` |
| `<GigaLearnInfer/ModelManager.h>` | `<RocketForgeInference/Inference/ModelManager.h>` |
| `<GigaLearnInfer/Models.h>` | `<RocketForgeInference/Networks/Model.h>` |
| `<GigaLearnInfer/RecentPolicyEnsemble.h>` | `<RocketForgeInference/Inference/RecentPolicyEnsemble.h>` |
| `<GigaLearnInfer/RuntimeOptions.h>` | `<RocketForgeInference/Core/RuntimeOptions.h>` |

`<GigaLearnCPP/Util/AvgTracker.h>` has no public replacement:
it is now private to the learner, so a bot that used it keeps its own copy.

## The refactor notes

The learner refactor kept its plans, decisions, reviews, and measurements in `Documentation/LearnerRefactor/` until it finished.
They were removed after the last step; commit `f5db60fa` holds them complete.
Read them there for why a part of the learner works as it does, or for the history of a golden recording.
