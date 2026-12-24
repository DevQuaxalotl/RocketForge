# Upgrading to the new learner

This release rebuilds RocketForge's learner.
Your saves need a one-time conversion, and bot code needs a few mechanical edits.
This page lists what to change when you come from the first release, in the order you'll meet it.

1. [Convert your saves](#1-convert-your-saves).
1. [Update your training plan and stages](#2-training-plans-and-stages).
1. [Update your agent and network code](#3-agents-and-networks), including the new include paths and namespace.
1. [Check your saved settings and presets](#4-saved-settings-presets-and-overrides).
1. [Read the behaviour changes](#5-behaviour-and-default-changes) that affect how a run trains.
   A bot you've already trained keeps its observations, action masks and learner defaults; see [Behaviour versions](Concepts/BehaviorVersions.md).
1. [See when a bot starts a new segment](#6-setup-hashes-and-segments).

Building is covered at the end, under [Building and linking](#7-building-and-linking).

## 1. Convert your saves

Training, the model benchmark and RLBot refuse a Models folder saved by an older RocketForge.

In ForgeGUI, showing an agent with old saves offers to convert them.
If you choose **Not Now**, the actions that would write to those saves, such as **Start Training**, **New Build** and **Import Model…**, ask again.
The conversion reports how many files it updated and where their originals are.

Everywhere else, the error names the command to run, with the folder:

```powershell
.\out\build\forge\ForgeConsoleTrainer.exe upgrade-saves "Bots\ExampleBot\ExampleAgent\Models"
```

With no folder, `upgrade-saves` converts the Models folder of `--agent`, or of the agent the GUI last selected.
It also takes a model folder outside an agent, such as a copied RLBot folder.
Close the GUI before you run the command, and stop any trainer before you convert either way:
the conversion refuses while a trainer holds one of the folder's builds.

The conversion copies every file it changes into a backup folder beside the converted one, and names it when it's done.
When it finishes it writes `save_format.json` into the folder.
Running it again on a converted folder changes nothing.
Saves it can't keep move into the backup instead of being deleted.
Pass the Models folder itself: the command refuses a build or segment folder inside one.
[`upgrade-saves`](CLI/ConsoleTrainer.md#upgrade-saves) has the full option list.

### What the conversion rewrites

Checkpoints and policy versions:
- Checkpoint statistics move to their current field names.
- Recent policy versions' compatibility records move to the current schema.
  A recent version or skill benchmark without a compatibility record can't be checked against a current build, so it moves into the backup.
  Training used to delete such recent versions when it started.
- Recent policy versions and skill benchmarks drop their action parser's class name, since its policy key already says which policies fit it.
- Dense networks trained with "Standardize Obs" get the observation scaling they trained behind, which only the trainer used to apply.
  A recent version or benchmark takes it from the checkpoint nearest to it in the same segment.

Agent and training setups (`agent_setup.json`, `training_setup.json` and the entries in `static_opponents.json`):
- An agent-wide activation becomes `default_activation`, with each head's training activation written out.
  Where an old dense model's head activation differed from the agent's, the converter keeps what training used, since the weights came from training.
- A missing car or action delay is written, and a setup with no recorded simulator is recorded as RocketSim v2.
- `decomposed_critic: true` becomes `critic_value_heads: "PerReward"`, and a false one is dropped.
- Each head's `add_layer_norm` is set to the agent's `add_layer_norm`, which is what every network trained with.
- A `training_setup.json` without an agent setup gets the agent's current one, at behaviour version 1.
  It also gets its recorded simulator, one "Training Precision" setting (FP32 when none was saved), the LeakyReLU auxiliary activations an agent-wide setup implied, and loses retired settings.
- A "Rating Drift Per 100M" setting becomes "MMR Drift Per 100M", multiplied by 1.3068 into MMR units.
- Each network's optimizer, which the agent setup recorded, becomes a "Policy Optimizer", "Critic Optimizer" or "Shared Head Optimizer" setting.
- Saves from the first release record no behaviour version, so they stay at version 1.
- Each segment's `setup_hash` is computed again from its converted setup, so converted segments keep matching their stages.

Segments, builds and ratings:
- Older segments get `segment_id`, `last_trained_at`, a `main` branch and their start timestep, and lose `segment_revision` (also in `rlbot_exports.json`).
- Segments named `S1`, `S2` and so on are renamed to version ids after the build's newest, in their old order, with their folders and the references to them inside the build.
  A reference to an old name in a file outside the Models folder keeps the old name.
- Every stored skill rating (checkpoints, benchmarks, segment baselines, opponent and reference registries) moves to the MMR scale and is stamped with `mmr_scale_version`.
  A bare mean becomes an estimate with the tracker's default starting uncertainty.
- An opponent or skill reference entry without a saved setup gets its checkpoint's setup.
  One with no setup to find plays with its source agent's current setup, as hand-written entries do.
- Benchmarks get their ids, stray `Skill Benchmarks` folders move into their build, and `benchmarks.json` is completed.
- Imported model manifests move to their current fields.

### If the conversion stops

A conversion that stops leaves the folder unmarked, and the error names the file it couldn't convert.
Fix the cause and run the command again.
The second run finishes the first one's work.
Each run has its own backup folder, so the true originals are split between them, and the second run names both.

A training setup saved without its agent setup is filled from the agent's current code, so the program you run must have that agent built in.
Run `upgrade-saves` from the same build you train with.

### What isn't converted

- Settings files (presets, queues, the GUI's settings, benchmark settings) convert each time they're read, because they're copied and shared outside any Models folder.
  A file keeps its old keys until it is saved again.
- Model benchmark libraries upgrade themselves when opened for writing (schema 8).
  A read-only open of an older library still reads its results.
- A segment without a `training_setup.json` can't have its rewards or settings rebuilt.
  It still runs as the agent's current setup on RocketSim v2, and the GUI still offers to assign the current setup to it.
- Imports convert their own copy, so you can import from an unconverted folder.

## 2. Training plans and stages

`learnerConfig` is now a tree of owners instead of the flat `ppo` and `ppg` groups.
Move each line to its owner:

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

Delete these lines; their settings are gone:
- `ppo.useHalfPrecision`, the half-precision inference copy.
  `networks.inference.fp16` now runs the policy in FP16 on CUDA, and `compute.trainingPrecision` sets the training precision.
- `ppo.maxEpisodeDuration`.
  It cut a trajectory for the learner without resetting the game.
  Collection now cuts every column at the end of each iteration the same way, so a bot you've already trained needs no replacement.
  A bot trained from scratch also gets a 120 s `TimeoutCondition` among the base stage's terminal conditions, which does reset the game.
- `ppo.overbatching`.
  Each epoch splits its rows evenly into the whole number of batches nearest to `batchSize`.
- `resampleStaticOpponentEveryEpisode`.
  An opponent arena now draws one of the static opponents in play for every episode.
- `otimType = ...` on the agent.
  Set `learnerConfig.training.defaultOptimizer` instead.

Other stage changes:
- `TrainingStage::GetStateSetter` is no longer virtual.
  Override `BuildStateSetter(blue, orange, filter, role)` instead.
- `GetFilteredRewards`, `CombineRewards`, `CombineRewardSpecs` and `CombineStateSetters` are no longer virtual either.
  An override of one still compiles if it isn't marked `override`, but training no longer calls it;
  move what it did into `GetRewards`, `GetRewardSpecs` or `GetStateSetters`.
- `CombineRewards` deletes the base rewards whose weight is 0, which used to leak.
  A new reward can't wrap one of those; wrap a new instance instead.
- Registering a stage, agent, observation builder or action parser under a name that's already taken is now an error when the program starts.
- An action parser's mask applies in training, matches and RLBot alike once the parser overrides `GetActionMask` or `GetActionMaskInto`.
  Training used to ignore a mask unless the parser also overrode `UsesActionMask` and `GetActionMaskInto`.
  To train without the mask, return `false` from `UsesActionMask`.
- Resuming a segment no longer lowers the policy's learning rate for its first 20 iterations.
  Warm start now applies when a new segment starts from a checkpoint, or when the resumed one's optimizer state can't be restored.
- A `RewardWrapper` around a `ZeroSumReward` now stops with an error unless it overrides `GetAllRewardsInto`.
  It used to drop the teammates' and opponents' shares without a word; make the `ZeroSumReward` the outer one.
- An exception from a state setter, observation builder, action parser or reward now always stops training.
  One thrown while arenas were created, reset or stepped through the action delay used to be logged only, and training went on.
- `GameState::GetXWall`, `GetYWall` and `GetCeiling` return Dropshot's own field, where they used to return Soccar's.
  Dropshot has no goals, so `GetGoalPos` and `VelocityBallToGoalReward` now stop with an error there instead of using Soccar's nets.
  The built-in default rewards include `VelocityBallToGoalReward`, so a Dropshot stage needs its own `GetRewards()`.
  Dropshot results in the Model Benchmark split the field into thirds by the same helpers,
  so their offensive, neutral and defensive shares don't compare with results saved before.
- An agent that trains on RocketSim v2 but predicts the ball with v3 sees its farthest prediction one tick earlier,
  the same as an agent that uses v3 for both.
- A focus state setter must override `UsesFocusCar()`.
- The skill tracker's settings are in MMR units.
  Its defaults are `initialSigma` 392.04, `beta` 196.02 and `minSigma` 19.60; multiply values your stage sets in the old units by 1.3068.
  The drift setting is `ratingDriftSigmaPer100MTimesteps` in MMR units.
- These are now errors, with exit code 2 from the console:
  - an override for the other algorithm, or for an add-on that is off;
  - an override for a head that is off;
  - goal-critic settings, or more than one critic network, on a PPG stage;
  - invalid auxiliary settings, or an epoch count outside the supported range;
  - a PPO stage with `epochs` below 1;
  - BF16 training on the CPU;
  - a stage with metrics on in a build configured without Python.
  The GUI shows the same errors before training starts.

## 3. Agents and networks

### Includes, targets and namespace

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
The `RG_IMEXPORT`, `RG_EXPORTED`, `RG_IMPORTED`, `GIGALEARN_INFER_STATIC` and `WITHIN_GGL` macros no longer exist; drop them.

### Agent and model code

- `Agent::MakeInferenceNetworks` returns `std::unique_ptr<RocketForge::NetworkSet>` and replaces `MakeInferenceModels` with its output argument.
  A scripted agent can pass its shared head and policy to the adopting `NetworkSet` constructor.
- `ModelSet` is `NetworkSet`.
  Use `ForwardTrunk`, `TrunkWidth` and `ForwardWithActivations` in place of `ForwardFeatures`, `GetFeatureSize` and `ForwardWithHidden`.
  A custom model with its own forward path implements `ForwardTrunk` and `ForwardHead`.
- `Model::Forward` and the `ModelManager` inference calls lost their `halfPrec` argument, so a custom model overrides `Forward(input)`.
- `Models.h` is `Networks/Model.h`; the class is still `Model`.
- Use `TrainableGroup::Kind::POLICY`, `CRITIC` or `SHARED_HEAD` to pick training settings for a network.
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

## 4. Saved settings, presets and overrides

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

An override value that can't be meant is now an error: a negative number for a count that can't be negative, `nan`, `inf`,
or a comma that doesn't separate thousands, such as `0,5`.

These saved overrides are dropped on load, because their settings are gone: "Use Half Precision", "Max Episode Duration" and overbatching.
A settings file's `pruneSourceCheckpoints` is ignored, and `train --prune-source` is rejected as an unknown option;
run [`prune`](CLI/ConsoleTrainer.md) on the source segment instead.
An old preset's `maxEloUncertaintyRange` is read unchanged as the MMR width.
The model benchmark's default early-stop width is 50 MMR.

## 5. Behaviour and default changes

These change how a run trains or what it reports.
Where the old behaviour can come back, the entry says how.

Defaults:
- A bot you've already trained keeps the first release's behaviour (behaviour version 1):
  the same observation builders and action masks, Adam, clipped PPO, FP32 training, no episode timeout,
  a gamma of 0.99, rewards clipped at 10, a minimum action probability of 0.0001, and no masked entropy, Fisher penalty or goal critic.
  This holds when you continue a segment or branch a new one from it.
- A bot trained from scratch gets behaviour version 2:
  car slots shuffled once per episode, demolished cars hidden, corrected action masks,
  Wiener-filtered Adam, CISPO-positive, masked entropy, the Fisher penalty, scaled FP16, a goal critic,
  a gamma of 0.998, rewards clipped at 20 and no minimum action probability.
  [Behaviour versions](Concepts/BehaviorVersions.md) lists every difference.
- A stage's own settings win over either version's defaults, so a version 1 bot can turn on any version 2 feature by setting it.
  A change to the effective setup starts a new segment from the previous checkpoint.
  The goal critic, HL-Gauss and reachability are the exception:
  a continued segment that was saved without one gets it from its override, such as `Training / Goal Critic`,
  or from the stage's code once you confirm the changed setup in the GUI.
- Code that constructs `AdvancedObsPadded`, `DefaultObsPadded` or `DefaultAction` itself, or derives from one, gets the new behaviour for every bot,
  because only the registered names follow a bot's version.
  To keep a bot you've already trained as it was, use `AdvancedObsPaddedV1`, `DefaultObsPaddedV1` or `DefaultActionV1` there.
- `TouchBallReward` and `VelocityPlayerToBallReward` now pay a demolished car 0, for every bot.
  A build you're already training picks this up without starting a new segment, since the rewards' names and weights are the same.
- `PickupBoostReward` and the event part of `BoostReward` no longer pay for the boost a car respawns with, for every bot.
- An agent that doesn't set `actionDelay` now trains at 0, where the default was `tickSkip - 1`.
  It also plays any model saved without its setup, such as imported weights, at 0.
  ExampleBot trains at 0 too, and on RocketSim v3, which [needs Rust to build](Features/SimulationEngines.md#build-v3).
  A build you've already trained keeps its simulator, but its action delay is part of the agent's setup:
  when they differ, the GUI asks which setup to continue with, and the console starts a new segment with the agent's.
  To go on training or playing a bot as before, set `actionDelay = tickSkip - 1;` after `tickSkip` in its agent.
- A new model benchmark setup, or a settings file that names no engine, plays on RocketSim v3 instead of v2.
- Eligible CUDA policy updates replay through captured graphs.
  `training-benchmark --no-training-graphs` measures a stage without them.

Collection:
- Each iteration steps every arena T steps, where T is `timestepsPerIteration` divided by the trained columns, rounded up, and cuts every episode still running.
  A cut bootstraps like a truncation.
- Opponents play in fixed arenas, sized so the recent and static percentages hold.
  Self-play arenas never face opponents.
  A team size with an opponent share above zero gets at least one opponent arena.
- A focus state setter's weight is now a share of arena time rather than of episodes.
  Short focus scenarios get more training at the same weight, so retune their weights.
- Every car's row is collected in a player-major grid, and only valid learner rows count towards timesteps, advantages, diagnostics and minibatches.
- An iteration smaller than `batchSize` trains as one batch.
- A goal counts once in the episode tally, the opponent statistics and the goal critic's label.
- On CUDA, two learner groups make two inference calls where the old collector made one.
  `Timing/Inference Time` includes the CUDA readback waits and isn't comparable with older runs.
- Seeded runs don't reproduce older runs' sample order.
- A resumed run mixes its checkpoint's timesteps into the seed, so it no longer opens with the same kickoffs and starts as the last session.
- A ball that crosses the goal line and comes back out within one step now counts as a goal.
- When two cars touch the ball within one step, `lastTouchCarID` is the car that touched it last instead of the later one in the car list.
- `RandomState` marks the cars it starts in the air as airborne.
  Their first observation and action mask used to say they were on the ground.

Updates:
- A new bot's first update scales its rewards by that iteration's own returns, where it used to train on unscaled rewards.
- A stage whose rewards all have a weight of 0 is an error; it used to train on the built-in rewards.
- Settings that can't train are refused before a run starts:
  a gamma or lambda outside 0 to 1, a negative learning rate or entropy scale, an action delay above the tick skip,
  and a `maxRecentVersions` no larger than `recentOpponentCohortSize` when training against recent versions.
- PPG honours advantage normalization, the policy gradient clip norm, the full log ratio and the Fisher penalty.
  PPG uses FP32 when scaled FP16 is requested and refuses a shared head.
  A resumed partial auxiliary cycle reads `PPG_AUX_BUFFER.lt`, which can reach gigabytes and which checkpoints, snapshots and imports copy.
  Resuming with a different Aux Phase Interval is an error.
- A new bot's PPO trains in scaled FP16 on CUDA, and FP32 on the CPU; a bot from the first release trains in FP32. BF16 is also available.
  An FP16 overflow skips the whole optimizer batch.
- MagSGD leaves a parameter unchanged on an all-zero gradient, where it produced NaN before.
- With a policy learning rate of 0, the policy's metrics from the update, such as its loss, entropy and KL, are left out instead of reported as 0.
  With a critic learning rate of 0, `Critic/Loss` is too.
- `Goal Critic/Blend Beta` reports the setting; the factor it used to report is `Goal Critic/Blend Scale`.
  `Goal Critic/Zero-Sum Raw Mean`, which repeated `Goal Critic/Mean Value`, is gone.

Ratings:
- A skill test plays as many games at once as training has arenas, within 128 and 500, instead of always up to 500.
  `skillTracker.maxArenas` still sets the number yourself.
- Every pair of skill-test games gets a new kickoff, where a test used to share 32 among all of its games.
  Games are judged in whole groups instead of as they finish, so quick games no longer count for more.
  Expect the skill ratings to shift once.
- After a skill test that can't measure a game mode, that mode's rating keeps its value but gets less certain,
  where it used to forget the training since the last test that could.
- Skill tests and the model benchmark rate on one Gaussian scale, reported as MMR (scale version 2).
  Ratings, anchors and uncertainty widths are 1.3068 times the old Gaussian values.
  Logged skill ratings and MMRs jump by that factor once, and `Debug/Skill MMR Scale Version` reports 2.
- The benchmark fits the whole roster jointly, and benchmark tables report MMR.
  Recalculate old logistic Elo from the games themselves.
- One upset can move a rating further than before, because the update is no longer clamped.
- A saved file with an `mmr_scale_version` this build doesn't know has its ratings skipped with a warning; resuming training from such stats stops with an error.
- Don't share checkpoints between this build and an older one: the older build reads the new values in its old units.

RLBot:
- The runner no longer looks for models in the parent of its working folder.
  It looks in a portable build's own folder, the agent's model path, then a portable build's working folder; move a model that relied on the parent folder, or pass `--model-dir`.
- A `--model-dir` or `ROCKETFORGE_MODEL_DIR` that holds no model is now an error; the runner used to fall back to another folder.
  Unknown options, and `--model-dir` or `--agent-setup` without a value, are rejected too.

Saved files:
- `Gameplay/Episode Length` is missing from an iteration in which no episode ended.

Training benchmark (`training-benchmark`):
- `--bf16-train` or `--fp16-train` choose the training precision; `--half-train` is an older name for `--bf16-train`.
- Captured training graphs are on by default, separately from rollout graphs; `--no-training-graphs` turns them off.

## 6. Setup hashes and segments

A converted segment continues as the same segment when its stage still sets up what it saved.
The conversion writes the settings this release records that the first release didn't, such as the precision and each network's optimizer,
and the bot keeps its behaviour version, so its stage's defaults match what it trained with.
A setting your updated code changes, such as an override you add, starts a new segment from the last checkpoint, as before.
Two settings that used to be ignored now apply, so a stage or queue row that has one gets a changed setup when it next trains:
an `Entropy Scale` override also replaces the stage's own 1v1, 2v2 and 3v3 scales,
and a batch size or learning rate set in a stage's constructor is kept.
For a changed setup, the GUI asks whether to go on in the same segment, and the console starts a new one.

The conversion keeps existing segments matching their own saved setups, so they still list, benchmark and export as before.

## 7. Building and linking

- The learner (`RocketForgeLearner`) and the inference library (`RocketForgeInference`) are static libraries on Windows and Linux.
  RLBot links only `RocketForgeInference`.
- nlohmann/json is in `ForgeTraining/ThirdParty/nlohmann_json/`.
- The trainer and GUI link the Python runtime for W&B and the viewer.
  Configure with `-DROCKETFORGE_WITH_PYTHON=OFF` to build without Python; metrics are then refused.
- A submittal export packs the inference library under `ForgeTraining/Learner/Inference/` and the JSON header under `ForgeTraining/ThirdParty/`.

## Include paths

Every public header, by its old include:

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

The learner refactor kept its plans, decisions, reviews and measurements in `Documentation/LearnerRefactor/` until it finished.
They were removed after the last step; commit `f5db60fa` holds them complete.
Read them there for why a part of the learner works as it does, or for the history of a golden recording.
