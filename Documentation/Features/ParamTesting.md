# Param testing

A *param test* compares training settings under equal conditions, such as two optimizers or two weights for one reward.
It trains the same stages several times and changes only the settings that you're comparing.
When every version has trained, you benchmark the results against each other.

You can set up and run a param test in ForgeGUI or [from the command line](#run-a-param-test-from-the-command-line).

## How a param test works

A param test has two parts:

- The **chain** is the list of stages to train, in order, each with a timestep target.
  Each stage continues from the model that the stage before it trained.
- An **arm** is one version of the settings to compare.
  It trains the whole chain with its own changed settings, called *overrides*, on its own branch.

For example, this test compares two optimizers over a chain of two stages:

| Arm | Overrides | Stage 1 | Stage 2 |
|---|---|---|---|
| `baseline` | none | trains to 200M timesteps | continues to 500M |
| `muon` | `Training / Optimizer Type` = `MUON` | trains to 200M timesteps | continues to 500M |

The arms train one after another, so this test trains 1 billion timesteps in total.
Every arm starts from the same point: either a fresh model or one saved segment.

Include an arm without overrides, such as `baseline`, so you can tell whether a change helps at all.

A param test is a [preset](../CLI/SettingsFiles.md#presets), so it has its own settings file, which also records its progress.
For the file format, the order that overrides apply in, and the version numbers of the arms, see [`paramTest`](../CLI/SettingsFiles.md#paramtest).

### Keep the arms equal

Nothing but the overrides should differ between arms.
Two kinds of setting need care, because your machine can also set them:

- **Execution settings.**
  An arm can't override a setting that this machine's [execution settings](../Concepts/ModelVersioning.md#execution-settings) also set.
  If one does, the run doesn't start.
- **The number of games.**
  The [machine settings file](../CLI/SettingsFiles.md#forge_machine_settingsjson) can choose a number of games to suit an arm's timesteps, team sizes, gamma, or lambda.
  Arms that change those can then run different numbers of games.
  To give every arm the same number, override `Games` on the chain's stages, which wins over the machine file.

## Run a param test in ForgeGUI

You need an agent with at least one training stage.
To create one, see [Add a bot](../AddingABot.md).

1. Open the **Param Testing** tab.
1. Under **Param Test**, select the agent, and click **New Param Test**.
   To continue an existing test, choose it under **Preset** instead.
1. Under **Start**, choose where every arm begins:
   - **Fresh model** starts from an untrained network.
   - **From a saved segment** starts from a segment of the test's build.
     Choose the stage and the segment.
1. Under **Chain**, click **Add Stage** for each stage to train, and set its target.
   To set all the targets at once, enter a number under **Plus per stage** and click **Fill Targets**.
   For example, 100M per stage after a start segment at 300M gives targets of 400M, 500M, and so on.
1. Under **Arms**, click **Add Arm** for each version to compare.
   Give it a name, and add its overrides.
   The picker lists the same reward weights and hyperparameters as the stage editor.
1. Optional: under **Benchmarking**, turn on **Run Model Benchmark After the Test**.
1. Click **Run Param Test**.
   If the tab lists validation errors, fix them first.
   The button is unavailable until then.

The tab saves every edit to the preset's file.
While the test runs, its preset is read-only, but you can edit the agent's other param tests.
The **Training** tab shows which arm and stage are training, but you can't edit a param test there.

### Follow the progress

Each arm shows its state: `Not started`, `Stage N of M`, `Finished`, or `Skipped`.
It also lists its segments.
A plain ID is a segment that exists, and an ID in parentheses is one that's planned.

To abandon the arm that's training and move to the next one, click **Save & Skip Segment**.

A run from the console, or a pull from a remote machine, can also record progress in the file.
That progress replaces what the tab shows, so an edit in the tab never overwrites it.

### Change or repeat an arm

If you edit an arm after it started training, its existing segments no longer match its settings.
The next run stops and lists the settings that changed, whether the arm had finished or was partway through.
To train the arm again with the new settings, click its **Reset** button.

**Reset Progress** resets every arm.
Neither button deletes segments from disk.

### Benchmark the arms

**Set Up Benchmark** puts the finished arms into the [model benchmark](ModelBenchmarking.md) setup, so you can review it before you run it.
It's unavailable while a benchmark runs.
With **Run Model Benchmark After the Test**, ForgeGUI sets up and runs the benchmark when the test finishes.

## Overrides

An *override* replaces one value of a stage, after the stage's code has set its defaults.
There are two kinds:

- `rewardWeight` changes the weight of the reward that you name, for every team size that uses the reward.
- `hyperparameter` changes a training setting, which has a group and a name, such as `Training / Learning Rate`.

The chain's stages can have overrides too, and they apply to every arm.
If an arm overrides the same value, the arm's override wins.

Overrides are part of the training setup that RocketForge records, so each arm trains in segments of its own.

### Order

The order of your list doesn't matter, because RocketForge applies overrides in a fixed order:

1. The game mode and team sizes, and the agent's parts, such as its observation builder and action parser.
1. `Training / Algorithm`, which is `PPO` or `PPG`.
1. The switches that turn training add-ons on and off.
1. General settings.
1. All other settings.
1. `Schedules` overrides.

A *general setting* sets a default for more specific ones.
It also replaces the values that the stage's code gave them.
If you override both, the specific setting wins:

| General setting | Settings that win over it |
|---|---|
| `Timesteps / Iteration` | `Batch Size` |
| `Learning Rate` | `Policy LR`, `Critic LR` |
| `Entropy Scale` | `1v1 Entropy Scale`, `2v2 Entropy Scale`, `3v3 Entropy Scale` |

### Settings that need something else

Some settings exist only when the stage uses the matching feature:

- **An algorithm's own settings** need that algorithm.
  For example, `Training / Epochs` on a PPG stage is an error.
- **Settings of built-in add-ons** need the add-on turned on.
  These are SIL, the entropy controller, the goal critic, HL-Gauss, and reachability.
- **Settings of a bot's own [training add-ons](TrainingAddOns.md#settings)** are named `Add-Ons / <add-on>/<setting>`.
- **Settings of a [custom optimizer](CustomOptimizers.md#settings)** are named `Custom Optimizers / <network group>/<optimizer>/<setting>`.

Before training starts, RocketForge checks each arm's settings together with the chain's, and names the arm and stage of any problem.
For example, the goal critic's beta and learning rate must be finite and can't be negative,
and its eight-tick discount must be greater than 0 and at most 1.

### Compare optimizers

Two overrides choose optimizers:

- `Training / Optimizer Type` sets the default for every network that doesn't choose its own:
  `ADAM`, `ADAMW`, `ADAGRAD`, `RMSPROP`, `MAGSGD`, or `MUON`.
- `Training / Policy Optimizer` sets the policy's optimizer alone.
  It takes the same values, plus `WIENER_ADAM` and `default`.
  It also replaces a [custom optimizer](CustomOptimizers.md) that the stage chose for the policy.

Case doesn't matter in the values.

The default isn't plain Adam everywhere.
When the optimizer type is `ADAM`, a PPO policy trains with `WIENER_ADAM`.
To test plain Adam, set `Policy Optimizer` to `ADAM` in an arm.
A bot from the first release does the opposite and trains with plain Adam, so to test Wiener-filtered Adam there, set `Policy Optimizer` to `WIENER_ADAM`.
For more information, see [Behavior versions](../Concepts/BehaviorVersions.md).

Each optimizer also has settings of its own in the `Training` group:

| Optimizer | Overrides |
|---|---|
| Adam | `Adam Epsilon` |
| Muon | `Muon Momentum`, `Muon Nesterov`, `Muon Newton-Schulz Steps`, `Muon Weight Decay` |
| Wiener-filtered Adam | The Wiener floor, horizon, lag, warmup, and steps per measurement. |

If an arm starts from a saved segment and changes the optimizer, it keeps the saved weights, but the optimizer starts fresh.
The saved optimizer state doesn't fit the new one.
An arm that starts from a fresh model has no saved state to lose.

Saved arms that set the retired `Training / Wiener Policy Adam` load as the `Policy Optimizer` that it meant.

### Compare policy losses

PPO has two built-in policy losses, `cispo-positive`, the default, and `clipped-ppo`.
To compare them, add the override `Training / Policy Objective` = `clipped-ppo` to one arm, and leave the other arm on the default.

Keep the exploration strength the same in both arms:

- Use the same entropy coefficient or schedule.
- Leave `Training / Entropy Controller` off, which is its default.
  When it's on, each arm adjusts its coefficient to its own policy gradient, so the arms no longer match.

The `cispo-positive` arm also accepts `Training / CISPO Lower Clip` and `Training / CISPO Upper Clip`.
Both are offsets from one, with defaults of `0.20` and `0.28`.
For the gradient and the training metric, see [CISPO-positive](../Concepts/PolicyUpdates.md#cispo-positive).

## Run a param test from the command line

Every step in this section runs from the terminal, so an agent can follow it from start to finish.
The examples use the example agent and a preset named `optimizer-test`.

### 1. Write the preset file

Create `presets/<name>.json` in the agent's folder.
For the example agent, that's `Bots/ExampleBot/ExampleAgent/presets/optimizer-test.json`.
The file name is the preset's name, and `list presets` shows the preset once the file exists.

Start from the example under [`paramTest`](../CLI/SettingsFiles.md#paramtest), and change the names, targets, and overrides:

- For the reward weights that an arm can override, run `reward-table --stage <stage>`.
- For hyperparameters, see [Overrides](#overrides).
- Leave out `segmentIds` and `skipped`, which the runner fills in.

### 2. Preview the test

`--preview` checks the file and prints one block for each arm.
It doesn't train or write anything:

```text
ForgeConsoleTrainer train --agent example-agent --preset optimizer-test --preview
```

```text
agent: example-agent  build: OptimizerTest  preset: optimizer-test  settings: ...\Bots\ExampleBot\ExampleAgent\presets\optimizer-test.json
Param test: 3 arms x 1 stages, start: new
Arm baseline  (branch baseline)
  1. example-basic-score  new v1.00
Arm muon  (branch muon)  overrides: Training / Optimizer Type = MUON
  1. example-basic-score  new v2.00
Arm bf16  (branch bf16)  overrides: Training / Training Precision = BF16
  1. example-basic-score  new v3.00
```

An arm that starts fresh gets its own major version.
A skipped arm shows only its header line, ending in `skipped`.

If the file has problems, the command lists all of them and exits with code 2.
Typical problems are:

- A stage or override name that doesn't exist.
- Chain targets that don't increase.
- Two arm names that turn into the same branch name.
- A start segment that's missing or has no checkpoint.

### 3. Train the arms

```text
ForgeConsoleTrainer train --agent example-agent --preset optimizer-test --no-metrics
```

The arms train one after another.
If the run stops, run the same command again to resume where it stopped.

To abandon the current arm and move to the next, press `S` in an interactive terminal.
To start an arm over, run `reset-progress --agent example-agent --preset optimizer-test --arm muon`.
The command asks for confirmation; in a script, add `--yes`.

You can also train on a remote pod:

1. Push with `-Preset optimizer-test`.
   For the full steps, see [Run a preset on a pod](../RemoteTraining/RemoteTraining.md#run-a-preset-on-a-pod).
1. Pull the results back with `./tools/remote/pull_models.ps1 -Agent example-agent -TrainingOnly -Preset optimizer-test`.

### 4. Benchmark the arms

When every arm has finished or been skipped, `train` writes the model benchmark setup itself.
You need the first command only after a pull, or to rebuild the setup:

```text
ForgeConsoleTrainer param-test benchmark-setup --agent example-agent --preset optimizer-test
ForgeConsoleTrainer model-benchmark
```

The setup lists each finished arm's last segment under the arm's name.
If the test began from a saved segment, the setup also includes that segment, as `start`.
To read the results, see [Model benchmarking](ModelBenchmarking.md#read-the-results).
