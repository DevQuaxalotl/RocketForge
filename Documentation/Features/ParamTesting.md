# Param testing

Param testing compares settings under equal conditions, such as two optimizers or two weights for one reward.
It trains the same stages several times, changing only the settings you are comparing,
and then benchmarks the results against each other.

## Terms

- **Param test:** one shared chain of stages, trained once per arm.
  A param test is a [preset](../CLI/SettingsFiles.md#presets), so it lives in its own settings file and records its own progress.
- **Chain:** the stages every arm trains, in order.
  Each stage continues the segment that the stage before it trained, as entries do in a [stage queue](../CLI/SettingsFiles.md#stages).
- **Arm:** one run of the whole chain, on its own branch and with its own overrides.
  Nothing else differs between arms.
  A setting that this machine's [execution settings](../Concepts/ModelVersioning.md#execution-settings) also set can't differ between arms,
  so an arm that overrides one stops the run from starting.
  `Games` can differ, because a stage's own value wins over the machine file's.
  Arms that change the timesteps, team sizes, gamma or lambda can also get [different numbers of games](../CLI/SettingsFiles.md#forge_machine_settingsjson)
  from the machine file; set `Games` on the chain to give every arm the same number.

The runner expands a param test into an ordinary stage queue, arm after arm, so each arm starts a chain of its own.
The file format, the order that overrides layer in, and the version numbering are under [`paramTest`](../CLI/SettingsFiles.md#paramtest).

## The Param Testing tab

The tab edits the agent's param-test presets; the **Training** tab shows one read-only.
Every edit is saved to the preset's file.

- **Param Test:** the agent, a selector that lists only that agent's param-test presets, and **New Param Test**.
- **Start:** a fresh model, or a saved segment (pick a stage and a segment) of the test's build.
- **Chain:** the shared stages, each with a target.
  **Fill Targets** sets each target to the start segment's timesteps (or 0) plus the **Plus per stage** timesteps times its position.
- **Arms:** each arm has a name, notes, and its overrides.
  The arm shows its state (`Not started`, `Stage N of M`, `Finished`, or `Skipped`)
  and its segments: recorded ids plain, planned ids in parentheses.
  The override picker lists the same reward weights and hyperparameters as the stage editor, and a hyperparameter with fixed values, such as `Optimizer Type`, is a combo.
  **Reset** clears one arm's recorded segments; **Reset Progress** clears every arm's. Segments on disk are kept.
  An arm edited after it finished isn't reused for its old model, and one edited partway isn't trained on under two setups:
  the run stops and lists the settings that changed, and **Reset** on that arm trains it again.
- **Benchmarking:** **Set Up Benchmark** writes the finished arms into the Model Benchmark setup,
  and **Run Model Benchmark After the Test** runs it when the test finishes.
  **Set Up Benchmark** is unavailable while a benchmark runs.
- **Run Param Test** goes through the **Training** tab's normal run path. Validation errors are listed in the tab, and any of them disables it.

While a test runs, its preset is read-only and the Training tab's progress names the arm and stage;
the agent's other param-test presets stay editable.
**Save & Skip Segment** abandons the current arm.
Arm progress that a CLI run or a remote merge recorded in the file wins over the tab's own copy, so a stale edit never overwrites it.

## Overrides

An override replaces a stage property after the stage has built its defaults.
It is a reward weight (`kind` `rewardWeight`, named by the reward) or a hyperparameter (`kind` `hyperparameter`, with a `group`, a `name` and a text `value`).
The chain stages can carry overrides too, and an arm's override replaces a chain override of the same name.
Every override a change makes goes into the training setup, so each arm trains in its own segments.
The order of the list doesn't matter.
`Training / Algorithm` (`PPO` or `PPG`) applies before every other override,
and a general setting applies before the settings that refine it:

| General setting | Settings that win over it |
|---|---|
| `Timesteps / Iteration` | `Batch Size` |
| `Learning Rate` | `Policy LR`, `Critic LR` |
| `Entropy Scale` | `1v1 Entropy Scale`, `2v2 Entropy Scale`, `3v3 Entropy Scale` |

A general setting also replaces the values that the stage's code gives those settings,
and a `Schedules` override applies last.
A reward weight applies to every team size that uses the reward.
An override only the other algorithm has, such as `Training / Epochs` on a PPG stage, is an error.
A stage that trains with a bot's own [training add-ons](TrainingAddOns.md#settings) also has the settings those list, as `Add-Ons / <add-on>/<setting>`,
and one with a [custom optimizer](CustomOptimizers.md#settings) has the optimizer's, as `Custom Optimizers / <network group>/<optimizer>/<setting>`.
Settings for SIL, the entropy controller, the goal critic, HL-Gauss and reachability require their respective add-ons to be enabled.
The queue validates the combined chain and arm settings before training and identifies the affected arm and stage.
Goal-critic beta and learning rate must be finite and nonnegative, and the eight-tick discount must be greater than zero and at most one.

`Training / Optimizer Type` sets the stage's default optimizer, which every network trains with unless it chooses its own.
Its values are `ADAM`, `ADAMW`, `ADAGRAD`, `RMSPROP`, `MAGSGD` and `MUON`; case doesn't matter.
`Training / Policy Optimizer` chooses the policy's optimizer on its own, from the same values plus `WIENER_ADAM`, or `default`.
It also replaces a [custom optimizer](CustomOptimizers.md) the stage chose for the policy.
With the default `ADAM`, a PPO policy trains with `WIENER_ADAM`; set `Policy Optimizer` to `ADAM` in an arm for plain Adam.
A bot from the first release trains with plain Adam instead (see [Behaviour versions](../Concepts/BehaviorVersions.md)),
so set `Policy Optimizer` to `WIENER_ADAM` there for Wiener-filtered Adam.
`Training / Adam Epsilon` and the `Training / Muon ...` overrides (`Momentum`, `Nesterov`, `Newton-Schulz Steps`, `Weight Decay`) set that optimizer's own parameters.
The Wiener floor, horizon, lag, warmup and steps per measurement are available in the same override picker.
Saved arms that set the retired `Training / Wiener Policy Adam` load as the `Policy Optimizer` it meant.
An arm that changes the optimizer type from a saved segment keeps the saved weights but starts with a fresh optimizer state,
because the old state doesn't fit the new optimizer.
An arm that starts from scratch has no saved state to lose.

To compare PPO policy losses, give one arm the `Training / Policy Objective` override `clipped-ppo`.
The other arm can use `cispo-positive`, PPO's default.
To compare the losses at the same exploration strength, leave `Training / Entropy Controller` off, its default,
and use the same entropy coefficient or schedule in both arms.
With adaptive control enabled, each arm calibrates its coefficient against its own policy gradient.
The CISPO-positive arm accepts `Training / CISPO Lower Clip` and `Training / CISPO Upper Clip`
as offsets from one (defaults `0.20` and `0.28`).
See [CISPO-positive](../Concepts/PolicyUpdates.md#cispo-positive) for the gradient and training metric.

## Run one from the command line

Everything below runs from the terminal, so an agent can follow it end to end.

1. **Write `presets/<name>.json`** in the agent's folder (`Bots/ExampleBot/ExampleAgent/presets/` for the example agent).
   The file name is the preset name, and `list presets` shows it once it exists.
   Start from the example under [`paramTest`](../CLI/SettingsFiles.md#paramtest) and change the names, targets and overrides.
   `reward-table --stage <stage>` lists the reward weights an arm can override, and [Overrides](#overrides) lists the hyperparameters.
   Leave out `segmentIds` and `skipped`; the runner fills them in.

2. **Preview it.**
   `--preview` validates the file and prints one block per arm without touching storage:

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
   Every problem the validation finds is listed together, with exit code 2:
   an unknown stage or override name, chain targets that don't increase,
   two arm names that sanitize to one branch name, or a start segment that is missing or has no checkpoint.

3. **Run it**, here or on a pod:

   ```text
   ForgeConsoleTrainer train --agent example-agent --preset optimizer-test --no-metrics
   ```

   The arms train one after another, and running the same command again resumes where it stopped.
   `S` in an interactive terminal abandons the current arm and moves to the next; `reset-progress --preset optimizer-test --arm muon` starts an arm over.
   On a pod, push with `-Preset optimizer-test` and pull the results back with
   `./tools/remote/pull_models.ps1 -Agent example-agent -TrainingOnly -Preset optimizer-test`;
   see [Run a preset on a pod](../RemoteTraining/RemoteTraining.md#run-a-preset-on-a-pod).

4. **Benchmark the arms.**
   `train` writes the Model Benchmark setup itself when every arm has finished or been skipped.
   After a pull, or to rebuild it, run `param-test benchmark-setup`, then the benchmark:

   ```text
   ForgeConsoleTrainer param-test benchmark-setup --agent example-agent --preset optimizer-test
   ForgeConsoleTrainer model-benchmark
   ```

   The setup lists each finished arm's final segment under the arm's name, plus the start segment as `start` when the test began from one.
   See [Model benchmarking](ModelBenchmarking.md) for reading the results.
