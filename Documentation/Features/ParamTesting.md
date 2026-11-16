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
- **Benchmarking:** **Set Up Benchmark** writes the finished arms into the Model Benchmark setup,
  and **Run Model Benchmark After the Test** runs it when the test finishes.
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

`Training / Optimizer Type` swaps the optimizer of every network.
Its values are `ADAM`, `ADAMW`, `ADAGRAD`, `RMSPROP`, `MAGSGD` and `MUON`; case doesn't matter.
`Training / Adam Epsilon` and the `Training / Muon ...` overrides (`Momentum`, `Nesterov`, `Newton-Schulz Steps`, `Weight Decay`) set that optimizer's own parameters.
An arm that changes the optimizer type from a saved segment keeps the saved weights but starts with a fresh optimizer state,
because the old state doesn't fit the new optimizer.
An arm that starts from scratch has no saved state to lose.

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
   Param test: 3 arms x 2 stages, start: new
   Arm baseline  (branch baseline)
     1. example-ball-chase  new v1.00
     2. example-basic-score  new v1.01 from example-ball-chase v1.00
   Arm muon  (branch muon)  overrides: Training / Optimizer Type = MUON
     1. example-ball-chase  new v2.00
     2. example-basic-score  new v2.01 from example-ball-chase v2.00
   Arm bf16  (branch bf16)  overrides: Training / Use Half Precision Training = true
     1. example-ball-chase  new v3.00
     2. example-basic-score  new v3.01 from example-ball-chase v3.00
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
