# Console trainer

`ForgeConsoleTrainer` is the terminal front end to RocketForge.
It trains, inspects, and manages models, renders and benchmarks them, and exports them, with no GUI.
It reads the same JSON settings files as ForgeGUI (see [Settings files](SettingsFiles.md)), so the two stay interchangeable.

This page is the command guide.
Each command's section repeats its `--help` text exactly, so `ForgeConsoleTrainer <command> --help` and this page always agree.

## Run the console trainer

| Platform | Executable |
|---|---|
| Windows | `out\build\forge\ForgeConsoleTrainer.exe` (build with `tools\build\build_and_test.ps1 -BuildGui`, or `cmake --build --preset build-console` inside the x64 VS2022 developer environment) |
| Linux / Docker | `ForgeConsoleTrainer` (on `PATH` inside the training image) |

Building `ForgeGUI` by any route also builds `ForgeConsoleTrainer`, so the tools and the GUI's Remote Sync panel never run an older exe.
The examples on this page write `ForgeConsoleTrainer` for either one.
Run them from the repository root.

## Grammar

```text
ForgeConsoleTrainer <command> [options]
```

- Options are named, and nothing depends on their order after the command name.
- With no command, or when the first argument is an option, the command is `train`.
  So `ForgeConsoleTrainer` and `ForgeConsoleTrainer --no-metrics` both run the saved queue.
- `ForgeConsoleTrainer --help` lists the commands, and `ForgeConsoleTrainer help <command>` or `<command> --help` prints one command's options.
- Older forms of the command (`<agent>`, `<agent> <stage>`, `new-stage`, `--debug`, `--list-agents`, `--list-stages`) no longer exist.
  Use `train --agent ...`, `train --stage ...`, `train --stage ... --from-stage ...`, `debug` and `list agents|stages` instead.

### Shared options

These names mean the same thing in every command that takes them.

| Option | Meaning |
|---|---|
| `--agent <name>` | Agent to work on. |
| `--build <name>` | Build within the agent. |
| `--segment <id>` | Segment ID within the build, for example `v1.3`. |
| `--imported <folder>` | Imported-model folder name (an alternative to a build and segment). |
| `--stage <name>` | Training stage. |
| `--checkpoint <ts>` | Checkpoint timesteps within the resolved segment. |
| `--file <path>` | `forge_settings.json` to read instead of the agent's. |
| `--preset <name>` | Preset whose settings file to read: `main` (the agent's `forge_settings.json`) or a file in the agent's `presets/` folder. Giving it with `--file` is a usage error. |
| `--out <path>` | Where a command writes its output. |
| `--yes` | Skip a confirmation. |
| `--json` | Machine-readable output on stdout. |

### Defaults

Defaults are read-only: the CLI never writes `forge_app_state.json`.

| Option | Default |
|---|---|
| `--agent` | The agent last selected in the GUI (`forge_app_state.json`), else `example-agent`. |
| `--preset` | The agent's preset last selected in the GUI (`forge_app_state.json`), else `main`; a selected preset whose file is gone counts as `main`. |
| `--build` | The `buildName` in the resolved preset's settings file; empty means the build named `V1`. |
| `--segment` | The build's active segment, for commands that need one. |
| `--checkpoint` | The newest checkpoint. |

Pass `--agent` and `--preset` explicitly in scripts, so a GUI selection can't change what they do.

A `--preset` value must name a preset that `list presets` shows.
Anything else, including a path such as `../x` or a file name such as `main.json`, fails with a usage error that points at `list presets`.
`settings-path`, and `sync-manifest` with `--file`, never open the preset file, so they check only that the value is a valid preset name.

### What every command prints

Before a command acts, it prints the values it resolved, for example:

```text
agent: example-agent  build: PreReleaseTesting  segment: v1.07
```

Commands that read a preset's settings file (`train`, `reset-progress`, `param-test`, `tune-machine`, `build-info`, and `merge-segment-ids`)
also print `preset: <name>`, or `preset: (file)` when `--file` chose it.
`sync-manifest` always prints `preset: <name>`, because the preset names the file it lists even when `--file` is read.

Commands whose stdout is read by a program (`list --json`, `export-rlbot`, `export-submittal`, and the five plumbing commands) print this line on stderr instead,
and leave stdout untouched.

### Errors and exit codes

Errors print as `<command>: <message>` on stderr.

| Exit code | Meaning |
|---|---|
| `0` | Success. |
| `1` | Runtime failure, such as a missing checkpoint or a failed save. |
| `2` | Usage or validation error, such as an unknown option, an unknown name, a refused confirmation, or saves from an older RocketForge that `upgrade-saves` hasn't converted. |

An unknown value fails and names the `list` command that supplies it, with up to three closest matches.
For example, `ForgeConsoleTrainer list segments --agent exmple-agent` prints:

```text
list: unknown agent 'exmple-agent'. Did you mean: example-agent? Run `ForgeConsoleTrainer list agents`
```

### What gets written

Command-line flags are one-off.
They never write to any JSON file, so a `--no-metrics` or `--stage` run leaves your saved setup alone.

A normal queue or param-test run is different: it records its own progress in the preset's own settings file
(`forge_settings.json` for `main`).
A queue records the segment ID each stage created, targets that a skip rewrote, and the reset on completion.
A param test records each arm's segment IDs and whether the arm was abandoned, and keeps them when it finishes;
it also writes its Model Benchmark setup to `forge_model_benchmark_settings.json`.
Remote training depends on that record (see [`merge-segment-ids`](#merge-segment-ids)).
`train --stage`, `--new`, and `--from-stage` never touch the settings file.

## Commands

| Group | Command | What it does |
|---|---|---|
| Bots | `create-bot` | Creates a new bot from ExampleBot. |
| Training | `train` | Runs a preset's stage queue or param test, or one stage forever. |
| Training | `reset-progress` | Clears a preset's recorded progress so the next run starts it over. |
| Training | `param-test` | Writes a finished param test's arms into the Model Benchmarking setup (`benchmark-setup`). |
| Inspect | `list` | Lists agents, stages, presets, builds, segments, checkpoints, stage options, static opponents, imported models, or engines. |
| Models | `delete-segment`, `prune` | Deletes a segment, or all but the newest checkpoint of a segment or build. |
| Models | `export-rlbot` | Exports a segment (or multi-mode routes) into an RLBot folder, or removes the export. |
| Models | `export-submittal` | Packages a segment (or multi-mode routes) for Bob the Bot Builder. |
| Models | `upgrade-saves` | Converts saves from an older RocketForge to this build's format. |
| Debug & analysis | `debug` | Renders a model in RocketSimVis. |
| Debug & analysis | `reward-table` | Prints a reward comparison matrix for a stage. |
| Debug & analysis | `reward-analysis` | Measures each reward's discounted return contribution. |
| Debug & analysis | `action-trace` | Traces a policy's actions to CSV. |
| Debug & analysis | `check-graphs` | Checks that a stage trains the same with CUDA training graphs as without them. |
| Benchmarking | `training-benchmark` | Measures training speed with timing buckets. |
| Benchmarking | `model-benchmark` | Plays models against each other and exports the GUI workbook. |
| Benchmarking | `tune-machine` | Benchmarks this machine's settings and writes `forge_machine_settings.json`. |
| Benchmarking | `start-library` | Builds a library of mid-game start states for `evaluate-snapshots`. |
| Benchmarking | `evaluate-snapshots` | Scores a run's snapshots by their win share against fixed anchor models. |
| Script plumbing | `models-path`, `settings-path`, `build-info`, `sync-manifest`, `merge-segment-ids` | Small commands the remote-training scripts call. |
| Help | `help [command]`, `--help`, `<command> --help` | Prints help. |

## Stop and skip

While `train` runs:

| Input | Effect |
|---|---|
| First Ctrl+C | Saves a checkpoint and stops the whole queue. On Linux this is SIGINT or SIGTERM. On Windows, Ctrl+C, Ctrl+Break, and closing the console window all count. |
| Closing the terminal, or losing its SSH connection | Linux only: the same as the first Ctrl+C. A trainer started with `nohup`, or inside `tmux`, keeps training. |
| Second Ctrl+C | Terminates immediately, without waiting for the save. |
| `Q` | Saves and stops the queue (interactive terminal only). |
| `S` | Saves and skips the current stage, then continues with the next queued stage (interactive terminal only). In a param test it abandons the current arm instead: the arm is marked skipped and the run moves on to the next arm. |
| `kill -USR1 <pid>` | Does the same as `S`, for runs with no keyboard. Linux only. In Docker, use `docker kill -s USR1 CONTAINER`; the entrypoint forwards it to the trainer. |

The same first-signal stop works in Docker: `docker stop -t 60 CONTAINER` sends SIGTERM, which the entrypoint forwards.
On Windows, closing the console window, logging off, or shutting down requests the same stop and then waits up to about 4.5 seconds for the save,
because the operating system kills the process at about five.
That save is best-effort: one that takes longer is cut off, so prefer Ctrl+C there.

`debug` also stops on Ctrl+C, and on Windows on `q` while the viewer has focus.
`tune-machine` stops on the first Ctrl+C too: it ends the running trial and writes nothing.
`training-benchmark --skill-tests` finishes the running iteration and its skill test, then deletes its temporary copies and reports no speeds.

## Command reference

Each usage block in the following sections is the command's `--help` output.

### Bots

#### `create-bot`

Copies ExampleBot into `Bots/<Name>`, renamed throughout, so a new bot starts from a working agent, stages, and RLBot folder.
It refuses a name that matches an existing bot folder or registered agent, and writes nothing in that case.

```text
Usage: ForgeConsoleTrainer create-bot <Name>

Creates Bots/<Name> from ExampleBot: the agent <Name> and its stages
<name>-basic-score and <name>-weight-tuning, renamed throughout.
Training state, models and RLBot binaries are not copied.

<Name> is letters and digits, starting with a letter (at most 32 characters),
and must not match an existing bot folder or agent.

Afterwards re-configure (cmake --preset forge) and rebuild before using the new agent.
```

### Training

#### `train`

Runs a preset's stage queue or param test, or one stage on its own.
The queue is the `stages` list in the preset's settings file ([Settings files](SettingsFiles.md#forge_settingsjson)),
and a param test is its `paramTest` block, whose arms train one after another.
The same file names the build, so the default build is the resolved preset's `buildName`.
Options such as `--no-metrics` and `--exec` apply to this run only.

```text
Usage: ForgeConsoleTrainer [train] [options]

Runs the preset's saved stage queue, or its param test, which trains the arms one after another.
The preset's settings file also names the build. Only the main preset (forge_settings.json)
is created from the example template on first run.
With --stage, trains that one stage forever instead.
A queue or param-test run records its own progress (created segment ids, completion) in the preset's own file;
one-off flags and --stage runs never write it.

Options:
  --agent <name>        Agent to train (default: the GUI-selected agent, else example-agent)
  --file <path>         Settings file to use instead of the preset's (relative paths resolve from the working directory)
  --preset <name>       Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
  --stage <name>        Train this stage alone, ignoring the queue or param test; continues the stage's newest segment in the build
                        (a new segment if the stage has none)
  --new                 With --stage: start a new segment from scratch instead of continuing
  --from-stage <name>   With --stage: start a new segment of the stage from that stage's newest segment in the build
  --teacher-agent <name> --teacher-checkpoint <folder>   With --stage: imitate this frozen teacher until stopped
  --keep-run-id         With --from-stage: keep the source run id instead of clearing it
  --preview             Print the resolved values and one line per queue entry (for a param test, one block per arm),
                        then exit without touching storage
  --no-metrics          Disable training metrics for this run
  --delete-newer        When the run goes back to an older checkpoint, delete the skill benchmarks and saved opponents
                        that later training left and the run won't use; without this they are kept and logged
  --exec <items|file>   Execution settings for this run, which fit it to the machine:
                        "<Group>/<Name>=<value>;..." or a settings file, layered over forge_machine_settings.json

Stopping: the first Ctrl+C saves and stops the whole queue; a second one terminates immediately.
In an interactive terminal, Q saves and stops the queue and S saves and skips the current stage;
in a param test, S abandons the current arm instead and moves on to the next one.
On Linux, `kill -USR1 <pid>` does the same as S.

Run `ForgeConsoleTrainer list stages` for the stage names.
```

`--preview` resolves everything and prints one line per queue entry, then exits without creating or changing anything in storage.
For a param test it prints one block per arm, as [Param testing](../Features/ParamTesting.md#run-a-param-test-from-the-command-line) shows.
Preview and training validate each stage after applying its saved setup and overrides.
A parameter test also checks its arms against the build.
An incompatible setting, such as BF16 training on a CPU stage or a reachability override with the head disabled, returns exit code 2.
A param test with every arm finished or skipped prints `Nothing to run: every arm is finished or skipped.` and exits 0.
When a param test completes, `train` prints each arm's final segment ID (or `skipped` / `not finished`)
and where it wrote the Model Benchmark setup, or `Model Benchmark setup not written: <reason>` when the write failed.
A queue run starts from the saved setup, so edit the file (or the GUI queue) to change what it trains.
`--stage S` is the quick-test path: it never reads the queue or param test and never writes the settings file.
Its segment rules:

| Flags | Segment trained |
|---|---|
| `--stage S` | Continues S's newest segment in the build, or starts a new one if S has none. |
| `--stage S --new` | Starts a fresh segment. |
| `--stage S --from-stage T` | Starts a new S segment from T's newest segment in the build. |

`--keep-run-id` is valid only with `--from-stage`.
`--delete-newer` removes the files that [going back to an older checkpoint](../Concepts/ModelVersioning.md#return-to-an-older-checkpoint) leaves unused.
Stopping and skipping are covered in [Stop and skip](#stop-and-skip).

Every run applies this machine's [execution settings](../Concepts/ModelVersioning.md#execution-settings) from
[`forge_machine_settings.json`](SettingsFiles.md#forge_machine_settingsjson) over each stage's own values and its queue entry's overrides,
except that a queue entry's own `Games` wins.
`--exec` layers more on top for this run only:
either items such as `--exec "Training/Micro Batch Size=50000;Training/Training CUDA Graphs=false"`,
or a file in the machine file's format, named by a path that ends in `.json` or names an existing file.
Only execution settings are accepted; any other setting, a reward weight, a bad value, or a missing file returns exit code 2.
Execution settings never change which segment a run continues, and `train` never writes them to the settings file.
The resolved values printed at startup include one `execution` entry per setting with where it came from,
such as `execution: Training/Micro Batch Size=50000 (--exec)`.

#### `reset-progress`

Clears the progress a preset has recorded in its settings file, so the next `train` starts it over.
It prints the resolved values and what it will clear, then asks `Continue? [y/N]`.
Trained segments stay in the build; only the preset file changes.

```text
Usage: ForgeConsoleTrainer reset-progress [--agent <name>] [--preset <name> | --file <path>] [--arm <name>] [--yes]

Clears the progress a preset has recorded in its settings file, so the next `train` starts it over.
For a queue, every entry's recorded segment is forgotten, and each entry goes back to the start, branch and target it had before the queue ran.
For a param test, the recorded segments and skipped flag of every arm (or of --arm) are cleared.
Trained segments stay in the build, and the preset's other settings are untouched.
Confirms first, and refuses without --yes when stdin is not a terminal.
Refused while a trainer holds the build or the preset.

Options:
  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)
  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
  --file <path>     Settings file to use instead of the preset's (relative paths resolve from the working directory)
  --arm <name>      Param test only: reset just this arm
  --yes             Skip the confirmation
```

For a queue it lists each entry with a recorded segment (`<n>. <stage>  <segment id>`), clears every `createdSegmentId`,
and puts back each entry's `requestedSetup` ([Settings files](SettingsFiles.md#stages)).
An entry recorded before entries kept a `requestedSetup` goes back to branch `main`, and each chain start to starting from scratch.
For a param test it lists each affected arm with its recorded IDs and whether it was skipped, and clears them.
`--arm` on a queue, or an unknown arm name, exits with code 2.
When nothing is recorded it prints `Nothing to reset.` and exits 0 without asking.
Without a terminal on stdin and without `--yes`, it refuses and exits with code 2; declining exits 1.
It also refuses while a trainer holds the build or the preset.

#### `param-test`

Tools for a preset that is a param test.
The one action today is `benchmark-setup`.

```text
Usage: ForgeConsoleTrainer param-test benchmark-setup [--agent <name>] [--preset <name> | --file <path>]

benchmark-setup: writes a param test's finished arms into the shared Model Benchmarking setup
(the file `model-benchmark` runs), labeled by arm name, plus the start segment as "start" when the test begins from one.
Replaces the setup's model list and keeps its other settings.
An arm is finished when its last chain stage reached the last chain target; the others are listed as excluded.
Fails, writing nothing, when no arm is finished.

Options:
  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)
  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
  --file <path>     Settings file to use instead of the preset's (relative paths resolve from the working directory)
```

It prints one line per model (`<label>  <segment id>  <timesteps>`), one per excluded arm, and the path it wrote.
A queue preset is a usage error (exit 2); a param test with no finished arm exits 1 and writes nothing.
`train` writes the same setup itself when a param test completes.

### Inspect

#### `list`

Prints what exists, so you know which value to pass to another command.
Every `Unknown ...` error from another command names the `list` subject that supplies the value.

```text
Usage: ForgeConsoleTrainer list <subject> [options]

Subjects:
  agents            Registered agents; * marks the default for --agent
  stages            Registered training stages
  presets           The agent's presets (main, then the files in presets/) with kind, build and progress;
                    * marks the default for --preset
  builds            The agent's builds, with total timesteps
  segments          The build's segments; * marks the active segment and the ones exported to RLBot
  checkpoints       The segment's checkpoints and autosaves
  stage-options     A stage's state setters and team sizes, the values `debug --state-setter` and `--team-size` take
                    (team-size index = position in the stage's weighted list; -1 in forge_debug_settings.json means no override)
  static-opponents  The build's static opponent selection, with the keys `debug --opponent` takes
  imported-models   The agent's imported models, with the folder names `--imported` takes
  engines           The simulation engines in this program, with the ids `trainingEngineVersion` takes

Options:
  --agent <name>    Agent to read (default: the GUI-selected agent, else example-agent)
  --build <name>    Build to read (default: the build in the preset's settings file)
  --segment <id>    Segment for `checkpoints` (default: the build's active segment)
  --stage <name>    Stage for `stage-options` (required); filters `segments`
  --file <path>     forge_settings.json that names the default build
  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
  --json            Print JSON on stdout and the resolved values on stderr
```

```text
ForgeConsoleTrainer list segments --agent example-agent --build PerfTesting --stage example-basic-score
```

```text
id     stage                branch    timesteps  checkpoints  last trained     exported  active
-----  -------------------  --------  ---------  -----------  ---------------  --------  ------
v1.00  example-basic-score  baseline  10003968   1            20260702-184954
v1.04  example-basic-score  main      10006528   1            20260830-183635
```

- `list agents` marks the default with `*`; `list builds` shows each build's total timesteps.
- `list presets` shows `main` first, then each file in the agent's `presets/` folder, and marks the default for `--preset` with `*`.
  `kind` is `queue` or `param test`, `build` is the build the file names (the default build when it names none),
  and `arms` is a param test's arm count.
  A queue's `progress` is `<recorded>/<entries> entries`, counting the entries that have recorded a segment.
  A param test's `progress` is `<done> done, <skipped> skipped, <n> arms`, where an arm is done when its last chain stage has recorded a segment.
  A file that fails to load shows `invalid` as its kind and the first error as its progress; `--json` rows add the file's `path`.
- `list segments` marks the build's `active` segment and the ones that have an RLBot export on disk (`exported`).
- `list stage-options --stage S` is the source of the values `debug --state-setter` and `--team-size` take.
  The state-setter index counts the active (non-zero-weight) state setters from 0 and is what `forceStateSetterIndex` stores.
  The team-size index is the position in the stage's weighted list and is what `teamSizeOverrideIndex` stores; `-1` means no override.
- `list static-opponents` prints the keys `debug --opponent` takes.
- `list imported-models` prints the folder names `--imported` takes.
  Models are imported in the GUI; see [Import models](../Features/ImportingModels.md).
- `list engines` prints every simulation engine in this program: RocketSim v2 and v3, then the ones you added.
  The `available` column is `*` for an engine this build can run, and otherwise gives the reason.
  See [Custom simulators](../Features/CustomSimulators.md).
- `--json` prints a JSON array on stdout and the resolved values on stderr, so `list ... --json | jq` works.

### Models

#### `delete-segment`

Removes one segment completely.
It prints what it will delete and asks `Continue? [y/N]`.

```text
Usage: ForgeConsoleTrainer delete-segment --segment <id> [options]

Permanently deletes one segment, its checkpoints and its RLBot export. Asks to confirm.
Also deletes its saved opponents and skill benchmarks, unless a segment trained from it remains.

Options:
  --segment <id>    Segment to delete (required; see `list segments`)
  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)
  --build <name>    Build (default: the build in the preset's settings file)
  --file <path>     forge_settings.json that names the default build
  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
  --yes             Skip the confirmation (required when stdin is not a terminal)

Refuses while a trainer holds the build.
```

Without a terminal on stdin and without `--yes`, it refuses and exits with code 2.
It also refuses while a trainer holds the build.

#### `prune`

Frees disk space by keeping only each segment's newest checkpoint.
Segment metadata, benchmarks, and exports are kept.

```text
Usage: ForgeConsoleTrainer prune (--segment <id> | --all) [options]

Deletes every checkpoint of a segment except the newest, keeping its metadata. Asks to confirm.

Options:
  --segment <id>    Segment to prune
  --all             Prune every segment of the build
  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)
  --build <name>    Build (default: the build in the preset's settings file)
  --file <path>     forge_settings.json that names the default build
  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
  --yes             Skip the confirmation (required when stdin is not a terminal)

Refuses while a trainer holds the build.
```

`prune --segment <id>` handles one segment and `prune --all` handles the whole build.
The confirmation, `--yes`, and build-lock rules are the same as for `delete-segment`.

#### `export-rlbot`

Exports a segment into an RLBot folder, or bundles multiple segments into one multi-mode RLBot bot.
`list segments` marks single-segment exports in its `exported` column.

```text
Usage: ForgeConsoleTrainer export-rlbot [options]

Exports a segment into a self-contained RLBot folder, or with --remove deletes that export.
Pass one or more --route options to export a multi-mode RLBot bot that picks a model by game mode and team size.

Options:
  --segment <id>              Segment to export (default: the build's active segment)
  --route <mode:teams=seg>    Repeatable route (e.g. Soccar:1v1=V1:v1.00, 1vX=v1.01, Hoops:2v2=Hoops:v1.00)
  --default-segment <seg>     Fallback segment for multi-mode exports (<build>:<id> or <id>)
  --name <name>               Bot name for a multi-mode export (or to remove with --remove)
  --remove                    Remove the segment's (or --name's multi-mode) RLBot export instead
  --agent <name>              Agent (default: the GUI-selected agent, else example-agent)
  --build <name>              Build (default: the build in the preset's settings file)
  --file <path>               forge_settings.json that names the default build
  --preset <name>             Preset to use: main (forge_settings.json) or a file in presets/ (default: GUI-selected, else main)
```

Single-segment exports take the build lock in both directions, so they refuse while a trainer holds the build.

#### `export-submittal`

Builds the package you upload to Bob the Bot Builder.
Stdout carries only the package path, so a script can capture it.
`--device` defaults to `cpu`, the only device the RLBot bot pack builds;
`gpu` packages must be built with the package's `scripts/build_bob.py`.
Pass one or more `--route` options to package multiple models into one multi-mode executable.

```text
Usage: ForgeConsoleTrainer export-submittal --out <folder> [options]

Packages a segment (or multi-mode --route set) for Bob the Bot Builder inside the output folder and prints the package path on stdout.

Options:
  --out <folder>              Parent folder the package is created in (required)
  --overwrite                 Replace an existing package
  --device <name>             cpu (default; the only device the RLBot bot pack builds) or gpu
  --segment <id>              Segment to package (default: the build's active segment)
  --route <mode:teams=seg>    Repeatable route (e.g. Soccar:1v1=V1:v1.00, 1vX=v1.01, Hoops:2v2=Hoops:v1.00)
  --default-segment <seg>     Fallback segment for multi-mode exports (<build>:<id> or <id>)
  --agent <name>              Agent (default: the GUI-selected agent, else example-agent)
  --build <name>              Build (default: the build in the preset's settings file)
  --file <path>               forge_settings.json that names the default build
  --preset <name>             Preset to use: main (forge_settings.json) or a file in presets/ (default: GUI-selected, else main)
```

#### `upgrade-saves`

Converts an agent's saves from an older RocketForge to this build's save format.
Training, the benchmark, and RLBot refuse saves in an older format, and their error names this command with the folder to pass.
The conversion marks the folder with `save_format.json`; running it again on a converted folder changes nothing.
A folder that an earlier build converted takes only the steps added since its recorded format.
It prints each file it changed, and the backup folder beside the converted one that holds their originals.
A recent policy version or skill benchmark without a compatibility record can't be checked against a current build, so it moves into the backup instead.
[Upgrade to the new learner](../UpgradingToTheNewLearner.md) lists what the conversion changes.

```text
Usage: ForgeConsoleTrainer upgrade-saves [<folder>] [options]

Converts saves from an older RocketForge to this build's format and marks the folder with it.
<folder> is an agent's Models folder, or a model folder outside one, such as a copied RLBot folder.
Each file it changes is copied first into a backup folder beside <folder>, which it names when done.
Saves it can't keep, such as recent policy versions without compatibility records, move into the backup.

Options:
  --agent <name>    Agent whose Models folder to convert when no folder is given
                    (default: the GUI-selected agent, else example-agent)

Refuses while a trainer holds one of the folder's builds.
```

### Debug and analysis

#### `debug`

Renders a model in the RocketSimVis viewer.
Which model and stage it renders comes from `forge_debug_settings.json` ([Settings files](SettingsFiles.md#forge_debug_settingsjson)),
and then your flags override it for this run.

```text
Usage: ForgeConsoleTrainer debug [options]

Renders a model in RocketSimVis, starting from the agent's forge_debug_settings.json (the GUI Debug tab's settings).
Without that file it renders the build's active segment on its trained stage.
Flags change this run only; the file is never written.
Reward and critic visualisation are GUI-only.

Options:
  --agent <name>           Agent to render (default: the GUI-selected agent, else example-agent)
  --build <name>           Build to render; alone, it renders that build's active segment
  --segment <id>           Segment to render (see `list segments`)
  --imported <folder>      Imported model to render instead of a segment (see `list imported-models`)
  --checkpoint <ts>        Checkpoint timesteps within the segment (default: newest; see `list checkpoints`)
  --stage <name>           Stage to render on (default: the segment's trained stage; required for imported models)
  --state-setter <i>       Force one state setter (index from `list stage-options`)
  --team-size <AvB>        Force one team size, e.g. 2v2 (from `list stage-options`)
  --player <i>             Player the camera starts on
  --opponent <key>         Static opponent key (see `list static-opponents`), `random` per episode, or `none`
  --episode-seconds <f>    End each episode after this much game time
  --speed <f>              Game speed, e.g. 2 for double speed
  --file <path>            forge_settings.json that names the default build
  --preset <name>          Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)

Press 'q' to quit (it works while the viewer has focus).
```

- On Linux the last line reads `Press Ctrl+C to quit.` instead, because the `q` key needs the Windows console.
- `--build` alone renders that build's active segment.
  `--imported` and `--stage` together render an imported model, which has no trained stage of its own.
- `--opponent <key>` pins a static opponent from the build's selection, `random` picks one per episode, and `none` turns static opponents off.
- Viewer keybinds (focus, speed, pause) go back to the render loop over UDP 9274.

#### `reward-table`

Shows each reward's weight, range, and effective maximum, and how they compare.
It builds the stage without starting training.

```text
Usage: ForgeConsoleTrainer reward-table --stage <name> [options]

Prints a reward comparison matrix for a stage without starting training.

Options:
  --stage <name>       Stage to print (required; see `list stages`)
  --agent <name>       Agent the stage belongs to (default: the GUI-selected agent, else example-agent)
```

#### `reward-analysis`

Collects experience with the segment's newest durable checkpoint and reports each reward's contribution to the discounted return.
The result is written into the segment folder, where the GUI loads it.

```text
Usage: ForgeConsoleTrainer reward-analysis [options]

Runs a segment's newest durable checkpoint for N timesteps per team size and reports each reward's discounted return contribution.
The result is saved in the segment folder, where the GUI loads it.

Options:
  --agent <name>       Agent to analyse (default: the GUI-selected agent, else example-agent)
  --build <name>       Build to analyse (default: the build named by the preset's settings file)
  --segment <id>       Segment to analyse (default: the build's active segment; see `list segments`)
  --stage <name>       Stage to analyse on (default: the segment's trained stage)
  --timesteps <n>      Timesteps per team size (default: the stage's batch size)
  --file <path>        forge_settings.json that names the default build
  --preset <name>      Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
```

#### `action-trace`

Replays a saved policy offline for debugging and parity checks against RLBot.
It writes a CSV of selected and applied actions plus a summary JSON.

```text
Usage: ForgeConsoleTrainer action-trace [options]

Runs a saved policy offline and writes selected policy actions plus per-tick applied controls to a CSV and a summary JSON.
The setup and checkpoint come from the resolved segment unless --setup and --checkpoint-path give them.

Options:
  --agent <name>           Agent to trace (default: the GUI-selected agent, else example-agent)
  --build <name>           Build to trace (default: the build named by the preset's settings file)
  --segment <id>           Segment to trace (default: the build's active segment; see `list segments`)
  --checkpoint <ts>        Checkpoint timesteps within the segment (default: newest; see `list checkpoints`)
  --file <path>            forge_settings.json that names the default build
  --preset <name>          Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
  --setup <path>           training_setup.json or agent_setup JSON source, instead of the segment's
  --checkpoint-path <path> Folder containing POLICY.lt, instead of the segment's checkpoint
  --out <path>             CSV output path (default: action_trace.csv)
  --episodes <n>           Number of rollouts (default: 8)
  --max-ticks <n>          Physics ticks per rollout (default: 720)
  --team-size <n>          Cars per team for --stage-reset, 1-3 (default: 1); --kickoff and --wall-probe trace one car alone
  --seed <n>               Deterministic reset variation seed (default: 1234)
  --kickoff                Trace normal kickoff starts (default reset mode)
  --wall-probe             Use the original side-wall probe reset
  --stage-reset <name>     Use any training stage's state setter for each rollout
  --snapshot-csv <p>       Replay from an RLBot trace row's obs_state_snapshot
  --snapshot-tick <n>      physics_tick row to load from --snapshot-csv
  --snapshot-bot-index <n> Choose a bot_index when multiple rows share the snapshot tick
  --snapshot-car-id <n>    Choose a car_id when multiple rows share the snapshot tick
  --action-sequence-csv <p> Use selected_action_id rows from an RLBot trace CSV
  --control-replay-csv <p> Apply per-tick applied_* controls from an RLBot trace CSV
  --control-replay-input-delay-ticks <n> Delay replayed controls by n physics ticks
  --control-replay-use-last-input Use RLBot flatbuffer last_input controls for replay
  --control-replay-focus-policy   Drive the snapshot focus car with the offline policy
  --force-action <n>       Force one policy action id instead of model selection
  --stochastic             Sample actions, with the training setup's minimum action probability, instead of taking argmax
  --temperature <f>        Policy temperature when stochastic (default: 1)

Without a reset mode, action-trace uses a normal kickoff reset.
The CSV is generic; the summary JSON also includes wall-dash and speed-flip mining helpers when applicable.
```

Most options select a reset mode (`--kickoff`, `--wall-probe`, `--stage-reset`, or one of the RLBot snapshot and replay inputs).
`--checkpoint` is the checkpoint's timesteps within the resolved segment, and `--checkpoint-path` is a checkpoint folder on disk.

#### `check-graphs`

Trains a stage on the same rollouts with and without CUDA training graphs and compares the networks.
Run it when a [training add-on](../Features/TrainingAddOns.md#cuda-graphs) starts supporting graphs.

```text
Usage: ForgeConsoleTrainer check-graphs --stage <name> [options]

Checks that a stage trains the same with CUDA training graphs as without them.
It collects a few rollouts with new networks, trains on them from the same start with and without graphs,
and compares every network's weights and every metric.
Run it after a training add-on starts returning true from SupportsCapture().
Never writes settings or checkpoints.

Exits with 0 when every network agrees, and with 1 when one doesn't or the stage can't use graphs.

Options:
  --stage <name>        Stage to check (required; see `list stages`)
  --agent <name>        Agent the stage belongs to (default: the GUI-selected agent, else example-agent)
  --rollouts <n>        Rollouts to train on (default: 3)
  --preset <name>       Take the parameterOverrides of this preset's queue entry for the stage
  --file <path>         Like --preset, from a settings file
  --preset-stage <name> Queue entry to take them from (default: the first entry for --stage)
  --override <items>    Overrides separated by ';', as for `training-benchmark`
```

The table gives, for each network, how far the run with graphs ended from the run without them,
and how far a second run without graphs did, both as a share of how far training moved the network.
RocketForge's own losses give 0% in both.
A network passes when both are at most 0.1%.
Metrics that differ by more than that are listed after the table and don't fail the check,
because a metric near zero can differ by rounding alone.

A stage can fail the second column when its loss draws random numbers,
or when an add-on keeps state that it doesn't pass to `addState`, because each run then differs on its own.
Opponents, skill tests, and metrics are off for the check.

### Benchmarking

#### `training-benchmark`

Measures training throughput (steps per second) with detailed timing buckets.
Benchmark against a trained policy, not a fresh one; the method and its pitfalls are in [Performance testing](../PerformanceTesting.md).

```text
Usage: ForgeConsoleTrainer training-benchmark --stage <name> [options]

Runs a bounded training benchmark with detailed timing buckets.
Training uses the stage's precision (FP16 by default), with CUDA graphs for eligible training updates.
Normal runs use the stage's training features. Use --lean to time the policy and one main critic with Adam.
Lean runs disable self-imitation, Fisher, reachability, HL-Gauss, the goal critic and entropy control.
Metrics and checkpoint writes are always off, and skill tracking is off unless --skill-tests is given.
Entropy groups are limited to the arena count. Fewer than five arenas disable entropy control for the benchmark.

Options:
  --stage <name>              Stage to benchmark (required; see `list stages`)
  --agent <name>              Agent the stage belongs to (default: the GUI-selected agent, else example-agent)
  --checkpoint-path <path>    Segment `checkpoints` folder to start from instead of a fresh policy
  --fresh-critics             Load only the policy from --checkpoint-path;
                              the critics, their optimizers and return stats start fresh
  --graphs                    Enable rollout CUDA graphs (default: stage setting)
  --no-rollout-graphs         Disable rollout CUDA graphs
  --no-training-graphs        Run every training update eagerly
  --lean                      Time the policy and one main critic with Adam and no training add-ons
  --all-features              Use the stage's training features (default; accepted for compatibility)
  --tf32                      Allow TF32 tensor-core matmuls (CUDA only; changes numerics; use it in both arms unless it is the change being measured)
  --goal-critic-beta <n>      Enable the PPO goal critic with this blend fraction (0 fits goal values without blending advantages)
  --fp32-train                Use FP32 for PPO or the PPG policy phase
  --bf16-train                Use BF16 for CUDA PPO or the PPG policy phase (compute capability 8+)
  --fp16-train                Use scaled FP16 for CUDA PPO
  --recent-opponents          Train against the build's recent policy versions (needs --checkpoint-path)
  --recent-cohort <n>         Selectable recent-opponent slots (stage default)
  --recent-rotation <n>       Learner timesteps per slot rotation (stage default)
  --recent-sampling <mode>    Uniform, Observe, or Hard (stage default)
  --static-opponents <names>  Train against these static opponents, separated by ','. Each name is a source agent such as Nexto,
                              a display name or a selection key, and picks that source's latest version.
                              The Build's own static-opponent list is left unchanged.
                              Set their share with "Saving/Train Against Static Percent" (stage default)
  --skill-tests               Run a skill test after every iteration; each logs its time by phase (needs --checkpoint-path).
                              It plays copies of the checkpoint Build's skill benchmarks and skill references,
                              so their ratings and files are left unchanged
  --warmup-iterations <n>     Iterations excluded from the steady-state figures (default: 3)
  --iterations <n>            Measured iterations (default: 4)
  --timesteps <n>             Timesteps per iteration (default: 8192)
  --arenas <n>                Parallel games (default: 128)
  --microbatch <n>            Maximum rows per PPO microbatch (default: 4096)
  --seed <n>                  Random seed (default: 1234)
  --performance-cores         Windows hybrid CPUs: collect on P-cores only
  --phase-timers              Wait for the GPU around each timed phase, so each phase's time is its own (slows the run)
  --stage-workload            Use the stage's own arenas, steps, batch, microbatch, graphs and TF32, with its overrides
  --exec <items|file>         Execution settings to apply, as for `train --exec` (needs --stage-workload)
  --json <path>               Also write the speeds, microbatch rows and steps per arena to this file

Overrides (the stage's defaults, then --lean if selected, then the preset's, then --override;
the options above win over all of them):
  --preset <name>             Take the parameterOverrides of this preset's queue entry for the stage
  --file <path>               Like --preset, from a settings file
  --preset-stage <name>       Queue entry to take them from (default: the first entry for --stage)
  --override <items>          Overrides separated by ';': <Group>/<Name>=<value> or reward:<Name>=<value>,
                              for example "Training/Self Imitation=false;Training/Entropy Controller=off"
Each iteration is one optimizer batch unless an override sets Training/Batch Size.
```

The summary ends with one line per timed phase of the training step (the `Timing/Phase` metrics), as milliseconds per iteration and a share of consumption time.
Without `--phase-timers`, GPU work overlaps the phases, so a phase's time is mostly the CPU's launch work.
Items in `--override` are separated by `;` because a value can contain commas as digit separators.
`--stage-workload` measures what `train` would run: the stage's own arenas, steps, batch, microbatch, graphs, and TF32, with the overrides from a preset or `--override`.
Options that set one of those values can't be combined with it, and too few arenas for the stage's entropy groups fail as they would in training.
`--exec` then applies [execution settings](../Concepts/ModelVersioning.md#execution-settings) to the run.
The command never reads `forge_machine_settings.json` by itself; pass the file to `--exec` to measure this machine's settings.
`--half-train` remains an alias for `--bf16-train`.

#### `tune-machine`

Benchmarks this machine and writes the fastest values of its [machine settings](SettingsFiles.md#forge_machine_settingsjson).
Each trial is a `training-benchmark --stage-workload` run in its own process, with the stage's overrides and a trained checkpoint.
How it searches, and which settings it leaves alone and why, is in [Performance testing](../PerformanceTesting.md#choose-a-machines-settings).

```text
Usage: ForgeConsoleTrainer tune-machine [options]

Benchmarks this machine with one stage's real workload, one setting at a time, and writes the fastest values
to forge_machine_settings.json. Settings the file already has are used as they are.
The file applies to every stage this machine trains. A stage that the Games value would leave with too few steps
per player trains fewer games.

  --agent <name>            Agent to tune with (default: the GUI-selected agent, else example-agent)
  --preset <name>, --file   Settings file that supplies the build, stage and overrides (default: the selected preset)
  --stage <name>            Stage to tune with (default: the preset's current stage)
  --checkpoint-path <path>  Segment `checkpoints` folder to start from (default: the stage's newest segment)
  --fresh-policy            Tune with an untrained policy when the stage has no checkpoint
  --recent-opponents        Include recent opponents in every trial
  --static-opponents <names>  Include these static opponents in every trial
  --max-arenas <n>          Highest arena count to try (default: from the stage's rollout length and GAE)
  --skip <settings>         Leave these settings alone, separated by ';', for example "Environment/Games"
  --retune <settings|all>   Tune these settings again although the file already sets them
  --dry-run                 Print the result without writing the file
  --yes                     Don't ask before starting on a busy machine
```

| To do this | Do this |
|---|---|
| Fix a setting at a value | Set it in the file, by hand or in the GUI. Every trial uses it, and it's never changed. |
| Leave a setting to each stage | Name it in `--skip`. It's neither tuned nor written. |
| Tune a setting the file already has | Name it in `--retune`, or pass `--retune all`. |

The file doesn't record who set a value, so a value that an earlier run wrote is fixed too.
The command lists the fixed settings before it starts.
If every setting is fixed or skipped, it says so and exits with 0.

Without `--stage`, it tunes with the first entry of the preset's queue that isn't finished, or the last entry when all are;
a param test or a transfer entry needs `--stage`.
Trials load the newest checkpoint of the segment that entry continues, else of the stage's newest segment in the build.
With none, the command stops with exit code 2; speeds from an untrained policy mislead, so `--fresh-policy` is always an explicit choice.

Before the first trial it measures the machine's load for three seconds,
and warns when the CPU, the GPU, or either memory is busy.
In an interactive terminal it then asks whether to go on; `--yes`, or a script, goes on after the warning.

It changes the file only when the tuned settings beat the starting ones in a final check,
and then writes only the settings it changed, keeping the previous file as `forge_machine_settings.json.bak`.
A setting that changed in the file while the command ran keeps the new value.
It also prints every value as a `train --exec` argument, for a container.
Every trial's settings and results go to `Logs/machine-tuning/<timestamp>.json`, with or without `--dry-run`.

The first Ctrl+C ends the running trial, writes nothing, and exits with 1.
Exit codes: 0 when tuning finishes, also when nothing beat the current settings; 1 for a failed baseline, a stop, or a refused prompt; 2 for a usage error.

#### `model-benchmark`

Runs the Model Benchmark from the console and writes the workbook the GUI exports.
The settings file format and the roster rules are in [Settings files](SettingsFiles.md#forge_model_benchmark_settingsjson).

```text
Usage: ForgeConsoleTrainer model-benchmark [options]

Runs the model benchmark described by forge_model_benchmark_settings.json and writes the same workbook the GUI exports.
Entries that give only agentName, buildName and versionId resolve to that segment's newest checkpoint.
Imported models use sourceLabel (or buildName) "Imported Model" and their folder name as versionId.
Models are named "agent / build / versionId", so each one can be selected once.
The gameMode setting picks Soccar, Hoops, Dropshot, Snowday or Heatseeker (default: Soccar).
Every model must play that mode.

Options:
  --settings <path>           Benchmark settings file (default: forge_model_benchmark_settings.json at the repo root)
  --out <path>                Workbook to write (default: Model Benchmarks/model-benchmark-<timestamp>.xml)
  --arenas <n>                Override the number of parallel games
  --max-games-per-mode <n>    Override the game budget per team size
  --seed <n>                  Override the seed (0 picks a new one)
  --optional-stats            Collect gameplay statistics
  --no-optional-stats         Skip gameplay statistics
  --run-until-max             Play the full game budget
  --stop-early                Stop once the stopping rules are met
  --all-primary               Treat every model as primary
```

The override flags change this run only; they are never written to the settings file.

#### `start-library`

Builds the start library that `evaluate-snapshots` games start from.
It reads the same settings format as `model-benchmark`, but uses only its roster, game mode, arena count, and engine.
The library records the engine and the seed the games ran with, a random seed as the value it picked.
Why games start mid-game, and how to choose the models, is in [Model benchmarking](../Features/ModelBenchmarking.md#evaluate-training-snapshots).

```text
Usage: ForgeConsoleTrainer start-library --out <path> --states <n> [options]

Builds a start library: mid-game states that evaluate-snapshots games start from.
It plays sampled games between the models of a Model Benchmark settings file, every model against every other,
and keeps one state from each game, taken at a time drawn from the capture window.
A game that ends before its capture time adds nothing.
Start libraries are Soccar only, so the settings file and its models must be too.
Sampled games differ from run to run, so keep the library file: games only compare when they start from the same one.

Options:
  --out <path>                Library file to write (required)
  --states <n>                States to keep (required)
  --settings <path>           Model Benchmark settings file whose models play
                              (default: forge_model_benchmark_settings.json at the repo root)
  --team-size <n>             Cars per team: 1, 2 or 3 (default: 1)
  --min-seconds <s>           Start of the capture window, in seconds of game time (default: 1)
  --max-seconds <s>           End of the capture window (default: 9)
  --arenas <n>                Games run in parallel (default: the settings file's)
  --seed <n>                  Seed for the capture times and the action sampling; 0 picks a random one (default: 1)
```

#### `evaluate-snapshots`

Scores every snapshot of one or more runs against the same anchor models, and prints a table of win shares.
The settings file format is in [Settings files](SettingsFiles.md#snapshot-evaluation-settings).
A settings file that names a different engine or team size than the library's, leaves out a library it needs,
or has an out-of-range value, exits with code 2.
When each pair plays more starts than the library holds, starts repeat,
and the command warns that the standard errors come out too small.
The table is followed by the seed the games ran with, a random seed as the value it picked.

```text
Usage: ForgeConsoleTrainer evaluate-snapshots --settings <path> [options]

Scores policy snapshots by their win share against fixed anchor models.
Every subject plays every anchor from the settings file's start library, or from fuzzed kickoffs with starts set to kickoffs,
each start twice with the models swapping cars, and by default every action is sampled from the policy.
Win share counts scored games only.
Standard errors treat all games from one start as one sample, since they aren't independent;
they show n/a until scored games come from at least two starts.
The pooled column averages the anchors with equal weight.
With kickoff starts, the pooled score also splits into games decided by a kickoff goal and games decided in open play.
With matchedEntropy set, each model samples at its own temperature,
the one that gives it that entropy over the library's states, so models trained to different entropies play equally randomly.
The temperatures print before the scores.

Options:
  --settings <path>           Evaluation settings file (required)
  --out <path>                Write a CSV of every subject's score against each anchor and pooled
  --arenas <n>                Override the number of parallel games
  --games <n>                 Override the games each subject plays against each anchor
  --seed <n>                  Override the seed; 0 picks a random one
```

The CSV has one row per subject and anchor, plus a `pooled` row per subject,
with the columns `agent`, `subject`, `timesteps`, `anchor`, `wins`, `losses`, `noResults`, `winShare`, and `standardError`.
With kickoff starts, the same four scores follow for games decided by a kickoff goal
(`kickoffWins`, `kickoffLosses`, `kickoffWinShare`, `kickoffStandardError`)
and for games decided in open play (`openPlayWins`, `openPlayLosses`, `openPlayWinShare`, `openPlayStandardError`);
a goal counts as a kickoff goal within the kickoff goal window, 10 seconds of game time.
The `pooled` row leaves their win and loss counts empty, and library starts leave all eight empty,
because a goal soon after a mid-game start didn't come off a kickoff.
Anchors are named by their display name, `agent / build / version`.
Subjects are named by their agent and version ID, because snapshot folders from different agents can share segment names.
`standardError` is empty where the table shows n/a.

With `matchedEntropy` set, a table before the scores lists every model's entropy at temperature 1 and the temperature it played at.
Entropy here is each decision's entropy as a share of the most its valid actions allow, averaged over the first decision of each library state from every car,
the same measure the entropy controller's gate uses.
A temperature below 1 means the model was more random than the target and plays sharper; above 1, the opposite.
The CSV doesn't record the temperatures.

### Script plumbing

#### `models-path`

Prints the agent's `Models` folder, relative to the repository root, as the only line on stdout.
The sync scripts and the Docker entrypoint call it before a `forge_settings.json` exists.

```text
Usage: ForgeConsoleTrainer models-path [--agent <name>]

Prints the agent's Models directory relative to the repo root, as the only line on stdout.
Needs no forge_settings.json.

Options:
  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)
```

#### `settings-path`

Prints a preset's settings file, relative to the repository root with forward slashes, as the only line on stdout.
A script can ask for it before the file has been synced, so it needs no settings file to exist,
and checks `--preset` only as a name.

```text
Usage: ForgeConsoleTrainer settings-path [--agent <name>] [--preset <name>]

Prints the preset's settings file relative to the repo root, as the only line on stdout.
Needs no settings file: --preset is checked as a name only, since the file may not have arrived yet.

Options:
  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)
  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
```

#### `build-info`

Prints `KEY=VALUE` lines the push scripts read.
The resolved values go to stderr, so stdout stays machine-readable.

```text
Usage: ForgeConsoleTrainer build-info [options]

Prints KEY=VALUE lines on stdout describing the build a queue run trains:
BUILD_NAME, BUILD_FOLDER, MODELS_REL, START_STAGE, START_SEGMENT, IS_NEW, TAG,
then one STATIC_OPPONENT_<i> line per opponent model folder outside the build.

Options:
  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)
  --build <name>    Build (default: the build in the preset's settings file)
  --file <path>     Settings file to read instead of the preset's (it must exist)
  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
```

#### `sync-manifest`

Prints the rclone filter list that push, pull, and pod seeding copy.
It lists the preset's own settings file in place of a fixed `forge_settings.json`, or none with `--no-settings`.
After a queue finishes, the list still holds the segments it trained, until the next run starts.
For a param test it lists every arm's segments, recorded and predicted,
and keeps the recorded segments of a skipped arm so an abandoned arm's checkpoints still leave the pod.
A queue's autosaves under `temp_checkpoints/` are left out of the default list and listed by `--temp-checkpoints`.
`--unsaved-autosaves` lists only the ones a push has to add, because the segment's last saved checkpoint is older.

`sync-manifest` is the one command that accepts `--file` together with `--preset`:
`--file` is the copy to read, such as a pulled remote copy, and `--preset` names the file the list includes.
That preset file is never opened, and might exist only on the remote, so `--preset` is then checked as a name only.

```text
Usage: ForgeConsoleTrainer sync-manifest [options]

Prints an rclone filter list on stdout of the files a preset's run needs (for push, pull and pod seed):
the preset's own settings file, build and segment metadata, every segment of the stage queue
or of every param-test arm (skipped arms included), their pools, the static opponents,
and each transfer stage's teacher checkpoint.

Options:
  --agent <name>        Agent (default: the GUI-selected agent, else example-agent)
  --build <name>        Build to list, taken as given (default: the build in the settings file)
  --preset <name>       Preset whose settings file the list names: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
  --file <path>         Settings file to read instead of the preset's, such as a pulled remote copy (it must exist).
                        Combines with --preset, unlike every other command: the list still names the preset's file,
                        and --preset is checked as a name only, since that file is not read
  --metadata-only       List only build and segment metadata
  --temp-checkpoints    List only the queue segments' autosaves (temp_checkpoints/)
  --unsaved-autosaves   List only the newest autosave of each queue segment whose last saved checkpoint is older
  --no-settings         Leave the preset's settings file out of the list
```

#### `merge-segment-ids`

Adopts the segment IDs that a remote run recorded in its copy of a preset's settings file into the local preset file named by `--preset`.
Every other local edit to the queue or param test stays.
A param test matches arms by name, never by position, so an arm added, removed, or renamed locally while the pod ran is left alone,
and a local skip is never cleared.
After each merge, the `--from` copy is kept beside the local file as `.<file name>.synced`,
and the next merge compares against it to tell what the remote run recorded since.
It prints `Adopted <n> recorded progress change(s) into <path>`, counting adopted entries, slots, skip flags, and targets.
It also lists adopted segments that aren't on this machine, and recorded segments that it couldn't place.

```text
Usage: ForgeConsoleTrainer merge-segment-ids --from <path> [options]

Copies the segment ids recorded in another copy of a preset's settings (a remote run's)
into the local preset's settings file, keeping every other local edit.
A queue adopts ids entry by entry; a param test adopts each arm's ids and skipped flag by arm name.
Entries that the other copy's run finished start over, as they do when a run finishes here.
Only progress recorded since the last sync is adopted, so progress reset here stays reset;
the first merge into a file has no last sync and adopts everything the other copy recorded.
Lists the recorded segments that no local entry clearly matches.
A queue and a param test adopt nothing from each other, nor do files that name different builds.
Fails while a training run is using the local file.

Options:
  --from <path>     Settings file whose recorded segment ids are adopted (required)
  --mark-synced     Adopt nothing; only remember --from as the copy last synced, such as after uploading it
  --agent <name>    Agent (default: the GUI-selected agent, else example-agent)
  --file <path>     Local settings file to update instead of the preset's
  --preset <name>   Preset to use: main (forge_settings.json) or a file in the agent's presets/ folder (default: the GUI-selected preset, else main)
```

### Help

#### `help`

`ForgeConsoleTrainer help` prints the command list,
and `ForgeConsoleTrainer help <command>` prints that command's usage,
the same text as `<command> --help`.

```text
Usage: ForgeConsoleTrainer <command> [options]
With no command, or when the first argument is an option, runs `train`.

Bots:
  create-bot          Creates a new bot from ExampleBot

Training:
  train               Runs a preset's stage queue or param test, or one stage forever
  reset-progress      Clears a preset's recorded progress so the next run starts it over
  param-test          Writes a finished param test's arms into the Model Benchmarking setup (`benchmark-setup`)

Inspect:
  list                Lists agents, stages, presets, builds, segments, checkpoints, stage options, static opponents, imported models or engines

Models:
  delete-segment      Permanently deletes a segment and its checkpoints
  prune               Deletes all but the newest checkpoint of a segment, or of every segment
  export-rlbot        Exports a segment (or multi-mode routes) into a self-contained RLBot folder, or removes the export
  export-submittal    Packages a segment (or multi-mode routes) for Bob the Bot Builder
  upgrade-saves       Converts saves from an older RocketForge to this build's format

Debug & analysis:
  debug               Renders a model in RocketSimVis from forge_debug_settings.json, with one-run overrides
  reward-table        Prints a reward comparison matrix for a stage (does not start training)
  reward-analysis     Collects N timesteps of experience and reports the discounted return contribution of each reward
  action-trace        Traces a saved policy's selected and per-tick applied actions to CSV
  check-graphs        Checks that a stage trains the same with CUDA training graphs as without them

Benchmarking:
  training-benchmark  Runs a bounded training benchmark with detailed timing buckets
  model-benchmark     Runs the model benchmark from forge_model_benchmark_settings.json and exports the GUI workbook
  tune-machine        Benchmarks this machine's fastest settings and writes forge_machine_settings.json
  start-library       Builds a start library of mid-game states from sampled games between models
  evaluate-snapshots  Scores policy snapshots by their win share against fixed anchor models

Script plumbing:
  models-path         Prints the agent's Models directory relative to the repo root
  settings-path       Prints the preset's settings file relative to the repo root
  build-info          Prints KEY=VALUE lines describing the build (folder, Models path, start segment, image tag)
  sync-manifest       Prints an rclone filter list of the files a preset's run needs (for push/pull/seed)
  merge-segment-ids   Copies the segment ids recorded in another settings file (--from) into the local preset's file

Help:
  help [command]      Lists the commands, or prints one command's options (also: <command> --help)
```

## Workflows

### First run

```text
ForgeConsoleTrainer list agents
ForgeConsoleTrainer list stages
ForgeConsoleTrainer train --agent example-agent --preview
ForgeConsoleTrainer train --agent example-agent --no-metrics
```

1. `list agents` shows which agents are registered; `*` marks the default.
1. `list stages` shows the stage names a queue entry can use.
1. `train --preview` prints the queue as it would run, without touching storage.
1. `train` with no `--stage` runs the saved queue.
   The first time, with no `forge_settings.json`, it asks whether to create one from the agent's example template.
   Without a terminal, it creates the file without asking.
   `--no-metrics` skips W&B, so no API key is needed.

### Edit and preview a queue

The queue lives in the agent's `forge_settings.json`, one `stages` entry per stage (see [Settings files](SettingsFiles.md#forge_settingsjson)).
Edit the file, then check the plan.
In this example, `MyBot` came from `create-bot` and gained a stage of its own, `mybot-advanced`:

```text
ForgeConsoleTrainer train --agent MyBot --preview
```

```text
agent: MyBot  build: PreReleaseTesting  settings: C:\RocketForge\Bots\MyBot\MyBotAgent\forge_settings.json
1. mybot-basic-score  continue v1.07 (1.4M / 10.0M)
2. mybot-advanced  new v1.08 from mybot-basic-score v1.07
```

Each line is one queue entry: whether it continues a segment or starts a new one, which segment it starts from, and its progress against the target.
Settings errors (an unknown stage, targets that don't increase) are reported the same way, with exit code 2, before anything runs.
To try a different file without replacing the saved one, pass `--file <path>`.
That file must already exist: only the agent's own `forge_settings.json` is created from the example template.

### Quick-test one stage

```text
ForgeConsoleTrainer train --agent example-agent --stage example-basic-score --no-metrics
```

`--stage` trains that stage forever, ignoring the queue, and never writes the settings file.
By default it continues the stage's newest segment in the build, or starts a new segment if the stage has none.

```text
ForgeConsoleTrainer train --agent example-agent --stage example-basic-score --new
ForgeConsoleTrainer train --agent MyBot --stage mybot-advanced --from-stage mybot-basic-score --keep-run-id
```

- `--new` starts a fresh segment.
- `--from-stage T` starts a new segment of the stage from stage T's newest segment in the build.
  `--keep-run-id` (only with `--from-stage`) keeps the source's W&B run ID instead of clearing it.
- Add `--preview` to any of these to see the plan first.

### Debug a segment in another stage

Render a segment on a stage other than the one it trained on, pinning the state setter and team size:

```text
ForgeConsoleTrainer list stage-options --agent example-agent --stage example-basic-score
ForgeConsoleTrainer debug --agent example-agent --build PreReleaseTesting --segment v1.07 --stage example-basic-score --state-setter 1 --team-size 1v1 --speed 2
```

```text
kind          index  name                weight
------------  -----  ------------------  ------
state-setter  0      FuzzedKickoffState  1
state-setter  1      RandomState         0.5
team-size     0      1v1                 1
```

`--state-setter` takes the index from this listing, counted over the state setters that are active (non-zero weight).
`--team-size` takes the label (`1v1`).
Other flags pick a camera player, a static opponent (`--opponent <key>`, `random`, or `none`; keys come from `list static-opponents`),
an episode length, and a game speed.
The command starts from `forge_debug_settings.json` (the GUI Debug tab's settings) when it exists,
applies your flags on top for this run only, and never writes the file back.
Reward and critic visualization are GUI-only.

To render an imported model, name its folder and a stage:

```text
ForgeConsoleTrainer list imported-models --agent example-agent
ForgeConsoleTrainer debug --agent example-agent --imported <folder> --stage example-basic-score
```

### Benchmark two models and open the workbook

`model-benchmark` reads `forge_model_benchmark_settings.json` at the repository root,
plays the selected models against each other, and writes the same workbook the GUI exports.
A roster entry needs only an agent, a build, and a segment ID.
Write the file by hand, or let the GUI's Model Benchmark tab write it:

```json
{
  "run1v1": true,
  "run2v2": false,
  "run3v3": false,
  "maxGamesPerMode": 200,
  "numArenas": 64,
  "selectedModels": [
    { "agentName": "example-agent", "buildName": "PreReleaseTesting", "versionId": "v1.05" },
    { "agentName": "example-agent", "buildName": "PreReleaseTesting", "versionId": "v1.07" }
  ]
}
```

```text
ForgeConsoleTrainer model-benchmark
ForgeConsoleTrainer model-benchmark --settings my-benchmark.json --out results\two-models.xml --run-until-max
```

The ranking prints when the run ends:

```text
Rank  Model                                      MMR  Range        Record (W-L-NR)
----  -----------------------------------------  ---  -----------  ---------------
1     example-agent / PreReleaseTesting / v1.07  168  [-6, 341]    3-1-0
2     example-agent / PreReleaseTesting / v1.05  0    [-173, 173]  1-3-0
```

The workbook is an Excel XML file.
It lands in `Model Benchmarks/model-benchmark-<yyyyMMdd-HHmmss>.xml` at the repository root, or at `--out`.
Open it in Excel, or import it into the GUI's benchmark library with **Library > Import Excel results** in the **Model Benchmarking** tab.
Benchmarking on a rented pod isn't supported.
The roster rules, and the settings the console ignores, are in [Settings files](SettingsFiles.md#forge_model_benchmark_settingsjson).

### Export for RLBot and for Bob

```text
ForgeConsoleTrainer list segments --agent example-agent --build PreReleaseTesting
ForgeConsoleTrainer export-rlbot --agent example-agent --build PreReleaseTesting --segment v1.07
ForgeConsoleTrainer export-rlbot --agent example-agent --build PreReleaseTesting --segment v1.07 --remove
ForgeConsoleTrainer export-submittal --agent example-agent --build PreReleaseTesting --segment v1.07 --out submissions
```

- `list segments` marks the segment the build continues from (`active`) and the ones that already have an RLBot export (`exported`).
- `export-rlbot` writes a folder that RLBot can run; `--remove` deletes it again.
  Both take the build lock, so they refuse while a trainer is running on the build.
- `export-submittal` creates the Bob the Bot Builder package inside the `--out` folder
  and prints the package path on stdout, so a script can pick it up.
  `--overwrite` replaces an existing package.

### Create a bot

```text
ForgeConsoleTrainer create-bot MyBot
cmake --preset forge
cmake --build --preset build-console
ForgeConsoleTrainer list agents
ForgeConsoleTrainer train --agent MyBot --preview
```

1. `create-bot` copies ExampleBot to `Bots/MyBot` and names the agent `MyBot`.
1. Reconfigure so the build picks up the new bot's folder, then rebuild.
1. `list agents` shows the new agent when you run the rebuilt executable.

### Prune a build

```text
ForgeConsoleTrainer list checkpoints --agent example-agent --build PerfTesting --segment v1.01
ForgeConsoleTrainer prune --agent example-agent --build PerfTesting --segment v1.01
ForgeConsoleTrainer prune --agent example-agent --build PerfTesting --all
ForgeConsoleTrainer delete-segment --agent example-agent --build PerfTesting --segment v1.00
```

`prune` keeps each segment's metadata and its newest checkpoint, and removes the rest.
`delete-segment` removes a segment entirely, including its checkpoints and its RLBot export.
Both print what they will remove and ask `Continue? [y/N]`.

- With no terminal on stdin (a pipe, a script, a pod), they refuse and exit with code 2 unless you pass `--yes`.
- They refuse while a trainer holds the build lock, so stop the queue first.
- `--yes` skips only the question; nothing checks whether another segment still refers to the one you delete.

### Draft and run a param test

The walkthrough is in [Param testing](../Features/ParamTesting.md#run-a-param-test-from-the-command-line).

### Remote training

On a rented GPU the same commands run inside the Docker image.
The pod's start command is the trainer's arguments,
so `train --agent example-agent --stage example-basic-score --no-metrics` is a valid start command,
and a start command that names no `--preset` trains the `main` preset.
Skip a stage with `docker kill -s USR1 CONTAINER`, and stop with `docker stop -t 60 CONTAINER`.
The sync scripts use `models-path`, `settings-path`, `build-info`, `sync-manifest`, and `merge-segment-ids` to decide what to copy.
See [Remote training](../RemoteTraining/RemoteTraining.md) for the full workflow.

## Related pages

- [Settings files](SettingsFiles.md): every JSON file the console reads, field by field.
- [Remote training](../RemoteTraining/RemoteTraining.md): Docker, R2 sync, and the pod stop and skip controls.
- [Performance testing](../PerformanceTesting.md): measuring training speed with `training-benchmark`.
