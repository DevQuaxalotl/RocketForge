# Settings files

The console trainer reads five kinds of JSON file, and reads the GUI's selected preset from a sixth.
ForgeGUI reads and writes the same files, so you can edit them by hand, with the GUI, or both.
The commands that use them are in the [console trainer guide](ConsoleTrainer.md).

| File | Location | Read by |
|---|---|---|
| `forge_settings.json` | `Bots/<bot>/<Agent>/forge_settings.json`, next to the agent's `Models/` folder; the `main` preset | `train` and every command that resolves a default build |
| `presets/<name>.json` | `Bots/<bot>/<Agent>/presets/<name>.json`; same format as `forge_settings.json` | The same commands, with `--preset <name>` |
| `forge_debug_settings.json` | `Bots/<bot>/<Agent>/forge_debug_settings.json`, next to `forge_settings.json` | `debug` |
| `forge_model_benchmark_settings.json` | The repository root | `model-benchmark`, `start-library` |
| Snapshot evaluation settings | Anywhere; named by `--settings` | `evaluate-snapshots` |
| `static_opponents.json` | `Bots/<bot>/<Agent>/Models/<BuildFolder>/static_opponents.json` | `train`, `debug --opponent`, `list static-opponents` |
| `forge_app_state.json` | The repository root | Every command that resolves a default agent or preset (read only) |
| `forge_machine_settings.json` | The repository root; never committed or copied into the Docker image | `train`, `tune-machine`, and GUI runs; the GUI and `tune-machine` write it |

Some rules apply to all of them:

- **Flags never write these files.**
  A one-off flag such as `--no-metrics`, `--stage`, or `debug --speed 2` changes that run only.
- **A queue run records its own progress** in `forge_settings.json`:
  the segment each stage created, targets that a skip rewrote, and the reset on completion.
  Everything else in the file stays as you wrote it, except that unknown keys are dropped (see the next rule).
- **Unknown keys are ignored on load and lost on the next save.**
  This includes `_comment` keys: JSON has no comments, and nothing round-trips keys it doesn't know.
- **The GUI rewrites a file whenever you change it there.**
  If a run in the console recorded progress in the file meanwhile, the GUI takes that progress over and keeps your edits.
  If the file changed in another way, the GUI asks whether to load the file or keep its own queue.
- **The GUI never replaces a preset it can't read.**
  For `main`, it locks the queue and logs the error;
  repair or delete the file, then click **Start Training** to load it again.
  For any other preset, it logs the error and shows `main` instead.
- **A missing field takes its default.**
  The tables on this page give each default, so a hand-written file can stay short.
- **Values come from `list`.**
  The last column of each table names the `list` command that prints the legal values.

## Presets

A preset is one complete training setup for an agent: the build, the global switches, and either a stage queue or a param test.
The agent's own `forge_settings.json` is the preset named `main`.
Every other preset is a file in the agent's `presets/` folder, and the file name without `.json` is its name.
A preset name uses letters, digits, spaces, `_`, `-`, and `.`, and can't be empty, `.`, or `..`, or end in `.json`.
All presets use the format described under [`forge_settings.json`](#forge_settingsjson), so a queue preset is a copy of a queue file under another name.
`list presets` prints the names, and `--preset <name>` picks one in every command that reads a settings file.

Only `main` is created from the example template on first run; a preset file is always written by you or by the GUI.
Each preset records its own progress, so a queue or param test resumes from its own file.
A run holds its preset until it ends, so nothing else can save, reset, rename, or delete that preset meanwhile.
The run refuses to start when the preset changed between reading it and holding it.
To train two builds at once, give each its own preset.
`--preset` defaults to the preset last selected in the GUI, kept per agent under `selectedPresets` in `forge_app_state.json`
(`{ "selectedPresets": { "example-agent": "optimizer-test" } }`), and to `main` when none is selected or its file is gone.

## `forge_settings.json`

The agent's training setup: the build it trains, global switches, and the queue of stages `train` runs.
`train --file <path>` reads a different copy; the agent's `forge_settings.example.json` is the template the first run copies.
Every preset file has this format.

A minimal two-stage queue, for a bot `MyBot` with its own stage `mybot-advanced`
(the file takes no comments, so the notes follow the block):

```json
{
  "schemaVersion": 1,
  "agentName": "MyBot",
  "buildName": "MyBuild",
  "globals": {
    "metricsEnabled": false
  },
  "stages": [
    {
      "stageName": "mybot-basic-score",
      "targetTotalTimesteps": 100000000
    },
    {
      "stageName": "mybot-advanced",
      "targetTotalTimesteps": 300000000
    }
  ]
}
```

- `buildName` selects the build the queue trains.
- `targetTotalTimesteps` is the total-timestep counter at which a stage hands over to the next.
  The counter carries across stages, so a stage that starts at 100M with a target of 300M trains for 200M steps.
- Each stage after the first bootstraps from the segment the stage before it created.
- `train --preview` checks the file and prints what each entry would do.

### Top level

| Field | Meaning | Allowed values | Default | Values from |
|---|---|---|---|---|
| `schemaVersion` | File format version. The trainer saves version 3 and reads files from version 1 on. | `1`, `2`, `3` | Automatic | |
| `agentName` | Agent the queue trains. | A registered agent | none (required) | `list agents` |
| `buildName` | Build the queue trains. | Any build name; empty isn't allowed | `V1` | `list builds` |
| `globals` | Switches for the whole queue. | Object; see [`globals`](#globals) | see [`globals`](#globals) | |
| `stages` | The queue, run in order. A param-test file has none. | At least one stage object | none (required for a queue) | |
| `paramTest` | A shared stage chain trained once per arm, instead of a queue. A file holds `stages` or `paramTest`, not both. | Object; see [`paramTest`](#paramtest) | none | |
| `finishedRunSegmentIds` | The segments that the queue's last finished run trained, kept so a sync can still find them. The trainer fills it in when the queue finishes. The next run and a progress reset clear it. | Segment IDs | none | |

### `globals`

| Field | Meaning | Allowed values | Default |
|---|---|---|---|
| `metricsEnabled` | Send metrics to W&B. `--no-metrics` turns it off for one run. | `true`, `false` | `true` |
| `debugMetrics` | Also send the `Debug/` metrics, each subsystem's internals, to W&B. See [Weights & Biases](../Features/TrainingDashboard.md#weights--biases). | `true`, `false` | `false` |
| `skillTestingEnabled` | Track the model's skill rating during training; `false` turns the skill tracker off. | `true`, `false` | `true` |
| `persistSegmentSnapshotsDuringTraining` | Keep every autosave as a permanent checkpoint instead of only the final save. | `true`, `false` | `false` |
| `metricsProject` | The W&B project every run logs to. Runs on a branch other than `main`, such as param test arms, start their run name with the branch. | Any project name; empty uses the agent's name | `""` |
| `render` | Rendered training in the GUI. The console never renders a queue run; use `debug`. | `true`, `false` | `false` |
| `debug` | The GUI's render and debug options, in the shape described under [`forge_debug_settings.json`](#debug-options). | Object | defaults |

### `stages[]`

Each entry continues the segment that the entry before it trained, so a run of entries forms one *chain*.
The first entry starts the queue's first chain from its own `bootstrap`, and an entry with `startsNewChain` starts another.

| Field | Meaning | Allowed values | Default | Values from |
|---|---|---|---|---|
| `stageName` | Stage to train. | A registered stage | none (required) | `list stages` |
| `targetTotalTimesteps` | Total timesteps at which this stage ends. Finite targets must increase within a chain. For a transfer stage, zero or an omitted target runs until stopped or skipped. | Positive integer, or `0` for open-ended transfer | Required for ordinary stages | |
| `branchName` | Branch the stage's segments belong to. | Any name | `main` | |
| `warmStartPolicy` | Train the policy at a lower learning rate at first when a new segment starts from another one's checkpoint. A segment stopped in the middle of it finishes it on resume; otherwise, resuming does this only when the optimizer state can't be restored. | `true`, `false` | The stage's own setting, normally `true` | |
| `warmStartIterations` | Iterations the warm start lasts. | Integer, 0 or more | The stage's own setting, normally `20` | |
| `keepRunId` | Keep the source W&B run ID when bootstrapping, instead of clearing it. | `true`, `false` | `false` | |
| `allowSegmentSetupMismatch` | Keep training a segment even when the stage's setup no longer matches the one it was created with, instead of starting a new segment from it. A critic head that only the stage's code turned on stays off; set its override, such as `Training / Goal Critic`, to train it. | `true`, `false` | `false` | |
| `transfer` | Frozen teacher and distillation settings for this stage. | Object | Omitted | [Transfer learning](../Features/TransferLearning.md) |
| `versionIncrement` | How a new segment is numbered. | `none`, `minor`, `major` | `none` | |
| `versionOverride` | Force a specific segment number, for example `{ "major": 2, "minor": 0 }`. It must not collide with an existing segment. | `null` or `{ major, minor }` | `null` | `list segments` |
| `versionNotes` | Notes saved with a new segment. | Text | empty | |
| `staticOpponentsEnabled` | Train against the build's selected static opponents. Left out or `null`, the entry does what its stage's own configuration says, which is off unless the stage turns static opponents on. `false` turns them off even for a stage that enables them. | `true`, `false`, or `null` | the stage's own setting | `list static-opponents` |
| `bootstrap` | How the queue's first stage picks its starting point. Ignored on later stages. | Object; see [`stages[].bootstrap`](#stagesbootstrap) | `new` | |
| `parameterOverrides` | Reward weights or hyperparameters replaced after the stage builds its defaults, such as `Environment / Team Sizes`. The GUI edits them under [**Train On**](../Features/TrainingDashboard.md#train-on). | Array of `{ kind, group, name, value }`; `kind` is `rewardWeight` or `hyperparameter` | none | |
| `createdSegmentId` | The segment this entry created or continues. The runner fills it in; edit it only to point the entry at another segment. | Segment ID, or empty | empty | `list segments` |
| `requestedSetup` | Runner bookkeeping: the entry's `targetTotalTimesteps`, `branchName`, `versionIncrement`, `versionOverride`, and `bootstrap` as you set them, saved before a run rewrites them to record its progress. Resetting the progress, or finishing the queue, puts them back and removes it. | Object | none | |
| `startsNewChain` | Starts a separate chain inside the queue: this entry bootstraps on its own (see `bootstrap`) instead of continuing the entry before it. Needs schema 2. The first entry always starts a chain. | `true`, `false` | `false` | |

### `stages[].bootstrap`

| Field | Meaning | Allowed values | Default | Values from |
|---|---|---|---|---|
| `mode` | Starting point of the first stage. `new` trains a fresh segment, `continueLatest` continues the build's active segment, `continueExisting` continues `selectedExistingVersionId`, and `loadFromOtherStage` starts a new segment from `sourceStage` and `sourceVersionId`. | `new`, `continueLatest`, `continueExisting`, `loadFromOtherStage` | `new` | |
| `branchMode` | Whether the first stage stays on its branch or starts another. | `continueExisting`, `continueSelected`, `createNew` | `continueExisting` | |
| `selectedExistingVersionId` | Segment to continue; required by `continueExisting`. | Segment ID or `null` | `null` | `list segments` |
| `sourceStage` | Stage of the source segment; required by `loadFromOtherStage`. | A registered stage or `null` | `null` | `list stages` |
| `sourceVersionId` | Source segment ID; required by `loadFromOtherStage`. | Segment ID or `null` | `null` | `list segments` |

`continueExisting` and `loadFromOtherStage` check that their IDs are present before anything runs.
A `branchMode` of `continueSelected` or `createNew` needs a non-empty `branchName`.
On an entry with `startsNewChain`, `bootstrap` is honored exactly as on the first entry.

### `paramTest`

A param test trains one stage chain once per arm, and the arms differ only by their overrides;
[Param testing](../Features/ParamTesting.md) explains the terms and the workflow.
The runner turns it into an ordinary queue (each arm's chain in turn, starting with arm 1's) and runs that,
so each arm trains on its own branch and starts its own chain.

```json
{
  "schemaVersion": 2,
  "agentName": "example-agent",
  "buildName": "OptimizerTest",
  "paramTest": {
    "start": { "mode": "new" },
    "chain": [
      { "stageName": "example-basic-score", "targetTotalTimesteps": 300000000 }
    ],
    "arms": [
      { "name": "baseline" },
      {
        "name": "muon",
        "parameterOverrides": [
          { "kind": "hyperparameter", "group": "Training", "name": "Optimizer Type", "value": "MUON" }
        ]
      }
    ]
  }
}
```

| Field | Meaning | Allowed values | Default | Values from |
|---|---|---|---|---|
| `start.mode` | How every arm begins. `new` trains each arm from a fresh model; `segment` branches each arm off one saved segment. | `new`, `segment` | `new` | |
| `start.sourceStage` | Stage of the start segment; required by `segment`. | A registered stage | empty | `list stages` |
| `start.sourceSegmentId` | The start segment; required by `segment`. It must exist, have a checkpoint, and have been trained as `sourceStage`. | Segment ID | empty | `list segments` |
| `chain[]` | The stages every arm trains, in order. At least one. | Chain stage objects | none (required) | |
| `arms[]` | The arms. At least one. | Arm objects; see the arm fields table | none (required) | |

A chain stage takes `stageName`, `targetTotalTimesteps`, `warmStartPolicy`, `warmStartIterations`, `staticOpponentsEnabled`, `notes`, and `parameterOverrides`,
with the meanings and defaults of the same fields under [`stages[]`](#stages), except that a chain stage's `staticOpponentsEnabled` is `true` or `false` and defaults to `false`.
Its targets must increase down the chain, and with `start.mode` `segment` the first target must exceed the start segment's timesteps.
The keys the expansion sets itself (`branchName`, `bootstrap`, `versionIncrement`, `versionOverride`, `createdSegmentId`, `startsNewChain`) are errors in a chain stage.

| Arm field | Meaning | Allowed values | Default |
|---|---|---|---|
| `name` | The arm's label, its branch name (sanitized like a build folder), and its label in the benchmark. Must be unique and, with a start segment, not `start`. | Non-empty text | none (required) |
| `notes` | Saved into the notes of each segment the arm creates. | Text | empty |
| `parameterOverrides` | Overrides for this arm. | Array of `{ kind, group, name, value }` | none |
| `segmentIds` | Runner bookkeeping: the segment each chain stage created, one slot per chain stage. | Segment IDs, empty for a stage that hasn't run | none |
| `skipped` | Runner bookkeeping: set when you abandon the arm with `S`; a skipped arm is left out of the run. | `true`, `false` | `false` |

Layering and versions:

- **Overrides layer in this order:** the stage's own defaults, then the chain stage's `parameterOverrides`, then the arm's.
  An arm override replaces a chain override that targets the same `kind`, `group`, and `name`.
- **Branches:** every arm trains on the branch named after it, so its checkpoints never mix with another arm's.
- **Versions:** with `start.mode` `new`, each arm's first segment starts a new major (`v1.00`, `v2.00`, ...)
  and the arm's later chain stages take the next minor numbers (`v1.01`, ...).
  With `start.mode` `segment`, each arm branches off the start segment inside its major and takes the next minor numbers.
- **Resuming:** the runner writes `segmentIds` as stages are created, so running again continues the unfinished arms.
  `reset-progress [--arm <name>]` clears the slots, and `train` refuses a file whose recorded segments no longer exist in the build.
- **Notes:** each segment's notes carry the chain stage's notes, the arm name and notes, the start, and the arm's effective overrides.

## `forge_debug_settings.json`

The GUI Debug tab's selection and options, one file per agent.
`debug` starts from this file and applies its flags on top for that run, so the file is the default `debug` renders when you pass nothing.
Without the file, `debug` renders the build's active segment on its trained stage.
The console never writes the file.

A minimal file that renders a trained segment, then one that renders an imported model:

```json
{
  "schemaVersion": 1,
  "buildName": "PreReleaseTesting",
  "segmentId": "v1.07",
  "renderStageName": "example-basic-score",
  "debug": {
    "gameSpeed": 2.0,
    "forceSingleStateSetter": true,
    "forceStateSetterIndex": 1,
    "teamSizeOverrideIndex": 0
  }
}
```

```json
{
  "schemaVersion": 1,
  "buildName": "",
  "segmentId": "Nexto",
  "renderStageName": "example-basic-score"
}
```

An **imported model** is saved as an empty `buildName` plus the imported folder's name in `segmentId`.
`debug --imported <folder>` writes nothing, but produces the same selection for that run,
and `--segment` or `--build` switch back to a trained segment.

### Selection

| Field | Meaning | Allowed values | Default | Values from |
|---|---|---|---|---|
| `schemaVersion` | File format version. | `1` | `1` | |
| `buildName` | Build to render. Empty means an imported model. | Build name, or empty | empty | `list builds` |
| `segmentId` | Segment to render, or, with an empty `buildName`, the imported folder name. Empty means the build's active segment. | Segment ID or folder name | empty | `list segments`, `list imported-models` |
| `renderStageName` | Stage to render on. Empty uses the segment's trained stage. An imported model has none, so it needs one. | A registered stage, or empty | empty | `list stages` |
| `showRewards` | GUI reward visualization. The console ignores it and never shows rewards. | `true`, `false` | `false` | |

### Debug options

These live under `debug` (and under `globals.debug` in `forge_settings.json`).

| Field | Meaning | Allowed values | Default | Values from |
|---|---|---|---|---|
| `playerIndex` | Player the camera starts on. | Integer, 0 or more | `0` | |
| `gameSpeed` | Game speed, for example `2` for double speed. | Number above 0 | `1.0` | |
| `teamSizeOverrideIndex` | Force one team size. It is a position in the stage's weighted team-size list, not a size. `-1` means the stage's own mix. | `-1` or a listed index | `-1` | `list stage-options` |
| `forceSingleStateSetter` | Render with one state setter instead of the stage's mix. | `true`, `false` | `false` | |
| `forceStateSetterIndex` | The state setter to force. It counts the active (non-zero-weight) setters from 0. | Listed index | `0` | `list stage-options` |
| `maxEpisodeTimeEnabled` | End each episode after `maxEpisodeTime`. | `true`, `false` | `false` | |
| `maxEpisodeTime` | Episode length in game seconds. | Number above 0 | `30.0` | |
| `includeStaticOpponent` | Play against the build's static opponents. `debug --opponent none` turns it off, any other value turns it on. | `true`, `false` | `false` | |
| `staticOpponentSelectionKey` | Pin one static opponent. Empty picks one at random each episode. | A key, or empty | empty | `list static-opponents` |
| `normMode`, `displayMode`, `forceDebugAll`, `debugEnabledRewards`, `hasRewardSelection`, `showCriticHeads`, `debugEnabledCriticHeads`, `hasCriticHeadSelection` | Reward and critic visualization. GUI only; the console accepts them and does nothing with them. | As saved by the GUI | GUI defaults | |

## `forge_model_benchmark_settings.json`

The Model Benchmark tab's setup: which models play, how many games, and when to stop.
`model-benchmark` reads it, or the file named by `--settings <path>`, and writes the same workbook the GUI exports.
The GUI rewrites this file whenever you change the Model Benchmark tab, so keep a hand-written roster in a separate file and pass `--settings`.

A minimal file, with two models picked from the saved segments:

```json
{
  "run1v1": true,
  "run2v2": false,
  "run3v3": false,
  "numArenas": 64,
  "maxGamesPerMode": 200,
  "selectedModels": [
    { "agentName": "example-agent", "buildName": "PreReleaseTesting", "versionId": "v1.05" },
    { "agentName": "example-agent", "buildName": "PreReleaseTesting", "versionId": "v1.07" }
  ]
}
```

### Run options

| Field | Meaning | Allowed values | Default | Console flag |
|---|---|---|---|---|
| `gameMode` | Game mode to play. Every model must be trained for it. An unknown mode stops the command. | `Soccar`, `Hoops`, `Dropshot`, `Snowday`, `Heatseeker` | `Soccar` | |
| `engineVersion` | Simulator the games run on. | `2`, `3`, or an [added engine's](../Features/CustomSimulators.md) number | `3` | |
| `numArenas` | Games run in parallel. | Integer above 0 | `500` | `--arenas` |
| `maxGamesPerMode` | Games for each pair of models at each team size. | Integer above 0 | `500` | `--max-games-per-mode` |
| `run1v1`, `run2v2`, `run3v3` | Which team sizes to play. | `true`, `false` | `true` | |
| `stochasticKickoff` | Sample legal policy actions until the first ball touch, then use deterministic actions. | `true`, `false` | `false` | |
| `kickoffTemperature` | Sampling temperature before the first touch. Lower favors preferred actions; higher adds variety. | Positive finite number when sampling is enabled; GUI range 0.01 to 10.0 | `0.70` | |
| `seed` | Reproducible seed. `0` picks a new one each run. | Integer | `0` | `--seed` |
| `runUntilMaxGames` | Play the full budget. `false` stops when the stopping rules in this table are met. | `true`, `false` | `true` | `--run-until-max`, `--stop-early` |
| `stopWhenRankingKnown` | A stopping rule used when `runUntilMaxGames` is off: stop when the ranking is known to `betterConfidence`. | `true`, `false` | `false` | |
| `betterConfidence` | Confidence level the ranking rule needs before it calls one model better. | 0 to 1 | `0.95` | |
| `mmrRangeConfidence` | Confidence level of each reported MMR range. | 0 to 1 | `0.95` | |
| `maxMmrUncertaintyRange` | Maximum MMR range width for early stopping. | Number above 0 | `50` | |
| `collectOptionalStats` | Collect gameplay statistics. | `true`, `false` | `true` | `--optional-stats`, `--no-optional-stats` |
| `selectedModels` | The roster. | Array of entries; see [`selectedModels[]`](#selectedmodels) | none | |

Older presets with a model's `skillRating` are converted to MMR units on load.
An older preset's `maxEloUncertaintyRange` and `eloRangeConfidence` are read as `maxMmrUncertaintyRange` and `mmrRangeConfidence` unchanged,
because the benchmark's old Elo and its MMR have the same slope at an even matchup.
An older preset's `includeOtherSimulatorResults` set to true is read as `reuseSelectedEngine` false with `reuseEngineVersions` 2 and 3.
The console flags change one run and are never saved.

**Library-only options are ignored.**
`fillMissingGames`, `libraryPath` (when it differs from the GUI's default),
`reuseSelectedEngine`, `reuseEngineVersions`, and `reuseEnvironmentKeys` belong to the GUI's results library, which the console doesn't use.
When one is set to a non-default value, the command prints a warning and carries on.
`presetName`, `stageFilter`, `hideImportedModels`, and `otherGameModes` belong to the GUI,
and are ignored without a warning.
`otherGameModes` holds the setups of the game modes that aren't selected.

### `selectedModels[]`

An entry needs only `agentName`, `buildName`, and `versionId`.
The command fills in the rest from storage: the segment's newest checkpoint and its `training_setup.json`.

| Field | Meaning | Allowed values | Default | Values from |
|---|---|---|---|---|
| `agentName` | Agent the model belongs to. | A registered agent | none (required) | `list agents` |
| `buildName` | Build the segment is in. An empty or missing value means the default build, `V1`. | Build name | `V1` | `list builds` |
| `versionId` | Segment ID, or the folder name for an imported model. | Segment ID or folder name | none (required) | `list segments`, `list imported-models` |
| `sourceLabel` | Set to `Imported Model` to mark an imported model. | Text | empty | |
| `included` | Set `false` to leave the entry out of this run. | `true`, `false` | `true` | |
| `resultsOnly` | A saved result with no model to run, from the GUI library. The console skips it. | `true`, `false` | `false` | |
| `primary` | Primary models play every selected model, and non-primary models play only primary ones. `--all-primary` overrides it. | `true`, `false` | `true` | |
| `checkpointPath` | Checkpoint folder to use instead of the segment's newest. | Path | empty | `list checkpoints` |
| `trainingSetupPath` | Explicit `training_setup.json` or `agent_setup.json`. Otherwise the benchmark checks the weights folder and its owning segment. | Path | empty | |
| `agentSetupSource` | `savedSegment` uses the saved setup, and `currentAgent` uses the agent's code as it is now. | `savedSegment`, `currentAgent` | `savedSegment` | |
| `stageName`, `notes`, `lastTrainedAt`, `latestTimesteps`, `colorIndex`, `fingerprint`, `libraryModelId`, `agentSetupJson`, `skillMmr`, `hasSkillRating` | Descriptive fields the GUI fills in. The console doesn't need them. | As saved | empty | |

Roster rules:

- **Imported models** are marked by `"sourceLabel": "Imported Model"` or by `"buildName": "Imported Model"`,
  with the imported folder's name as `versionId`.
  This differs from `forge_debug_settings.json`, which marks an imported model with an empty `buildName`.
  Here an empty `buildName` means the default build.
- **Names must be unique.**
  Each model is named `agent / build / versionId`, so one model can be selected once; a duplicate is an error (exit code 2).
- **A model with no saved setup** runs on the agent's current code, the way the GUI does.
- **A missing or unreadable settings file**, an unknown agent or segment, and a roster with fewer than two included models are errors (exit code 2).
- **Exports** land in `<repo>/Model Benchmarks/model-benchmark-<yyyyMMdd-HHmmss>.xml`, or at `--out`.
  Benchmarking on a rented pod isn't supported.

## `forge_machine_settings.json`

This machine's [execution settings](../Concepts/ModelVersioning.md#execution-settings): values that fit training to its speed and memory, such as the microbatch size.
They apply to every stage of every agent trained on this machine, over the stage's own value and its queue entry's overrides
(`Games` is the exception, described later in this section),
and they never change which segment a run continues.
The GUI writes the file from **Machine Settings**, and [`tune-machine`](ConsoleTrainer.md#tune-machine) writes the values it measures fastest.
Both leave the file's other entries as they are, and `tune-machine` never changes a setting the file already has unless `--retune` names it.
`tune-machine` keeps the previous file as `forge_machine_settings.json.bak`.
The GUI and `train` read it each time a run starts, and `train --exec` layers over it for one run.

```json
{
  "executionOverrides": [
    { "kind": "hyperparameter", "group": "Training", "name": "Micro Batch Size", "value": "50000" },
    { "kind": "hyperparameter", "group": "Training", "name": "Training CUDA Graphs", "value": "false" }
  ]
}
```

Each item has the same form as a queue entry's `parameterOverrides` item, and only these settings are accepted:
`Games`, `Performance Cores Only`, `Collection Threads`, and `Idle Spin Microseconds` in group `Environment`,
and `Micro Batch Size`, `Fit Micro Batch To Memory`, `Training CUDA Graphs`, and `Fisher Rows Per Chunk` in group `Training`.
A `Games` value below the stage's `Training/Entropy Arena Groups` fails the stage's validation.

One `Games` value can't suit every stage, because more games leave each player fewer steps per iteration.
A stage that would get too few to learn from trains fewer games instead, and the log says so.
It never goes below the stage's own number this way, and a queue entry that sets `Games` trains exactly that many.
`train --exec` uses its `Games` value as given.

`Performance Cores Only` is for Windows hybrid CPUs: `true` runs training on the performance cores only, with power throttling off.
`Collection Threads` (0 to 1024) is how many threads step the games; `0`, the default, sizes the pool from the CPU limits.
`Idle Spin Microseconds` (0 or more) is how long an idle collection thread polls for work before it sleeps; `0`, the default, is off.
Polling saves waking the thread, which costs more on virtual machines, but it takes CPU time from other threads.
These three apply to the whole process, so a queue entry can't override them.
The GUI applies them when it starts, so changing one there takes effect after an app restart.
A `performanceCoresOnly` value in an older settings file's `globals` is ignored; set it here instead.

Any other setting, or a value its setting can't take, stops `train` with exit code 2 and names the item;
the GUI refuses to start and names the file.
A setting a stage doesn't use, such as `Fisher Rows Per Chunk` on a stage with the Fisher penalty off, is skipped for that stage with a log line.

The file belongs to one machine, so `.gitignore` and `.dockerignore` both leave it out, with its `.bak` copy.
A container gets its values from `train --exec` instead.

## Snapshot evaluation settings

What `evaluate-snapshots` plays: the anchors, the snapshots to score, and where games start.
The file has no fixed name or place, and nothing writes it.
Relative paths in it resolve against the folder the command runs in, so the following example runs from the repository root.

A file that scores every checkpoint of one segment after 500M steps:

```json
{
  "startLibrary": "Model Benchmarks/starts-1v1.json",
  "anchors": [
    { "agentName": "example-agent", "buildName": "V1", "versionId": "v1.03" },
    { "agentName": "example-agent", "buildName": "V1", "versionId": "v1.04" }
  ],
  "snapshotFolders": [
    {
      "agentName": "example-agent",
      "buildName": "V1",
      "folder": "Bots/ExampleBot/ExampleAgent/Models/V1/segments/v1.06_example-basic-score/checkpoints",
      "trainingSetupPath": "Bots/ExampleBot/ExampleAgent/Models/V1/segments/v1.06_example-basic-score/training_setup.json",
      "minTimesteps": 500000000
    }
  ]
}
```

| Field | Meaning | Allowed values | Default |
|---|---|---|---|
| `starts` | Where games start: `library` from the start library's mid-game states, `kickoffs` from fuzzed kickoffs. | `library`, `kickoffs` | `library` |
| `startLibrary` | Library file written by `start-library`. With library starts, every game pair starts from it; with kickoff starts, it only calibrates `matchedEntropy`. Its team size sets the mode. | Path | none; required for library starts and for `matchedEntropy` |
| `teamSize` | Cars per team. With a library, it must match the library's. | `1`, `2`, `3` | the library's, or `1` without one |
| `sampleActions` | Sample every action from the policy. `false` plays each policy's most likely action. | `true`, `false` | `true` |
| `matchedEntropy` | Entropy share every model plays at. Each model samples at its own temperature, found before the games from the library's states, so a policy trained to a higher entropy isn't penalized for sampling more off moves. `0` samples every model at temperature 1. It needs `sampleActions` and a `startLibrary`. | `0`, or above 0 and below 1 | `0` |
| `gamesPerPair` | Games each subject plays against each anchor. An odd count rounds up, because each start is played twice. | 1 to 2147483646 | `1000` |
| `numArenas` | Games run in parallel. | Integer above 0 | `500` |
| `seed` | Seed for the start order and the action sampling. `0` picks a random one. | Integer | `1` |
| `engineVersion` | Simulator the games run on. It must match the library's engine. | `2`, `3`, or an added engine's number | the library's, or `3` without one |
| `anchors` | The models every subject plays. They don't play each other. | Array of `selectedModels[]` entries | none (required) |
| `subjects` | Models to score, given one at a time. | Array of `selectedModels[]` entries | empty |
| `snapshotFolders` | Folders whose snapshots are all scored. See `snapshotFolders[]` after this table. | Array | empty |

Anchors and subjects use the [`selectedModels[]`](#selectedmodels) format,
and their `primary`, `included`, and `resultsOnly` fields are ignored: every anchor and subject plays.
A value out of range, a missing `startLibrary` that the settings need, or an `engineVersion` or `teamSize` that differs from the library's,
stops the command with exit code 2.

**`snapshotFolders[]`** names a folder whose subfolders each hold a `POLICY.lt`,
such as a segment's `checkpoints` folder or a build's `skill_benchmarks` folder.

| Field | Meaning | Default |
|---|---|---|
| `agentName`, `buildName` | Agent and build the snapshots belong to. | none (required), `V1` |
| `folder` | The folder of snapshots. | none (required) |
| `trainingSetupPath` | `training_setup.json` every snapshot in the folder was trained with. | empty |
| `minTimesteps`, `maxTimesteps` | Only snapshots saved inside this range are scored. | all |

A snapshot's timesteps come from its `STATS.json`, then its `RUNNING_STATS.json`, then the last number in its folder name.
A snapshot with none of them is scored only when neither `minTimesteps` nor `maxTimesteps` is set.
Each snapshot is named after its folder, prefixed with the segment's name for a `checkpoints` folder.

## `static_opponents.json`

The build's static opponents: other models the trained agent plays against during training and in `debug`.
One file per build, at `Bots/<bot>/<Agent>/Models/<BuildFolder>/static_opponents.json`.
The GUI's static opponent dialog writes it; you can also write entries by hand.

A segment opponent and an imported opponent, with only the `source_*` fields:

```json
{
  "static_opponents": [
    {
      "source_agent": "example-agent",
      "source_build": "PreReleaseTesting",
      "source_version_id": "v1.05"
    },
    {
      "source_agent": "example-agent",
      "source_build": "",
      "source_version_id": "Nexto"
    }
  ]
}
```

The `"source_build": ""` on the second entry is what marks it as an imported model.
Leaving the key out doesn't: a missing `source_build` defaults to `V1`, and the entry is read as a segment of the build named `V1`.

### Fields

| Field | Meaning | Allowed values | Default | Values from |
|---|---|---|---|---|
| `schema_version` | File format version. The runner writes it. | `2` | `2` | |
| `target_agent`, `target_build` | The agent and build the file belongs to. Written by the GUI; optional. | Names | empty | |
| `static_opponents` | The opponents. | Array of entries | none | |
| `source_agent` | Agent that owns the opponent's model. | A registered agent | none (required) | `list agents` |
| `source_build` | Build the opponent segment is in. Empty (`""`) marks an imported model. | Build name or `""` | `V1` when the key is missing | `list builds` |
| `source_version_id` | Segment ID, or the folder name for an imported model. | Segment ID or folder name | none (required) | `list segments`, `list imported-models` |
| `source_stage` | Stage the segment trained on. Filled in from the segment. For an imported model it is `__imported_models__`. | A registered stage | filled in | `list stages` |
| `display_name` | Name shown in lists. | Text | filled in | |
| `checkpoint_path` | Checkpoint the opponent plays with. | Path | newest checkpoint of the segment | |
| `agent_setup` | The opponent's network and observation setup. | Object | read from the segment's `training_setup.json` | |

Missing `source_stage`, `display_name`, `checkpoint_path`, and `agent_setup` are filled in when the file is loaded.
The file on disk isn't changed by loading.
`list static-opponents` shows the resolved entries and the `key` that `debug --opponent <key>` takes.

When a stage that trains against static opponents starts, the trainer rewrites the file with the filled-in entries,
each pointing at its source's newest checkpoint.

An entry that can't be resolved is skipped with a warning, so training still starts without it:

```text
[StaticOpponents] Skipping entry <agent> / <build> / <id>: <reason>.
See `ForgeConsoleTrainer list segments --agent A --build B` (or `list imported-models --agent A`) for what exists.
```

An entry also needs `source_agent` and `source_version_id`, and the source agent must be registered in the build.
A skipped entry stays in the file exactly as you wrote it, after the filled-in ones, so it's used after its source is on the machine.
Training fails when no entry can be resolved.
`sync-manifest` lists a skipped entry's source folder too, so a remote run downloads it before it resolves the file.

## Where these files meet the CLI

- `train` reads the resolved preset's settings file (`forge_settings.json` for `main`), `forge_machine_settings.json`, and, for static opponents, `static_opponents.json`.
- Every command that resolves a default agent or preset reads `forge_app_state.json`; none writes it.
- `debug` reads `forge_debug_settings.json`, and `static_opponents.json` for `--opponent`.
- `model-benchmark` reads `forge_model_benchmark_settings.json`, and `start-library` reads its roster.
- `evaluate-snapshots` reads the snapshot evaluation settings named by `--settings`.
- `build-info`, `sync-manifest`, and `merge-segment-ids` read the preset's settings file for the build and its queue or param test.
  `models-path` takes no `--preset` and reads no settings file, and `settings-path` only prints the preset's settings file path.
  `merge-segment-ids --from <path>` copies the `createdSegmentId` and `finishedRunSegmentIds` values (a param test's `segmentIds` and `skipped` flags by arm name)
  of a remote run's copy of the file into the local file and leaves your other edits alone.
  It keeps that copy as `.<file name>.synced` beside the local file, to compare against at the next sync.
- `param-test benchmark-setup`, and `train` when a param test completes, write `forge_model_benchmark_settings.json`.
- `tune-machine` reads the resolved preset's settings file for the stage and its overrides, and reads and writes `forge_machine_settings.json`.
- The model and build folders themselves are described in [Model versioning](../Concepts/ModelVersioning.md).
