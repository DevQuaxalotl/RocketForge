# Model versioning

RocketForge keeps a record of how each trained model was made: which training it continued from, which stage trained it, and with which settings.
You use that record whenever you continue training, compare two versions of a bot, or choose a model to play.

This page explains how the record is organized, what happens when you change a stage's setup,
and what to expect when you go back to an older checkpoint.
The end of the page is a reference for the files on disk.

## Builds, segments, and checkpoints

Training is organized in three levels:

- A *build* is the whole training history of one version of your bot.
  It usually starts at 0 timesteps and grows until you consider that version complete.
  If you don't name a build, it's called `V1`.
- A *segment* is one continuous stretch of training inside a build.
  It trains one stage with one setup.
  Most builds collect many segments over time.
- A *checkpoint* is the model as it was saved at one moment in a segment.
  It's named by the total timesteps the model had trained for, counting the segments it was built on.

A [stage](../Features/TrainingStages.md) isn't part of the history itself.
It's the code that says what to train: the rewards, starting states, and settings.
A segment records which stage trained it and exactly how that stage was set up at the time.

When a segment starts from another segment's checkpoint, the segment it starts from is its *parent*.
Following the parents from any segment back to the first one shows everything that went into its model.

### Example

This build trains ExampleBot through two stages, and then tries a variation of the second stage:

| Segment | Stage | Parent | Branch | Starts at | Ends at |
|---|---|---|---|---|---|
| `v1.00` | `example-basic-score` | none | `main` | 0 | 1B |
| `v1.01` | `example-weight-tuning` | `v1.00` | `main` | 1B | 3B |
| `v1.02` | `example-weight-tuning` | `v1.00` | `more-boost` | 1B | 2B |

`v1.01` and `v1.02` both start from the 1B checkpoint of `v1.00`, so you can compare them fairly.
The model in `v1.02` has trained for 2B timesteps, and none of the training in `v1.01` is part of it.

The build's total is the training done in all of its segments, including the ones you don't continue: 1B + 2B + 1B = 4B timesteps.

## Segment numbers

A segment's ID is a revision number, such as `v1.00`.
The first segment of a build is `v1.00`, and a new segment normally takes the next free minor number: `v1.01`, `v1.02`, and so on.

To choose the number yourself, set **Revision** or **Override Revision** in the queue row's settings:

| Choice | Number of the new segment | In a settings file |
|---|---|---|
| **Next Minor** | The next free minor number, such as `v1.03`. | `"versionIncrement": "minor"` |
| **Next Major** | The next major number, such as `v2.00`. | `"versionIncrement": "major"` |
| **Override Revision** | The number you enter. | `"versionOverride": { "major": 2, "minor": 0 }` |

A run refuses an override that names an existing segment, or one that another queue row will create.
Taking that number would resume the other segment's checkpoints and overwrite its history.

When you train an earlier queue row further, the rows after it train again in new segments, with the branch and numbering you asked for.
A row with an override then takes the next free minor number instead, because its earlier segment keeps the number you entered.

## Branches

A *branch* is a label that groups related segments, so that you can tell an experiment from the main line of training.
Every segment has one, and it's `main` unless you choose another.

To try a different setup on a model you've already trained, start a new segment from its segment and give it a new branch name.
In the GUI, both choices are in the queue row's settings:
**Load From Existing Segment** picks the segment to start from, using its newest save, and **Create new branch** names the branch.

The label doesn't affect training.
The parent and the checkpoint that a segment started from define where its model came from.

## When a stage's setup changes

Each segment keeps a record of the setup it trained with.
When a queue row continues a segment, RocketForge compares that record with the stage's current setup.

If they match, training goes on in the same segment.
If they differ, for example because you changed a reward's weight, RocketForge by default leaves the old segment as it is
and trains on from its latest checkpoint in a new child segment.
That way, each segment's record stays true for all of its training.

What you see depends on where you train:

- **ForgeGUI** asks first.
  **Start New Segment** creates the child segment.
  **Overwrite** keeps training the same segment and replaces its saved setup.
- **The console trainer** creates the child segment, unless the queue entry sets
  [`allowSegmentSetupMismatch`](../CLI/SettingsFiles.md#stages).
- **A param test** stops with an error.
  Reset the arm, or change its setup back.

Some settings can change without a new segment.
They're in two groups: execution settings, and settings that only affect saving, measuring, and warming up.

### Execution settings

Execution settings change how fast training runs or how much memory it uses, but not which segment it trains.
You can therefore continue a segment on another machine with different values, and it keeps its segment ID.

| Setting | Notes |
|---|---|
| `Environment / Games` | The number of arenas that collect experience at once. |
| `Environment / Performance Cores Only` | Belongs to the process, not to a stage. |
| `Environment / Collection Threads` | Belongs to the process, not to a stage. |
| `Environment / Idle Spin Microseconds` | Belongs to the process, not to a stage. |
| `Training / Micro Batch Size` | The number of rows the GPU trains on at once. |
| `Training / Fit Micro Batch To Memory` | |
| `Training / Training CUDA Graphs` | |
| `Training / Fisher Rows Per Chunk` | |
| `microBatchSize` of a [transfer](../Features/TransferLearning.md#training) | |

The segment's record still includes the values that its stage used.

Two of these settings can have a small effect on training:

- **`Games`** changes the mix of games in each batch.
  With few games, a stage can't split its focus scenarios and team sizes as finely, and the log warns about it.
- **`Micro Batch Size`** also sets how many optimizer steps the return predictor of
  [self-imitation](../Features/PolicyUpdateSettings.md#ppo-self-imitation) takes, but only when you set it in a stage or a queue entry.
  A value set for the machine or for one launch changes only the rows per pass, so it never changes those steps.

### Settings that don't change the setup

RocketForge also ignores settings that only decide what a run saves and measures, or how it warms up:

- `Saving / Timesteps / Save` and `Saving / Checkpoints To Keep`
- `Saving / Warm Start Policy`, `Saving / Warm Start Iterations`, and `Saving / Warm Start Policy LR Multiplier`
- `Metrics / Skill Tracker Enabled` and `Training / Reach Diagnostic Interval`
- the build's list of static opponents, for a stage that doesn't train against them

There's one exception.
A finished queue row or param-test arm still reports a changed warm start, because its model was trained with the old one.

## Return to an older checkpoint

You can start training again from a checkpoint that later training already went past,
for example by starting a new segment from `v1.00` when `v1.01` already continues it.
The later segments and their checkpoints stay in the build.
If you don't need them, delete them in **File Management**.

The later training also left saved opponents and skill benchmarks, which all of the build's segments store in shared folders.
Each run uses only the files from its own lineage, up to the timestep it loads, so your new training has no use for the later ones.
RocketForge handles them as follows:

- **ForgeGUI** says how many there are and how large they are, and asks whether to delete or keep them.
  It deletes them only after the checkpoint has loaded, and it doesn't ask again after the new training has saved.
- **The console trainer** keeps them and logs that it did, unless you pass `--delete-newer`.

If you keep the files, the new training never uses them, but the segments they come from still can.

The question also covers saved opponents that no longer fit because the tick skip, action delay, game mode, or action parser changed.

RocketForge never offers to delete these files:

- Files that another row of the queue, or another of the agent's presets, still uses.
- Any file at all while one of the agent's presets can't be read, because that preset might use it.

Other than that, a run deletes only the oldest saved opponents of its own lineage, beyond the number it keeps.

Deleting a segment in **File Management** also deletes its saved opponents and skill benchmarks,
unless a segment that was trained from it remains.

## Rename, copy, and hide

**Rename a build.**
**Rename Build** in the GUI renames the build and updates everything that refers to it by name, so your queues keep their progress.
That includes presets, debug settings, multi-mode exports, the Model Benchmarking setup and the open benchmark library's presets,
static opponents, and skill references.
It refuses while a trainer is using the build,
and it lists any file that it couldn't update, such as a preset that another run holds.

**Copy a build.**
If you copy a build folder, the copy takes its folder's name as its build name, so you can train both.

**Hide a segment.**
To keep a segment on disk but leave it out of the normal model lists, select it in **File Management** and click **Deactivate Segment**.
This changes the segment's `status` from `active` to `inactive`, and doesn't change its place in the history.

## Storage layout

The rest of this page describes the files that hold the record.
You need it only if you work with the files directly.

Each agent has a `Models` folder, which holds its builds:

```text
Models/
  save_format.json
  builds.json
  Imported Models/
    <ImportedModelFolder>/
      imported_model.json
  <BuildFolder>/
    build.json
    static_opponents.json
    skill_references.json
    rlbot_exports.json
    recent_policy_versions/
      recent_policy_versions.json
    skill_benchmarks/
      benchmarks.json
    segments/
      <SegmentId>_<StageName>/
        segment.json
        training_setup.json
        checkpoints/
          <TotalTimesteps>/
        temp_checkpoints/
          <TotalTimesteps>/
        rlbot/
```

The `Models` folder is in the agent's own folder, next to its `forge_settings.json`.
It stays there even when the program runs from the generated build output.
In folder names, characters that aren't safe in a file name are replaced.

Files for the whole agent:

| File or folder | What it holds |
|---|---|
| `save_format.json` | The save format of everything under `Models/`. |
| `builds.json` | The agent's builds, and which one is active in the GUI. |
| `Imported Models/` | [Imported models](../Features/ImportingModels.md), which belong to no build. |

Files for each build:

| File or folder | What it holds |
|---|---|
| `build.json` | The build's metadata, including its active segment. |
| `segments/` | One folder for each segment. |
| `recent_policy_versions/` | Saved opponents: recent versions of the policy, for self-play and version play. |
| `skill_benchmarks/` | Skill benchmarks. |
| `static_opponents.json` | The static opponents you selected. |
| `skill_references.json` | The skill references that this build's skill tests compare it with. |
| `rlbot_exports.json` | The build's RLBot exports. |

Files for each segment:

| File or folder | What it holds |
|---|---|
| `segment.json` | The segment's metadata, including its parent and branch. |
| `training_setup.json` | The setup it trained with. See [Training setup snapshot](#training-setup-snapshot). |
| `checkpoints/` | Permanent checkpoints. |
| `temp_checkpoints/` | Autosaves made between permanent checkpoints. |
| `rlbot/` | The segment's RLBot files, when it has them. |

### Checkpoint folders

A checkpoint's folder name is the total timesteps the model has trained for, counting the segments it was built on,
not only the timesteps of its own segment.
For example, a segment that starts at `6000000000` and ends at `7000000000` trained for `1000000000` timesteps.

When a queue resumes a segment or branches from it, it uses the newest save, whether that's a checkpoint or an autosave.
A run that crashed before its first permanent checkpoint therefore continues from its last autosave instead of starting the segment over.

RocketForge writes a checkpoint in full under `<TotalTimesteps>.saving` and then renames it,
so a crash during a save never leaves a numbered folder behind.
A numbered folder without a model or running stats doesn't count as a checkpoint.

### Save format

A `Models` folder from an older RocketForge has no `save_format.json`.
Training, the model benchmark, and RLBot refuse it until you convert it with ForgeGUI or `ForgeConsoleTrainer upgrade-saves`.
Until then, listing its builds and segments leaves its files unchanged.
For the steps, see [Convert your saves](../UpgradingToTheNewLearner.md#convert-your-saves).

Saves from a RocketForge version between releases also record a `dev_revision`, because their format can still change.
An RLBot export carries its own `save_format.json`, so it still loads after you copy it elsewhere.

### Lineage fields

These fields in `segment.json` record where a segment came from:

| Field | Meaning |
|---|---|
| `parent_segment_id` | The segment that this one started from. |
| `source_checkpoint_path` | The checkpoint that this segment started from. This path, not the timestep count, identifies the source. |
| `branch_name` | The branch label, `main` by default. |
| `row_parent_segment_id` | The segment that the queue row itself builds on. Present only when this segment replaced a partly trained one after the row's setup changed. |

`build.json` stores `active_segment_id`, which the queue updates each time it saves progress.
To list the segments behind the current model, start at `active_segment_id` and follow each `parent_segment_id` back to the first segment.

### Training setup snapshot

Every segment saves its setup in `training_setup.json`, next to `segment.json`.
The file records the following information:

- The agent, stage, segment ID, save time, and run name.
- The reward table: entries, weights, ranges, categories, and effective maximum values.
- The environment, PPO and PPG, saving, metrics, normalization, and static-opponent settings.
- The stage's own setup, in `stage_setup`: each team size's rewards with their settings, the state setters, the end conditions,
  and a few options such as the guiding policy.
- The queue entry's overrides, in `parameter_overrides`, when it had any.

The tick skip and action delay appear twice.
The agent setup holds the agent's own values, and the environment settings hold the values the stage trained at, after its overrides.
Skill references, benchmarks, RLBot, and exports play the model at the trained values.

### How setups are compared

RocketForge condenses the snapshot into a `setup_hash`, a short value that changes when the setup changes.
Equal hashes mean that a segment still matches its stage.
When the hashes differ, RocketForge compares the saved snapshot itself, and the segment still matches if nothing that counts has changed.

Some parts of the snapshot need special treatment:

- **The save time and the run name** aren't in the hash, because they change on every resume.
- **The segment's ID** is in the hash, so two segments with the same setup have different hashes.
- **`stage_setup`** isn't in the hash, because segments from before it was recorded would stop matching.
  RocketForge compares it directly instead, and a difference counts as a changed setup like any other.
  An older segment gets its record the next time it trains, so only later changes to it are noticed.
- **`parameter_overrides`** aren't in the hash, because the other values already include them.
  RocketForge uses them to notice that you edited the overrides of a finished queue entry.
- **`Games`, `Micro Batch Size`, and the [settings that don't change the setup](#settings-that-dont-change-the-setup)**
  are in the hash, so that segments saved while they still counted keep their hashes.
  A segment whose hash differs only in them still matches, because the comparison of the snapshots ignores them.
