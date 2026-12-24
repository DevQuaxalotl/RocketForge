# Model versioning

RocketForge versions trained agents build-first.
A *build* is the named training history of one agent version.
A *training segment* is one continuous stretch of training inside a build,
and most builds contain many segments over their lifespan.
Segments are numbered as revisions, own their checkpoints and setup snapshot,
and can point back to a parent segment when they branch from an existing checkpoint.

The versioning system answers the following questions:

- Which build produced this model?
- Which training segment and stage produced each checkpoint?
- What training setup did that segment use?
- Which segment is the active continuation?
- Which models are eligible for benchmarking, for use as static opponents, or for RLBot export?

## Agent models folder

Each agent has a stable `Models` folder, which holds the build storage:

```text
<agent>/
  forge_settings.json
  forge_settings.example.json
  Models/
    builds.json
    V1/
      build.json
      segments/
```

`ResolveAgentModelsFolder()` resolves this root from either the agent name or the agent's runtime model path.
That way, training metadata stays stable even when runtime paths point at generated build output.

## Build

A build is the top-level training history for an agent version.
A build typically starts at 0 timesteps and continues until you consider that bot version complete.
It can be mostly linear,
or it can branch when you want to test different training setups from the same checkpoint.

When `buildName` isn't set, the build is named `V1`.

A build stores the following items:

- `build.json`: persistent build metadata.
- `segments/`: one folder for each training segment.
- `recent_policy_versions/`: the registry and files of recent policy versions, for self-play and version play.
- `skill_benchmarks/`: benchmark artifacts.
- `static_opponents.json`: the registry of selected static opponents.
- `skill_references.json`: the skill references that rate this build's training.
- `rlbot_exports.json`: the RLBot export registry.

`Models/builds.json` is the agent-level build registry.
It lists an agent's known builds and marks one as active for GUI selection.

A build's name always leads to its own folder.
If you copy a build folder, the copy takes its folder's name as its build name, so both can be trained.

**Rename Build** in the GUI also updates the presets, debug settings, multi-mode exports, Model Benchmark setup,
the open benchmark library's presets, static opponents and skill references that name the build, so queues keep their progress.
It refuses while a trainer is using the build,
and lists any file it couldn't update, such as a preset that another run holds.

## Training segment

A training segment is one continuous training span in a build.
It has one segment revision ID, one stage name, one setup hash, one checkpoint folder,
one optional parent segment, and one metadata file.

Segments are stored as follows:

```text
Models/
  V1/
    segments/
      v1.00_example-basic-score/
        segment.json
        training_setup.json
        checkpoints/
          1000000000/
        temp_checkpoints/
```

The segment folder name is `<segment_id>_<stage_name>`, with unsafe folder characters sanitized.

### Segment revision

Segment IDs are revisions:

```text
v1.00
v1.01
v1.02
v2.00
```

When RocketForge creates a segment, it normally allocates the next minor revision.
A stage queue entry can request a major increment instead,
or provide an explicit `versionOverride` with `{ major, minor }`.
A run refuses an override that names an existing segment, or one another queue row will create,
since taking it would resume that segment's checkpoints and overwrite its history.
When an earlier queue row trains further, the rows after it train again in new segments, with the branch and numbering they asked for.
A row with a `versionOverride` then takes the next free minor revision, because its earlier segment keeps the requested one.

### Training stage

A training stage is the curriculum implementation that a segment trains with,
such as ExampleBot's `example-basic-score`.
The segment's `training_setup.json` file and `setup_hash` capture the stage's exact setup.
For more information, see [Training stages](../Features/TrainingStages.md).

### Training setup snapshot

Every segment saves a `training_setup.json` file next to its `segment.json` file.
The snapshot records the following information:

- The agent, stage, segment revision, save time, and run name.
- The reward table entries, weights, ranges, categories, and effective maximum values.
- The environment, PPO and PPG, saving, metrics, normalization, and static-opponent settings.
- The stage's own setup, in `stage_setup`: each team size's rewards with their settings, the state setters, the end conditions,
  and a few options such as the guiding policy.
- The queue entry's overrides, in `parameter_overrides`, when it had any.
  The other values already include them, so they aren't part of the `setup_hash`;
  RocketForge uses them to notice that a finished entry's overrides were edited.

The agent setup holds the agent's own tick skip and action delay,
and the environment settings hold the ones the stage trained at, after its overrides.
Skill references, benchmarks, RLBot and exports play the model at the trained values.

RocketForge computes the `setup_hash` from the setup snapshot.
Fields that change on every resume, such as the save time and the run name, are excluded from the hash.
The segment's own ID is part of it, so two segments with the same setup still have different hashes.
`stage_setup` is excluded too, because segments from before it was recorded would stop matching.
RocketForge compares it directly instead, and a difference counts as a changed setup like any other.
An older segment gets its record the next time it trains, so only later changes to it are noticed.

### Execution settings

Execution settings change how fast training runs or how much memory it uses, but not which segment it trains:

- `Environment / Games`
- `Environment / Performance Cores Only`, `Environment / Collection Threads` and `Environment / Idle Spin Microseconds`,
  which belong to the process rather than a stage
- `Training / Micro Batch Size`
- `Training / Fit Micro Batch To Memory`
- `Training / Training CUDA Graphs`
- `Training / Fisher Rows Per Chunk`
- the `microBatchSize` of a [transfer](../Features/TransferLearning.md#training)

When RocketForge compares a stage's setup with a segment's saved setup, it ignores them,
so a segment continues on another machine with different values and keeps its segment ID.
The snapshot still records the values its stage used.
`Games`, the number of arenas, sets how many games collect experience at once.
It changes the mix of games in each batch, and with few games a stage can't split its focus scenarios and team sizes as finely,
which the log warns about.
In a stage or a queue entry, `Micro Batch Size` also sets how many optimizer steps [self-imitation](../Features/PolicyUpdateSettings.md#ppo-self-imitation)'s return predictor takes.
A machine's or launch's value changes only the rows per pass, so it never changes those steps.

### Settings that don't change the setup

RocketForge also ignores settings that only decide what a run saves and measures, or how it warms up:

- `Saving / Timesteps / Save` and `Saving / Checkpoints To Keep`
- `Saving / Warm Start Policy`, `Saving / Warm Start Iterations` and `Saving / Warm Start Policy LR Multiplier`
- `Metrics / Skill Tracker Enabled` and `Training / Reach Diagnostic Interval`
- the build's list of static opponents, for a stage that doesn't train against them

A finished queue row or param-test arm still reports a changed warm start, since its model was trained with the old one.

These settings, `Micro Batch Size` and `Games` stay in the `setup_hash`, so segments that were saved while they still counted keep their hashes.
A segment whose hash differs only in them still matches, because RocketForge then compares the saved snapshot.

## Branch

Segment metadata represents a branch with the following fields:

- `parent_segment_id`: the segment that this segment branched from.
- `row_parent_segment_id`: only on a segment that replaced a partly trained one after its queue row's setup changed;
  the segment that the row itself builds on.
- `source_checkpoint_path`: the checkpoint that started the branch.
- `branch_name`: a user-facing label, `main` by default.

The checkpoint is the reproducible source of the branch.
Timesteps are useful for display, but the checkpoint path is the durable source reference.

## Going back to an older checkpoint

Skill benchmarks and saved opponents are shared by all of a build's segments,
and each run uses only those from its own lineage, up to the timestep it loads.
When a run goes back to a checkpoint that was trained on past, the files from that later training are of no use to it:

- **ForgeGUI** says how many there are and how large, and asks whether to delete or keep them.
  It doesn't ask again once the new training has saved.
- **The console trainer** keeps them and logs it, unless you pass `--delete-newer`.

Either way, the later segments and their checkpoints stay; delete those in **File Management**.
Deleting a segment there also deletes its saved opponents and skill benchmarks, unless a segment that was trained from it remains.
Kept files stay out of the new training for good, but the segments they come from can still use them.
Files that another row of the queue or another of the agent's presets still uses are never offered,
and nothing is offered while one of the agent's presets can't be read.
Saved opponents that no longer fit, because the tick skip, action delay, game mode or action parser changed, are part of the same question.
A run otherwise deletes only its own lineage's oldest saved opponents, beyond the number it keeps.

## Active segment and active path

`build.json` stores `active_segment_id`, which updates when the queue saves progress for the current segment.
To reconstruct the active path, start at `active_segment_id`
and follow each segment's `parent_segment_id` back to the root segment.

A segment's `status` controls whether it appears in normal model lists:

| Status | Meaning |
|---|---|
| `active` | Visible and available in normal segment lists. |
| `inactive` | Kept on disk, but hidden unless a list requests inactive segments. |

`branch_name` and `parent_segment_id` describe lineage;
`status` describes curation and visibility.

## Storage layout

Schema version 1 uses the following build layout:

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

`save_format.json` records the save format of everything under `Models/`.
A build from between releases also records a `dev_revision`, because its format can still change.
A Models folder from an older RocketForge has none, and training, the benchmark and RLBot refuse it until ForgeGUI or `ForgeConsoleTrainer upgrade-saves` converts it.
Until then, listing its builds and segments leaves its files unchanged.
An RLBot export carries its own `save_format.json`, so it still loads after it is copied elsewhere.

Checkpoint folder names use the global total-timestep counter.
For example, a segment that starts at `6000000000` and ends at `7000000000` trained for `1000000000` timesteps.

A checkpoint is written in full under `<TotalTimesteps>.saving` and then renamed,
so a crash during a save never leaves a numbered folder behind.
A numbered folder without a model or running stats doesn't count as a checkpoint.
`temp_checkpoints/` holds the autosaves between durable saves.
A queue resumes or branches from a segment's newest save of either kind,
so a run that crashed before its first durable save continues from its last autosave instead of starting the segment over.

## Summary

A build is the complete version history of one agent version,
and a training segment is one continuous training span inside that build.
Together, segment revisions, parent links, setup hashes, training setup snapshots, checkpoints, and curation flags
describe how a model was produced and how it can be used.

When the setup changes, RocketForge protects reproducibility by creating a child segment,
unless you explicitly allow the mismatch.
When you explore branches, their trained timesteps still count toward the build,
and the active path is reconstructed from `active_segment_id` and `parent_segment_id`.
