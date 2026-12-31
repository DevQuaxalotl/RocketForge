# Training sessions

A training session is one run of the training queue, from when you click **Start Training** until the queue finishes or you stop it.
This page explains how to start, stop, and resume a session without losing progress,
and why RocketForge sometimes refuses to start one.

Training that you start from ForgeGUI runs inside the ForgeGUI process.
If you close ForgeGUI, training ends, and there's no background session to reconnect to.
To train without the GUI open, use the [console trainer](../CLI/ConsoleTrainer.md), which runs the same queue.

## Start training

The first row of the queue decides where training starts.
Each later row continues from the checkpoint that the row before it produced, unless you start a new chain there.
A *chain* is a run of rows that continue one another.

To start from nothing, choose **New (start from scratch)** in the row's settings.
The row then uses the agent's current setup and loads no checkpoint.
A segment ID left over from an earlier run has no effect on it.

### Choose an agent setup

When a row loads an existing checkpoint, ForgeGUI compares the agent setup saved with that checkpoint to the agent's current one.
The agent setup includes the observation builder, action parser, and network sizes.
If the two differ, ForgeGUI asks which one to use:

- **Use Saved Agent Setup** trains with the setup that the checkpoint was made with.
- **Use Current Agent Setup** trains with the agent as its code defines it now.
  For a segment you continue, this replaces the segment's saved setup, but only after the model has loaded with the new one.

ForgeGUI also asks when the checkpoint comes from an earlier row that has already reached its target.
**Use Saved Agent Setup** also applies to the rows after it in the same chain.

The simulator, ball predictor, and [behavior version](../Concepts/BehaviorVersions.md) aren't part of this choice.
They follow the checkpoint whichever setup you use.
For more information, see [Simulation engines](SimulationEngines.md).

### If the queue doesn't start

The queue refuses to start when a row can't be trained:

| Cause | What to do |
|---|---|
| The row continues or starts from a segment that the build doesn't have. The row shows it as missing. | Choose another segment. |
| The row's stage isn't registered anymore. | Choose another stage, or restore the stage's code. |
| The segment's checkpoints aren't on this computer, because only its metadata was pulled. | Pull its checkpoints, or choose another segment. |
| Another trainer is using the build or the preset. | See [One writer per build](#one-writer-per-build). |

## Stop, skip, and close

Stopping and skipping both save a checkpoint, so you can continue later.
The learner saves at its next safe point, so a stop can take a moment.

| To do this | In ForgeGUI | In the console trainer |
|---|---|---|
| Save and end the whole queue | Click **Stop and Save**. | Press `Q`, or press Ctrl+C once. |
| Save and go on to the next row | Click **Save & Skip Segment**. | Press `S`. |
| End at once, without saving | Not available | Press Ctrl+C a second time. |

In a param test, skipping abandons the current arm and goes on to the next one.

If you close the ForgeGUI window while training runs, it asks "Save and stop training before closing?".
**Yes** saves, stops, and then closes the window.
**Cancel** keeps training.

The `Q` and `S` keys work only in an interactive terminal.
On Linux and in Docker, you can use signals instead, and closing the terminal also saves and stops.
On Windows, closing the console window leaves only a few seconds for the save, so press Ctrl+C there instead.
For the signals and the exceptions, see [Stop and skip](../CLI/ConsoleTrainer.md#stop-and-skip).

## What a checkpoint preserves

A checkpoint holds the model weights, running statistics, training counters, and any available optimizer state.
Training continues from there when you resume.

It doesn't hold the games that were being played.
The experience collected since the last update, the arenas' random number state, and their contact caches aren't saved.
A resumed run therefore continues the training, but doesn't repeat exactly what the interrupted run would have done.

## One writer per build

Only one trainer can use a build at a time.
Two trainers writing to the same build would overwrite each other's progress.
This applies to ForgeGUI, the console trainer, and scripts alike:
a second launch fails with a message that the build is already in use.
**File Management** also can't delete, prune, or edit segments of a build that another trainer is using.

The same goes for a preset, because the run records its progress in the preset's file.
To train two builds with the same settings at once, [duplicate the preset](../CLI/SettingsFiles.md#presets).

### Lock files

RocketForge enforces both rules with operating-system file locks, which it holds while the queue runs:

- `.training-writer.lock` in the build's folder
- `.<file name>.lock` beside the preset's settings file

Both locks are released when the process that holds them exits, even if it crashed, so you don't need to delete these files.
If a lock can't be opened, RocketForge reports an error and doesn't train.
