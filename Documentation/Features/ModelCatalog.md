# Model catalog

The *model catalog* is ForgeGUI's index of an agent's builds, segments, and checkpoints.
The **File Management**, **Param Testing**, and **Model Benchmarking** tabs all list models from it,
so they always agree with each other.

This page explains how the catalog stays current, what to do after you change model folders by hand,
and which files you can safely delete.

## How the catalog stays current

You don't need to refresh the catalog while you train.
Each checkpoint save updates the segment's and the build's metadata directly,
and the catalog picks up the change in the background.
It also watches the agent's `Models` folder for file changes, and periodically checks it,
so the model lists follow changes made by another ForgeGUI window, the console trainer, or a remote-training pull.

The lists keep your selected rows, column widths, and baseline choices across refreshes where they can.
While a confirmation dialog is open in **File Management**, its list waits to refresh until you close the dialog.

Imported models are listed too, but they don't belong to a build, so they don't count toward any build's totals.

## Refresh after you change model folders by hand

If you copy a segment folder into a build, or otherwise change the `Models` folder while ForgeGUI isn't running,
click **Refresh Files** in **File Management**.
It reconciles the build metadata with the folders on disk in the background,
so the copied segments appear with their checkpoints and totals.

Browsing the lists never writes to the model metadata;
only training, **Refresh Files**, and the model-management actions do.

## Files that can't be read

A damaged `segment.json`, saved setup, or other metadata file doesn't stop the rest of the agent's models from being listed.
What the file describes is left out, or listed without the part that couldn't be read,
and **File Management** and **Add Models** in **Model Benchmarking** say how many files are affected.
To see their names, hold the pointer over the message.
**Param Testing** shows the same message on its start segment.

What to do depends on the reason in the message:

- A damaged file: restore it from a backup, and then click **Refresh Files**.
- A save from an older RocketForge: [convert the agent's saves](../UpgradingToTheNewLearner.md).
- A save from a newer RocketForge: open it with that version.

A model whose saved setup can't be used is never benchmarked with the current agent's settings unless you choose **Current** for it.
A file that can't be opened at all, for example because another program has it locked, stops the refresh instead,
and the lists keep what they last showed.

## Checkpoints and autosaves

A training segment has two kinds of saves:

- *Checkpoints*, in the segment's `checkpoints/` folder, are permanent.
  They appear in the checkpoint lists, and they count toward the build's totals.
- *Autosaves*, in the segment's `temp_checkpoints/` folder, are temporary.
  You can resume training from an autosave and render it, but it doesn't appear in the permanent checkpoint list.

A numbered folder without a checkpoint's files in it is ignored.

To keep every autosave as a permanent checkpoint, turn on **Permanent Snapshots** under **Global Settings** on the **Training** tab,
or set `persistSegmentSnapshotsDuringTraining` in [`forge_settings.json`](../CLI/SettingsFiles.md#globals).
For the full folder layout, see [Model versioning](../Concepts/ModelVersioning.md#storage-layout).

## Keep model metadata safe

RocketForge protects the metadata files in the following ways:

- It replaces `builds.json`, `build.json`, and each `segment.json` atomically,
  so a crash never leaves a half-written file.
- One process at a time updates an agent's metadata.
  The others wait for it.
- If a process stops between updating a segment and updating its build,
  the next training run rebuilds the build's totals before it continues.
- Saves keep each segment's starting skill ratings, notes, and eligibility flags.

These protections cover RocketForge's own writes.
If you edit the metadata files by hand, do it while no trainer or ForgeGUI window is running,
and then click **Refresh Files**.

## Cache files

The catalog keeps its index in a `.rocketforge` folder inside the agent's `Models` folder.
Those files are a disposable local cache:
git ignores them, and you can delete them at any time.
ForgeGUI rebuilds them on its next scan, without changing any model data or benchmark history.
