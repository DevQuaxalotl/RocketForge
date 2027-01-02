# Unattended training

`tools/training/watch_run.py` looks after a training run while you're away.
It starts the console trainer, restarts it after a crash, checks the metrics it prints, and records what happened.
It needs Python 3.9 or later and nothing else.

You can use it on its own, or let an AI coding agent use it through the
[manage-training-run](../../.agents/skills/manage-training-run/SKILL.md) skill.
The agent sleeps until something needs a decision, so a quiet night costs almost nothing.

## Start a run

Everything after `--` goes to [`ForgeConsoleTrainer train`](../CLI/ConsoleTrainer.md#train):

```powershell
python tools/training/watch_run.py supervise --rule "Policy/Entropy < 0.3 for 50" -- --agent example-agent --preset main
```

The command runs until training is over, so leave its terminal open.
On Windows it also keeps the computer from going to sleep.
It can't prevent a restart for Windows Update, so pause updates before a long absence.

In another terminal:

| Command | What it does |
|---|---|
| `watch_run.py status` | Prints a short summary with the trend of the main metrics over the whole watch, or over the last `H` hours with `--hours H`. |
| `watch_run.py wait` | Blocks until something needs attention, prints it, and exits. `--timeout-hours H` makes it report after that long anyway. |
| `watch_run.py stop` | Saves and stops the run. Ctrl+C in the supervisor's terminal does the same. |

Closing the supervisor's terminal instead of stopping the run can leave the trainer running unwatched.

## Follow a run in the GUI

```powershell
python tools/training/watch_run.py attach
```

`attach` follows the newest [run log](../Debugging.md#find-a-runs-log), or the one that `--log` names.
It reports the same events, but it can't restart or stop a run it didn't start.
The GUI stays open when its training ends, so that shows up as a `stalled` event.

## Rules

A rule names a metric as the console prints it, a comparison (`<`, `<=`, `>`, or `>=`), a limit,
and for how many iterations in a row it must hold, 10 if you leave it out:

```text
Policy/Entropy < 0.3 for 50
Progress/Steps Per Second < 60000 for 100
Progress/Total Timesteps >= 5,000,000,000 for 1
```

`--rule` reports, and `--stop-rule`, for `supervise` only, also saves and stops the run. Repeat either for more rules.
A rule fires once, and again only after its condition has been false for as many iterations.
Some metrics are printed only every 10th iteration or after a skill test, and only iterations that print the metric count.

## Restarts

After a crash, the run continues from its newest save, autosaves included, and whatever it trained since then is lost.
How much that is depends on the stage's [`tsPerSave`](LearnerConfiguration.md):
a stage that saves every 1 billion timesteps can lose hours, however quickly it restarts.
`status` and the `crashed` event say how much is unsaved.
The save interval is part of a segment's [setup snapshot](../Concepts/ModelVersioning.md#training-setup-snapshot),
so decide on it before a long run rather than partway through.

The first restart comes after 30 seconds, and each further one within 6 hours waits twice as long, up to 10 minutes.
After the run has saved, a restart leaves out `--new`, `--from-stage`, and `--keep-run-id`, which start another segment.

The supervisor gives up when a restart can't help:

- the trainer exits with code 2, which means its arguments or settings are wrong;
- it crashes three times in a row without a save;
- it has restarted `--max-restarts` times, 5 by default, within 6 hours.

A run that stops responding isn't restarted unless you pass `--restart-on-stall`, because ending it loses what it hasn't saved.

## Events

| Event | Meaning | Ends `wait` |
|---|---|---|
| `started`, `crashed` | The run started, or crashed and will restart. | No; the next report includes them. |
| `rule` | A rule's condition held for long enough. | Yes |
| `nan` | Three iterations in a row had a NaN or infinite metric. | Yes |
| `stalled` | No iteration finished for `--stall-minutes`, 20 by default. | Yes |
| `disk_low` | Less than 10 GB is free on the drive with the logs. | Yes |
| `missing_metric` | A rule's metric hasn't appeared in 500 iterations, so check its name. | Yes |
| `gave_up` | The run failed and won't be restarted. | Yes |
| `stop_failed` | The stop request couldn't be sent, or the trainer failed while it was stopping. | Yes |
| `watcher_error` | The watcher couldn't do its checks for about 5 minutes, for example because the disk is full. | Yes |
| `finished` | The run completed or was stopped. | Yes |
| `ended` | The process that `attach` followed is gone. | Yes |

Each watch keeps its files in `Logs/watch/<start time>/`:
`events.jsonl`, `history.jsonl` with 5-minute means of every printed metric, `output.log` with what the trainer printed since its last start,
and a `failure-<n>.log` for each failure with the last 200 lines that aren't metrics.
Delete the folders you no longer need; nothing removes them for you.

## Runs of several days

The files grow slowly: a run log takes about 40 MB a day at 1,500 iterations an hour, `output.log` as much again, and `history.jsonl` about 1 MB.
A run log is one file from the trainer's start to its end, however long that is.
The trainer keeps only the 10 newest console logs, so other commands can push out the log of an earlier crash; its `failure-<n>.log` stays.

Start `supervise` in a terminal of its own rather than from an agent's session, so that closing the agent's app doesn't end it.
The agent then needs only `wait`.
Nothing starts the run again after the computer restarts.

## Related pages

- [Training sessions](TrainingSessions.md): stopping, skipping, and what a checkpoint keeps.
- [Debug and inspect your bot](../Debugging.md): run logs and what a crash writes to them.
- [Remote training](../RemoteTraining/RemoteTraining.md): training on a rented GPU.
