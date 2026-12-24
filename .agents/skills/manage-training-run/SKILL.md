---
name: manage-training-run
description: Look after a RocketForge training run while the user is away, restarting it after crashes and reacting to metrics, without polling. Use when asked to babysit, monitor, watch or manage training, to keep a run alive overnight, or to be told when a metric or timestep target is reached.
---

# Manage a training run

`tools/training/watch_run.py` does the watching in an ordinary process, which costs no tokens.
It restarts a crashed run by itself, and wakes you only for an event that needs a decision.
[Documentation/Features/UnattendedTraining.md](../../../Documentation/Features/UnattendedTraining.md) lists the options, the rules and the events.

Each wake rereads your whole conversation, so the cost is the number of wakes times the length of the conversation.
Start in a fresh session, don't read run logs whole, and never poll with a timer, a sleep loop or repeated `status` calls.

## 1. Agree on the job before the user leaves

Settle these in one question, with a recommendation for each:

- **What to train:** the agent and the preset or stage.
- **What to watch:** two to four rules, such as an entropy floor or a timestep target.
  Take limits from the run's own recent values, not from general advice; `status` or an earlier run log shows them.
- **How much a crash may lose.** Divide the stage's `tsPerSave` by its steps per second.
  If that is more than about an hour, say so and let the user decide.
  Changing it counts as a change to the segment's setup, so never do it on your own.
- **What you may do alone.** Unless the user says more, that is: let the script restart crashes, and save and stop the run.
  Changing rewards, settings or code, deleting checkpoints, and starting a different run need the user's word.

## 2. Start

1. Build the console trainer, since the exe can be old or from another branch:
   `cmake --build --preset build-console` in the x64 developer environment.
1. Run `ForgeConsoleTrainer train <arguments> --preview` and check that it continues the segment the user means.
1. Start the supervisor as a background task that outlives your turn:

   ```powershell
   python tools/training/watch_run.py supervise --rule "Policy/Entropy < 0.3 for 50" -- --agent <agent> --preset <preset>
   ```

   For a run that is already going in the GUI, use `attach` instead. It reports the same events but can't restart or stop the run.
   For a run of several days, ask the user to run this command in their own terminal instead,
   since closing your app can end your background tasks and the run with them.
1. Start the waiter as a second background task, then end your turn:

   ```powershell
   python tools/training/watch_run.py wait
   ```

   It exits when something needs you, and that exit is what wakes you.
   Add `--timeout-hours 12` only if the user wants regular reports.
1. Confirm once that the run got going: `status` shows iterations above zero after a few minutes.
   Tell the user what is watched and what you'll do about it.

If your tool can't wake you when a background task ends, tell the user, and use its scheduler with an interval of hours instead.

## 3. When you're woken

The waiter's output holds the event and, for a failure, the end of the log. Decide from that; run `status` if you need the trend, with `--hours 6` for the recent part of a long run.

| Event | What to do |
|---|---|
| `rule` | Do what was agreed for that rule. For anything else, report it and leave the run going. |
| `nan` | The policy is probably lost, and newer saves hold NaN too. Run `stop`, then report which checkpoints are older than the event. Don't restart. |
| `stalled` | Look at the end of the log. A skill test or a long save can explain it. If the process is hung, report it; ending it loses unsaved progress. |
| `gave_up` | Read the error. Restart only if you fixed a cause outside the code and settings, such as a full disk or another program using the GPU. |
| `disk_low`, `watcher_error` | Report it. Don't delete anything to make room. |
| `finished`, `ended` | Report the result. |
| `missing_metric` | A rule's metric name is probably misspelled. Tell the user which rule isn't working. |
| `stop_failed` | Check that the trainer is gone and which checkpoint is newest, and report both. |

If the waiter says the watcher stopped responding, check whether the trainer process it names is still running before you start another supervisor.
A second trainer on the same build is refused, so attach to the running one.

Then start `wait` again, unless the watch has ended, and end your turn.
Tell the user about an event once, in a line or two, through a push notification if you have one.

## 4. When the user is back

Run `status` once and report the timesteps gained, the restarts with their causes, the rules that fired, and what you did.
For a deeper look at the metrics, use the [analyze-wandb-run](../analyze-wandb-run/SKILL.md) skill.
