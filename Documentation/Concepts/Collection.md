# Collection and training graphs

Training repeats one cycle, called an *iteration*.
First comes *collection*: the arenas play, and RocketForge records every step.
Then comes the *update*: the learner trains on what was recorded.

Both halves work with fixed sizes.
Every arena plays the same number of steps, and every batch is padded to a standard shape.
Because the sizes repeat, the trainer can reuse its memory, and the GPU can replay recorded work instead of being told each step again.
Much of RocketForge's training speed comes from this.

This page explains what happens in an iteration, which of the recorded steps train the bot, and how the GPU recordings work.
You don't need any of it to train a bot, but it helps you read the training log and metrics.
To change the settings, see [Collection](../Features/TrainingStages.md#collection) in Training stages
and [Learner configuration](../Features/LearnerConfiguration.md).

## How it works

An iteration goes through these stages:

1. **Play.** Every arena takes the same number of steps, `T`.
   Each car's steps are recorded in a grid, with one column per car and one row per step.
2. **Cut.** After `T` steps, collection stops, even in the middle of an episode.
   An episode that's still running is *cut*: its recording ends here, and the next iteration picks the episode up where it left off.
   A cut is a form of *truncation*, which [Episodes that are cut](#episodes-that-are-cut) explains.
3. **Score.** The learner works out the *advantage* of each step: how much better the step turned out than the critic expected.
4. **Update.** The learner shuffles the steps that count, splits them into batches, and trains on each batch.

The following sections explain each stage.

## Iteration length

You choose roughly how many steps an iteration collects, with `timestepsPerIteration`.
The trainer divides that target among the cars that train, which gives every arena the same fixed length, `T`.
This is called *fixed-T collection*:

```text
T = ceil(timestepsPerIteration / trainedColumns)
```

- `T` is the number of steps that every arena takes.
- `trainedColumns` is the number of cars that train, over all arenas.
- `ceil` rounds up to a whole number.

How many cars train depends on the arena:

| Arena | Cars that train |
|---|---|
| Self-play | All of them. |
| Opponent | Only the learner's team. |
| [Focus](../Features/TrainingStages.md#focus-scenarios) | Only the focus car. |

For example, suppose that a stage runs 100 arenas of 1v1, and 10 of them are opponent arenas.
The 90 self-play arenas train 180 cars, and the opponent arenas train 10, which makes 190 trained columns.
With a target of 50,000 steps, `T` is 50,000 / 190, rounded up to 264.
The iteration then collects 264 × 190 = 50,160 steps.

When an opponent arena has uneven teams, such as 1v2, the learner's side is drawn at random for each episode.
The trainer counts the average of the two sides, so an iteration can collect slightly more or fewer steps than the target.

`T` changes only when the number of trained columns does, for example when the first recent version becomes available as an opponent.
The log then shows the new value, such as `Rollout: 264 steps per column (190 trained columns)`.

## Episodes that are cut

An episode can stop being recorded in two ways, and the difference matters to the critic:

- **It ends.** Something in the game finished it, such as a goal.
  No more rewards follow.
- **It's truncated.** Recording stopped, but play could have gone on, so there were more rewards to come.
  A timeout truncates an episode, and so does a cut.

After a truncation, the learner fills in the missing rewards with the critic's estimate of how much was still to come.
This is called *bootstrapping*.
Without it, the critic would learn that no more rewards follow a truncated step.

The learner bootstraps a cut and a timeout in the same way.
They differ only in what the arena does next: a timeout resets the arena, and a cut doesn't.

## Which steps train

The grid holds every car's steps, but not every car is there to train.
The game needs an opponent's cars, and the other cars in a focus arena, but the learner doesn't train on their rows.

The rows that do train are called *valid rows*.
Only valid rows count as timesteps.

### Batches

Each epoch shuffles the valid rows and splits them evenly into batches.
The number of batches is whichever whole number brings each batch closest to `rollout.batchSize`, with at least one batch.
In the preceding example, 50,160 rows with a batch size of 50,000 train as one batch.

A batch that's too large for one pass on the GPU runs as several equal *chunks*, whose size `rollout.microBatchSize` limits.
To keep the chunks equal, the learner adds *padding rows* to the end of the batch.
A mask marks the padding, and the losses leave it out, so it doesn't affect training.

## Staggered collection

During collection, the GPU chooses actions and the CPU simulates physics.
If all the arenas moved together, each would spend time waiting for the other.

On CUDA, RocketForge splits the arenas into two halves and staggers them:
while the CPU simulates one half, the GPU chooses actions for the other.
The recorded steps are exactly the same as if both halves had moved together.

### Action delay

A bot with an action delay keeps its previous action for a few ticks before the new one takes effect.
Staggered collection uses that time: the arena simulates those ticks while the GPU chooses the next action.

A static opponent keeps the action delay that it was trained with, whether that's shorter or longer than the learner's.
For example, a learner with no action delay can play against a bot that was trained with one.

### When the halves move together

Collection falls back to moving all the arenas together, which is slower, in any of these cases:

- CUDA graphs are unavailable or turned off for collection.
- The learner has more than 256 actions.
- A static opponent has more than 2,048 actions, or has no agent of its own.
- More than 32 static opponents are loaded, or `opponents.recentOpponentCohortSize` is above 31.

## Captured training graphs

A GPU runs a training step as thousands of small operations, and the CPU has to launch each one.
With a small network, launching the operations can take longer than running them.

A *CUDA graph* removes most of that cost.
It records a sequence of operations once, and the GPU then replays the whole sequence from a single command.
A recording works only for data of the same shape in the same place in memory, which is why the learner trains on equal chunks.

Collection uses CUDA graphs to choose actions, and the update uses them to train.
The rest of this section is about the update.

### What gets recorded

The first batch runs without a graph.
During the second batch, the learner makes two main kinds of recording:

- The forward and backward pass over one chunk, which is replayed for every chunk.
- Gradient clipping and the optimizer step, which are replayed once per batch.

Work that needs an answer on the CPU, such as the overflow check for FP16, runs between the replays.

### When recording starts over

A change to the recorded work makes the recordings useless, so the learner discards them.
The next batch then runs without a graph, and recording starts again.
Typical causes are the following:

- A parameter is frozen or unfrozen.
- The chunk size changes.
- A setting that's part of the loss changes, such as when HL-Gauss takes over from the scalar critic.

An occasional restart is normal, and costs one batch at the slower speed.

### When graphs aren't used

The update runs without graphs on the CPU, and when an optimizer or a training add-on doesn't support them.
In the second case, the log gives the reason once, in a line that starts with `Training CUDA graphs are off because`.

Graphs change how fast the update runs, not what it computes.
Turning them on or off therefore doesn't start a new [segment](ModelVersioning.md#execution-settings).
To measure what they save on your stage, see [Performance testing](../PerformanceTesting.md).

## Metrics to check

If training is slower than you expect, start with these metrics.
Weights & Biases receives the `Debug/` metrics only when [debug metrics](../CLI/SettingsFiles.md#globals) are on.

| Metric | What to look for |
|---|---|
| `Debug/Policy Inference Staggered Steps` | The number of steps collected with the halves staggered. It normally equals `T`. A value of 0 on CUDA means that the halves moved together. |
| `Debug/Policy Inference Group Step Gate Timeouts` | Normally 0. A higher value means that the program or the GPU stalled for over a second during collection. The step ran again, so the data is still correct. |
| `Debug/Training Graph Replays` | The number of times that the update replayed a recording. The metric is missing when the update runs without graphs. |
| `Timing/Graph Recaptures` | The number of times that recording started over. A value above 0 in most iterations means that something keeps changing the recorded work. |

## Related pages

- [Opponents and MMR](OpponentsAndMMR.md): how arenas are divided between self-play and opponents.
- [Critic networks and HL-Gauss](CriticNetworks.md): how the critic estimates the rewards still to come.
- [Performance testing](../PerformanceTesting.md): how to measure and compare training speed.
