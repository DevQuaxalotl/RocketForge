# Collection and training graphs

Each training iteration has two halves:
*collection*, where the arenas play and record what happened,
and the *update*, where the learner trains on those records.
RocketForge shapes both halves around fixed sizes.
Fixed sizes let the trainer reuse its memory every iteration and record the GPU work once and replay it,
which is where much of its speed comes from.

This page explains fixed-T collection, valid rows and captured training graphs.
For the settings, see [Collection](../Features/TrainingStages.md#collection)
and the training graph rows of [Learner configuration](../Features/LearnerConfiguration.md).

## Fixed-T collection

### Why it exists

A simple collector runs every arena until it has gathered a target number of steps, then stops, whatever the arenas were doing.
The number of steps each arena contributes then varies from iteration to iteration,
and so do the shapes of everything built from them.
Fixed-T collection steps every arena the same number of times, so the iteration's shape is known before it starts.

### How it works

The trainer works out the iteration length once:

```text
T = ceil(timestepsPerIteration / trainedColumns)
```

Key:

- `timestepsPerIteration`: the stage's target number of training steps per iteration.
- `trainedColumns`: the number of cars whose actions train, over all arenas.
  A self-play arena trains all its cars, an opponent arena trains only the learner's team, and a focus arena trains only its focus car.
- `T`: the number of steps every arena takes this iteration.

In words: the trainer divides the target evenly over the cars that train, rounding up, so the iteration never falls short.

Every car's step is written into a grid with one column per car and one row per step,
in storage that's allocated once and reused.
When the iteration ends, any episode still running is *cut*: the next iteration continues it.
For the advantages, a cut works like a time limit:
the critic's estimate of the next state stands in for the rest of the episode, because the episode didn't really end.
`T` changes only when the number of trained columns changes, for example when the first opponent arenas start,
and the log says so.

The grid lives on the training device, and the optimizer gathers its minibatches directly from it.

### Staggered collection

On CUDA, collection splits the arenas into two groups and staggers them:
while one group's physics runs on the simulator threads, the GPU picks the other group's actions.
Each group's step is one CUDA graph that uploads its observations, runs the policy and samples the actions.
The graph also runs the recent versions and static opponents playing in that group, alongside the learner's policy.
Rows, resets and random draws match collecting both groups together exactly.

With an action delay, each arena holds its previous action for the delay ticks while its inference runs.
A static opponent keeps its own timing, so it can change actions inside that delay.
One whose own delay is longer than the learner's holds its previous action until its own tick,
so a learner at action delay 0 can still play bots trained with a delay.

The two groups step together, which is slower, when CUDA graphs are unavailable, more than 32 versions are in play,
or a static opponent has no agent of its own or more than 2,048 actions.

`Debug/Policy Inference Group Step Gate Timeouts` should stay at 0.
Above that, something held the main thread or the whole GPU for a second during collection; the collector reran the step, so the data is sound.

## Valid rows

Not every recorded row trains.
An opponent's cars and a focus arena's other cars are stepped and recorded, because the game needs their actions,
but their rows aren't the learner's experience.
The rows that do train are the *valid rows*; the others are left out of the update and don't count as timesteps.

The update needs fixed shapes too, while the number of valid rows varies a little between iterations.
So each optimizer batch is *packed*:
its valid rows come first, padding rows fill it to a whole number of equal chunks, and a mask marks which rows are real.
Every loss is a sum over real rows divided by their count, so padding rows contribute nothing.
The batch count itself follows the rows: each epoch splits the valid rows evenly into the whole number of batches nearest to the batch size.

## Captured training graphs

### Why they exist

On a GPU, a training step is thousands of small kernel launches,
and with small networks the CPU can spend more time launching them than the GPU spends running them.
A *CUDA graph* records a sequence of launches once, so the GPU can replay the whole sequence from one command.
Recording requires that every replay has the same shapes and memory addresses, which is what packed batches provide.

### How they work

The first optimizer batch runs normally.
The learner then records the forward and backward pass of one chunk, and the clipping and optimizer step of one batch.
Later batches copy their rows into the recorded buffers and replay:
the forward and backward once per chunk, then clipping and the step once per batch.

Anything that changes the recorded work discards the recordings and starts over with a normal batch:
freezing or unfreezing a parameter, a different chunk size, or a setting that changes the loss, such as the HL-Gauss handoff.
`Timing/Graph Recaptures` counts these, and `Debug/Training Graph Replays` the replays.
Work that has to look at results on the CPU, such as FP16's overflow check, runs between replays.

A captured update computes the same thing as an ordinary one, so the setting doesn't change a segment's setup identity.
CPU training always runs normally.
On CUDA, an update that can't be captured runs normally, and the log names the reason once.
To measure what graphs save on your stage, compare runs of the [training benchmark](../CLI/ConsoleTrainer.md#training-benchmark)
with and without `--no-training-graphs`.

## Related pages

- [Opponents and MMR](OpponentsAndMMR.md): how arenas are split between self-play and opponents, which decides the trained columns.
- [Performance testing](../PerformanceTesting.md): measuring training speed.
