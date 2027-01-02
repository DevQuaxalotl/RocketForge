# Performance testing

Training speed is measured in steps per second (SPS): how many timesteps RocketForge trains on each second.
Faster training gives you a better bot in the same time, so it's worth knowing what makes a run fast or slow.

This page shows you how to measure speed reliably with `ForgeConsoleTrainer training-benchmark`,
how to find the fastest settings for your machine, and what RocketForge's own measurements say about networks and features.

To tune your machine without measuring anything yourself, go to [Choose a machine's settings](#choose-a-machines-settings).

## What the benchmark measures

Each training iteration collects experience, then learns from it.
The benchmark reports a speed for each part and for the whole:

- **Collection SPS:** how fast the simulator and the policy produce steps.
- **Consumption SPS:** how fast the learner processes them.
- **Overall SPS:** the speed of the two together, which is what you get in a real run.

## Prepare a trained baseline

Always measure with a trained policy.
A fresh policy rarely touches the ball, so its episodes are short, and the timing mostly shows how fast arenas reset.

1. Close Rocket League and other programs that use the CPU or GPU.
1. Train a stage, such as ExampleBot's `example-basic-score`, for roughly 50-100M steps.
   By then, episodes run about 900-1300 steps, and the cost of a step matches real training.
1. Keep that build as your reference for later measurements.

## Run the benchmark

1. Build the trainer with the `build-console` preset, whose configure preset is `forge`.
1. From the repository root, run the benchmark on your baseline:

   ```powershell
   out\build\forge\ForgeConsoleTrainer.exe training-benchmark --agent example-agent --stage example-basic-score --stage-workload --warmup-iterations 3 --iterations 4 --checkpoint-path Bots\ExampleBot\ExampleAgent\Models\PerfTesting\segments\v1.00_example-basic-score\checkpoints
   ```

1. Read the `Steady state` line, which gives the overall, collection, and consumption SPS.

These options shape the run:

- `--checkpoint-path` takes the segment's `checkpoints` folder, not a numbered checkpoint folder inside it.
- `--stage-workload` measures the stage at the size that it trains.
  Leave it out to choose `--arenas`, `--timesteps`, and `--microbatch` yourself.
- `--warmup-iterations 3` leaves the first three iterations out of the summary.
  Every arena starts with a new episode, so the first iterations aren't typical.
- `--json <path>` also saves the figures to a file for a script to read.

### Read the phases

The lines under `Steady state` split consumption into its phases.
Three of the names need explaining:

| Phase | What it mainly measures |
|---|---|
| `Learn Shuffle Add-Ons` | The entropy controller's measurement. |
| `Learn Batch Add-Ons` | The Fisher penalty. |
| `Learn Optimizer Measurement` | What the Wiener filter measures. |

The GPU runs work in the background, so one phase's work can show up in the time of the next.
To compare phases, add `--phase-timers`, which waits for the GPU around each one.
The waiting lowers the overall speed a little.

### Measure one thing

| To measure | Do this |
|---|---|
| A preset's settings | Add `--preset <name>`. It uses the `parameterOverrides` of that preset's queue entry for the stage. |
| One changed setting | Add `--override "Training/Self Imitation=true"`. It wins over the stage and the preset. |
| [Execution settings](Concepts/ModelVersioning.md#execution-settings) | Add `--exec "Environment/Games=512"` to a `--stage-workload` run. |
| The networks alone | Add `--lean`. It trains one main critic with Adam and turns the training add-ons off. |
| The gain from CUDA graphs | See [Turn CUDA graphs off](#turn-cuda-graphs-off). |
| 3v3 speed | Use a 3v3 stage. In 1v1, the same network collects only two player steps per arena step. |
| Opponents | Add `--static-opponents` or [`--recent-opponents`](#recent-opponents). Both are off by default. |

### Turn CUDA graphs off

How you turn the graphs off depends on the run:

- With `--stage-workload`, add `--exec "Training/Training CUDA Graphs=false"`.
- Without it, add `--no-training-graphs` or `--no-rollout-graphs`.

The benchmark prints how many updates replayed a graph.
Zero means that the run trained without graphs.

### Recent opponents

`--recent-opponents` includes games against earlier versions of the policy.
The benchmark reads them from `<build>/recent_policy_versions/v1.00_<timesteps>/`, where each folder holds a `POLICY.lt` and a `STATS.json`.

Four versions are enough.
Copy them from a real run of the same agent, and keep the originals:
the `policy_compatibility` in `STATS.json` must match the trainer exactly, and the trainer can delete the folder of a version that doesn't match.

The benchmark uses versions from the checkpoint's segment and the segments that it continued from.
If none fits, it exits before it collects anything.

Three options change how opponents are chosen:

- `--recent-sampling` sets how versions are drawn.
- `--recent-cohort` sets how many slots there are.
- `--recent-rotation` sets how often one slot changes.

To compare two values, keep the checkpoint, versions, seed, and sample target the same.
Read the versions and goals that the run reports beside its collection SPS.

## Compare two builds

Speed varies a lot between runs of the same build.
Overall SPS varied about 7% across three back-to-back runs, and pinned runs have spread about 17%.
If you compare one new run with a number that you wrote down earlier, you can't detect a gain of a few percent.
Alternate the two builds instead, so that both meet the same conditions:

1. Copy the runtime folder of the original build somewhere else.
   This is build A.
1. Rebuild with your change.
   This is build B.
1. Run A B A B A B A B, one at a time, with nothing else using the CPU or GPU.
1. Average the `Steady state` figures of each build's four runs, and compare the averages.

For a change to collection, compare collection SPS.
Consumption SPS is noisier, and overall SPS includes that noise.

Keep a change only when it shows a measured benefit.

### Find where time goes

Use the Visual Studio profiler, or add temporary timers around the code in question.
Remove the timers after you have your measurements, and never commit them.

## Choose a machine's settings

The best values of some settings depend on your CPU and GPU, not on your bot.
`ForgeConsoleTrainer tune-machine` finds them, and writes them to [`forge_machine_settings.json`](CLI/SettingsFiles.md#forge_machine_settingsjson).
For how to run it, see [`tune-machine`](CLI/ConsoleTrainer.md#tune-machine).

Like any benchmark, it needs a trained checkpoint and a quiet machine, so close Rocket League and other GPU programs first.
A full run can take hours, and the command estimates its time after the first trial.

### What it tunes

The command benchmarks one stage, with that stage's own workload and overrides.
It tests one setting at a time, and keeps each winner while it tests the next setting:

| Step | Setting | Values tried | Skipped when |
|---|---|---|---|
| 1 | Performance Cores Only | on, off | the CPU isn't a Windows hybrid CPU |
| 2 | Games | 128 to 2048, within the [limits](#how-many-games-it-tries) | |
| 3 | Collection Threads | automatic, automatic minus 2, physical cores | two values give the same size |
| 4 | Idle Spin Microseconds | 0, 50, 200 | |
| 5 | Micro Batch Size | the batch in 1, 2, 4, and 8 passes | training doesn't use CUDA |
| 6 | Games again | the chosen count and its neighbors | |

### How it decides

The first trial measures 12 iterations.
Later trials measure about 20 seconds' worth, which gives clock speeds time to settle.

Because runs are noisy, each comparison alternates the present value and the candidate.
The candidate must be at least 3% faster in the median.
It must also win all three rounds, or four of five if it lost one of the first three.

For the number of games, the command tries higher counts until they stop getting faster.

At the end, four alternating rounds compare the result with the settings that you started with.
The file changes only if the result still wins.

If a trial stops responding, the command ends it.

### How many games it tries

More games aren't always better, even when they're faster.
An iteration collects a fixed number of steps, so with more games, each game plays fewer of them.
Where a game's share ends, the learner no longer has real rewards to work with, and uses the critic's estimate of the rest.

The command therefore stops at the highest count that still leaves each game enough steps: at least 32, and at least three *GAE lookaheads*.
A lookahead is roughly how far ahead the learner's advantage estimates look:

```text
lookahead = 1 / (1 - gamma × lambda)
```

- `gamma` is the discount on future rewards.
- `lambda` is the setting that balances real rewards against the critic's estimates.

In words: the closer the two settings are to 1, the more steps each game needs.
For example, with a gamma of 0.99 and a lambda of 0.95, a lookahead is about 17 steps, so each game needs about 50.
A 1v1 stage with 100,000 steps per iteration collects 50,000 for each of a game's two cars, which allows about 990 games.

`--max-arenas` replaces this limit.
The lowest count is the stage's number of entropy arena groups.

### What it leaves alone

Some settings are expected to be at least as fast on every machine that supports them, or exist for another reason.
They stay stage settings:

| Setting | Why it isn't tuned |
|---|---|
| TF32 matmul | Expected to be faster on Ampere and newer GPUs, and ignored by older ones. |
| FP16 action picking | Its speed depends mostly on the network, not the machine. |
| Training CUDA graphs | Faster in every [measurement](#training-cuda-graphs). |
| Rollout CUDA graphs | Expected to be faster on any CUDA GPU. Turning them off is for debugging. |
| Fisher Rows Per Chunk | More rows per pass is faster, and 1,024 rows are small next to a microbatch. |
| Fit Micro Batch To Memory | It keeps a microbatch that doesn't fit from failing, so it stays as the stage sets it. |

If one of them causes a memory or driver problem on your machine, you can still set
`Training CUDA Graphs`, `Fit Micro Batch To Memory`, or `Fisher Rows Per Chunk` in the machine file.

## Windows scheduling

Hybrid CPUs have fast performance cores (P-cores) and slower efficiency cores (E-cores).
The thread that runs collection spends most of its time waiting, so Windows can move it to an E-core or slow it down.
In some runs, this roughly halved collection SPS.

To prevent it, keep training on the performance cores:

- For training, set the `Performance Cores Only` [machine setting](CLI/SettingsFiles.md#forge_machine_settingsjson) to `true`.
- For `training-benchmark`, which doesn't read that file, add `--performance-cores`.

Either one restricts the process to the performance cores, turns power throttling off, and sizes the collection pool to match.
The startup log confirms it, for example with `restricted process to 16 CPUs`, `power throttling disabled`,
and `Collection thread pool: 16 worker threads`.

## Microbatch size

A *microbatch* is the number of rows that the GPU processes at once during an update.
No other setting affects update speed as much.
In one test, splitting each epoch into 16 passes cut overall SPS by more than half.

Set `microBatchSize` high, and let `compute.fitMicroBatchToMemory` lower it to what fits, instead of tuning it for each GPU.
The fit aims for three quarters of the free device memory.
The margin matters on Windows: an update that needs more memory than the card has doesn't fail there, but spills into shared system memory and slows down.

To fix a size for one machine, use an [execution setting](Concepts/ModelVersioning.md#execution-settings).

## What our measurements say

This section holds results from RocketForge's own tests.
They show what to expect, but your machine's figures will differ.

As a reference point, ExampleBot trains at about 350,000 steps per second overall on an RTX 4090, and learning alone runs at about 555,000.
That's with its [default networks](AddingABot.md#choose-the-network), its stage's mix of 1v1, 2v2, and 3v3,
500 arenas, 100,000 steps per iteration, and a 25,000-row microbatch.
For what its critic costs, see the [critic architecture tests](Internals/CriticArchitectureValidation.md#what-examplebot-uses).

### Actor size with fixed critics

![One-, two-, and three-million-parameter policy throughput for 1v1 and 3v3](Images/attention-policy-budget.png)

The chart compares policies of different sizes, all with the same critic, in the lean configuration.
The policies use attention to read the car and ball tokens, with the controlled car as the single query.
These runs measured speed, not playing strength.

- **Depth costs more than width.**
  Each added block cost 10-15%, but widening the feed-forward layers by half cost 2-3%.
- **Sizes don't have to be powers of two, but keep them multiples of 32.**
  That also gives each attention head its full 32 channels.
- **Attention between all tokens is far slower.**
  In FP32, one self-attention block in front of a three-block policy cut 3v3 speed to about a fifth.
  Its update ran about six times faster in BF16.
- **The critic counts too.**
  Giving the critic the policy's three-block encoder cost 12.5% in 1v1 and 18% in 3v3.

### Fused layers

LibTorch normally runs a layer as a series of small GPU programs, called *kernels*, one for each operation.
On CUDA, RocketForge replaces common series with one *fused* kernel of its own.
A fused kernel runs a whole encoder block, or several of its steps, and a second one runs the backward pass.

On an RTX 4090 with 200,000 steps per iteration, 500 arenas, and 1v1, fusing gave these speeds:

| Agent | Overall SPS, separate modules | Overall SPS, fused | Learning SPS, separate modules | Learning SPS, fused |
|---|---:|---:|---:|---:|
| Attention | 287,000 | 440,000 | 444,000 | 1,009,000 |
| Dense | 398,000 | 462,000 | 741,000 | 1,023,000 |

You don't need to turn fusing on.
A layer is fused whenever its design allows it:

| Layer | When it's fused |
|---|---|
| Single-query cross-attention block | FP16 or BF16, pre-norm with a residual connection, no key norm, and no output gate. Heads up to 64 channels, and a width up to 512. |
| SwiGLU feed-forward block | Pre-norm with a residual connection. One kernel up to width 160 in FP16 and BF16; otherwise a kernel per step. |
| Token embeddings | FP16 or BF16, when only the self token is read out and updated, and every attention block reads the input tokens with or without the pads. |
| Gated dense layer | A linear layer followed by a layer norm and SwiGLU. |
| Single-query attention read | Any precision, with heads up to 256 channels wide and any number of keys. |

The attention block, the embeddings, and the one-kernel feed-forward block need a GPU with compute capability 8.0.
The others need 7.5.

A layer outside these limits runs as separate LibTorch operations, and one model can mix the two.
The results match within rounding, which the tests check.

To check which kernels run on your GPU, look in the log.
The first use of each kernel on a device logs one line, for example
`Fused CUDA single-query attention on device 0: active (NVIDIA GeForce RTX 4090)`.
If the GPU is too old or the driver rejects a kernel, the line gives the reason, and training uses LibTorch instead.

To build without fused kernels, as the `rlbot` preset does, configure with `-DROCKETFORGE_CUDA_MODEL_KERNELS=OFF`.

### Second derivatives

The Fisher penalty differentiates a gradient, which takes a second backward pass.
On CUDA in FP32, three layers run that pass in one kernel each:

- Layer norm up to width 2,048, with or without its scale and shift.
- The SwiGLU gate, at any width.
- Single-query attention over up to 256 tokens, with heads of up to 256 channels.

Each layer is handled on its own, so any stack of these layers benefits, and other layers keep LibTorch's operators.
The kernels stop at the second derivative: asking for a third in CUDA FP32 throws an error.

[Transfer learning](Features/TransferLearning.md) gains the most, because it runs the penalty on every small optimizer step.
For ExampleBot, these kernels raised it from 144,000 to 181,000 steps per second.
Part of that gain came from running the penalty's sample in one chunk instead of two.

### Training CUDA graphs

[Training graphs](Concepts/Collection.md#captured-training-graphs) record an update's GPU work once and replay it.
They raised learning SPS by a third on a small attention network, and overall SPS by 7-11% with every training feature on.

Some setups can't use them:

- Adagrad and RMSprop can't step inside a graph.
- An add-on might not support graphs.

The update then runs without graphs, and the log names the reason once,
for example `Training CUDA graphs are off because the policy optimizer can't step inside a graph`.

### Cost of training features

An early test with every feature on measured what each one cost:

| Feature | Share of the time |
|---|---|
| Self-imitation | about a third |
| Each extra PPO epoch | about a third |
| Fisher penalty | about 11% |
| Entropy controller | 6% |
| HL-Gauss, Wiener-filtered Adam, a second critic | 2-3% each |

These figures say nothing about playing strength.
Measure that before you turn a feature off for speed.

### Opponents

At 256 arenas on an RTX 4090, a run took a tenth of its samples from games against recent versions, which used 47 arenas.
It ran 6-8% slower than self-play alone.
Static opponents such as Nexto, Element, and Necto cost about the same.

Part of the cost is extra simulation: an opponent arena trains only the learner's cars, so the run needs more steps for the same number of samples.

## Tried and dropped

These ideas looked promising and measured no better, so check here before you try one again:

- **One batched forward pass for all recent versions**, instead of one per version, was slower.
  The versions no longer overlap on their own GPU streams.
- **Inferring static opponents after each group's graph replay**, with one call per version, was slower by about 10% overall than running them inside the graph.
- **Packing more arena groups into each chunk of the entropy probe** gave a quarter of the replays and was no faster.
- **Skipping ball-prediction revalidation** made no measurable change.
