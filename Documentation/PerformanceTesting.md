# Performance testing

This page shows you how to measure training speed (steps per second, SPS) reliably, how to find where the time goes,
and what RocketForge's own measurements say about networks and features.
Everything here uses `ForgeConsoleTrainer training-benchmark`.

## Use a trained baseline

Benchmark against a trained policy, never a fresh one.
A fresh policy rarely touches the ball, so episodes are short and resets dominate the timing.
Train a stage (such as ExampleBot's `example-basic-score`) for roughly 50-100M steps first;
after that, episodes run about 900-1300 steps and the step cost matches real training.
Keep that build as your reference.

`--checkpoint-path` takes the segment's `checkpoints` folder, not a numbered checkpoint folder inside it.

## Running the benchmark

Build with the `build-console` preset (configure preset `forge`), and run from the repo root (the checkpoint path is relative to it):

```
out\build\forge\ForgeConsoleTrainer.exe training-benchmark --agent example-agent --stage example-basic-score --stage-workload --warmup-iterations 3 --iterations 4 --checkpoint-path Bots\ExampleBot\ExampleAgent\Models\PerfTesting\segments\v1.00_example-basic-score\checkpoints
```

`--stage-workload` measures the stage at the size it trains.
Leave it out to choose `--arenas`, `--timesteps` and `--microbatch` yourself.
`--warmup-iterations 3` drops the first iterations from the summary,
because every arena starts fresh and episode length is still ramping up.
Read the `Steady state` line: overall, collection and consumption SPS.
The lines under it split consumption into its phases.
`Learn Shuffle Add-Ons` is mainly the entropy controller's measurement, `Learn Batch Add-Ons` the Fisher penalty,
and `Learn Optimizer Measurement` what the Wiener filter measures.
Add `--phase-timers` when you compare phases: it waits for the GPU around each one, so each phase's time is its own, at some cost to overall speed.

| To measure | Do this |
|---|---|
| A preset's settings | Add `--preset <name>`, which takes the `parameterOverrides` of that preset's queue entry for the stage. |
| One changed setting | Add `--override "Training/Self Imitation=true"`, which wins over the stage and the preset. |
| [Execution settings](Concepts/ModelVersioning.md#execution-settings) | Add `--exec "Environment/Games=512"` to a `--stage-workload` run. |
| The networks alone | Add `--lean`, which trains one main critic with Adam and turns the training add-ons off. |
| What CUDA graphs gain | Without `--stage-workload`, compare with `--no-training-graphs` or `--no-rollout-graphs`; with it, use `--exec "Training/Training CUDA Graphs=false"`. The run prints how many updates replayed, and zero means it trained without graphs. |
| 3v3 speed | Use a 3v3 stage. The same network in 1v1 collects only two player steps per arena step. |

Static opponents are off unless `--static-opponents` names them, and recent ones unless you add [`--recent-opponents`](#recent-opponents).
`--json <path>` saves the figures for a script to read.

## Comparing two builds

Run-to-run noise is large: overall SPS varied about 7% across three back-to-back runs, and pinned runs have spread about 17%.
Runs against a recorded baseline can't resolve a gain of a few percent, so interleave them:

1. Copy the pre-change build's runtime folder aside as arm A, then rebuild as arm B.
2. Run A B A B A B A B (four per arm), one at a time, with nothing else CPU-heavy running.
3. Compare the arm means of the `Steady state` line.

Use collection SPS as the primary metric for collection-side changes;
consumption SPS is the noisy one and drags overall SPS with it.
Keep a change only when it shows a measured benefit.

## Finding where time goes

Use the Visual Studio profiler, or temporary scoped timers around the sections in question.
Never commit the timers; remove them once you have your measurements.

## Recent opponents

`--recent-opponents` reads versions from `<build>/recent_policy_versions/v1.00_<timesteps>/`,
each holding a `POLICY.lt` and a `STATS.json`.
Four versions are enough.
Copy them from a real run of the same agent: the `policy_compatibility` in `STATS.json` must match the running trainer exactly,
and the trainer may delete the folder of a version that doesn't.
The benchmark uses the versions of the checkpoint's segment and its recorded ancestors, and exits before collection when none fits.

`--recent-sampling`, `--recent-cohort` and `--recent-rotation` choose how versions are drawn, how many slots there are and how often one rotates.
To compare two of them, keep the checkpoint, versions, seed and sample target the same,
and read the versions and goals the run reports beside collection SPS.

## Choosing a machine's settings

`ForgeConsoleTrainer tune-machine` finds the fastest values of the settings whose best value depends on the machine,
and writes them to [`forge_machine_settings.json`](CLI/SettingsFiles.md#forge_machine_settingsjson).
Its options are in the [console guide](CLI/ConsoleTrainer.md#tune-machine).
Like any benchmark here, it needs a trained checkpoint and a quiet machine, so close Rocket League and other GPU programs first.

It benchmarks one stage, with that stage's own workload and overrides, and tests one setting at a time, carrying each winner forward:

| Step | Setting | Values tried | Skipped when |
|---|---|---|---|
| 1 | Performance Cores Only | on, off | the CPU isn't a Windows hybrid CPU |
| 2 | Games | 128 to 2048, from the stage's entropy arena groups up to the limit below | |
| 3 | Collection Threads | automatic, automatic minus 2, physical cores | two values give the same size |
| 4 | Idle Spin Microseconds | 0, 50, 200 | |
| 5 | Micro Batch Size | the batch in 1, 2, 4 and 8 passes | training doesn't use CUDA |
| 6 | Games again | the chosen count and its neighbours | |

The first trial measures 12 iterations, and later ones about 20 seconds' worth, which gives clock speeds time to settle.
Runs are noisy, so each comparison alternates the current value and the candidate,
and a candidate wins only when it's at least 3% faster in the median and won all of three rounds, or four of five.
Arena counts are climbed upward until they stop getting faster.
More arenas cut each one's share of an iteration shorter, and past each cut GAE uses the critic's estimate in place of rewards,
so the highest count tried leaves each arena at least three GAE lookaheads of steps, and at least 32.
A lookahead is 1 / (1 - gamma × lambda) steps; `--max-arenas` replaces the limit.
At the end, four alternating rounds compare the result with the starting settings, and the file changes only if the result still wins.
A trial that hangs is stopped.
A full run can take hours; the command estimates its time after the first trial.

These settings aren't tuned, because they should be at least as fast on every machine that supports them.
They stay stage settings.

| Setting | Why |
|---|---|
| TF32 matmul | Expected to be faster on Ampere and newer GPUs, and ignored by older ones. |
| FP16 action picking | Its speed depends mostly on the network, not the machine. |
| Training CUDA graphs | Faster in every [measurement](#training-cuda-graphs). |
| Rollout CUDA graphs | Expected to be faster on any CUDA GPU; turning them off is for debugging. |
| Fisher Rows Per Chunk | More rows per pass is faster, and 1,024 rows are small next to a microbatch. |
| Fit Micro Batch To Memory | It keeps a microbatch that doesn't fit from failing, so it stays as the stage sets it. |

The machine file still accepts `Training CUDA Graphs`, `Fit Micro Batch To Memory` and `Fisher Rows Per Chunk`,
as a way around a memory or driver problem.

## Windows scheduling

On hybrid CPUs (P-cores plus E-cores) Windows can demote the mostly-waiting collection thread to an E-core or throttle it,
which in some runs roughly halved collection SPS.
Set the `Performance Cores Only` [machine setting](CLI/SettingsFiles.md#forge_machine_settingsjson) to `true` for training.
`training-benchmark` doesn't read that file, so pass it `--performance-cores`.
Either one restricts the process to the performance cores, disables power throttling, and sizes the collection pool to match.
The startup log confirms it with `restricted process to 16 CPUs`, `power throttling disabled` and `Collection thread pool: 16 worker threads`.

## Microbatch size

The microbatch is the largest single lever on update speed:
in one test, splitting each epoch into 16 passes cut overall SPS by more than half.
Set `microBatchSize` high and let `compute.fitMicroBatchToMemory` lower it to what fits, rather than tuning it per GPU.
It aims for three quarters of the free device memory,
because on Windows an update that needs more memory than the card has spills into shared system memory and slows down instead of failing.
To fix a size for one machine, use an [execution setting](Concepts/ModelVersioning.md#execution-settings).

## What our measurements say

ExampleBot's [default networks](AddingABot.md#choose-the-network), with its stage's mix of 1v1, 2v2 and 3v3 at 500 arenas,
100,000 steps per iteration and a 25,000-row microbatch, train at about 350,000 steps per second overall on an RTX 4090,
with learning alone at about 555,000.
The [critic architecture tests](Internals/CriticArchitectureValidation.md#what-examplebot-uses) measure what its critic costs.

### Sizing the actor with fixed critics

![One-, two- and three-million-parameter policy throughput for 1v1 and 3v3](Images/attention-policy-budget.png)

The chart compares attention policies that read the car and ball tokens with the controlled car as the single query,
all with the same critic, in the lean configuration.
These runs measured speed, not playing strength.

- **Depth costs more than width.**
  Each added block cost 10–15%, while widening the feed-forward layers by half cost 2–3%.
- **Sizes don't have to be powers of two, but keep them multiples of 32.**
  That also gives each attention head its full 32 channels.
- **Attention between all tokens is far slower.**
  In FP32, one self-attention block in front of a three-block policy cut 3v3 speed to about a fifth.
  Its update ran about six times faster in BF16.
- **The critic counts too.**
  Giving the critic the policy's three-block encoder cost 12.5% in 1v1 and 18% in 3v3.

### Fused layers

On CUDA, RocketForge runs common layers in kernels of its own instead of one LibTorch kernel per operation.
A fused layer runs a whole encoder block, or several of its steps, in one kernel per direction.

| Layer | When it's fused |
|---|---|
| Single-query cross-attention block | FP16 or BF16, pre-norm with a residual connection, no key norm and no output gate. |
| SwiGLU feed-forward block | Pre-norm with a residual connection. One kernel up to width 160 in FP16 and BF16; otherwise a kernel per step. |
| Token embeddings | FP16 or BF16, when only the self token is read out and updated, and every attention block reads the input tokens with or without the pads. |
| Gated dense layer | A linear layer followed by a layer norm and SwiGLU. |
| Single-query attention read | Any precision, with heads up to 256 channels wide and any number of keys. |

The attention block, embedding and one-kernel feed-forward layers need compute capability 8.0, and the others 7.5.
A layer outside these limits runs as separate LibTorch operations, and one model can mix the two.
Results match those operations within rounding, which the tests check.

On an RTX 4090 with 200,000 steps per iteration, 500 arenas and 1v1:

| Agent | Overall SPS, separate modules | Overall SPS, fused | Learning SPS, separate modules | Learning SPS, fused |
|---|---:|---:|---:|---:|
| Attention | 287,000 | 440,000 | 444,000 | 1,009,000 |
| Dense | 398,000 | 462,000 | 741,000 | 1,023,000 |

On each device, the first call checks that the kernels load and logs one line per kernel, for example
`Fused CUDA single-query attention on device 0: active (NVIDIA GeForce RTX 4090)`.
An older GPU, a driver that rejects them, or a CPU-only build logs why and uses LibTorch instead.
Configure with `-DROCKETFORGE_CUDA_MODEL_KERNELS=OFF` to build without them, as the `rlbot` preset does.

### Second derivatives

The Fisher penalty differentiates a gradient.
On CUDA in FP32, three layers run that second backward pass in one kernel each:

- layer norm up to width 2,048, with or without its scale and shift;
- the SwiGLU gate, at any width;
- single-query attention over up to 256 tokens, with heads of up to 256 channels.

They work layer by layer, so any stack of these blocks gets them, and other layers keep LibTorch's operators.
The kernels stop at the second derivative: asking for a third in CUDA FP32 throws.
They took ExampleBot's [transfer learning](Features/TransferLearning.md), which runs the penalty on every small optimizer step, from 144,000 to 181,000 steps per second,
part of which came from running the penalty's sample in one chunk instead of two.

### Training CUDA graphs

[Training graphs](Concepts/Collection.md#captured-training-graphs) raised learning SPS by a third on a small attention network,
and overall SPS by 7–11% with every training feature on.
An optimizer that can't step inside a graph, Adagrad or RMSprop, keeps an update without them, and so does an add-on that doesn't support them.
The log names the reason once, for example `Training CUDA graphs are off because the policy optimizer can't step inside a graph`.

### Cost of training features

Self-imitation and each extra PPO epoch are the expensive features: either took about a third of the time in an early full-feature test.
There the Fisher penalty cost about 11%, the entropy controller 6%, and HL-Gauss, Wiener-filtered Adam and a second critic 2–3% each.
Measure playing strength before you turn a feature off for speed.

### Opponents

At 256 arenas on an RTX 4090, taking a tenth of the samples from games against recent versions, which used 47 arenas,
ran 6–8% slower than self-play alone.
Static opponents such as Nexto, Element and Necto cost about the same.
Part of that is collecting more steps, since an opponent arena trains only the learner's cars.

## Tried and dropped

These looked promising and measured no better, so check here before trying one again:

- **One batched forward for all recent versions**, instead of one per version: slower, because the versions no longer overlap on their own GPU streams.
- **Inferring static opponents after each group's graph replay**, one call per version: slower by about 10% overall than running them inside the graph.
- **Packing more arena groups into each chunk of the entropy probe**: a quarter of the replays, and no faster.
- **Skipping ball-prediction revalidation**: no measurable change.
