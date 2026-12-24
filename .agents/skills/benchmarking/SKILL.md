---
name: benchmarking
description: Measure RocketForge training speed (SPS) or compare two builds with training-benchmark. Use for any performance measurement, profiling run or claim that a change made training faster or slower.
---

# Benchmarking

[Documentation/PerformanceTesting.md](../../../Documentation/PerformanceTesting.md) explains the method and the tool.
These are the points that make a result wrong without any error:

1. **Build the console trainer first.**
   `build_and_test.ps1` without `-BuildGui` builds only the tests, so the exe can be old or from another branch.
   Build it with `cmake --build --preset build-console` in the x64 developer environment.
1. **Use a trained checkpoint.** A fresh policy rarely touches the ball, so resets dominate the timing.
1. **Point `--checkpoint-path` at the segment's `checkpoints` folder.**
   A numbered checkpoint folder inside it is refused.
1. **Match the real workload.** `--stage-workload` uses the stage's own arenas, steps, batch, microbatch, graphs and TF32,
   so it can't be combined with `--arenas`, `--timesteps` or `--microbatch`.
   A checkpoint trained with fewer team sizes than the stage fails with "Weighted Team Size ... exceeds Agent maxTeamSize";
   benchmark with a checkpoint trained at the stage's team sizes.
1. **Compare like with like.**
   Keep the same checkpoint, seed and settings, alternate the two builds over several runs, and report the range as well as the median.
   Build the baseline from the unchanged commit, for example in a `git worktree`.
1. **Measure on one machine.** Speeds from different machines, including two rented pods of one type, don't compare.

`ForgeConsoleTrainer training-benchmark --help` lists every option.
