# Exact checks

Short training runs are too noisy to show a small change in the learner's numbers.
So a change that must not move training results is checked against recordings instead:
the code replays a recorded update or rollout and compares its tensors and metrics.
CPU comparisons are exact by default.
CUDA checks and the [historical CPU replays](#historical-recordings) have specific rounding allowances.
These checks are opt-in, because the recordings hold model files and aren't in Git.
Without their variables the tests report as skipped.

## The checks

| Check | Test file | What it replays | Variable |
|---|---|---|---|
| Golden update | `ForgeTrainingTests/GoldenUpdate_tests.cpp` | One recorded policy and critic update per learner configuration, on CPU and CUDA | `FORGE_GOLDEN_UPDATE_DIR` |
| Rollout golden | `ForgeTrainingTests/RolloutGolden_tests.cpp` | One recorded rollout's values, bootstrap values, advantages, and critic targets per configuration | `FORGE_ROLLOUT_GOLDEN_DIR` |
| Grid parity | `ForgeTrainingTests/FixedStepCollection_tests.cpp` | Whole collection runs on the rollout grid, iteration by iteration | `FORGE_GRID_PARITY_DIR` |
| Old checkpoint | `ForgeTrainingTests/NetworkSetCheckpoint_tests.cpp` | Converts a copy of a checkpoint saved by an older RocketForge, then loads it through the learner and the inference source | `FORGE_BASELINE_CHECKPOINT` |

The cases are the tests in each file; each recording is named after its case.
The CUDA cases also need `ROCKETFORGE_TEST_GPU=1`.
For the old-checkpoint check, `FORGE_BASELINE_SETUP` names the checkpoint's `training_setup.json` when the test can't find it from the checkpoint folder.

## Record on a new machine

Use a new folder for each LibTorch version.
First copy the cases listed in [Historical recordings](#historical-recordings) into it, keeping their names and directory structure.
Record the remaining goldens at an unchanged commit before changing anything.
A recording made at that commit is the reference for the next change.
Keep the folders outside the repository's tracked files.

```powershell
$env:FORGE_GOLDEN_UPDATE_DIR = "<folder>\golden-update"
$env:FORGE_ROLLOUT_GOLDEN_DIR = "<folder>\rollout-golden"
$env:ROCKETFORGE_TEST_GPU = "1"
$env:FORGE_GOLDEN_RECORD = "1"; $env:FORGE_ROLLOUT_GOLDEN_RECORD = "1"
powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -Filter "GoldenUpdate*:RolloutGolden*"
Remove-Item Env:FORGE_GOLDEN_RECORD, Env:FORGE_ROLLOUT_GOLDEN_RECORD
powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -Filter "GoldenUpdate*:RolloutGolden*"
```

The record run skips the captured CUDA replay, which refuses to run while recording.
The second run must pass with nothing skipped; run it twice to be sure the recordings repeat.
Keep the variables set for every later test run, or the golden tests skip.

`FORGE_GOLDEN_CASES` and `FORGE_ROLLOUT_GOLDEN_CASES` take comma-separated case labels and limit recording to those cases;
the other cases are still checked.

## Historical recordings

The following cases are replay-only, even in record mode.
Keep the originals unchanged.

- Under `FORGE_GOLDEN_UPDATE_DIR`, keep `cpu/ppg-fisher-off` and `cuda/ppg-fisher-off`.
  These folders hold the original CPU and CUDA recordings from before PPG shared the actor update.
  Their metadata calls the case `ppg`.
- Under `FORGE_ROLLOUT_GOLDEN_DIR`, keep `dense` and `decomposed-popart`.
  They contain trajectories from the retired carry-over collector.
  Their first iteration is in raw reward units, so the checks revalue it without a return scale.
  The `fixed-t/` cases are separate recordings.

The update check translates the eleven historical `LossAndEntropy/` names in the expected `report.json` in memory.
It still requires each corresponding `Policy/`, `Critic/`, or `Debug/` value.
New recordings store `libtorch_version` in each `meta.json`.
The version identifies the producer and is excluded from rollout metadata equality.

Only the preceding replay-only cases default to LibTorch 2.9.1 when the version is absent.
Replaying them on 2.13.0 permits the following absolute differences on CPU.
The limits come from replaying the same saved inputs with both libraries.

| Comparison | Maximum absolute difference |
|---|---:|
| PPG policy and critic weights and biases | `2e-8` |
| Adam first and second moments | `1e-8` |
| Policy and critic update magnitudes, relative entropy loss, and auxiliary policy clone KL | `2e-8` |
| Revalued critic predictions, bootstraps, advantages, and targets | `2e-6` |
| Collected action log probabilities compared with the first legacy iteration | `5e-7` |

States, actions, masks, rewards, terminal flags, and shuffle order still match exactly.
The existing comparison of critic outputs across different batch sizes keeps its separate rounding allowance.
Other version pairs receive no extra tolerance.
For a new library version, verify the same inputs on both runtimes before adding any rounding allowance.

## Re-record only on purpose

The checks compare exact values, so a change in floating-point operation order fails them even when it's mathematically equivalent.
For example, fusing Wiener-filtered Adam's two matrix covariance updates into one `addmm` changes their rounding and fails the CPU recording,
so they stay separate operations.

A recording is re-made only when a change is meant to move the numbers, such as a fix or a new default.
Name the case and the reason in the change's description.
A grid-parity recording can't be re-made meaningfully:
it was checked against the vector collector, which no longer exists,
so `FORGE_GRID_PARITY_RECORD=1` only checks that the grid repeats itself.

The learner refactor's notes, in the commit named in [Upgrade to the new learner](../UpgradingToTheNewLearner.md#the-refactor-notes),
record every case, every re-recording and its reason, and the machine each recording came from.
