# AGENTS.md

Guidance for AI coding agents working in this repository.
How RocketForge is used is documented in [Documentation/](Documentation/README.md); read the page for the area you're changing rather than relying on this file for details.
This file holds what the docs don't: how to build and test, and the rules that code changes must follow.

## What this is

RocketForge is a C++ framework for training Rocket League bots with reinforcement learning.
It wraps GigaLearn (the PPO learner) and RocketSim (the simulator),
and has a console trainer, a Qt GUI, and an RLBot runner for playing a trained bot in game.

| Folder | What it holds |
|---|---|
| `ForgeTraining/` | The core library: stages, rewards, observation builders, action parsers, storage, debug rendering. |
| `ForgeTraining/GigaLearn/` | The learner, and `GigaLearnInfer`, the inference-only half that RLBot also links. |
| `ForgeTraining/RLGym/` | RLGymCPP and the simulator layer: one `RocketSim::Arena` API over RocketSim v2 and the optional v3. |
| `ForgeConsoleTrainer/` | The `ForgeConsoleTrainer` CLI. |
| `ForgeGUI/` | The Qt 6 GUI around the same library. |
| `ForgeTrainingTests/` | GoogleTest unit tests. |
| `RLBot/` | The RLBot runner. |
| `Bots/` | Bots, each with an agent and a training plan. Only `ExampleBot` and `PublicBots` are tracked. |
| `tools/` | `setup/` installers, `build/` build and test scripts, `remote/` Docker and R2 sync, `training/` and `rlbot/` utilities. |

Namespaces: `RLGC` (environment), `GGL` (learner), `RocketForge` (orchestration).

## Before writing code

Read [Documentation/CodeStandards.md](Documentation/CodeStandards.md) first, every time.
It covers naming, comments, layout, error handling, tests, and CMake conventions.
When you hand work to a subagent, tell it to read that file too; subagents don't load it on their own.

## Build and test

Windows is the main platform.
Every CMake call on Windows must run inside the x64 Visual Studio 2022 developer environment, or CUDA detection fails.
`tools/build/build_and_test.ps1` sets that up and is the normal way to build:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1            # configure, build, run all tests
powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -Filter X  # tests whose name contains X
powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -CTest     # one process per test, with a timeout
powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -BuildGui  # also build ForgeGUI
```

For a raw CMake call, get `vcvars64.bat` from `tools/build/VsDevEnv.ps1` (`Get-VcvarsPath`) and run CMake after it in the same `cmd /c`.
On Linux, use `tools/build/build_and_test.sh` and the `forge-console-linux` preset.

- Presets: `forge` (console, tests, and the GUI when Qt is found), `rlbot` (the RLBot runner, its own tree), `forge-console-linux`.
  Build presets are listed in `CMakePresets.json`.
- Source files are collected when CMake configures.
  After adding a `.cpp` file or a bot folder, re-configure before building.
- Test files are listed explicitly in `ForgeTrainingTests/CMakeLists.txt`; add new ones there.
- The whole suite takes under half a minute.
  A run that takes minutes is a hung test; `-CTest` names it.
- Tests that need the collision meshes, CUDA, or RocketSim v3 report as skipped when that's missing.
  On a fully set-up machine, nothing should be skipped.
- RocketSim v3 needs Rust and the `ForgeTraining/RLGym/RocketSimV3/upstream` submodule; without them the build is v2-only.
  Never edit files under `RocketSimV3/upstream/`.

## Rules for code changes

These are invariants that aren't obvious from any one file.

**Devices and CUDA**
- Never hard-code `torch::kCUDA`.
  Training uses `LearnerDeviceType::AUTO`, and inference picks its device through `RocketForge::ResolveInferenceUseGPU`.
- A CPU-only libtorch builds without a CUDA toolkit.
  Keep every CUDA-only include behind `RG_CUDA_SUPPORT`.
- The libtorch version is shared by the Windows build and the Docker image (`Dockerfile`); change them together.

**Rewards**
- The reward cache (`ForgeTraining/src/Rewards/RewardCache.h`) is absent during RLBot play and offline analysis.
  Reward code must work without it.
- Owners of multi-part rewards (`RLGC::MultiPartReward`) must be created with `std::make_shared`.
  Declare a reward's own parts as `PartIndex`, never `enum Part`, which hides `Part()`.
  Prefer one multi-part reward over separate `_Cont` and `_Event` reward classes.
- Reward, stage, and agent names are persisted:
  they feed each segment's `setup_hash`, the critic heads, and saved adaptive weights.
  Renaming one splits existing models off into new segments; use `RewardPart::nameOverride` to keep an existing name.

**Serialization**
- Settings, config, and metadata types serialize through `GGL::JsonArchive` (`GigaLearnInfer/JsonArchive.h`):
  one `Serialize(GGL::JsonArchive&)` member per type, free `SerializeFields` overloads for types you can't change,
  and `GGL::EnumNames<E>` for enums.
  Don't write paired `ToJson` and `FromJson` functions.
- `RewardCategory` has two name tables on purpose, one for `training_setup.json` and one for reward-analysis output.
  Don't merge them.

**Simulation**
- Reach the collision meshes through `RocketSim::CollisionMeshesFolder()`, never a hard-coded path.
- Each arena names its engine.
  Work that needs an engine that wasn't built fails with the reason; it never falls back to the other engine.

**Console trainer**
- Each command's `--help` text is repeated in its section of `Documentation/CLI/ConsoleTrainer.md`; change both together.
- The CLI never writes `forge_app_state.json`; only the GUI does.
- Exit codes are 0 for success, 1 for a runtime failure, and 2 for usage or validation errors.

## Bots

`Bots/*/` is ignored except `ExampleBot` and `PublicBots`, so other bots in a checkout are someone's private work.
Never commit model files (`.lt`), and don't name bots that aren't in the repository in committed code, docs, or commit messages.
Use `ExampleBot` for examples.
A new bot starts from `ForgeConsoleTrainer create-bot <Name>`; see [Adding a bot](Documentation/AddingABot.md).

## Documentation

When a change alters behaviour that a page in `Documentation/` describes, update that page in the same change.
Write docs and comments one sentence or clause per line, as [CodeStandards.md](Documentation/CodeStandards.md#line-breaks-in-multi-line-text) describes.

## Reviews

Every code review checks the comments in the changed code against the Comments section of `CodeStandards.md`:
each comment should explain a non-obvious why, an invariant, or outside context,
and be written for the code as it will be read later, not for the change that added it.
When a review is handed to subagents, make this check part of their instructions.

A change to `ForgeGUI` (widgets, layouts, dialogs, `theme.qss`) also needs a visual check.
The GUI widget test exes render real widgets offscreen with the real theme, at 1280x800 and 1800x1000:
run `ForgeTrainingDashboardTests.exe <output folder>`, or `ForgeModelBenchmarkPickerTests.exe` with `FORGE_BENCHMARK_RENDER_DIR` set,
with `QT_QPA_PLATFORM=offscreen`.
Look at the PNGs for clipped text, squashed controls, unthemed backgrounds, and overlap.
UI that no render shows needs a render added in the same change.
Passing widget tests don't replace this check.
