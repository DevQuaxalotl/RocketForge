# AGENTS.md

Guidance for AI coding agents working in this repository.
How RocketForge is used is documented in [Documentation/](Documentation/README.md); read the page for the area you're changing rather than relying on this file for details.
This file holds what the docs don't: how to build and test, and the rules that code changes must follow.

## What this is

RocketForge is a C++ framework for training Rocket League bots with reinforcement learning.
It builds on GigaLearn (the PPO learner it grew from) and RocketSim (the simulator),
and has a console trainer, a Qt GUI, and an RLBot runner for playing a trained bot in game.

| Folder | What it holds |
|---|---|
| `ForgeTraining/` | The core library: stages, rewards, observation builders, action parsers, storage, debug rendering. |
| `ForgeTraining/Learner/` | The learner (`RocketForgeLearner`), and in `Inference/` the inference-only half (`RocketForgeInference`) that RLBot also links. |
| `ForgeTraining/ThirdParty/` | Vendored libraries, such as nlohmann/json. |
| `ForgeTraining/RLGym/` | RLGymCPP and the simulator layer: one `RocketSim::Arena` API over RocketSim v2 and v3; v3 is the default for training and builds only with Rust. |
| `ForgeConsoleTrainer/` | The `ForgeConsoleTrainer` CLI. |
| `ForgeGUI/` | The Qt 6 GUI around the same library. |
| `ForgeTrainingTests/` | GoogleTest unit tests. |
| `RLBot/` | The RLBot runner. |
| `Bots/` | Bots, each with an agent and a training plan. Only `ExampleBot` and `PublicBots` are tracked. |
| `Sims/` | Simulation engines beyond RocketSim. Only the adapters for RocketGPU and catSim are tracked, without the simulators; a user's own folders are ignored by git. |
| `tools/` | `setup/` installers, `build/` build and test scripts, `remote/` Docker and R2 sync, `training/` and `rlbot/` utilities. |

Namespaces: `RLGC` (environment), `RocketForge` (the learner and orchestration).

## Skills

Step-by-step procedures for recurring work are in `.agents/skills/`, one folder each, in the [Agent Skills](https://agentskills.io) format.
If your tool doesn't load them by itself, open the `SKILL.md` when its task comes up, and give a subagent the path.

| Skill | Use it |
|---|---|
| [rocketforge-precommit](.agents/skills/rocketforge-precommit/SKILL.md) | Before a commit, or to build and test a change. |
| [gui-snapshots](.agents/skills/gui-snapshots/SKILL.md) | After or while reviewing a `ForgeGUI` change. |
| [benchmarking](.agents/skills/benchmarking/SKILL.md) | To measure training speed or compare two builds. |
| [analyze-wandb-run](.agents/skills/analyze-wandb-run/SKILL.md) | To inspect a Weights & Biases run. |
| [manage-training-run](.agents/skills/manage-training-run/SKILL.md) | To look after a training run while the user is away. |

## Before writing code

Read [Documentation/CodeStandards.md](Documentation/CodeStandards.md) first, every time.
It covers naming, comments, layout, error handling, tests, and CMake conventions.
Its rule index lists every rule in one line with a key such as `SPACE-1`;
read the index, then the sections for the code you're changing, and cite rules by key in reviews.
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
On Linux, use `tools/build/build_and_test.sh` and the `forge-console-linux` preset; add `--gui` for the `forge-gui-linux` preset, which also builds ForgeGUI and runs its offscreen tests.

- Presets: `forge` (console, tests, and the GUI when Qt is found), `rlbot` (the RLBot runner, its own tree), `forge-console-linux`, `forge-gui-linux`.
  Build presets are listed in `CMakePresets.json`.
- Source files are collected when CMake configures.
  After adding a `.cpp` file or a bot folder, re-configure before building.
- Test files are listed explicitly in `ForgeTrainingTests/CMakeLists.txt`; add new ones there.
- The script builds only the tests unless you pass `-BuildGui`, so `ForgeConsoleTrainer.exe` may be old or from another branch.
  Build it (`cmake --build --preset build-console`) before you run a CLI command or a script that uses it,
  above all one that writes saves: branches can differ in save format.
- The script runs the suite as four parallel processes and skips the `GoldenUpdate` and `ParamTestRun` suites, which take about a third of the run.
  `-All` includes them, and `-Shards 1` runs one process.
  A run that takes much longer is a hung test; `-CTest` names it.
- Tests that need the collision meshes, CUDA, or RocketSim v3 report as skipped when that's missing.
  On a fully set-up machine, nothing should be skipped.
- RocketSim v3 needs Rust and the `ForgeTraining/RLGym/RocketSimV3/upstream` submodule; without them the build is v2-only, and ExampleBot, which trains on v3, can't train.
  Never edit files under `RocketSimV3/upstream/`.

## Rules for code changes

These are invariants that aren't obvious from any one file.

**Devices and CUDA**
- Never hard-code `torch::kCUDA`.
  Training uses `LearnerDeviceType::AUTO`, and inference picks its device through `RocketForge::ResolveInferenceUseGPU`.
- A CPU-only libtorch builds without a CUDA toolkit.
  Keep every CUDA-only include behind `RG_CUDA_SUPPORT`.
- The libtorch version is shared by the Windows build and the Docker image (`Dockerfile`); change them together.

**Bot-specific code**
- RocketForge holds what many bots could use; what describes how one bot plays or trains stays in that bot's folder.
  A network layout for one bot is a custom encoder (`REGISTER_ENCODER`, [Custom encoders](Documentation/Features/CustomEncoders.md)), not a new option on the stock encoder,
  and its kernels build from the bot's folder with `rocketforge_add_cuda_kernels`.
  A loss or auxiliary task for one bot, with any labels it records in collection, rewards it adds and any change it makes to the advantages,
  is a training add-on (`REGISTER_TRAINING_ADDON`, [Training add-ons](Documentation/Features/TrainingAddOns.md)), not a new learner option.
  So is a policy loss or a critic that replaces the built-in one, or a whole training algorithm
  ([Custom training algorithms](Documentation/Features/CustomAlgorithms.md)), and one bot's optimizer is a custom optimizer
  (`REGISTER_OPTIMIZER`, [Custom optimizers](Documentation/Features/CustomOptimizers.md)).
- Headers a bot's encoder or kernels may include live under `Inference/src/public/`: `RocketForgeInference/Networks/` for C++, with encoders in `Encoders/` and the layers they're built from in `Layers/`,
  and `RocketForgeInference/Kernels/` for `.cuh` and the kernel support check.
- The source export names the inference files it packages one by one (`InferenceRuntimeExport.cpp`); add a new inference file there.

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
- Settings, config, and metadata types serialize through `RocketForge::JsonArchive` (`RocketForgeInference/Core/JsonArchive.h`):
  one `Serialize(RocketForge::JsonArchive&)` member per type, free `SerializeFields` overloads for types you can't change,
  and `RocketForge::EnumNames<E>` for enums.
  Don't write paired `ToJson` and `FromJson` functions.
- The save format number counts public releases; a change between releases raises only its dev revision (CodeStandards.md, DESIGN-8).
- `RewardCategory` has two name tables on purpose, one for `training_setup.json` and one for reward-analysis output.
  Don't merge them.

**Simulation**
- Reach the collision meshes through `RocketSim::CollisionMeshesFolder()`, never a hard-coded path.
- Each arena names its engine.
  Work that needs an engine that wasn't built fails with the reason; it never falls back to the other engine.
- RocketForge ships RocketSim v2 and v3.
  Any other simulator is an added engine (`REGISTER_SIM_ENGINE`, [Custom simulators](Documentation/Features/CustomSimulators.md)) in `Sims/` or a bot's folder,
  not a new backend in the `Sim` library.
- Engine ids are persisted as engine versions and feed the setup hash.
  2 and 3 are RocketSim; an added engine's id is 100 or more.
  100 to 999 are for adapters tracked in `Sims/` (100 RocketGPU, 101 catSim); a user's own engine takes 1000 or more.
  Code that needs something of an engine reads a property the engine declares (`RocketSim::EngineInfo`) instead of testing for an engine by id.
  The few checks for v2's older behaviour give every other engine the general path.
- Never commit a simulator's source or game data under `Sims/`: each adapter's `upstream/` and `Sims/CatSim/data/` stay ignored.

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

A change that must not move the learner's training numbers is checked with the opt-in [exact checks](Documentation/Internals/ExactChecks.md);
record their goldens at the unchanged commit before you start.

## Before each commit

Review your own diff against `CodeStandards.md` before every commit, not only before a merge.
`<base>` below is the commit your work started from.

1. Run `python tools/build/readability/format_changed.py <base>`, which formats only the code lines you changed.
1. Run `python tools/build/readability/check_layout.py <base>` and fix what it lists in your changes:
   missing blank lines around blocks and wrapped declarations, comments touching code, and public functions without a contract comment.
1. Read the diff (`git diff <base>`) as a reviewer would, checking it against the rules a script can't judge:
   - names (CodeStandards.md, Naming conventions);
   - the comment check in [Reviews](#reviews);
   - steps separated by blank lines, with lines that do the same job kept together (SPACE-1);
   - no bare literal arguments;
   - error handling and exit codes;
   - no leftover debug code;
   - docs updated with any behaviour change.
1. Build and run all the tests (`tools/build/build_and_test.ps1 -All`), and render the GUI for a `ForgeGUI` change.

A pass that only reformats or re-spaces code is checked with `python tools/build/readability/verify_tokens.py --base <base>`,
which fails if anything but layout changed.

## Reviews

Every code review checks the comments in the changed code against the Comments section of `CodeStandards.md`:
each comment should explain a non-obvious why, an invariant, or outside context, or summarize logic that takes time to parse,
and be written for the code as it will be read later, not for the change that added it.
Also look for complicated logic that has no comment (CMT-7).
When a review is handed to subagents, make this check part of their instructions.

A change to `ForgeGUI` (widgets, layouts, dialogs, `theme.qss`) also needs a visual check.
The GUI widget test exes render real widgets offscreen with the real theme,
the main window at its minimum size of 1744x840 and at 1800x1000:
run `ForgeTrainingDashboardTests.exe <output folder>`, or `ForgeModelBenchmarkPickerTests.exe` with `FORGE_BENCHMARK_RENDER_DIR` set,
with `QT_QPA_PLATFORM=offscreen`.
Look at the PNGs for clipped text, squashed controls, unthemed backgrounds, and overlap.
UI that no render shows needs a render added in the same change.
Passing widget tests don't replace this check.
