---
name: rocketforge-precommit
description: Build, test and review a RocketForge change before committing it. Use before any commit, when asked to build or run the tests, and after finishing a change that hasn't been verified yet.
---

# Pre-commit check

[AGENTS.md](../../../AGENTS.md) holds the rules: "Build and test" and "Before each commit".
This skill is the order to carry them out in.

## 1. See what changed

Read `git status` and the diff. These decide how you build:

| Change | Also do |
|---|---|
| New `.cpp` file or bot folder | Configure again (no `-SkipConfig`). |
| New test file | Add it to `ForgeTrainingTests/CMakeLists.txt`, and configure again. |
| Anything under `ForgeGUI/` | Add `-BuildGui`, run the GUI widget tests, and follow [gui-snapshots](../gui-snapshots/SKILL.md). |
| Anything under `RLBot/` | Build the `rlbot` preset. |
| A bot with its own test exe | Build and run that exe through CTest. |

## 2. Check test coverage

New or changed behaviour with branching, state or math needs a test, and a bug fix needs a regression test.
Renames, comments, formatting and thin wrappers don't.
Put a test in the `<Area>_tests.cpp` that covers the class, or in a new one.
A test that needs something a machine may lack starts with the matching guard from `ForgeTrainingTests/TestSupport.h`
(`ROCKETFORGE_REQUIRE_ROCKETSIM`, `_COLLISION_MESHES`, `_DROPSHOT_MESHES`, `_ENGINE`, `_CUDA`).

## 3. Review the diff

Follow steps 1 to 3 of "Before each commit" in AGENTS.md (format, layout check, read the diff).

## 4. Build and run the tests

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -All
```

Add `-SkipConfig` when no source files were added, and `-BuildGui` for GUI changes.
`-Filter <text>` runs a subset while working, and `-CTest` names a hung test.
A test that fails only in a sharded run is rerun with `-Shards 1` before you treat it as a regression.
On Linux, use `tools/build/build_and_test.sh`.

Extra builds, inside the x64 developer environment:

```powershell
. .\tools\build\VsDevEnv.ps1
$vcvars = Get-VcvarsPath

# GUI widget tests, after a -BuildGui run
cmd /c "`"$vcvars`" >nul && cmake --build out/build/forge --target ForgeModelBenchmarkPickerTests ForgeModelBenchmarkSavedResultsTests ForgeTrainingDashboardTests && ctest --preset tests -R GUI"

# RLBot
cmd /c "`"$vcvars`" >nul && cmake --preset rlbot && cmake --build --preset build-rlbot"
```

## 5. Report

State whether the build succeeded, the passed, failed and skipped counts,
the reason for each skip that your change could affect, and which extra checks ran.
Skips for missing collision meshes, CUDA or an unbuilt engine are gaps in the machine, not regressions.
End with "ready to commit" or "not ready" and why.
