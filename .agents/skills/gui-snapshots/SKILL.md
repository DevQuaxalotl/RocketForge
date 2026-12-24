---
name: gui-snapshots
description: Render RocketForge's Qt GUI offscreen to PNGs and look at them, without launching or driving the real app. Use after any change to ForgeGUI widgets, layouts, dialogs or theme.qss, during every review of a GUI feature, and whenever the user reports something that looks wrong (clipped text, squashed buttons, wrong colors, overlap).
---

# GUI snapshots

The GUI widget test exes can save offscreen renders of real widgets with the real theme (`theme.qss`).
This is the way to see the GUI. It never launches `ForgeGUI.exe` and never touches the mouse, keyboard or UI Automation,
so it needs no permission. Driving the real GUI still needs the user's OK every time.

## 1. Build the test exe

`build_and_test.ps1 -BuildGui` does not build the widget test exes. Build them in the x64 VS2022 dev environment:

```powershell
$bat = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
$bat = Join-Path $bat "VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$bat`" >nul 2>&1 && cmake --build out/build/forge --target ForgeTrainingDashboardTests ForgeModelBenchmarkPickerTests ForgeModelBenchmarkSavedResultsTests"
```

Build only the target you need.

## 2. Render

Put the output folder in a temporary folder, never in the repo.

| Exe | How to request renders | What it saves |
|---|---|---|
| `ForgeTrainingDashboardTests.exe` | Pass the output folder as the first argument | Dashboard, training and parameter testing tabs, mostly at 1280x800 and 1800x1000, plus dialogs and rows such as machine settings and transfer learning |
| `ForgeModelBenchmarkPickerTests.exe` | Set the `FORGE_BENCHMARK_RENDER_DIR` environment variable | Model Benchmark widget, test setup dialog, and running state |
| `ForgeModelBenchmarkSavedResultsTests.exe` | Pass the output folder as the first argument | Saved results, result tables and the save comparison dialog |

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
$exe = Get-ChildItem out/build/forge -Recurse -Filter ForgeTrainingDashboardTests.exe | Select-Object -First 1
Push-Location $exe.DirectoryName; & $exe.FullName "$env:TEMP\forge-snapshots"; "exit $LASTEXITCODE"; Pop-Location
```

The render pass runs after all the checks, so a failing check means no PNGs. Fix the check first.

## 3. Look

Open and look at every PNG for the area you changed.
If your model can't view images, say so and ask the user to look at them. Check both sizes. Look for:

- clipped or hidden text, especially values in spin boxes and combo boxes;
- buttons squashed below their icon or label (a `QPushButton#name` rule in `theme.qss` does not style a `QToolButton` with that name);
- unthemed light backgrounds: `QScrollArea::setWidget` turns on background fill for the inner widget, so it needs a dark rule in `theme.qss`;
- overlapping widgets, wrapped labels, and rows that do not line up with their neighbours;
- empty space or scrollbars that a resize should not cause.

When something looks wrong, render the same view before your change, so you know whether your change caused it.

## 4. Cover new UI

When a change adds or reshapes a tab, row type or dialog that no render shows, add a scene to `Snapshots()` in
`ForgeGUI/tests/TrainingDashboard_tests.cpp` (or the benchmark tests' render block) in the same change.

- Build the window with the test's fixtures, such as `PresetFixture` and `MakePresetWindow`, so nothing writes outside a temp folder.
- Fill it with realistic values. Long names and large numbers (`1.50B`) are what clip.
- Show the expanded state of collapsible rows.
- Grab a dialog with `dialog->grab()` without calling `exec()`.

## Limits

- Offscreen renders do not show hover or focus states, tooltips, or open popups and menus.
- Mnemonic `&` can render as `_` in group titles.
- Fonts come from `%WINDIR%\Fonts`, which the test mains set up.
- The agent combo lists every agent registered in the checkout, private bots included.
  Do not commit renders or send them outside this machine without checking that they show no private bot names.
- An offscreen render cannot replace the user's own check of how the GUI behaves. It catches layout and theme problems only.
