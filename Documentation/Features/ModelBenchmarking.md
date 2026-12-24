# Model benchmarking

Model benchmarking plays models against each other in the simulator and ranks them on the skill tracker's MMR scale.
Use it to check whether a new segment beats the last one,
or how your bot compares with public bots such as Nexto.

This page shows you how to run a benchmark in ForgeGUI, read and reuse its results, and run the same benchmark from the console.

## The MMR scale

The benchmark fits all selected models together from weighted game results,
using the same Gaussian performance model and initial uncertainty as skill testing.
The overall ranking sets the lowest-rated model to zero.
For two well-established ratings, a 10-point lead predicts a 51.44% win rate and a 100-point lead predicts 64.09%.
At an even matchup, the Gaussian curve has the same slope as the 400-point logistic Elo curve that earlier benchmarks used.
At a 400-point lead it predicts 92.55%, where Elo predicts 90.91%.

The benchmark always uses the skill tracker's default settings, whatever a stage sets,
so every benchmark rates on one scale.
A stage that changes `beta` or `initialSigma` gets skill-test ratings that aren't on the benchmark's scale.

A lopsided matchup measures little:
a record with almost no losses shows that one model is much stronger, not by how much.
The initial uncertainty keeps the gap finite (a 100–0 record gives about 787 MMR, 1,000–0 about 970),
so read the range, not the point value.

The overall ranking weights each pair's games so that a pair playing several team sizes doesn't count several times,
while each team size's own ranking counts every game of that size.
With less evidence per pair, the overall ranking is pulled toward the middle slightly more; that difference is by design.

Version 2 of the MMR scale multiplies the earlier Gaussian MMR gaps and uncertainty widths by 1.306797.
New exports name their scale in the Summary worksheet, under `MMR Scale Version`.
An exported workbook keeps the values it was written with,
but opening a comparison or importing a workbook rebuilds the ranking from its stored games.
Only earlier Gaussian MMR values convert by that multiplier;
for an earlier logistic Elo benchmark, rebuild the ranking from its game records.

The Summary worksheet also holds the ids of the [simulators](SimulationEngines.md) the games were played in, under `Simulator IDs`.
Importing an older workbook without ids that names a simulator this program doesn't have is refused.

## Key terms

- **Library:** a database file that holds your benchmark results and presets.
  Every game you play is stored there, and later runs reuse those games instead of playing them again.
  You can keep separate libraries for separate projects.
- **Comparison set:** the models in a benchmark, with a role for each one.
  A *preset* is a comparison set and its test setup, saved by name in the library.
- **Role:** what a model does in the next run.
  - **Target** models are the ones you're measuring. They play every other model except those on **Results only**.
  - **Opponent** models play the targets, and never play new games against each other.
  - **Results only** models contribute their saved games but don't play new ones,
    so they don't need a local checkpoint.
- **Show:** whether a model appears in the displayed results, independently of its role.

## Run a benchmark in ForgeGUI

1. Open the **Model Benchmarking** tab.
1. Choose a library.
   If none is open, use the **Library** menu to create one or open an existing one.
1. Choose the **Game mode**: Soccar, Hoops, Dropshot, Snowday, or Heatseeker.
   For more information, see [Game modes](#game-modes).
1. Add models to the comparison set.
   Click **Add Models…**, filter by agent, build, branch, or stage, and click a row to add it.
   Choosing an agent here doesn't change the one selected for training.
   The picker also offers the latest autosave of each segment.
   To add the public bots, see [Public inference agents](../../Bots/PublicBots/README.md).
1. Set each model's role: **Target**, **Opponent**, or **Results only**.
   **Make All** sets every model's role at once.
1. Click **Test Setup…**, review the settings, and click **Apply setup**:
   - **Simulation Engine:** the simulator that plays new games: RocketSim v2 or v3, or an engine you [added](CustomSimulators.md).
     For more information, see [Simulation engines](SimulationEngines.md).
   - **Team sizes:** 1v1, 2v2, 3v3, or all of them.
   - **Target Games per Matchup:** the game budget for each pair of models at each team size. The default is 500.
   - The seed and the execution settings, such as the number of parallel games.
   - **Scheduling:** **Fill missing games to target** counts matching saved games toward the budget and plays only the rest.
     **Run new games** plays the full number of games again, whatever the library already holds.
   - **Compatibility:** which saved games count. For more information, see [Reuse saved games](#reuse-saved-games).
1. Optional: click **Review Schedule…** to see which matchups saved games already cover, which will be played, and which are blocked.
1. Click **Run Benchmark**.
   Before it starts, the benchmark checks that the match engine and every model's ball-prediction engine are built.
1. Watch the results update as games finish.
   To end early, click **Stop**.
   The run keeps every finished game.

Runs save to the library automatically when they complete or stop.
If you close the window during a run, the GUI asks first, then stops the run and saves its finished games before it closes.
If a save fails, the results stay in memory, and **Retry Save** tries again.

## Game modes

Each run plays one game mode, and every model in it must be trained for that mode.
**Add Models…** lists only the selected mode's models.
A model's mode comes from the setup it was trained with, so a stage's **Game Mode** override counts.

One library holds every mode, but their games never combine:
rankings, coverage, saved environments, previous runs, and exports cover only the selected mode.
Games recorded before the benchmark supported other modes count as Soccar.

ForgeGUI remembers a separate comparison set and test setup for each mode, so switching modes and back restores them.
Loading a preset switches to the mode it was saved with.

Dropshot games start from the four floors that Dropshot skill tests use, from undamaged to heavily damaged.
Each matchup spreads its games over the floors as evenly as their number allows, and the models swap sides on the same floor.

The simulator can't predict goals in Dropshot or Heatseeker, so shots and saves always read 0 there.
Goals and ratings aren't affected.

## Read the results

The results combine the library's saved games with the live games of the current run.
Each view refreshes only while it's selected.

| View | What it shows |
|---|---|
| **Overall Ranking** | Each model's MMR rating and its confidence range. |
| **Kickoff Breakdown** | Results split by kickoff. |
| **Pairwise Summary** | Wins, losses, and draws for each pair of models. |
| **Detailed Stats** | Gameplay statistics, such as ball touches, bumps, and demolitions, when the run collects them. |
| **Match Coverage** | How many games each matchup has, against its budget. |
| **Environment Coverage** | Which simulators, environments, and ball-prediction setups the games came from. |
| **Details** | The individual game records. |

When models aren't connected through any chain of games, the ranking shows MMR as unavailable,
because their ratings can't be compared.

## Save and reuse a setup

- To save the comparison set and its test setup, click **Save** or **Save As…**.
  To switch presets, choose one under **Preset**.
  If you have unsaved changes, ForgeGUI asks first.
- To start again from an earlier run, click **Use Previous Run…** and select the run.
  It restores the run's models, their roles, and its test setup.
- To share results, click **Export to Excel**.
  **Library > Import Excel results…** adds a supported export to the active library, leaving out the games that library already has.
  Games of a run that was still going when you exported aren't imported; export again once it's saved.
  Exports from older versions don't say which games they hold, so importing one of those twice counts its games twice.

## Choose each model's setup

Each model plays with one of two agent setups:

- **Trained** restores the setup that the model was trained with, from its checkpoint.
  This is the usual choice.
- **Current** uses the agent definition compiled into the current build,
  including its ball-prediction settings, and ignores the checkpoint's saved setup.
  Use it to test a changed agent definition against an old checkpoint.
  Changing a C++ agent definition requires a rebuild.

A model on **Current** counts as a separate model when its settings differ from the trained ones,
so its games never combine with the ones it played on **Trained**.
Its name in the results ends with "(Current setup)".
Games saved before the two were told apart count as **Trained**.

A single benchmark can match a dense policy against an attention policy,
or two policies with different attention settings, including checkpoints of the same agent.
Leave each model on **Trained** to use its own architecture and observation builder.
For an imported checkpoint, keep `agent_setup.json` beside the weights.
Imports without a saved setup use **Current**.

A preset or previous run remembers the setup each model actually used.
If that setup no longer matches its source, the model's label adds "(saved version)",
and its tooltip lists the differences.
Choosing **Trained** or **Current** again replaces the remembered setup with the one the source has now.

The engine selected in **Test Setup** plays every new game.

### Kickoff sampling

Models play deterministic actions by default.
To add variety to kickoffs, enable **Stochastic kickoff inference** in **Test Setup**.
Each model then samples legal policy actions until the first car-ball touch,
and plays deterministic actions for the rest of the game.
Sampling stays off after that first touch, even if the ball returns to the center, and starts again for the next game.

**Kickoff temperature** controls how varied the sampled actions are:
lower values favor the policy's preferred actions, and higher values add variety.
The GUI accepts 0.01 to 10.0, and the default is 0.70.

Presets, run setups, and exports save both settings,
and the console uses the same `stochasticKickoff` and `kickoffTemperature` settings.
A fixed seed also seeds the sampling, but a run reproduces only with the same models, engine, timing, device, and execution settings.

## Reuse saved games

A saved game counts toward a matchup's budget only when it matches the exact checkpoint and setup that the run uses,
so a benchmark never plays the same game twice and never mixes in games from a different model.
With **Scheduling** set to **Fill missing games to target**, a run plays only the games that the budget still needs.
Completed draws count toward the budget.

**Test Setup > Compatibility** controls which saved games count, and which appear in the results:

- By default, every environment of the selected simulator counts, including future revisions of it.
- Games from the other simulator count only when you select that simulator too.
- To narrow reuse to exact recorded environments, clear **Use selected simulation engine and all its environments**,
  click **All environments...** beside the simulator, clear **Include all environments**, and choose them.
  For example, choose a recorded kickoff-sampling environment to reuse only games played with that sampling setup.

Results recorded before RocketForge supported RocketSim v3 count as v2 games.
Libraries from older versions upgrade automatically when you open them, and keep all of their games, models, and presets.
Older versions of RocketForge can't open an upgraded library, because they would mix its game modes.
New runs record the simulator's revision, the car order, and each model's ball-prediction engine.
That record describes where a game came from; it doesn't make v2 and v3 physics equivalent.

### How models are identified

A benchmark identifies each model by a fingerprint of its checkpoint and setup files,
and verifies every fingerprint before a run.
For an imported scripted policy, the fingerprint covers `INFERENCE_POLICY.json` and the weight file it declares.
A public policy without a `.lt` file has no file fingerprint,
so the benchmark identifies it by its name and path instead, and marks it as unverified.

## Run a benchmark from the console

`ForgeConsoleTrainer model-benchmark` runs the benchmark described in `forge_model_benchmark_settings.json` at the repository root,
and writes the same workbook that ForgeGUI exports:

```powershell
ForgeConsoleTrainer model-benchmark --max-games-per-mode 200
```

For the file's fields, see [Settings files](../CLI/SettingsFiles.md).
For every option, see [`model-benchmark`](../CLI/ConsoleTrainer.md#model-benchmark).

## Evaluate training snapshots

To compare training setups, score each run's snapshots against the same fixed anchor models,
and compare the win shares.
This measures much smaller differences than MMR from deterministic kickoff games:
with the most likely action every tick, a small change in the policy can turn a kickoff it always wins into one it always loses,
and that noise changes from one snapshot to the next, so it hides real progress.
Sampled actions make every game play out differently, so each one adds new information.

Games start from one of two places, set by `starts` in the settings file:

- **Kickoffs** (`kickoffs`).
  Every kickoff is symmetric, so no start can hand the game to one side.
  Each kickoff is played twice, with the models swapping cars, from fuzzed kickoff positions.
  The output splits each score into games decided by a kickoff goal and games decided in open play,
  so a subject that only wins kickoffs shows apart from one that outplays the anchor after them.
- **Mid-game states from a start library** (`library`).
  Each game starts from a state taken from sampled games between strong models, so it tests the situations a bot meets in a match.
  Every start is played twice, with the models swapping cars.
  A start that hands the goal to whichever car is on offense splits 1–1 whoever plays it,
  which pulls every win share toward one half and shrinks the gaps between subjects.
  A subject far below an anchor shows how often that happens: each such start gives it a win,
  so its win share can't fall below the share of starts that are decided before they're played.

To set up library starts:

1. Build a start library with [`start-library`](../CLI/ConsoleTrainer.md#start-library),
   from games between two or three models near the level you'll compare.
   Keep the file, and use it for every run you compare: scores are only comparable when the games start from the same library.
   Give it at least half as many states as each subject plays games against each anchor;
   with fewer, starts repeat, and the standard errors treat each repeat as a new sample, so they come out too small.
Kickoff starts need no library, unless `matchedEntropy` is set, which calibrates on a library's states.
With either kind of start:

1. Pick two or three anchors whose win share against the snapshots you'll score stays between about 20% and 80%.
   Games against a much stronger or weaker anchor are mostly decided before they start.
1. Run [`evaluate-snapshots`](../CLI/ConsoleTrainer.md#evaluate-snapshots) on each run's snapshot folder.
   Compare runs by their last few snapshots, averaged, rather than by one snapshot.

Each anchor's standard error counts both games from one start as one sample,
since they share a start and aren't independent.
A subject plays every anchor from the same starts,
so the pooled standard error also counts all its games from one start, against every anchor, as one sample.
A standard error needs scored games from at least two starts; until then it shows n/a.
Standard errors cover the games only, not how much two training runs with the same settings would differ.

A library state holds the ball and every car, but not the boost pads:
every game from a library starts with all pads active.
