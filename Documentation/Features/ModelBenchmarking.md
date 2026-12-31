# Model benchmarking

A model benchmark plays trained models against each other in the simulator and ranks them by MMR.
Use it to check whether a new segment beats the last one,
or how your bot compares with public bots such as Nexto.

The skill tracker rates a bot while it trains, against its own earlier versions.
A benchmark instead compares any models that you choose, whenever you choose.

This page shows you how to run a benchmark in ForgeGUI or from the console, read the results, and reuse saved games.
The last section covers a different tool, [snapshot evaluation](#evaluate-training-snapshots),
which measures small differences between training runs.

## Key terms

- **Library:** a database file that holds your benchmark results and presets.
  Every game that you play is stored there, and later runs reuse those games instead of playing them again.
  You can keep separate libraries for separate projects.
- **Comparison set:** the models in a benchmark, with a role for each one.
- **Preset:** a comparison set and its test setup, saved by name in the library.
- **Matchup:** one pair of models at one team size.
- **Role:** what a model does in the next run:

| Role | New games | Use it for |
|---|---|---|
| **Target** | Plays every other model, except those on **Results only**. | The models that you're measuring. |
| **Opponent** | Plays the targets, but not other opponents. | The models that you measure against. |
| **Results only** | Plays none. Its saved games still count, so it doesn't need a local checkpoint. | Models that already have enough games. |

For example, two targets and three opponents make 7 pairs at each team size:
one between the two targets, and six between a target and an opponent.

## Run a benchmark in ForgeGUI

Before you start, stop any training in ForgeGUI.

1. Open the **Model Benchmarking** tab.
1. If no library is open, use the **Library** menu to create one or open an existing one.
1. Choose the **Game mode**: Soccar, Hoops, Dropshot, Snowday, or Heatseeker.
   For more information, see [Game modes](#game-modes).
1. Click **Add Models**, and click the row of each model that you want to compare.
   You can filter the list by agent, build, branch, or stage, and it also offers the latest autosave of each segment.
   Choosing an agent here doesn't change the one selected for training.
   To add the public bots, see [Public inference agents](../../Bots/PublicBots/README.md).
1. In the **Next run** column, choose each model's role.
   **Make All** sets every model's role at once.
1. Click **Test Setup**, choose the [settings](#test-setup), and click **Apply setup**.
1. Optional: click **Review Schedule** to see which matchups saved games already cover, which will be played, and which are blocked.
1. Click **Run Benchmark**.
   The benchmark first checks that your build has the selected engine and every model's ball-prediction engine.

The results update as games finish, and the run saves to the library when it ends.
To end early, click **Stop**.
The run keeps every finished game.

If you close the window during a run, ForgeGUI asks first, then stops the run and saves its finished games before it closes.
If a save fails, the results stay in memory, and you can click **Retry Save** to try again.

### Test setup

| Setting | What it does |
|---|---|
| **Simulation Engine** | The simulator that plays every new game: RocketSim v2, v3, or one that you [added](CustomSimulators.md). |
| **Team sizes** | 1v1, 2v2, 3v3, or any combination. |
| **Target Games per Matchup** | The number of games for each matchup. The default is 500. |
| **Arenas** | How many games run in parallel. |
| **Seed** | Fixes the random draws. 0 picks a seed for you. |
| **Scheduling** | Whether saved games count toward the target. |
| **Compatibility** | Which saved games to use. See [Reuse saved games](#reuse-saved-games). |
| **Stochastic kickoff inference** | Adds variety to kickoffs. See [Kickoff sampling](#kickoff-sampling). |

**Scheduling** has two choices:

- **Fill missing games to target** counts matching saved games and plays only the rest.
  With a target of 500 and 320 saved games, a matchup plays 180 more.
- **Run new games** plays the full number again, whatever the library already holds.

For help with the engine, see [Simulation engines](SimulationEngines.md).

### Kickoff sampling

By default, models always play their most likely action, so similar kickoffs tend to play out the same way.
To add variety, turn on **Stochastic kickoff inference** in **Test Setup**.
Each model then draws its actions at random, weighted by its policy, until the first car touches the ball.
After that touch, it plays its most likely action for the rest of the game, even if the ball returns to the center.

**Kickoff temperature** controls how varied the draws are.
Lower values favor the policy's preferred actions, and higher values add variety.
ForgeGUI accepts 0.01 to 10.0, and the default is 0.70.

Presets, run setups, and exports save both settings.
In the console's settings file, they're `stochasticKickoff` and `kickoffTemperature`.
A fixed seed also fixes the sampling,
but a run repeats exactly only with the same models, engine, timing, device, and execution settings.

## Read the results

The results combine the library's saved games with the games of the current run.
The **Show** column chooses which models appear in them, whatever their roles.

| View | What it shows |
|---|---|
| **Overall Ranking** | Each model's MMR and its confidence range. |
| **Kickoff Breakdown** | How much of each model's MMR comes from kickoff goals and how much from later goals. |
| **Pairwise Summary** | Wins, losses, and draws for each pair of models. |
| **Detailed Stats** | Gameplay statistics, such as ball touches, bumps, and demolitions, when the run collects them. |
| **Match Coverage** | Which models have played each other, and which are linked only through other models. |
| **Environment Coverage** | Which simulators, environments, and ball-prediction setups the games came from. |
| **Details** | The runs, dates, game totals, and engines behind the results, with any warnings. |

Two models can be compared without playing each other, as long as a chain of games links them.
If A played B and B played C, the ranking covers all three.
When no chain links the models, the ranking shows their MMR as unavailable.

### The MMR scale

A benchmark rates all the selected models together, from all their games.
It uses the same rating model as the [skill tracker](../Concepts/OpponentsAndMMR.md#the-skill-tracker-and-mmr).
The lowest-rated model is set to zero, so what matters is the gap between two models:

| MMR lead | Predicted win rate |
|---|---|
| 10 | 51.44% |
| 100 | 64.09% |
| 400 | 92.55% |

These rates apply to two models whose ratings are well established.
Near an even matchup, the scale has the same slope as the 400-point Elo scale.
They drift apart at large gaps: Elo predicts 90.91% for a 400-point lead.

Every benchmark uses the skill tracker's default settings, whatever a stage sets, so all benchmarks share one scale.
If a stage changes `beta` or `initialSigma`, its skill-test ratings are on a different scale.

**Lopsided matchups measure little.**
A record with almost no losses shows that one model is much stronger, but not by how much.
The benchmark keeps the gap finite by starting from a limited uncertainty: a 100-0 record gives about 787 MMR, and 1,000-0 gives about 970.
For such a matchup, read the confidence range, not the rating.

**The overall ranking isn't an average of the team sizes.**
Each team size has its own ranking, which counts every game of that size.
The overall ranking gives each pair's games less weight when the pair plays several team sizes, so the pair doesn't count several times.
With less evidence per pair, its ratings sit slightly closer together.
That difference is by design.

## Game modes

Each run plays one game mode, and every model in it must be trained for that mode.
**Add Models** lists only the models of the selected mode.
A model's mode comes from the setup that it was trained with, so a stage's **Game Mode** override counts.

One library holds every mode, but games from different modes never combine.
Rankings, coverage, saved environments, previous runs, and exports cover only the selected mode.
Games recorded before the benchmark supported other modes count as Soccar.

ForgeGUI remembers a comparison set and a test setup for each mode, and restores them when you switch back.
Loading a preset switches to the mode that it was saved with.

Two modes behave differently:

- **Dropshot** games start from the four floors that Dropshot skill tests use, from undamaged to heavily damaged.
  Each matchup spreads its games over the floors as evenly as it can, and the models swap sides on the same floor.
- **Dropshot and Heatseeker** always show 0 shots and saves, because the simulator can't predict goals in those modes.
  Goals and ratings aren't affected.

## Save and share

- To save the comparison set and its test setup as a preset, click **Save** or **Save As**.
- To switch presets, choose one under **Preset**.
  If you have unsaved changes, ForgeGUI asks first.
- To start again from an earlier run, click **Use Previous Run** and select the run.
  This restores the run's models, their roles, and its test setup.
- To share results, click **Export to Excel**.
- To add someone's export to your library, use **Library > Import Excel results**.
  The import leaves out games that the library already has.

Some exports need care:

- An export made during a run includes games that aren't saved yet, and the import skips them.
  Export again after the run is saved.
- Exports from older versions of RocketForge don't say which games they hold.
  If you import one of those twice, its games count twice.
- The import refuses an older workbook that names a simulator your build doesn't recognize.

### Scale versions in exports

A workbook's Summary worksheet names its MMR scale under `MMR Scale Version`,
and the IDs of the [simulators](SimulationEngines.md) that played its games under `Simulator IDs`.

A workbook keeps the values that it was written with.
When you open a comparison or import a workbook, ForgeGUI rebuilds the ranking from the stored games, so it's always on the present scale.

To convert ratings from an old workbook by hand, check which scale it used:

- **Version 1 of the Gaussian scale:** multiply the MMR gaps and the widths of the uncertainty ranges by 1.306797 to get version 2.
- **The earlier logistic Elo scale:** no multiplier converts it.
  Rebuild the ranking from the game records.

## Choose each model's setup

An agent's code can change after a model was trained, so each model can play with one of two agent setups.
To see the **Agent Setup** column, turn on **Model details**.

- **Trained** restores the setup that the model was trained with, from its checkpoint.
  This is the usual choice.
- **Current** uses the agent definition in your build, including its ball-prediction settings, and ignores the saved one.
  Use it to test a changed agent definition against an old checkpoint.
  After you change an agent's C++ code, rebuild before you run the benchmark.

With **Trained**, each model uses its own network and observation builder.
One benchmark can therefore match a dense policy against an attention policy,
or two checkpoints of the same agent with different attention settings.

An imported checkpoint needs its `agent_setup.json` beside the weights to use **Trained**.
Without that file, it uses **Current**.

### Setups that differ

When a model's **Current** settings differ from its trained ones, the benchmark treats the two as separate models.
Their games never combine, and the name in the results ends with "(Current setup)".
Games saved before RocketForge told the two apart count as **Trained**.

A preset or a previous run remembers the setup that each model used.
If the source has changed since, the model's label adds "(saved version)", and its tooltip lists the differences.
To replace the remembered setup with the one that the source has now, choose **Trained** or **Current** again.

## Reuse saved games

A saved game counts toward a matchup only when both models used the same checkpoint and setup as in this run.
Completed draws count too.

**Test Setup > Compatibility** controls which saved games count toward the target and appear in the results.
By default, every game from the selected simulator counts, including games from later revisions of it.
Games from another simulator count only when you select that simulator too.

To reuse only games that were played under particular conditions, such as one kickoff-sampling setup:

1. Clear **Use selected simulation engine and all its environments**.
1. Select a simulator, and click **All environments** beside it.
1. Clear **Include all environments**, and select the recorded environments that you want.

Each new game records the simulator's revision, the car order, and each model's ball-prediction engine.
The record tells you where a game came from.
It doesn't make games from RocketSim v2 and v3 equivalent.

### How models are identified

A benchmark identifies each model by a *fingerprint*, which is computed from its checkpoint and setup files.
It verifies every fingerprint before a run.
Two kinds of imported model are special:

- For a scripted policy, the fingerprint covers `INFERENCE_POLICY.json` and the weight file that it names.
- A public policy without a `.lt` file has no fingerprint.
  The benchmark identifies it by name and path, and marks it as unverified.

### Libraries from older versions

A library from an older version of RocketForge upgrades when you open it, and keeps all of its games, models, and presets.
Older versions can't open it afterward, because they would mix its game modes.
Results recorded before RocketForge supported RocketSim v3 count as v2 games.

## Run a benchmark from the console

`ForgeConsoleTrainer model-benchmark` runs the benchmark that `forge_model_benchmark_settings.json` describes, at the repository root.
It writes the same workbook that ForgeGUI exports:

```powershell
ForgeConsoleTrainer model-benchmark --max-games-per-mode 200
```

For the file's fields, see [Settings files](../CLI/SettingsFiles.md#forge_model_benchmark_settingsjson).
For every option, see [`model-benchmark`](../CLI/ConsoleTrainer.md#model-benchmark).

## Evaluate training snapshots

Suppose that you trained the same bot with two different settings, and want to know which run learned faster.
The difference is often too small for a benchmark to measure.
`evaluate-snapshots` measures it: it plays saved versions from each run against the same frozen models and compares how often they win.

It uses these terms:

- **Snapshot**, or *subject*: a saved version from one of the runs that you compare.
- **Anchor:** a frozen model that every snapshot plays.
- **Win share:** the fraction of the games with a winner that the snapshot won.
- **Start:** the state that a game begins from, either a kickoff or a moment in the middle of a game.

### Why it samples actions

In a benchmark, each model always plays its most likely action, so similar kickoffs repeat the same few plays.
A small change in the policy can then turn a kickoff that it always wins into one that it always loses.
That noise changes from one snapshot to the next, and hides real progress.

By default, snapshot evaluation instead draws actions at random, weighted by the policy.
Every game then plays out differently, so every game adds information.

### Choose where games start

The `starts` setting chooses between two kinds of start.
Either way, each start is played twice, with the models swapping cars.

**Mid-game states (`library`, the default)** test the situations that a bot meets during a match.
The states come from a *start library*, a file of moments taken from games between strong models.
Some of those moments are already decided, such as a car with an open net.
Whoever has the attacking car wins, so the two games split 1-1.
This pulls every win share toward one half, and makes the gaps between snapshots look smaller.
For example, if 20% of the starts are already decided, even a very weak snapshot wins one game from each of them,
so its win share can't fall below 10%.

**Kickoffs (`kickoffs`)** are symmetric, so neither side starts with an advantage.
The positions are varied slightly from game to game.
The output separates games decided by a kickoff goal from games decided in open play,
which shows whether a snapshot outplays the anchor or only wins kickoffs.

### Run an evaluation

1. If you use mid-game starts, build a start library with [`start-library`](../CLI/ConsoleTrainer.md#start-library).
   - Use games between two or three models that are near the level you want to compare.
   - Include at least half as many states as `gamesPerPair`, the number of games that each snapshot plays against each anchor.
     For 1,000 games, that's 500 states.
1. Choose two or three anchors.
   Each should give your snapshots a win share between about 20% and 80%.
   Games against a much stronger or weaker anchor are mostly decided before they start.
1. Write a settings file.
   For its fields, see [Snapshot evaluation settings](../CLI/SettingsFiles.md#snapshot-evaluation-settings).
1. Run [`evaluate-snapshots`](../CLI/ConsoleTrainer.md#evaluate-snapshots) on each run's snapshot folder.
1. Compare the average of each run's last few snapshots, not single snapshots.

Keep the start library, and use the same file for every run that you compare.
Win shares from different libraries aren't comparable.

Kickoff starts don't need a library, with one exception:
the `matchedEntropy` setting measures the policies on a library's states.

A library state holds the ball and every car, but not the boost pads, so each of its games starts with every pad active.

### Read the standard errors

Each win share comes with a *standard error*, which says how much it could vary by chance.

The games from one start aren't independent, so they count as one sample:

- For one anchor, a sample is the two games from a start.
- For the pooled result, a sample is all of a snapshot's games from a start, against every anchor.

A standard error needs games with a winner from at least two starts, and shows n/a until then.

Two things can mislead you:

- If the library has too few states, starts repeat.
  Each repeat counts as a new sample, so the standard errors come out too small.
- Standard errors cover only the luck of the games.
  Two training runs with the same settings can still differ by more than that.
