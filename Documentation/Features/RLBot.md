# Play your bot in Rocket League with RLBot

[RLBot](https://rlbot.org/) runs bots in real Rocket League matches.
RocketForge includes an *RLBot runner*, a program that loads a model you trained and plays it in one of those matches.
The runner uses the same observation builder, action parser, and action delay that the model trained with.

To get a bot into a match, you do four things:

1. [Build the RLBot runner](#build-the-rlbot-runner), once.
1. [Export a segment](#export-a-segment), which makes one trained model playable.
1. [Add your bots to RLBot](#add-your-bots-to-rlbot), once per agent.
1. Start a match with the bot.

The sections after those cover choices you can make later, such as playing on the CPU,
using a different model for each game mode, and packaging a bot for the RLBot bot pack.
The last part of the page explains [how the runner matches training](#how-the-runner-matches-training).
You don't need that part to play your bot.

## Before you begin

- Install Rocket League and [RLBot v5](https://rlbot.org/).
- Build RocketForge and train at least one segment.
  For a walkthrough, see [Get started with RocketForge](../GettingStarted.md).

## Build the RLBot runner

One runner, `RLBot.exe`, contains every agent compiled into RocketForge.
Build it in one of the following ways:

- **Visual Studio or Rider:** open the repository folder, select the **RLBot** configure preset,
  and then build with the **RLBot, copied into every agent** build preset.
- **Command line:** in an **x64 Native Tools Command Prompt for VS 2022**, from the repository root, run:

  ```powershell
  cmake --preset rlbot
  cmake --build --preset build-rlbot-all-agents
  ```

The build copies `RLBot.exe` into every agent's `rlbot` folder, which is where exports take it from.

### When to rebuild

Rebuild the runner when you add or change C++ code that a bot plays with,
such as an agent, an observation builder, an action parser, or a custom encoder.
Each export has its own copy of the runner, so export the segment again after you rebuild.

You don't need to rebuild for a model with a different network.
One runner loads both dense and attention checkpoints, whatever their layer sizes, widths, and head counts.

### Build options

The defaults suit most bots.
Change them for the following cases:

| To do this | Use |
|---|---|
| Build a runner that uses only the CPU | `cmake --preset rlbot -DRLBOT_USE_GPU=OFF` |
| Include the fused CUDA kernels that training uses | `cmake --preset rlbot -DROCKETFORGE_CUDA_MODEL_KERNELS=ON` |
| Build the runner without copying it into the agents' folders | `cmake --build --preset build-rlbot` |

The default runner supports CUDA, and it can still play on the CPU when you ask it to.

The `rlbot` preset leaves the fused kernels out because they add about 100 MB, and every export holds its own copy of the runner.
Without them, the model runs through LibTorch alone, which gives the same results within FP32 rounding.

The runner has its own build tree, `out/build/rlbot`.

## Export a segment

An export makes one [segment](../Concepts/ModelVersioning.md) playable in RLBot.
You can export from ForgeGUI or from the command line.

In ForgeGUI:

1. Open the **File Management** tab.
1. Select the segment.
1. Click **Export to RLBot**.

On the command line, run the following command, which exports the build's active segment:

```powershell
ForgeConsoleTrainer export-rlbot --agent example-agent
```

To export another segment, find its ID with `ForgeConsoleTrainer list segments`, and pass it with `--segment`.
The `exported` column of that list shows which segments have an export.

### After more training

You don't need to export again when the segment trains further.
Each checkpoint save updates the export to play the new checkpoint, and changes the bot's name to show the new timesteps.

A [multi-mode export](#multi-mode-and-per-team-size-bots) is different.
It keeps the checkpoints it was made with, so export it again to use newer ones.

### Remove an export

In ForgeGUI, select the exported segment and click **Remove from RLBot**.
On the command line, run `export-rlbot` with `--remove`.

You can't create or remove an export with `export-rlbot` while a trainer is using the build.

### Where the files are

| Files | Location | Purpose |
|---|---|---|
| Agent template | `Bots/<bot>/<Agent>/rlbot/` | The files every export of the agent starts from. Edit `loadout.toml` here to change the car, and `bot.toml` or `device.txt` to change the defaults. |
| Segment export | `Models/<Build>/segments/<Segment>/rlbot/` | One segment's runner, settings, and launch script. The script loads the checkpoint from the segment's folder. |
| Discovery configs | `Bots/<bot>/<Agent>/rlbot_exports/` | One `.bot.toml` file per export, which RLBot reads to list your bots. |

The `Models` folder is in the agent's folder.

## Add your bots to RLBot

You add a folder once per agent.
After that, everything you export from that agent appears in RLBot.

1. Open RLBot.
1. Open the **Add/Remove** dialog.
1. Add the agent's `rlbot_exports` folder, for example `Bots\ExampleBot\ExampleAgent\rlbot_exports`.
1. Find your bot in the bot list.
   Its name combines the agent, the build, the segment ID, and the segment's timesteps.
1. Add the bot to a team, and start the match.

To test the bot before you open the game, see [Check a bot without the game](#check-a-bot-without-the-game).

## Choose the inference device

Exports run on the GPU by default.
The export's `device.txt` file, which holds `gpu` or `cpu`, sets the device.

- To change the default for future exports, edit the agent's `Bots/<bot>/<Agent>/rlbot/device.txt`.
- To change one export, edit `device.txt` in that export's `rlbot` folder.
- To change the device for one launch, pass `--device cpu` or `--device gpu` to the export's `run.bat`.

If the GPU can't be used, the runner reports the error and exits.
It never switches to the CPU without telling you.

When you start `RLBot.exe` directly instead of through `run.bat`, the `RLBOT_USE_GPU` build option sets the default device.

### Check which model is playing

The runner prints two lines when it starts, and one more when play starts:

```text
RocketForge RLBot: example-agent on GPU, obs=231, actions=90, FP32, most likely action
RocketForge RLBot: model folder C:\RocketForge\Bots\ExampleBot\ExampleAgent\Models\Default\segments\v1.00_example-basic-score\checkpoints\1000000
RocketForge RLBot: 2v2 match, team batching on
```

- The first line gives the agent and the device.
- The second line gives the checkpoint folder that the weights came from.
- The third line gives the bot's team size against the other team's.
  It appears again whenever the team sizes change.

## Check a bot without the game

The runner can play short simulated matches by itself, without RLBot or Rocket League.
Run these commands from the export's `rlbot` folder:

```powershell
.\run.bat --check
.\run.bat --bench --device cpu
```

- `--check` tells you whether the bot can play.
  Run it before you start a match or submit a package.
- `--bench` tells you whether the bot answers fast enough for the game.

In a submission package, run `RLBot.exe --check` instead.

Both commands play 10 seconds of game time at each team size up to the agent's `maxTeamSize`, starting from kickoffs.
The opponents only drive forward.
The bot runs the same code as in a real match, in the simulator it trained on.

### What `--check` tests

The check plays each team size as blue and as orange.
It prints how many of its actions the bot used.
A bot that uses only one or two is probably reading an observation it didn't train on.

The check fails, with exit code 1 and the reason, in any of these cases:

- The model, its setup, its simulator, or the collision meshes don't load.
- The bot's code throws an exception.
- An observation, the network's output, or a control isn't a usable number.
- The model can't read the observation in any of the matches.

The last case can happen with an observation builder that doesn't pad for missing cars, because its observation changes size with the team sizes.
If only some of the matches have the wrong size, the check skips those with a warning.

### Read the `--bench` results

The bench plays at the game's speed and prints how long the bot takes to answer each packet it decides on.
The `late` column counts the decisions that weren't ready when their action was due.

The time a bot has depends on its `actionDelay`.
With an `actionDelay` of 0 or 1, it has one tick, which is 8.33 ms.
With 7, it has seven ticks.

Keep the following in mind:

- Rocket League isn't using the machine during the test, so leave some room.
- With `--hivemind off`, a decision is the time for all the team's cars added up.
  In a match those cars decide side by side, so this result doesn't tell you whether the bot keeps up.
- Other options apply as they do in a match, so `--shadow on` shows what the [shadow arena](#shadow-arena) costs.
- To time the [look-ahead](#look-ahead), add a delay that's longer than the `actionDelay`.
  For example, with an `actionDelay` of 0, `--shadow on --add-input-delay 3` looks 3 ticks ahead.

### Check a multi-mode bot

A [multi-mode bot](#multi-mode-and-per-team-size-bots) plays the matches that its routes name, and the default model's team sizes.
Each match uses the model that it would use in the game.
Where a route leaves something open, the test fills it in:

| Route | What the test plays |
|---|---|
| `1vX`, for a model with a `maxTeamSize` of 3 | 1v1, 1v2, and 1v3. |
| Any team sizes | Even sizes only, such as 1v1 and 2v2. |
| Any game mode | Only the mode that the model trained in. |

The check also fails when a route names a bigger team than its model's `maxTeamSize`.
It warns when a match goes to a model that wasn't built for teams that big, and when no match tested one of the models.

### What the simulated matches leave out

- Ball touches aren't in the simulated packets, so the ball is never armed in Dropshot and never seeks a goal in Heatseeker.
- A multi-mode bot doesn't change models during a match.

## Multi-mode and per-team-size bots

One RLBot bot can hold several trained segments and choose between them.
For example, it can play one model in 1v1, another in 2v2, and a third in Hoops.
The runner checks the number of players on every packet, so it also switches models when someone joins or leaves during a match.

You need the following:

- The segments, all trained with the same agent.
- *Routes*, which say which segment plays which game mode and team sizes.
- A default segment, which plays when no route matches.

### Export a multi-mode bot

In ForgeGUI:

1. Open the **File Management** tab, and select the segments.
1. Click **Multi-Mode RLBot...**.
   If the button says something else, open its dropdown and click **Export Multi-Mode to RLBot...**.
1. In the table, set the game mode and team sizes for each segment.
1. Under **Fallback Model**, choose the default segment.
1. Name the bot, and click **Export to RLBot**.

On the command line, pass a `--route` for each match type:

```powershell
ForgeConsoleTrainer export-rlbot --agent example-agent --name "Example Multi-Mode" `
    --route Soccar:1v1=Soccar1v1:v1.00 --route Soccar:2v2=Soccar2v2:v1.00 `
    --route Soccar:1vX=AllModes:v1.00 --route Hoops:2v2=Hoops2v2:v1.00 `
    --default-segment AllModes:v1.00
```

A route has the form `[<mode>:]<own>v<other>=<build:segment|segment>`.
Without a mode, it applies to every game mode.
Without `--default-segment`, the default is the segment named with `--segment`, or else the first route's segment.

A multi-mode export is written to `Models/rlbot_multi_mode/<name>/`, and it appears in RLBot like any other export.
Its routes are in `model_routing.json`.

To remove it, choose it under **Existing** in the export dialog and click **Remove Export**,
or run `export-rlbot --remove --name <name>`.

To make a submission package from several segments, see [Package several models in one bot](#package-several-models-in-one-bot).

### How a route is chosen

Team sizes are written as the bot's own team against the other team:

| Pattern | Matches |
|---|---|
| `1v3` | One against three. |
| `1vX` | One against any number. |
| `Any` | Every match. |

When several routes match, the runner uses the most specific one.
A route that names the game mode comes first, then one that names the bot's own team size, then one that names the other team's size.

With the preceding command, a Soccar 1v1 match uses `Soccar1v1`,
and a Soccar 1v2 match uses `AllModes` through the `1vX` route.
A Hoops 3v3 match has no route, so it uses the default.

### Train segments for each mode

You don't need a separate `Agent` class, or a separate stage, for each mode.
Set the mode and team sizes on the queue entry instead:

- **In ForgeGUI:** on the **Training** tab, open a row's settings and choose its team sizes and game mode under
  [**Train On**](TrainingDashboard.md#train-on).
- **In a settings file:** add [`parameterOverrides`](../CLI/SettingsFiles.md#stages) to the queue entry.
  Use `Environment / Game Mode`, and `Environment / Team Sizes` with a value such as `1v1` or `1v1 x1, 2v2 x1`.

You can also override `Environment / Max Team Size`, `Environment / Obs Builder`, `Environment / Action Parser`,
and `Environment / Use Ball Prediction`.
In ForgeGUI, these are under **More overrides**.

If a mode needs a different network or hyperparameters, override one or both of these C++ functions:

- `Agent::ConfigureForMode(GameMode, int maxTeamSize)`
- `TrainingStage::ConfigureForMode(GameMode, int maxTeamSize, const std::vector<WeightedTeamSize>&)`

RocketForge calls them when a mode or team-size override applies, or when a stage calls `ApplyModeProfile`.
A bot that uses neither isn't affected.

## Team batching (hive mind)

With *team batching*, teammates that play the same model share one process, and the policy runs once for the whole team instead of once per car.
RLBot calls this a hive mind.

Team batching only makes inference cheaper.
Each car still has its own observation, action mask, previous action, action delay, and kickoff playback.
It doesn't train a policy that plays as a team.

It's on by default in the runner, in exports, and in submission packages.
A single car works with it on, and each opposing team gets its own process.

[RLBot groups bots with the same agent ID on the same team](https://wiki.rlbot.org/v5/botmaking/hiveminds/).
If you play different models or versions together, give them different IDs.

To turn team batching off:

- **For an agent's exports:** set `hivemind = false` in the agent's `rlbot/bot.toml`, and export again.
- **For a submission package:** clear **Team batching (hive mind)** in the export dialog.
- **For one launch:** pass `--hivemind off` to `run.bat`.

When you read development traces, note that `inference_us` is the whole batch's duration, repeated for each car.
Don't add it up across teammates.

## Package a bot for the RLBot bot pack

A submission package lets other people build your bot without RocketForge.
It contains your bot's inference sources, its checkpoint, and its build scripts,
and you build it with [Bob the Bot Builder](https://wiki.rlbot.org/).

1. Export the package.
   In ForgeGUI, open the **File Management** tab, select the segment, and click **Export for Submittal...**.
   On the command line, run the following, which prints the package path:

   ```powershell
   ForgeConsoleTrainer export-submittal --agent example-agent --out C:\RLBotSubmissions
   ```

1. In the package folder, run `bob build`, which is how the bot pack builds it.
   To build with a LibTorch of your own instead, run `python scripts/build_bob.py --libtorch "C:/path/to/libtorch"`.
1. Test the built bot with `RLBot.exe --check`.

The package includes the source of any [custom encoder](CustomEncoders.md#play-in-rocket-league) that the bot's networks use, but not the encoder's CUDA kernels.
It can't include a [custom simulator](CustomSimulators.md#play-in-rocket-league).
A package built for ExampleBot includes both of the observation builders that its network presets use.

### CPU and GPU packages

Packages target the CPU by default, because the RLBot bot pack builds only CPU bots.
The agent's own `device.txt` doesn't change that.
CPU packages run on Windows and Linux.

GPU packages run only on Windows with an NVIDIA GPU.
To make one:

1. Pass `--device gpu` when you export, or select **GPU inference** in the export dialog.
1. Build the package with `python scripts/build_bob.py`.

To change a package's device after you export it, edit its `rlbot/device.txt`, and rebuild the package.

A package never contains the LibTorch DLLs, and a GPU package uses a CUDA LibTorch that it shares with other bots.
The package's README explains where the bot looks for LibTorch,
and how to choose another folder with `LIBTORCH_CUDA_ROOT` or `LIBTORCH_CPU_ROOT`.
The layout follows [GGLBot's bob-gpu branch](https://github.com/SubparN0va/GGLBot/tree/bob-gpu).

### Package several models in one bot

A package can hold a [multi-mode bot](#multi-mode-and-per-team-size-bots).

- **In ForgeGUI:** select several segments before you click **Export for Submittal...**,
  or turn on **Route different models by game mode / team size** in the export dialog.
- **On the command line:** pass `--route` and `--default-segment` to `export-submittal`, as you do for `export-rlbot`.

The package holds the routes in `rlbot/model_routing.json` and the models in `rlbot/models/<id>/`.
It includes every observation builder, action parser, and custom encoder that the models need.

## Runner options

`run.bat` passes extra arguments on to `RLBot.exe`, so you can add any of these options to an export's launch command.

| Option | Effect |
|---|---|
| `--device gpu\|cpu` | Sets the inference device. |
| `--hivemind on\|off` | Turns team batching on or off. The default is `on`. |
| `--check` | Plays short simulated matches, and fails if the bot can't play. See [Check a bot without the game](#check-a-bot-without-the-game). |
| `--bench` | Times the bot's decisions in simulated matches. See [Check a bot without the game](#check-a-bot-without-the-game). |
| `--model-dir <folder>` | Loads this checkpoint folder, or the newest checkpoint in a folder of numbered ones. |
| `--agent-setup <file>` | Applies this saved agent setup. Exports pass their own `agent_setup.json`. |
| `--model-routing <file>` | Loads a multi-mode `model_routing.json`. It replaces `--model-dir` and `--agent-setup`, and doesn't work with recording or replay. |
| `--shadow on\|off` | Turns the [shadow arena](#shadow-arena) on or off. The default is the agent's `useShadowArena`. |
| `--look-ahead on\|off` | Turns the [look-ahead](#look-ahead) on or off. It needs the shadow arena. The default is `on`. |
| `--input-delay auto\|<ticks>` | Sets the game's [input delay](#input-delay). The default, `auto`, measures it. |
| `--add-input-delay <ticks>\|<shortest>-<longest>` | Adds lag, to [test the bot under it](#test-play-under-more-lag). The default is 0. |
| `--capture-dir <folder>` | Records the match for offline replay. Off by default. |
| `--replay <file>` | Replays a recording without RLBot. Needs `--model-dir` and `--capture-dir`. |
| `--allow-incomplete` | With `--replay`, accepts a recording that was cut off, up to its last complete callback. |
| `--debug` | Logs diagnostics during play, such as each change in the measured input delay. |
| `--list-agents` | Prints the agents compiled into the runner. |
| `--help` | Prints the options. |

The runner stops with an error on an unknown option, an invalid value, or options that don't go together.

For recording and replay, see [RLBot match recording and offline replay](../../tools/rlbot/capture/README.md).

### Start the runner directly

You can play any checkpoint folder without exporting it:

```powershell
RLBot.exe example-agent --model-dir <checkpoint-folder>
```

The runner needs the model's saved setup, which records settings such as the tick skip and action delay.
It looks for `agent_setup.json` or `training_setup.json` beside the weights, and then for `training_setup.json` in the segment that owns the checkpoint.
To name a setup file yourself, pass `--agent-setup <file>`.
Without a saved setup, the model plays with the agent's current settings, and the runner logs a warning.
Keep each setup with the weights it belongs to.

If you don't pass `--model-dir`, the `ROCKETFORGE_MODEL_DIR` environment variable can name the folder instead.
A folder named in either way must hold a model, directly or in a numbered checkpoint folder.

If you use neither, the runner loads from the agent's model path.
A submission package looks for `model_routing.json` or a checkpoint in its own folder first.

## Troubleshooting

### `RLBot export executable is missing for <agent>`

The agent's `rlbot` folder has no `RLBot.exe`.
Build the `build-rlbot-all-agents` preset, as described in [Build the RLBot runner](#build-the-rlbot-runner), and export again.

### The bot doesn't appear in RLBot

Check that you added the agent's `rlbot_exports` folder, not the agent's `rlbot` folder or a segment folder.
Then check that `rlbot_exports` contains a `.bot.toml` file for the segment.

### `Failed to construct agent '<agent>'`

The runner was built before the agent existed.
Rebuild the `build-rlbot-all-agents` preset, and export again.

### `This bot can't run in this RLBot build`

The segment trained on a simulation engine that this runner wasn't built with, such as RocketSim v3.
Install what that engine needs, rebuild the runner, and export again.
For more information, see [Simulation engines](SimulationEngines.md).

### `RocketForge RLBot: GPU initialization failed`

CUDA or the CUDA build of LibTorch isn't available.
Install them, or set the export's `device.txt` to `cpu`.

## How the runner matches training

A bot plays best when a match gives it the same observations and the same timing as training.
The game differs from training in three ways, and the runner handles each of them:

| Difference | What the runner does |
|---|---|
| RLBot doesn't report everything that the simulator does. | It rebuilds the missing state. See [What the runner reads from RLBot](#what-the-runner-reads-from-rlbot). |
| The game sets some car flags differently from the simulator. | It can read them from a simulator that runs beside the game. See [Shadow arena](#shadow-arena). |
| The game applies controls later than training did. | It sends them early. See [Action timing](#action-timing). |

The shadow arena is the only one that you turn on yourself.

## What the runner reads from RLBot

RLBot sends the runner a *packet* that describes the state of the game.
The runner turns each packet into the same `GameState` that training builds from the simulator.

### Cars

The packet leaves out some of a car's state.
The runner rebuilds the following fields from earlier packets, with the rules that RocketSim v3 uses:

| Field | Where it comes from |
|---|---|
| `flipTime` | The packet's dodge time while a flip's torque lasts, then a timer that restarts when the torque ends. |
| `flipRelTorque` | The packet's dodge direction. It's (0, 0) for a stall. |
| `isBoosting`, `boostingTime`, `timeSinceBoosted` | The car's boost input and tank, with v3's minimum boost time of 0.1 s. |
| `handbrakeVal` | The car's handbrake input, which rises and falls at v3's powerslide rates. |

The jump and air timers are approximations, unless the shadow arena is on.

### Dropshot

- **Floor tiles:** `dropshotTiles` and `dropshotTilesInv` come from the packet.
  The game spaces its tiles slightly wider than RocketSim does,
  so the runner matches them to `RLGC::DropshotTileLayout` by position when the match starts.
- **Ball charge:** `ball.dsInfo.chargeLevel` is RLBot's charge level plus one, which is RocketSim's scale.
- **Which floor the ball can damage:** RLBot doesn't report this, so the runner follows v3's rule.
  A touch arms the ball against the toucher's opponents.
  The ball disarms at a goal, or when tiles are damaged or repaired.
- **Hit force:** RLBot doesn't report the force that the ball has built up, so the runner estimates `ball.dsInfo.accumulatedHitForce`
  from each touch and the relative speed of the car and the ball.
  The estimate follows the game's rule, which differs from RocketSim's, so the value can differ from training.
  It always stays within the charge level that RLBot reports.
- **Not available:** RLBot doesn't report when the ball last damaged a tile, or a touch by a car's wheels alone.
  `ball.dsInfo.lastDamageTick` keeps its default, unlike in training.
  The runner misses the wheel touches, which in the game arm the ball and add hit force.

### Heatseeker

- **Which goal the ball seeks:** RLBot doesn't report this, so the runner follows v3's rules.
  A touch sends the ball to the opponents' goal, and a bounce off a back wall sends it to the other one.
- **Target speed:** `ball.hsInfo.curTargetSpeed` is the speed that RLBot reports.
- **Time since the last hit:** `ball.hsInfo.timeSinceHit` counts from the last touch that raised the target speed.

## Shadow arena

The game and RocketSim don't always agree about what a car is doing.
The clearest case is a jump.
The game reports the car as airborne several ticks before its wheels leave the ground.
Right after every jump, the bot then gets an observation and an action mask that differ from training.

A *shadow arena* removes these differences.
It's a simulator that the runner keeps in step with the match, on the engine that the agent trained with.
The policy reads each car's flags and timers from it, so they mean what they meant in training.
An observation builder also gets simulator state that packets don't carry, such as ball touches.

To turn it on, set the following in the agent's constructor, then rebuild RocketForge and the runner, and export again:

```cpp
useShadowArena = true;
```

Only the runner reads this setting, and saved setups don't record it, so you can turn it on for a model that's already trained.
Exports and submission packages both use it.
To change it for one launch, pass `--shadow on` or `--shadow off`.

If the engine can't play the match's game mode, the bot stops with the reason before play starts.

### Where each value comes from

- **From the packet:** each car's position, rotation, velocities, and boost, the ball, the boost pads, and Dropshot's tiles.
- **From the simulator:** ground contact, jumping, flipping, supersonic, handbrake, boosting, their timers, and ball touches.
- **From both:** whether a jump or flip is used.
  It counts as used as soon as either one reports it, so the policy is never offered a move that the car has already spent.
  When the game gives a move back, as after a flip reset, the car gets it back within a few ticks, even if the simulator missed the cause.

### How it stays in step

Each packet steps the simulator with the inputs that the game applied.
A car that has drifted from the packet is set back to it.
After a break in play, a demolition, or a respawn, the simulator starts again from the packet.

To measure how closely it follows a recorded match, use `RLBot --score-tracking`,
described in [RLBot match recording and offline replay](../../tools/rlbot/capture/README.md).
A replay uses the shadow arena and look-ahead settings that the match was recorded with.

## Action timing

In training, an action first applies `actionDelay` ticks after the state that it was decided on.
The runner times each action so that the same is true in the game.

### Input delay

The game takes at least one tick to apply the controls it receives, and often takes longer.
This is the *input delay*.
Training has one tick too, so only the ticks beyond the first need correcting.
The runner measures the input delay during play, and sends each action that many ticks sooner.

For example, suppose that the model trained with an `actionDelay` of 7 and the input delay is 3 ticks.
Two of those ticks are extra, so the runner sends each action 5 ticks after the decision instead of 7.

The runner assumes an input delay of one tick until it has measured four changes of its controls.
To log each change in the measurement, pass `--debug`.
To use a fixed delay instead, pass `--input-delay <ticks>`.
With `--input-delay 1`, nothing is sent early.

### Look-ahead

The runner can only send an action early if the action was going to wait.
With an `actionDelay` of 0, which is the default, there is no wait to shorten.
Every action then lands late by the input delay less one tick.
With `--debug`, the runner logs how late that is.

The *look-ahead* makes up the difference by deciding for the moment when the action will land.
It copies the shadow arena, steps the copy forward by the missing ticks, and gives the policy the predicted cars, ball, boost pads, and Dropshot tiles.
For example, with an `actionDelay` of 0 and an input delay of 3 ticks, the policy decides on the state 2 ticks ahead.

During those ticks, the bot's own cars apply the controls that the runner has already sent, and every other car holds its last input.
The prediction never uses controls older than the ones the game already shows.

The look-ahead needs the shadow arena, and is on whenever the shadow arena is.
To turn it off for one launch, pass `--look-ahead off`.

### Goals, kickoffs, and slow decisions

- **Between episodes:** through a goal, its replay, and the kickoff countdown, the runner sends neutral controls.
  The kickoff's first packet gets a decision at once, as an episode's first step does in training.
- **Slow decisions:** each bot answers the newest packet, so a slow decision skips packets instead of falling behind.

### Test play under more lag

To test how the bot plays with more lag than your machine has, pass `--add-input-delay <ticks>`.
The runner then holds every output back by that many ticks before it goes to the game.
It measures the added delay as it would a real one, and makes up what it can.
After each kickoff, the car has neutral controls until the first output has waited its ticks.

To test uneven lag, pass a range, such as `--add-input-delay 2-5`.
Each change of the controls draws its own delay from the range, and a change that would arrive after a newer one never reaches the game.
The runner aims for the median delay, so an action that takes longer or shorter still lands off by the difference.

Two limits apply when you combine this with `--input-delay`:

- A fixed `--input-delay` is the game's own delay.
  The runner adds `--add-input-delay` to it.
- A range needs `--input-delay auto`.
  The measurement is wrong when the range is wider than the usual time between changes of the controls.

A recording keeps both what the runner decided, in each callback's `schedule`,
and what went to the game after it was held back, in its `controls`.

## Run the RLBot regression tests

This section is for contributors who change the runner.

1. Configure the `rlbot` preset with tests enabled:

   ```powershell
   cmake --preset rlbot -DRLBOT_BUILD_TESTS=ON
   ```

1. Build, and run the tests with the `RLBot` CTest label:

   ```powershell
   cmake --build --preset build-rlbot
   ctest --test-dir out/build/rlbot -L RLBot
   ```

To also run the policy and packet checks on CUDA, set `ROCKETFORGE_TEST_GPU=1`.

To compile a generated submission package as a separate check,
set `ROCKETFORGE_SUBMITTAL_TEST_PACKAGE_DIR` to an absolute path that doesn't exist yet,
and run the `SubmittalExport.WritesPortableBobPackage` test in `ForgeTrainingTests`.
The test writes the package there.
It holds placeholder checkpoints for packaging checks, not a playable model.
