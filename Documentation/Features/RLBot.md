# Play your bot in Rocket League with RLBot

[RLBot](https://rlbot.org/) runs bots in real Rocket League matches.
RocketForge ships an RLBot runner that loads a trained segment and plays it with the same observation builder,
action parser, and action delay that it trained with.

## How it fits together

| Piece | Where it lives | What it is |
|---|---|---|
| RLBot runner | `RLBot.exe`, built by the `rlbot` preset | One executable that contains every agent compiled into RocketForge. |
| Agent RLBot template | `Bots/<bot>/<Agent>/rlbot/` | The `bot.toml`, `loadout.toml`, `device.txt`, and `run.bat` that every export of the agent starts from. Edit the bot's loadout and display details here. |
| Segment export | `Models/<Build>/segments/<Segment>/rlbot/` | A self-contained bot folder for one segment: the runner, the agent setup, and launch scripts that point at the segment's newest checkpoint. |
| Discovery configs | `Bots/<bot>/<Agent>/rlbot_exports/` | One `.bot.toml` per exported segment. Add this folder to RLBot, and every export of the agent appears in RLBot's bot list. |
| Submission package | A folder you choose | A package for the RLBot bot pack, built with Bob the Bot Builder. |

## Before you begin

- Install Rocket League and [RLBot v5](https://rlbot.org/).
- Build RocketForge and train at least one segment.
  For a walkthrough, see [Get started with RocketForge](../GettingStarted.md).

## Build the RLBot runner

The runner has its own configure preset, `rlbot`, so it builds in its own tree, `out/build/rlbot`.
Build it with the `build-rlbot-all-agents` build preset.
That preset builds the runner and then updates every agent's `rlbot` folder automatically:
it copies in the new `RLBot.exe` and regenerates `run.bat`.
Exports start from that folder, so every agent picks up the new runner without any manual copying.

Build it in one of the following ways:

- **Visual Studio or Rider:** open the repository folder, select the **RLBot** configure preset,
  and then build with the **RLBot, copied into every agent** build preset.
- **Command line:** in an **x64 Native Tools Command Prompt for VS 2022**, from the repository root, run:

  ```powershell
  cmake --preset rlbot
  cmake --build --preset build-rlbot-all-agents
  ```

Build the runner once with the agents, observation builders and action parsers you plan to use.
One attention-capable runner loads both dense and attention checkpoints, including different layer sizes, widths and head counts.
Rebuild when adding a new C++ agent or component implementation.
The `build-rlbot` preset builds only the runner in `out/build/rlbot`, and leaves the agents' folders unchanged.

The runner is built with CUDA support by default (`RLBOT_USE_GPU=ON`),
and that build still runs on the CPU when you ask it to.
To build a CPU-only runner, configure with `cmake --preset rlbot -DRLBOT_USE_GPU=OFF`.

Each export holds its own copy of `RLBot.exe`, so the `rlbot` preset keeps the file to a few megabytes.
It builds without the fused CUDA kernels that training uses, which would add about 100 MB,
and the linker drops the code that the runner never calls.
Play then runs the model through LibTorch alone, which gives the same results within FP32 rounding.
To build a runner with the kernels, configure with `cmake --preset rlbot -DROCKETFORGE_CUDA_MODEL_KERNELS=ON`.

## Export a segment

An export makes one segment playable in RLBot.

1. Export the segment.
   Without `--segment`, the command exports the build's active segment:

   ```powershell
   ForgeConsoleTrainer export-rlbot --agent example-agent
   ```

   To export another segment, find its id with `ForgeConsoleTrainer list segments`, and pass it with `--segment`.
   In ForgeGUI, open the **File Management** tab, select the segment, and click **Export to RLBot**.
1. Check the export.
   `ForgeConsoleTrainer list segments` shows exported segments in its `exported` column.

The export copies the runner and the agent's RLBot template into the segment's `rlbot` folder,
and writes a discovery config to the agent's `rlbot_exports` folder.

For a direct launch, `RLBot.exe example-agent --model-dir <checkpoint-folder>` looks for `agent_setup.json` alongside the weights,
or for `training_setup.json` in the owning segment.
Use `--agent-setup <file>` to select either setup file explicitly.
Without a saved setup, the model plays with the agent's current settings, such as its tick skip and action delay, and the runner logs a warning.
Keep each setup with its matching weights.
Portable submissions built for ExampleBot include both stock observation builders.

While the segment keeps training, each checkpoint save refreshes its export:
the launch script moves to the new checkpoint, and the bot's name updates to the new timesteps.
You don't need to export again after more training.

To remove an export, run `export-rlbot` with `--remove`.
Both directions take the build lock, so they refuse while a trainer holds the build.

## Multi-mode and per-team-size bots

A single RLBot bot can bundle several saved segments and select the right model for the live game mode and team sizes.
The runner checks live player counts on every packet,
so it also switches models automatically when players join or leave mid-match.

### Training mode-specific segments with one agent

You do not need separate `Agent` classes to train dedicated 1v1, 2v2, 3v3, or Hoops models:

- **Training queue (GUI)**: open a row's settings on the Training tab and pick its team sizes and game mode under
  [**Train On**](TrainingDashboard.md#train-on).
  You don't need a separate stage for each mode.
- **Settings file (CLI)**: add the same overrides to a queue entry's [`parameterOverrides`](../CLI/SettingsFiles.md#stages):
  `Environment / Team Sizes` (for example `1v1`, `2v2`, or `1v1 x1, 2v2 x1`) and `Environment / Game Mode`.
  `Environment / Max Team Size`, `Environment / Obs Builder`, `Environment / Action Parser`,
  and `Environment / Use Ball Prediction` can be overridden too; in the GUI they are under **More overrides**.
- **Opt-in C++ hooks**: override `Agent::ConfigureForMode(GameMode, int maxTeamSize)`
  and/or `TrainingStage::ConfigureForMode(GameMode, int maxTeamSize, const std::vector<WeightedTeamSize>&)`
  to adapt observation builders, networks, or hyperparameters when a mode or team-size override applies
  (or when a stage calls `ApplyModeProfile`).
  Bots that do not use mode overrides behave identically to before.

### Exporting a multi-mode bot

- **In ForgeGUI (File Management)**:
  - Selecting one segment keeps the single-model flow unchanged.
  - Select two or more segments and click **Export to RLBot** or **Export for Submittal...**
    to open the mode-routing table pre-populated with those segments.
  - You can also open multi-mode export without multi-selecting:
    use the dropdown arrow on **Export to RLBot** (**Export Multi-Mode to RLBot...**),
    or toggle **Route different models by game mode / team size** inside **Export for Submittal...**.
- **In ForgeConsoleTrainer**:
  Pass repeatable `--route [<mode>:]<own>v<other>=<build:segment|segment>` options
  and an optional `--default-segment` fallback to `export-rlbot` or `export-submittal`:

  ```powershell
  ForgeConsoleTrainer export-rlbot --agent example-agent --name "Example Multi-Mode" `
      --route Soccar:1v1=Soccar1v1:v1.00 --route Soccar:2v2=Soccar2v2:v1.00 `
      --route Soccar:1vX=AllModes:v1.00 --route Hoops:2v2=Hoops2v2:v1.00 `
      --default-segment AllModes:v1.00
  ```

Team-size patterns match own team size versus opponent team size (`1v3` is solo vs three; `1vX` is solo vs any; `Any` matches all).
When several routes match, the most specific route wins (exact game mode, then exact own size, then exact opponent size),
falling back to the default model if no route matches.

Local multi-mode exports write a `model_routing.json` manifest under `Models/rlbot_multi_mode/<name>/`
with a discovery `.bot.toml` in `rlbot_exports/`, and pass `--model-routing` from `run.bat`.
Portable Bob submittal packages bundle `rlbot/model_routing.json` and `rlbot/models/<id>/`
along with every observation builder, action parser, and custom encoder needed by the routed models.

## Add your bots to RLBot

You add the folder once per agent.
After that, every segment you export from that agent appears in RLBot.

1. Open RLBot.
1. Open the **Add/Remove** dialog.
1. Add the agent's `rlbot_exports` folder, for example `Bots\ExampleBot\ExampleAgent\rlbot_exports`.
1. Find your bot in the bot list.
   Its name combines the agent, the build, and the segment's timesteps.
1. Add the bot to a team, and start the match.

## Choose the inference device

Each export runs on the GPU by default.
The device comes from the export's `device.txt`, which holds `gpu` or `cpu`.

- To change the default for future exports, edit the agent's `Bots/<bot>/<Agent>/rlbot/device.txt`.
- To change one export, edit `device.txt` in that export's `rlbot` folder.
- To override the device for one launch, pass `--device cpu` or `--device gpu` to the export's `run.bat`.
- When you start `RLBot.exe` directly, the `RLBOT_USE_GPU` build option sets the default.

The runner validates the device before it connects to RLBot, and warms up the policy at the team's batch size.
If the GPU fails to initialize, the runner reports the error and exits; it never falls back to the CPU silently.

The runner prints two lines when it starts, and one when play starts and again whenever the team sizes change.
All start with `RocketForge RLBot:`.

```text
RocketForge RLBot: example-agent on GPU, obs=231, actions=90, FP32, most likely action
RocketForge RLBot: model folder C:\RocketForge\Bots\ExampleBot\ExampleAgent\Models\Default\segments\v1.00_example-basic-score\checkpoints\1000000
RocketForge RLBot: 2v2 match, team batching on
```

The second line is the checkpoint folder the weights load from, so you can tell which model is playing.
The third is the bot's team size against the other team's.

## Team batching (hive mind)

RLBot can run matching teammates in one process.
RocketForge then evaluates the shared policy once per decision for the whole team,
instead of once per car.
Each car still keeps its own observation, action mask, previous action, action delay, and kickoff playback.
Team batching changes how inference runs; it doesn't train a team policy.

Team batching is on by default in the runner, in RLBot exports, and in submission packages.
[RLBot groups bots with the same agent ID on the same team](https://wiki.rlbot.org/v5/botmaking/hiveminds/),
so give different models or versions different IDs.
Each opposing team gets its own process, and a single car works with batching on.

To turn it off for an agent, set `hivemind = false` in the agent's `rlbot/bot.toml`, and export again.
The export keeps an explicit `hivemind = false`, and passes `--hivemind off` to the runner.
For a submission package, clear the team batching option in the export dialog.

When you read development traces, note that `inference_us` is the whole batch's duration repeated for each car,
so don't add it up across teammates.

## What the runner reads from RLBot

The runner turns each RLBot packet into the same `GameState` that training builds from the simulator.
Where the packet doesn't report something, the runner rebuilds it from earlier packets with the rule RocketSim v3 uses:

| Field | Where it comes from |
|---|---|
| `flipTime` | The packet's dodge time while a flip's torque lasts, then a timer that restarts when the torque ends, as in v3. |
| `flipRelTorque` | The packet's dodge direction, as v3 stores it: (0, 0) for a stall. |
| `isBoosting`, `boostingTime`, `timeSinceBoosted` | Each car's boost input and tank, with v3's 0.1 s minimum boost time. |
| `handbrakeVal` | Each car's handbrake input, rising and falling at v3's powerslide rates. |

In Dropshot it also fills the floor and the ball:

- **Floor tiles:** `dropshotTiles` and `dropshotTilesInv` come from the packet's tiles.
  The runner matches RLBot's tiles to `RLGC::DropshotTileLayout` by position when the match starts,
  so the order holds even though the game spaces its tiles slightly wider than RocketSim.
- **Ball charge:** `ball.dsInfo.chargeLevel` is RLBot's charge level plus one, RocketSim's scale.
- **Which floor the ball can damage:** RLBot doesn't report it, so the runner follows v3's rule.
  A touch arms the ball against the toucher's opponents, and the ball disarms when it damages or repairs tiles, or at a goal.
- **Not available:** RLBot doesn't report the hit force the ball has built up or when it last damaged a tile,
  so `ball.dsInfo.accumulatedHitForce` and `ball.dsInfo.lastDamageTick` keep their defaults, unlike in training.

In Heatseeker it also fills `ball.hsInfo`:

- **Which goal the ball seeks:** RLBot doesn't report it, so the runner follows v3's rules.
  A touch sends the ball to the toucher's opponents' goal, and a bounce off a back wall sends it to the other one.
- **Target speed:** `ball.hsInfo.curTargetSpeed` is the speed RLBot reports.
- **Time since the last hit:** `ball.hsInfo.timeSinceHit` counts from the last touch that raised the target speed.

## Shadow arena

A packet reports each car's flags as the game sees them, which isn't always how RocketSim, and so training, sees them.
The clearest case is a jump: the game reports the car as airborne several ticks before its wheels leave the ground,
so the action mask and the observation differ from training right after every jump.

With a shadow arena, the runner keeps a simulator in step with the game, on the engine the agent trained with,
and the policy reads every car through it.
It also gives an observation builder simulator state that packets don't carry, such as ball touches.
Turn it on with `useShadowArena = true;` in the agent's constructor.
Only the runner reads the setting, and saved setups don't record it, so a model that has already trained can turn it on.
RLBot exports run the agent's own code, and submission packages pass `--shadow on` in their launch commands, so both use it too.
If the engine can't play the match's mode, the bot stops with the reason before play starts.

- **From the packet:** each car's position, rotation, velocities and boost, the ball, the boost pads, and Dropshot's tiles.
- **From the simulator:** ground contact, jumping, flipping, supersonic, handbrake, boosting, their timers, and ball touches, as training reports them.
- **From both:** a jump or flip counts as used as soon as either says so, so the policy is never offered a move the car has already spent.
  When the game gives a move back, as after a flip reset, the car gets it back within a few ticks even if the simulator missed why.

Each packet steps the simulator with the inputs the game applied, and a car that has drifted is set back to the packet.
After a break in play, a demolition or a respawn, the simulator starts again from the packet.

`--shadow on|off` overrides the agent's setting for one run.
A replay uses the setting the match was recorded with, and so does the [look-ahead](#action-timing) it enables.
`RLBot --score-tracking` scores how closely it follows a recorded match; see [RLBot match recording and offline replay](../../tools/rlbot/capture/README.md).

## Action timing

The runner times each action so that it reaches the car when it did in training,
where an action first applies `actionDelay` ticks after the state it was decided on.

- **Input delay:** the game applies controls one tick or more after the packet they answer.
  The runner measures that delay during play, and sends each queued action sooner by whatever exceeds the one tick that training has too:
  with a delay of 3 ticks, 2 ticks sooner.
  It assumes one tick until it has measured four changes of its controls, and with `--debug` it logs each change of the delay.
- **Between episodes:** through a goal, its replay and the kickoff countdown, the runner sends neutral controls.
  The kickoff's first packet gets a decision at once, as an episode's first step does in training.
- **Slow decisions:** each bot answers the newest packet, so a slow decision skips packets instead of falling behind.

A model can only make up as much input delay as it has action delay to give.
With an action delay of 0, the default, there is no queued action to send sooner,
so without the look-ahead every action lands late by the game's delay less one tick; with `--debug` the log says by how much.

- **Look-ahead:** with a [shadow arena](#shadow-arena), the runner makes up the rest by deciding on the tick the action will land.
  It steps a copy of the simulator that many ticks ahead and gives the policy the cars, ball, boost pads and Dropshot tiles it predicts.
  Its own cars take the controls already sent, but never ones older than the game already shows, and every other car holds its last input.
  It's on whenever the shadow arena is; `--look-ahead off` turns it off for one run.

`--input-delay <ticks>` replaces the measurement with a fixed delay, and `--input-delay 1` sends nothing early.
Give the game's own delay: the runner adds `--add-input-delay` to it.

`--add-input-delay <ticks>` holds every output back that many ticks before it goes to the game,
to test play under more lag than your machine has.
Each kickoff starts from neutral controls until the first output has waited its ticks.
A range such as `2-5` tests uneven lag: each change of the controls draws its own delay from the range,
and one that would arrive after a newer change never reaches the game.
The runner measures the added delay as it would a real one and makes up what it can.
Under uneven lag it aims for the median delay, so an action that takes longer or shorter still lands off by the difference.
A range needs `--input-delay auto`, and measures wrong when it is wider than the usual time between changes of the controls.
A recording keeps both what the runner decided, in each callback's `schedule`,
and what went to the game once it had been held back, in its `controls`.

## Runner options

`run.bat` passes extra arguments on to `RLBot.exe`, so you can append any of these options to an export's launch command.

| Option | Effect |
|---|---|
| `--device gpu\|cpu` | Inference device for this launch. |
| `--hivemind on\|off` | Team batching. The default is `on`. |
| `--model-dir <folder>` | Checkpoint folder to load, or a folder of numbered checkpoints, from which the newest is used. |
| `--model-routing <file>` | Multi-mode `model_routing.json` manifest mapping game modes and team sizes to checkpoints. It replaces `--model-dir` and `--agent-setup`, and doesn't work with recording or replay. |
| `--agent-setup <file>` | Agent setup snapshot to apply. Exports pass their `agent_setup.json`. |
| `--capture-dir <folder>` | Record the match for offline replay. Off by default. |
| `--replay <file>` | Replay a recording offline, without RLBot. Needs `--model-dir` and `--capture-dir`. |
| `--allow-incomplete` | With `--replay`, accept a recording that was cut off, up to its last complete callback. |
| `--input-delay auto\|<ticks>` | The game's input delay that queued actions are sent early for. The default, `auto`, measures it; see [Action timing](#action-timing). |
| `--shadow on\|off` | Read each car through a simulator kept in step with the game; see [Shadow arena](#shadow-arena). The default is the agent's `useShadowArena`. |
| `--look-ahead on\|off` | With the shadow arena, decide on the tick an action lands when the input delay is longer than `actionDelay` covers; see [Action timing](#action-timing). The default is `on`. |
| `--add-input-delay <ticks>\|<shortest>-<longest>` | Hold every output back this many more ticks, to test play under more lag; a range varies it from one change of the controls to the next. The default is 0. |
| `--debug` | Log diagnostics during play, such as each change in the measured input delay. Off by default. |
| `--check` | Play short simulated matches without RLBot, and fail if the bot can't play; see [Check a bot without the game](#check-a-bot-without-the-game). |
| `--bench` | Time the bot's decisions in simulated matches; see [Check a bot without the game](#check-a-bot-without-the-game). |
| `--list-agents` | Print the agents compiled into the runner. |
| `--help` | Print the options. |

The runner stops with an error on an unknown option, an invalid value, or options that don't go together.

`ROCKETFORGE_MODEL_DIR` sets the checkpoint folder when you don't pass `--model-dir`.
A folder named by either must hold a model, directly or in a numbered checkpoint folder.
Without either, a portable build looks for `model_routing.json` or a checkpoint in its own folder,
then in the agent's model path, then in the working folder; any other launch loads from the agent's model path.

For recording and replay, see [RLBot match recording and offline replay](../../tools/rlbot/capture/README.md).

## Check a bot without the game

The runner can play an exported bot by itself, without RLBot or Rocket League.
Both commands play 10 seconds of game time at each team size up to the agent's `maxTeamSize`, starting from kickoffs.
They use the same code that plays a real match, against cars that only drive forward, in the simulator the bot trained on.

A [multi-mode bot](#multi-mode-and-per-team-size-bots) plays the matches of all its routes and the default model's team sizes instead,
each with the model it would use in a real match.
`X` in a route is filled in with every size up to the model's `maxTeamSize`, so `1vX` plays 1v1, 1v2 and 1v3 for a 3v3 model.
A route for any team sizes plays only even ones, such as 1v1 and 2v2.
A route for any game mode plays only the mode its model trained in, and changing models during a match isn't tested.

- **`--check`** tells you whether the bot can play: run it before you submit a package or start a match.
  It plays each team size as blue and as orange.
  It fails, with exit code 1 and the reason, when the model, its setup, its simulator or the collision meshes don't load,
  when the bot's code throws, or when an observation, the network's output or a control isn't a usable number.
  It also fails when a route names a bigger team than its model's `maxTeamSize`,
  and warns when a match would go to a model that wasn't built for teams that big, or when no match tested one of the models.
  Without padding, an observation's size changes with the team sizes, so it also warns about matches whose observation the model can't read,
  and fails when that leaves none to play.
  The matches it warns about aren't played.
  It also prints how many of its actions the bot used.
  A bot that uses only one or two is probably reading an observation it didn't train on.
- **`--bench`** tells you whether the bot keeps up with the game.
  It plays at the game's speed and prints how long the bot takes to answer the packets it decides on.
  An action has to be ready when it's due to go out, which the runner works out from the model's `actionDelay` (see [Action timing](#action-timing)).
  With an `actionDelay` of 0 or 1 that is one tick, 8.33 ms, and with 7 it is seven ticks.
  The `late` column counts the decisions that took longer.
  Rocket League isn't using the machine during the test, so leave some room.

```powershell
.\run.bat --check
.\run.bat --bench --device cpu
```

In a submission package, run `RLBot.exe --check` instead.
The other options apply as they do in a match, so `--shadow on` shows what the shadow arena costs.
The look-ahead only runs when the input delay is longer than the model's `actionDelay` covers.
To time it, add a delay longer than the `actionDelay`: with an `actionDelay` of 0, `--shadow on --add-input-delay 3` looks 3 ticks ahead.
With `--hivemind off`, a decision is the time for all the team's cars added up.
In a match those cars decide side by side, so the bench then doesn't say whether the bot keeps up.

Ball touches aren't simulated in the packets, so the ball is never armed in Dropshot and never seeks a goal in Heatseeker.

## Package a bot for the RLBot bot pack

A submission package contains only your bot's inference sources, its checkpoint, and its build scripts,
with no dependency on a RocketForge checkout.
Those sources include any [custom encoder](CustomEncoders.md#playing-in-rocket-league) the bot's networks name, but not its CUDA kernels.
You build it with [Bob the Bot Builder](https://wiki.rlbot.org/).

1. Export the package:

   ```powershell
   ForgeConsoleTrainer export-submittal --agent example-agent --out C:\RLBotSubmissions
   ```

   The command prints the package path.
   In ForgeGUI, open the **File Management** tab, select the segment, and click **Export for Submittal**.
1. Build the package with Bob.
   A CPU package builds with a plain `bob build`, as the bot pack runs it.
   To build locally with a LibTorch of your own, run `python scripts/build_bob.py --libtorch "C:/path/to/libtorch"` in the package folder.

Packages target the CPU by default, because the RLBot bot pack builds only CPU bots,
and the agent's `device.txt` doesn't change that default.
CPU packages run on Windows and Linux.

To build a GPU package for Windows with an NVIDIA GPU,
pass `--device gpu`, or select the GPU option in the export dialog, and build it with `scripts/build_bob.py`.
GPU packages use a shared CUDA LibTorch, following
[GGLBot's bob-gpu branch](https://github.com/SubparN0va/GGLBot/tree/bob-gpu).
Packages never bundle the LibTorch DLLs.
The package's own README explains where the runtime looks for them, and the `LIBTORCH_CUDA_ROOT` and `LIBTORCH_CPU_ROOT` overrides.

To change a package's device after you export it, edit its `rlbot/device.txt`, and rebuild the package.

## Troubleshooting

### `RLBot export executable is missing for <agent>`

The agent's `rlbot` folder has no `RLBot.exe`.
Build the `build-rlbot-all-agents` preset, as described in [Build the RLBot runner](#build-the-rlbot-runner), and export again.

### The bot doesn't appear in RLBot

Check that you added the agent's `rlbot_exports` folder, not the agent's `rlbot` folder or a segment folder,
and that `rlbot_exports` contains a `.bot.toml` for the segment.

### `Failed to construct agent '<agent>'`

The runner was built before the agent existed.
Rebuild the `build-rlbot-all-agents` preset.

### `This bot can't run in this RLBot build`

The segment trained on a simulation engine that this runner wasn't built with, such as RocketSim v3.
Install that engine's prerequisites, and rebuild the runner.
For more information, see [Simulation engines](SimulationEngines.md).

### `RocketForge RLBot: GPU initialization failed`

CUDA or the CUDA build of LibTorch isn't available.
Install them, or set the export's `device.txt` to `cpu`.

## Run the RLBot regression tests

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
set `ROCKETFORGE_SUBMITTAL_TEST_PACKAGE_DIR` to a new, absolute scratch folder,
and run the `SubmittalExport.WritesPortableBobPackage` test.
That package holds placeholder checkpoints for packaging checks, not a playable model.
