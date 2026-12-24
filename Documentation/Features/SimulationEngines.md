# Simulation engines

RocketForge can train and play on two versions of the RocketSim simulator: RocketSim v2 and RocketSim v3.
Both are built into the same executables, and each agent chooses which one it trains on.
This page shows you how to build v3, how to choose an engine and a ball predictor for your agent,
how each tool picks its engine, and where the two engines behave differently.

For how the engines are wired in, see [Simulation engine internals](../Internals/SimulationEngines.md).
Other simulators can be added beside these two.
RocketForge includes the adapters for RocketGPU's CPU simulator and for catSim, which build once you clone the simulator in,
and you can write an adapter for any other; see [Custom simulators](CustomSimulators.md).

## Which engines your build has

v2 is always built.
v3 is built when two things are present:

- The v3 source, the `ForgeTraining/RLGym/RocketSimV3/upstream` submodule.
- A Rust toolchain.

Without them, the build still succeeds, with v2 only.
Agents train on v3 unless they choose another engine, ExampleBot included,
so on a v2-only build an agent needs `trainingEngineVersion = 2` to train.

After it configures, `tools/build/build_and_test.ps1` prints an engines line, for example:

```text
Engines: v2 (built), v3 (built)
```

When v3 isn't built, the line gives the reason.
RocketForge never falls back from one engine to the other:
work that needs an engine your build lacks stops with a message that names the fix.
In ForgeGUI, that message is a **Simulator not available** dialog.

## Build v3

1. Initialize the v3 source, if you didn't clone with `--recursive`:

   ```powershell
   git submodule update --init ForgeTraining/RLGym/RocketSimV3/upstream
   ```

1. Install Rust.
   On Windows, run `tools/setup/install_rust.ps1`; on Linux, run `tools/setup/install_rust.sh`.
1. Configure and build again.
   The engines line now shows `v3 (built)`.

The pinned Rust toolchain is 1.99.0, set in `ForgeTraining/RLGym/RocketSimV3/bindings/rust-toolchain.toml`,
and the minimum is 1.95.
To build once with another installed rustup toolchain, without changing your default, set `ROCKETSIM_V3_RUST_TOOLCHAIN`.

The `ROCKETFORGE_ENABLE_V3` CMake option controls the build:

| Value | Effect |
|---|---|
| `AUTO` | Builds v3 when it can. This is the default. |
| `ON` | Fails the configure step when v3 can't be built. The Docker training image uses `ON`, so it never ships with v2 only. |
| `OFF` | Never builds v3. |

## Choose an engine for your agent

Set the engine in your agent's constructor.
`Bots/ExampleBot/ExampleAgent/src/ExampleAgent.cpp` shows these settings.

| Field | Values | Meaning |
|---|---|---|
| `trainingEngineVersion` | `2`, `3`, or an added engine's number | The engine that runs training games. The default is `3`. |
| `ballPredictionEngineVersion` | `0`, `2`, `3`, or an added engine's number | The engine that predicts the ball's path for observations. `0`, the default, follows the training engine. |
| `useBallPrediction` | `true` or `false` | Whether the agent's observations use ball prediction. |

`ForgeConsoleTrainer list engines` prints the engines in your build with their numbers.

These settings apply to new training.
Once a segment exists, its saved setup decides, as described in [What a checkpoint remembers](#what-a-checkpoint-remembers).

Ball prediction always runs at the engine's native 120 Hz.
Each model predicts with its own prediction engine,
so a model trained with v2 prediction keeps v2 prediction even in a v3 match.

If you write a custom observation builder that reads ball prediction,
call `GameState::GetFutureBallState()` rather than a RocketSim arena directly,
so that it uses the agent's prediction settings.

## How each tool picks its engine

| Tool | Engine |
|---|---|
| Training | The engine in the agent setup, or in the checkpoint that training continues from. Before it starts, the queue checks that every engine its stages need is built, including each stage's ball-prediction engine, and each stage logs the engines it uses. The **Training** tab has no engine control. |
| Debug rendering | The engine in the selected checkpoint's saved setup. Imported models use their current agent definition. |
| Param Testing | The baseline checkpoint's engine and ball predictor. |
| Model benchmarking | The engine you choose in **Test Setup > Simulation Engine**, for every model. A new setup starts on v3. Each model keeps its own ball predictor. For more information, see [Model benchmarking](ModelBenchmarking.md). |
| RLBot | The real game supplies the physics; the model keeps its own ball predictor, which in Dropshot predicts on the floor as the game reports it. A runner built without an engine that the model needs refuses to start. |

Observations use the ball-prediction engine even when `useBallPrediction` is off,
so the queue checks that engine too.

## What a checkpoint remembers

Each segment's `training_setup.json` records the engine, the ball-prediction engine, and whether ball prediction is on.

- Continuing a checkpoint, branching from one, and later queue stages all keep the checkpoint's engine settings,
  even if you've since changed the agent's defaults.
- Checkpoints saved before RocketForge recorded an engine count as v2.
- A checkpoint with malformed engine settings is an error, rather than a guess.

Loading an old setup never rewrites it on disk.

## Engine differences

The two engines aren't physically identical, and their trajectories differ.
The following differences are known, and deliberately left as they are.
If your rewards or observations read one of these fields, treat it as engine-specific.

| Field or behavior | v2 | v3 |
|---|---|---|
| `obsOnGround` | `isOnGround && !isJumping`, the RLBot-style flag that turns false as soon as a jump starts. | `isOnGround`. |
| `supersonicTime` | Time spent supersonic. | Always 0. v3 keeps a grace timer for the time since dropping below supersonic speed, which isn't exposed. |
| `tickCountWhenExtraImpulseApplied` (ball hit info) | Set when the extra-impulse hit applies. | Never set (0). |
| Setting the ball in Hoops | Restarts the launch delay. | Doesn't restart the launch delay. A `BallState` with `ticksSinceKickoff` set moves it to that age. |
| Respawn spots after a seeded kickoff | Drawn from the current random engine. | Follow from the seed. |
| Prediction after a same-tick ball set | Stale until the next step. | Refreshed immediately. |
| `jumpTime` | Time since the jump started, counting until the car lands; 0 after that. | Never stops counting. It restarts when a jump starts, and again when the jump ends. |
| `flipTime` | Time since the flip started, counting until the car lands; 0 after that. | Never stops counting. It restarts when a flip starts, and again when the flip's torque ends. |
| Tick rate | Configurable per arena. | 120 Hz only. Creating a v3 arena at another rate throws an exception. |
| Which Dropshot floor the ball damages | Either side until the ball is charged; a charged ball damages only the side opposite its last touch. | Only the side opposite its last touch, at any charge. An untouched ball, or one that has just damaged a tile, damages nothing until it's touched again. |

No observation builder or reward in this repository reads `jumpTime`, `flipTime` or `supersonicTime`.
In RLBot play, `obsOnGround` comes from the game's `isOnGround`, or from the simulator when the agent uses the [shadow arena](RLBot.md).

v3 also doesn't support v2-only solver options, custom boost-pad layouts, or mutators.
It rotates the ball natively by default.
Setting a game state teleports objects and doesn't restore the solver's caches.

`ForgeTrainingTests/SimEngineDifferences_tests.cpp` checks the first five differences,
so a change in either engine shows up as a test failure.

## Supported game modes

Soccar is the validated game mode.
An agent trains in the mode its `gameMode` names, which is Soccar unless the agent sets it.

Dropshot runs on both engines.
Its arena has no boost pads, so `GameState` reports no boost locations there;
an observation builder or reward that reads the 34 Soccar pads needs its own Dropshot version.
Cars spawn with 100 boost, which recharges.
`GameState::dropshotTiles` holds each floor tile's damage, in the order of `RLGC::DropshotTileLayout`:
sorted by y and then x, as RLBot's packet orders them.
`dropshotTilesInv` is the same floor seen from orange's side.
The ball's charge is in `GameState::ball.dsInfo`.
`DropshotKickoffState` keeps the floor between episodes the way a match does.
After a goal it repairs only the conceding team's floor, as the game does,
and one goal in six (by default) repairs both, standing in for a new match.
After an episode that ends without a goal, such as a timeout, both floors stay as they were, like an overtime kickoff.
Goal replay doesn't support Dropshot.
The game event tracker reports goals there but no shots or saves, because it can't predict a Dropshot goal.
The same holds in any mode `Arena::CanPredictGoals` doesn't list.

Heatseeker and Snowday run on Soccar's arena.
Their kickoffs and goals are tested on both engines, but their gameplay isn't validated against the game.
Hoops needs its own collision meshes, and Hoops gameplay isn't validated.
Its 20 boost pads (`RLGC::CommonValues::BOOST_LOCATIONS_HOOPS`) are sorted by y and then x,
matching RLBot's order and mirroring across the center for orange.
Stock `EntityObs` supports Hoops (writing the 20 Hoops pad values followed by 14 zero-padded slots to keep `EntityObsLayout` fixed-width),
and the entity encoder's `bigPadTokens` and `boostPadTokens` use the Hoops pad locations when the agent's mode is Hoops.
The other stock observation builders (`DefaultObs`, `DefaultObsPadded`, `AdvancedObs`, and `AdvancedObsPadded`) require the 34 Soccar boost pads
and refuse modes with a different pad count, such as Hoops and Dropshot;
bots for Dropshot provide their own observation builder.
