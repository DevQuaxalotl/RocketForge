# catSim adapter

Runs [catSim](https://github.com/adventure-gpt/catsim-public) as a RocketForge simulation engine.
This folder holds the adapter only.
catSim itself isn't part of RocketForge, and neither is the game data it needs; you add both.

catSim is written in Rust and has no C++ API.
`bindings/` is a small C interface over it, which `src/CatSimBackend.cpp` calls.

## Add the engine

1. **Rust.**
   The adapter builds catSim with the Rust toolchain RocketSim v3 already uses.
   If your build has RocketSim v3, you have it; otherwise run `tools/setup/install_rust.ps1` (Windows) or `tools/setup/install_rust.sh` (Linux).
1. **catSim's source.**
   From the root of your RocketForge checkout:

   ```text
   git clone https://github.com/adventure-gpt/catsim-public Sims/CatSim/upstream
   ```

1. **catSim's game data.**
   catSim reads tables and arena meshes that its own dumper writes from your copy of Rocket League.
   Follow [catSim's readme](https://github.com/adventure-gpt/catsim-public#five-minutes-to-a-first-simulation) to make the `catsim_data` folder,
   then either copy its contents to `Sims/CatSim/data`, or set the `CATSIM_DATA` environment variable to where it is.
   The data comes from the game, so don't share it; git ignores `Sims/CatSim/data`.
1. **Configure and build** as usual.
   The configure output says `catSim engine: added` with its version, and `ForgeConsoleTrainer list engines` lists it as engine 101.
   Without the game data the engine is still listed, marked as unable to run, with where it looked.

For a clone kept somewhere else, name it when you configure:

```text
cmake --preset forge -DROCKETFORGE_CATSIM_DIR=D:/code/catsim-public
```

To train on it, set `trainingEngineVersion = 101;` in your agent's constructor.
See [Custom simulators](../../Documentation/Features/CustomSimulators.md#train-on-it).

## What the adapter does

- **Soccar at 120 ticks a second, with the standard boost pads.**
  That is what catSim simulates; other modes, tick rates, and custom pads are refused with the reason.
- **Stock car bodies only.**
  catSim reads each body from the game data, so a car must be the Octane, Dominus, Plank, Breakout, Hybrid, Merc, or Psyclops preset.
- **At most five cars a team**, the number of kickoff spots.
  The engine tests add up to three cars and the training test is 1v1; 3v3 was stepped by hand with random controls.
- **Add every car before setting a state.**
  catSim builds its world when its cars are known, so adding a car rebuilds the arena at a kickoff.
- **Kickoffs** use catSim's own kickoff spots, picked from the seed.
- **After a goal** catSim takes the ball away.
  The adapter reports the ball where it crossed the line until the ball is set or a kickoff starts; the cars keep driving.
  catSim's own wait after a goal is skipped, so the goal's explosion doesn't push the cars, as it doesn't in RocketSim.
- **Touches** are recorded on every tick a car is in contact with the ball, as RocketSim records them.
- **Demolitions.**
  catSim doesn't say which car a demolition destroyed, so the adapter takes the nearest opponent demolished on that tick.
  A car that demolishes two cars in one tick reports one of them.
- **Fields catSim doesn't keep.**
  A touch records its tick and the ball's position, but not where on the ball it landed or the extra speed it added.
  `supersonicTime` reads 0, and `airTime` is counted by the adapter.
  `hasJumped` also reads true after a dodge made without a first jump.
- **Goal replay** is refused, because the adapter doesn't declare that setting a car's state restores it exactly.
- **A fault inside catSim** during a step ends the program with catSim's message, because a Rust panic can't cross into C++.

## Build beside RocketSim v3

RocketSim v3's bindings and this adapter's are two Rust static libraries linked into the same programs.
They link together only while both are built by the same Rust toolchain and this one is built without link-time optimization,
which `bindings/Cargo.toml.in` and `bindings/rust-toolchain.toml` set.
Change either and the link fails with duplicate symbols from Rust's standard library.
`bindings/rust-toolchain.toml` carries the same pin as `ForgeTraining/RLGym/RocketSimV3/bindings/rust-toolchain.toml`, so change the two together.
A toolchain named with `-DROCKETSIM_V3_RUST_TOOLCHAIN=` is used for catSim too.

## On another machine

The engine looks for its game data in `Sims/CatSim/data` of the checkout it was built from, or in the folder `CATSIM_DATA` names.
A trainer or an RLBot runner moved to another machine needs the data there too, with `CATSIM_DATA` set to it;
without it, a bot that trained on catSim refuses to start, with where it looked.
The Docker image leaves `Sims/CatSim/data` out (`.dockerignore`), so the data isn't pushed to a registry with the image.
Mount your data into the container and set `CATSIM_DATA` to the mounted folder.

## Tested with

catSim 0.1.3, commit `e28fcd03fece`, on Windows with MSVC and Rust 1.99.0.
RocketForge's engine tests (`AddedEngines/SimConformance.*/Engine101`) and a short training run (`Engines/AddedEngineTraining.*/Engine101`)
run on it whenever the engine and its game data are in the build; without the data they report as skipped.
The adapter reaches into catSim's internals more than its Python API does, so a newer catSim might not compile against it;
if the build breaks, check out the commit named at the start of this section.
The Linux build hasn't been tried.
