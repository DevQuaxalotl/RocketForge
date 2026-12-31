# Custom simulators

RocketForge trains on RocketSim v2 or v3, and you can add another simulator to your own checkout without changing RocketForge.
Training, debug rendering, model benchmarking, and ball prediction then run on it as they do on RocketSim.

RocketForge calls a simulator an *engine*.
This page shows you how to write the *adapter* that connects one, in these steps:

1. [Write the backend](#write-the-backend), a class that drives your simulator.
1. [Register it](#register-it) under a number.
1. [Build it](#build-it) from a folder under `Sims/`.
1. [Test it](#test-it) with RocketForge's engine tests.
1. [Train on it](#train-on-it).

You might not need to write anything.
RocketForge already includes the adapters for two simulators, [RocketGPU](../../Sims/RocketGPU/README.md) and [catSim](../../Sims/CatSim/README.md).
To use one, you clone the simulator in; see [Sims](../../Sims/README.md).
To choose between the engines you have, see [Simulation engines](SimulationEngines.md).

`ForgeTrainingTests/CustomSimEngine/` holds a small working example, which the test suite trains on.
Its cars never jump and are never demolished, so it doesn't pass the [engine tests](#test-it) that need those.

## Engine requirements

RocketForge steps many *arenas* at once, where an arena is one game.
Your engine provides them one at a time, on the CPU.
Each arena must do the following:

- Hold one ball, the cars that are added to it, and the mode's boost pads.
- Step a number of ticks with one set of controls per car.
- Let RocketForge read and set the state of the cars, ball, and pads between steps.
- Start a kickoff from a seed.
- Tell whether the ball has scored.
- Predict the ball's path.

RocketForge calls each arena from one thread at a time, but it makes and steps different arenas on several threads at once.
If your engine shares state between arenas, it has to guard that state.

A simulator that steps every arena in one call, or that runs on the GPU, doesn't fit this design.
See [Limits](#limits).

## Write the backend

Derive a class from `RocketSim::EngineBackend::ArenaBackend`, which `RocketSim/ArenaBackend.h` declares.
One object of your class is one arena.

RocketForge passes its own value types, such as `CarState`, `BallState`, and `CarControls`.
Your class converts between those and your simulator's types.
They use Rocket League's units: unreal units, radians, and seconds.

The following class declares every function that you must write:

```cpp
#include <RocketSim/EngineRegistry.h>

namespace MySim {
	class Backend : public RocketSim::EngineBackend::ArenaBackend {
	public:
		Backend(RocketSim::GameMode mode, const RocketSim::ArenaConfig& config, float tickRate);

		uint32_t AddCar(RocketSim::Team team, const RocketSim::CarConfig& config) override;
		void Step(int ticks, uint64_t startTick, const RocketSim::CarControls* controls, RocketSim::EngineBackend::StepResult& out) override;

		RocketSim::CarState GetCarState(uint32_t idx) override;
		void SetCarState(uint32_t idx, const RocketSim::CarState& state) override;
		void ResetCarStepContact(uint32_t idx) override;

		RocketSim::BallState GetBallState() override;
		void SetBallState(const RocketSim::BallState& state) override;

		uint32_t NumPads() override;
		RocketSim::BoostPadConfig GetPadConfig(uint32_t idx) override;
		BoostPadStateRaw GetPadState(uint32_t idx) override;
		void GetPadTimers(RocketSim::BoostPadTimers* out) override;
		void SetPadState(uint32_t idx, const BoostPadStateRaw& state) override;

		void ResetToRandomKickoff(int seed) override;
		bool IsBallScored() override;
		int PredictBall(const RocketSim::BallState& start, int numTicks, RocketSim::BallState* out) override;
	};
}
```

The following sections say what each part must do.

### Constructor

The constructor makes an empty arena for the game mode.
If your simulator can't run the mode, the tick rate, or an `ArenaConfig` setting, throw `std::invalid_argument` with a message that says which one.

### Add cars

`AddCar` returns the car's index.
Indices run 0, 1, 2 in the order that cars are added.
Every other function names a car by this index.

### Step

`Step` runs `ticks` ticks.
`controls` holds one entry per car index, and `startTick` is the number of the step's first tick.
Report what happened in `out`:

- **`out.bumps`:** clear the list, then add each bump and demolition in tick order.
- **`out.lastScoredTick`:** set it to the last tick of this step that ended with the ball past a goal line, counting from 1.
  Leave it at 0 if there was none.

### Car state

`GetCarState` and `SetCarState` read and write a whole car.
Most fields mean what their names say.
The following ones have rules:

| Field | Rule |
|---|---|
| `ballHitInfo` | Holds the car's latest touch, and keeps it across steps. |
| `ballHitInfo.tickCountWhenHit` | The tick of the touch, counted from `Step`'s `startTick`. |
| `ballHitInfo.ballPos` | The ball's position when that tick began. |
| `wasOnGroundDuringStep` | Becomes true when the car touches the ground, and stays true until `ResetCarStepContact`. |
| `carContact.otherCarID` | The other car's index plus one, or 0 for no contact. |
| `tickCountSinceUpdate` | Starts over when a state is set. |

If your simulator has no value for a field, leave the field at its default.
First check whether your observation builder or rewards read it.

### Boost pads

Report the mode's standard pads, in any order.
RocketForge matches them to the game's pads by position, and stops with an error when the count differs.

Soccar has 34 pads, and `RLConst::BoostPads` holds their positions.
Dropshot has none.

### Kickoffs and goals

- `ResetToRandomKickoff` places the ball and the cars for a kickoff.
  The same seed must give the same kickoff.
  We recommend that it also gives the same respawn spots afterward.
- `IsBallScored` returns whether the ball is past a goal line at this moment.

### Ball prediction

RocketForge calls `PredictBall` on an arena that has no cars.
Start the ball at `start`, and write its state after each of `numTicks` ticks to `out`.
Return the index of the first state that has scored, or -1 if none has.

### Optional functions

`ArenaBackend` has defaults for its other functions, and most engines keep them.
Override them in these cases:

| Function | Override it if |
|---|---|
| `GetTiles`, `SetTiles` | Your engine runs Dropshot. The defaults throw an exception. |
| `ContinuePrediction` | A prediction changes the arena, as breaking Dropshot tiles does. It works like `PredictBall`, but `start` is where the last prediction ended. The default calls `PredictBall`. |
| `GetCarContinuation`, `SetCarContinuation`, `GetBallContinuation`, `SetBallContinuation` | Your engine keeps state between ticks that `CarState` and `BallState` leave out. |
| `Clone` | Your simulator can copy an arena exactly. See [Exact copies](#exact-copies). |
| `ShiftArenaTick` | You override `Clone`, and the backend stores ticks such as `ballHitInfo.tickCountWhenHit`. It moves those ticks when a copy is restored into an arena with a higher tick count. |

An engine without Dropshot refuses the mode in its constructor, so nothing calls its tile functions.

### Exact copies

Two features copy an arena: the RLBot runner's [look-ahead](RLBot.md#look-ahead), which steps a copy on every decision,
and [goal replay](TrainingStages.md#goal-replay), which saves arenas and resumes them later.

`Clone` returns a copy of the whole arena that steps exactly as the original does.
If you don't override it, RocketForge builds a new arena and copies the state through your getters and setters.
That works for the look-ahead, but it has two costs:

- The copy leaves out anything that your simulator keeps between ticks and the getters don't return.
  It stays close to the original for a few ticks, and can then drift.
- Building an arena can take longer than a tick.

If setting a state in your engine leaves nothing of the state before it, you can avoid both costs without `Clone`.
Declare [`restoresCarStateExactly`](#optional-settings), and the look-ahead reuses one copy by setting its state again.

## Register it

Register the class under a number and a display name, in its `.cpp` file:

```cpp
REGISTER_SIM_ENGINE(1500, "My sim", MySim::Backend)
```

### Choose the number

Use 1000 or more for an engine of your own.
RocketForge keeps the lower numbers, and refuses to register an engine under one below 100:

| Numbers | Used for |
|---|---|
| 2 and 3 | RocketSim v2 and v3. |
| 100 to 999 | Adapters that come with RocketForge, such as 100 for RocketGPU and 101 for catSim. |
| 1000 or more | Your own engines. |

The number identifies the engine in every training setup, benchmark result, and start library made on it.
It's also part of the setup hash.
This has two consequences:

- Don't change the number after you train on the engine.
  A change splits your existing models off into new segments.
- If you share the engine, other people must use the same number to load each other's models.

Two engines in one program can't have the same number.

### Optional settings

The macro covers an engine that needs no setup, runs every mode, and doesn't report a version.
For anything else, fill in an `EngineDefinition` and call `RocketSim::RegisterEngine` instead of the macro:

```cpp
namespace {
	const bool REGISTERED = [] {
		RocketSim::EngineDefinition engine;
		engine.id = 1500;
		engine.displayName = "My sim";
		engine.revision = MySim::Version();
		engine.createArena = [](RocketSim::GameMode mode, const RocketSim::ArenaConfig& config, float tickRate, const uint64_t&) {
			return std::unique_ptr<RocketSim::EngineBackend::ArenaBackend>(std::make_unique<MySim::Backend>(mode, config, tickRate));
		};
		engine.init = [](const std::filesystem::path& collisionMeshesFolder, bool silent) { MySim::LoadData(collisionMeshesFolder); };
		engine.isInitialized = [] { return MySim::IsLoaded(); };
		engine.canRun = [](RocketSim::GameMode mode) { return mode == RocketSim::GameMode::SOCCAR; };
		RocketSim::RegisterEngine(std::move(engine));

		return true;
	}();
}
```

`id`, `displayName`, and `createArena` are required.
`createArena` makes one arena or throws an exception, and never returns null.
The other fields are optional:

| Field | Meaning | If you leave it out |
|---|---|---|
| `init` | Loads what the engine needs before its first arena. | Nothing is loaded. |
| `isInitialized` | Returns whether `init` has loaded the engine. | The engine counts as loaded once `init` has returned. |
| `canRun` | Returns whether the engine can run a mode. | The engine runs every mode. |
| `revision` | The engine's own version, which benchmark results record. | No version is recorded. |
| `unavailableReason` | Why this build can't run the engine, for example because a library is missing. | The engine can run. |
| `restoresCarStateExactly` | Whether setting the state of a car, the ball, a pad, or the tiles leaves nothing of what it overwrote. | False. |
| `supportsExactSnapshot` | Whether RocketForge can save an arena and resume it without drift. | False, unless `restoresCarStateExactly` is true. |

Some of these need more care:

- **`init`** receives the folder of RocketForge's collision meshes.
  Some programs call it more than once, so it must do nothing the second time.
  If it throws an exception, the engine is listed as unable to run, with the exception's message as the reason.
  The other engines still load.
- **`unavailableReason`** is the message that the user sees, so say how to fix the problem.
  The engine is then listed, but refuses to make an arena.
- **`supportsExactSnapshot`** is what goal replay requires.
  Set it to true if you override `Clone`, and `ShiftArenaTick` where it's needed, as RocketSim v3 does.
  You don't need to set it if you set `restoresCarStateExactly`.

## Build it

1. Give the engine a folder of its own under `Sims/`.
1. In that folder, add a `CMakeLists.txt` that calls `rocketforge_add_sim_engine`:

   ```cmake
   # Sims/MySim/CMakeLists.txt
   add_subdirectory(mysim-source)

   rocketforge_add_sim_engine(MySimEngine
       SOURCES src/MySimBackend.cpp
       LIBRARIES mysim
       CONFORMANCE_ID 1500)
   ```

   - `SOURCES` are your backend's files.
   - `LIBRARIES` are the simulator's own libraries.
     Each is a CMake target or the full path of a library file.
   - `CONFORMANCE_ID` is optional.
     Give it the number that your engine registers under, and RocketForge's [engine tests](#test-it) run on your engine too.

1. Configure and build again.
1. Check that the engine is there:

   ```text
   ForgeConsoleTrainer list engines
   ```

   The command prints each engine's ID, name, and revision, and whether this build can run it.

The engine is built into every RocketForge executable, including the tests and the RLBot runner.
Git ignores every folder that you add under `Sims/`, so your simulator stays out of RocketForge's repository.

### Keep the engine somewhere else

An engine's folder can also be in either of these places:

- **Outside the checkout**, such as in a repository of its own.
  Name the folder when you configure, and separate several with semicolons:

  ```text
  cmake --preset forge -DROCKETFORGE_SIM_DIRS=D:/code/MySim
  ```

  Each build tree remembers its own setting.
  If you build the RLBot runner, pass the option to the `rlbot` preset too.
  To clear it, pass `-DROCKETFORGE_SIM_DIRS=`.
- **In a bot's folder**, for an engine that only that bot uses.
  Call `rocketforge_add_sim_engine` from the bot's own `CMakeLists.txt`.

## Test it

With `CONFORMANCE_ID` set, the test executable runs two groups of tests on your engine:

```text
ForgeTrainingTests --gtest_filter=AddedEngines*:*AddedEngineTraining*
```

- **`AddedEngines/SimConformance.*`** checks what RocketForge relies on from an arena in Soccar:
  - Cars: their order, setting and reading states, and ground contact over a step.
  - Contact: touches and their ticks, bumps, and demolitions.
  - The field: goals, pad timers, and seeded kickoffs.
  - Ball prediction, compared with stepping the ball.
  - Setting a state, which must leave the rest of the car alone.
- **`Engines/AddedEngineTraining.*`** collects steps through the environment and runs a short training run on the CPU.

These tests check that the engine meets RocketForge's requirements.
They don't check that it plays like Rocket League, and nothing else in RocketForge does either.

If an engine can't run on the machine, for example because its data is missing, its tests are reported as skipped.

## Train on it

Set the engine's number in your agent's constructor:

```cpp
trainingEngineVersion = 1500;
```

By default, the same engine also predicts the ball.
To predict on a different one, set `ballPredictionEngineVersion` to its number.
See [Choose an engine for your agent](SimulationEngines.md#choose-an-engine-for-your-agent).

In ForgeGUI, the engine appears in the Model Benchmarking tab's **Simulation Engine** list.

## What is saved

Each segment's `training_setup.json` records the number of the training engine and of the ball-prediction engine.
When you continue a checkpoint, it keeps its engines, as it does with RocketSim.

If a program wasn't built with a saved engine, it stops before it starts.
The message gives the engine's number and says to build its folder under `Sims/`.
RocketForge never falls back to another engine.

Benchmark results record the engine's display name and revision.
Results from engines with different display names aren't combined, so don't change the name after you have results.

## Play in Rocket League

In Rocket League, the game supplies the physics.
The RLBot runner still needs the engine that a model trained on and the engine that it predicts the ball on, and it refuses to start without them.

- **An engine under `Sims/`** is built into the runner when you build it from your checkout.
- **An engine named with `ROCKETFORGE_SIM_DIRS`** must be named again when you configure the `rlbot` preset.
- **An engine that loads its own data**, as catSim does, needs that data on the machine that the bot plays on.

An agent with a [shadow arena](RLBot.md#shadow-arena) also runs its training engine beside the game.

You can't make a source package (`export-submittal`) for a model that trains or predicts on an added engine.
A source package holds only RocketSim v2 and v3, so the export refuses the agent.

## Limits

- **One arena per call, on the CPU.**
  RocketForge steps each arena in its own job, and then builds that arena's observations, rewards, and terminal checks on the CPU.
  It has no way to call a simulator that steps every arena in one batched call, or on the GPU.
  GPU physics would also need observation builders, rewards, terminal conditions, and state setters that run on the GPU.
  Each of those is a C++ object that reads one arena's state.
- **Goal replay** runs only on an engine that declares `restoresCarStateExactly` or `supportsExactSnapshot`.
- **The collision meshes must still be present.**
  RocketForge loads RocketSim v2 and v3 as well as your engine, and they need the meshes.
- **Remote training needs the simulator's source.**
  The Docker image builds whatever is in the folder that you build it from, `Sims/` included.
  A fresh clone has the two adapters but no simulator,
  so put your engine's folder, or a simulator's `upstream` clone, in before you build the image.
  The image leaves out catSim's game data; see [its README](../../Sims/CatSim/README.md#on-another-machine).

## Simulators with other shapes

Your simulator might not be a C++ class with one arena per object.

### A C++ API like RocketSim's

An API with one arena object that has cars, a ball, and a step function maps onto `ArenaBackend` function by function.
Hold one of its arenas in your backend, and convert the states.
If the library also has a GPU build, build its CPU library.
`Sims/RocketGPU` works this way.

### Another language

A simulator written in another language, such as Rust, needs a C interface first.
Write a small one, and call it from your backend.
RocketForge reaches RocketSim v3 this way, through `ForgeTraining/RLGym/RocketSimV3/bindings`, and `Sims/CatSim` does the same.

If the simulator needs its own data files, load them in `init`.
When they're missing, make the engine unavailable with a reason that tells the user where to put them.

A second Rust static library links beside RocketSim v3's only when the build settings match.
See [Build beside RocketSim v3](../../Sims/CatSim/README.md#build-beside-rocketsim-v3).
