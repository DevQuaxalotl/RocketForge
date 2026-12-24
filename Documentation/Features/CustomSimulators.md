# Custom simulators

RocketForge ships with two simulators, RocketSim v2 and RocketSim v3.
You can add another one to your own checkout without changing RocketForge:
write one class that drives your simulator, register it under a number, and put its folder in `Sims/`.
Training, debug rendering, model benchmarking and ball prediction then run on it as they do on RocketSim.

`ForgeTrainingTests/CustomSimEngine/` holds a working example, a small simulator that the test suite trains on.
Its cars never jump and are never demolished, so it doesn't pass the [engine tests](#test-it) that need those.

RocketForge already includes the class, or *adapter*, for two simulators, [RocketGPU](../../Sims/RocketGPU/README.md) and [catSim](../../Sims/CatSim/README.md).
You only clone the simulator in; see [Sims](../../Sims/README.md).

RocketForge calls a simulator an engine.
For choosing between the engines you have, see [Simulation engines](SimulationEngines.md).

## What RocketForge asks of an engine

RocketForge runs many arenas at once, each on its own thread-pool job.
An engine gives it one arena at a time:

- An arena holds one ball, the cars that are added to it, and the mode's boost pads.
- It steps a number of ticks with one set of controls per car.
- Its car, ball and pad states can be read and set between steps.
- It can start a kickoff from a seed, tell whether the ball has scored, and predict the ball's path.

Each arena is called from one thread at a time, and different arenas are called from different threads at once.
Arenas are also made on several threads at once.
An engine that keeps state shared between arenas has to guard it.

The engine runs on the CPU.
See [Limits](#limits) for simulators that step every arena in one call, or on the GPU.

## Write the backend

An engine's arena is a class that derives from `RocketSim::EngineBackend::ArenaBackend`
(`RocketSim/ArenaBackend.h`).
It reads and writes RocketForge's own value types, such as `CarState`, `BallState` and `CarControls`,
so the class converts between those and your simulator's types.
They use Rocket League's units: unreal units, radians and seconds.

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

What each part has to do:

| Part | Contract |
|---|---|
| Constructor | Makes an empty arena for the mode. Throw `std::invalid_argument`, saying which, for a mode, tick rate or `ArenaConfig` setting your simulator can't run. |
| `AddCar` | Returns the car's index. Indices run 0, 1, 2 in the order cars are added, and every other call names a car by its index. |
| `Step` | Steps `ticks` ticks. `controls` holds one entry per car index. Clear `out.bumps`, then add each bump and demolition in tick order. Set `out.lastScoredTick` to the latest tick, counted from 1, that ended with the ball past a goal line; leave it at 0 when none did. |
| Car state | `ballHitInfo` is the car's latest touch and stays in its state across steps, with `tickCountWhenHit` counted from `Step`'s `startTick` and `ballPos` the ball's position when that tick began. `wasOnGroundDuringStep` stays true once the car has been on the ground, until `ResetCarStepContact`. `carContact.otherCarID` is the other car's index plus one, or 0 for none. Reset `tickCountSinceUpdate` when a state is set. |
| Pads | Report the mode's standard pads, in any order: RocketForge matches them to the game's pads by position, and stops with an error when the count differs. Soccar has 34; `RLConst::BoostPads` holds their positions. Dropshot has none. |
| `ResetToRandomKickoff` | Places the ball and the cars for a kickoff. The same seed must give the same kickoff, and should give the same respawn spots after it. |
| `IsBallScored` | Whether the ball is past a goal line now. |
| `PredictBall` | Called on an arena that has no cars. Start the ball at `start`, write its state after each of `numTicks` ticks to `out`, and return the index of the first state that has scored, or -1. |
| `ContinuePrediction` | Like `PredictBall`, but `start` is where the last prediction ended. Override it if a prediction changes the arena, as breaking Dropshot tiles does; the default calls `PredictBall`. |

An engine without Dropshot leaves `GetTiles` and `SetTiles` alone, and refuses the mode when it is asked for an arena.
An engine that runs Dropshot overrides both; the defaults throw.
The continuation functions are for an engine that keeps state between ticks which `CarState` and `BallState` leave out;
most engines leave those alone too.
`Clone` returns a copy of the whole arena that steps exactly as the original would.
If the backend caches fields stamped with `Arena::tickCount` (such as `ballHitInfo.tickCountWhenHit`),
also override `ShiftArenaTick` so restored snapshots stay aligned when placed onto an arena at a higher tick count.
The RLBot runner's [look-ahead](RLBot.md#action-timing) steps such a copy on every decision.
Without it, `Arena::Clone` copies an arena through the getters and setters.
Such a copy leaves out whatever your simulator keeps between ticks that they don't carry,
so it stays close to the original for a few ticks and can then drift.
It also builds an arena each time, which can take longer than a tick.
An engine without `Clone` that declares `restoresCarStateExactly` has the look-ahead set the state of one copy again and again instead.

A field of `CarState` that your simulator has no value for keeps its default.
Check what your observation builder and rewards read before you leave one out.

## Register it

Register the class under a number and a display name, in its `.cpp` file:

```cpp
REGISTER_SIM_ENGINE(1500, "My sim", MySim::Backend)
```

The number is the engine's identity:

- It must be 100 or more.
  Lower numbers are kept for the engines RocketForge ships, which are 2 and 3.
- Pick 1000 or more for an engine of your own.
  100 to 999 are kept for adapters that come with RocketForge, which today are 100 (RocketGPU) and 101 (catSim).
- It is saved in every training setup, benchmark result and start library made on the engine, and it feeds the setup hash.
  Changing it later splits your existing models off into new segments.
- Two engines in one program can't share a number.
  If you share your engine with other people, they need the same number to load each other's models.

An engine that loads data before its first arena, runs only some modes, or reports its own version
calls `RocketSim::RegisterEngine` with an `EngineDefinition` instead of the macro:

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

| Field | Meaning |
|---|---|
| `createArena` | Makes one arena, or throws; it never returns null. |
| `init` | Loads what the engine needs. `RocketSim::Init` calls it with RocketForge's collision meshes folder, more than once in some programs, so it must do nothing the second time. If it throws, the engine is listed as unable to run with the exception's message as the reason, and the other engines still load. |
| `isInitialized` | Whether `init` has loaded the engine. Leave it unset and RocketForge counts the engine as loaded once `init` has returned. |
| `canRun` | Whether the engine has what it needs for a mode. Leave it unset for an engine that runs every mode. |
| `revision` | The engine's own version, which benchmark results record. |
| `unavailableReason` | Set it when this build can't run the engine, for example because a library is missing, to the message the user should see. The engine is then listed but refuses to make an arena. |
| `restoresCarStateExactly` | Set it to true only if setting the state of a car, the ball, a pad or the tiles leaves nothing of what it overwrote. The RLBot runner's look-ahead uses it to reuse one copy of the arena, and it implies `supportsExactSnapshot`. |
| `supportsExactSnapshot` | Set it to true when `ArenaSnapshot` can capture and restore an arena without drift, either through `restoresCarStateExactly` or by overriding `ArenaBackend::Clone` and, when tick-stamped fields are cached, `ArenaBackend::ShiftArenaTick` (as RocketSim v3 does). [Goal replay](TrainingStages.md#goal-replay) requires it. |

## Build it

Give the engine a folder of its own under `Sims/`, with a `CMakeLists.txt` that calls `rocketforge_add_sim_engine`:

```cmake
# Sims/MySim/CMakeLists.txt
add_subdirectory(mysim-source)

rocketforge_add_sim_engine(MySimEngine
    SOURCES src/MySimBackend.cpp
    LIBRARIES mysim
    CONFORMANCE_ID 1500)
```

`SOURCES` are your backend's files.
`LIBRARIES` are the simulator's own libraries, each a CMake target or the full path of a library file.
`CONFORMANCE_ID` is optional: give it the number your engine registers under, and RocketForge's engine tests run on your engine too.
See [Test it](#test-it).
The helper builds the files into every RocketForge executable, the RLBot runner included, so that the registration runs.
The test executable is one of them, so the tests still build with your engine present.

Git ignores every folder you add under `Sims/`, so your simulator stays out of RocketForge's repository.
There are two other places an engine's folder can live:

- **Outside the checkout**, such as in a repository of its own.
  Name the folder when you configure, and separate several with semicolons:

  ```text
  cmake --preset forge -DROCKETFORGE_SIM_DIRS=D:/code/MySim
  ```

  Each build tree remembers its own setting, so give it to the `rlbot` preset too if you build the RLBot runner.
  Pass `-DROCKETFORGE_SIM_DIRS=` to clear it.
- **In a bot's folder**, for an engine only that bot uses.
  Call `rocketforge_add_sim_engine` from the bot's own `CMakeLists.txt`.

After adding the folder, configure and build again.
Then check that the engine is there:

```text
ForgeConsoleTrainer list engines
```

It prints each engine's id, name and revision, and whether this build can run it.

## Test it

With `CONFORMANCE_ID` set, the test executable runs two groups of tests on your engine:

```text
ForgeTrainingTests --gtest_filter=AddedEngines*:*AddedEngineTraining*
```

- `AddedEngines/SimConformance.*` checks what RocketForge relies on from an arena in soccar:
  car order, state round trips, touches and their tick, ground contact over a step, bumps and demos, goals,
  seeded kickoffs, ball prediction against stepping, pad timers, and that setting a state leaves the rest of the car alone.
- `Engines/AddedEngineTraining.*` collects steps through the environment and runs a short CPU training run.

They check that the engine keeps RocketForge's contract.
They don't check that it plays like Rocket League.
An engine that can't run on the machine, for example because its data is missing, reports them as skipped.

## Train on it

Set the engine's number in your agent's constructor:

```cpp
trainingEngineVersion = 1500;
```

`ballPredictionEngineVersion` works as it does for RocketSim:
0 predicts the ball on the training engine, and another engine's number predicts on that engine.
See [Choose an engine for your agent](SimulationEngines.md#choose-an-engine-for-your-agent).

In ForgeGUI, the engine appears in the Model Benchmarking tab's **Simulation Engine** list.

## What is saved

Each segment's `training_setup.json` records the training engine's number and the ball-prediction engine's number.
Continuing a checkpoint keeps its engines, as it does for RocketSim.

A program that doesn't hold a saved engine stops before it starts,
with a message that gives the engine's number and says to build its folder under `Sims/`.
It never falls back to another engine.

Benchmark results record the engine's display name and revision as the physics they were played on.
Results played under one display name don't pool with results played under another, so keep the name once you have results.

## Playing in Rocket League

In Rocket League the game supplies the physics.
The RLBot runner still needs the engine a model trained on and the one it predicts the ball on,
and it refuses to start without them.
Folders under `Sims/` build into the `rlbot` preset as well, so a runner built from your checkout has your engine.
An agent with a [shadow arena](RLBot.md#shadow-arena) also runs its training engine alongside the game.
An engine that loads data of its own needs that data on the machine the bot plays on, as catSim does.
A folder named with `ROCKETFORGE_SIM_DIRS` must be named again when you configure that preset.

A source package (`export-submittal`) holds RocketSim v2 and v3 only.
It refuses an agent that trains or predicts on an added engine.

## Limits

- **One arena per call, on the CPU.**
  RocketForge steps each arena in its own job and then builds that arena's observations, rewards and terminal checks on the host.
  A simulator that steps every arena in one batched call, or on the GPU, has no hook yet.
  GPU physics would also need observation builders, rewards, terminal conditions and state setters that run on the device,
  where today each is a C++ object that reads one arena's state.
- **Goal replay** runs only on an engine that declares `restoresCarStateExactly` or `supportsExactSnapshot`.
- **RocketForge's own engines still load.**
  `RocketSim::Init` loads RocketSim v2 and v3 as well as your engine, so the collision meshes still have to be present.
- **Remote training.**
  The Docker image builds whatever is in the folder you build it from, `Sims/` included.
  A fresh clone has the two adapters but no simulator, so put your engine's folder, or a simulator's `upstream` clone, in before building the image.
  catSim's game data is left out of the image; see [its README](../../Sims/CatSim/README.md#on-another-machine).
- **Behaviour is yours to check.**
  The [engine tests](#test-it) check RocketForge's contract.
  Nothing checks that an added engine plays like Rocket League.

## Simulators with other shapes

Some simulators don't come as a C++ class with one arena per object.

- **A simulator with a RocketSim-style C++ API**, one arena object with cars, a ball and a step function,
  maps onto `ArenaBackend` method by method: hold one of its arenas in your backend and convert the states.
  For a library that also offers a GPU build, build its CPU library.
  `Sims/RocketGPU` does this.
- **A simulator written in another language**, such as Rust, needs a C interface first.
  Write a small C ABI over it and call that from your backend,
  the way RocketForge reaches RocketSim v3 through `ForgeTraining/RLGym/RocketSimV3/bindings`.
  A simulator that needs its own data files loads them in `init`,
  and sets `unavailableReason` when they are missing so the user is told where to put them.
  `Sims/CatSim` does this.
- **A second Rust static library** links beside RocketSim v3's only with matching build settings;
  see [Building beside RocketSim v3](../../Sims/CatSim/README.md#building-beside-rocketsim-v3).
