# RocketGPU adapter

Runs [RocketGPU](https://github.com/thecosmicskye/RocketGPU)'s CPU simulator as a RocketForge simulation engine.
This folder holds the adapter only.
RocketGPU itself isn't part of RocketForge; you add it by cloning it here.

## Add the engine

From the root of your RocketForge checkout:

```text
git clone https://github.com/thecosmicskye/RocketGPU Sims/RocketGPU/upstream
```

Then configure and build as usual.
The configure output says `RocketGPU engine: added` with its version, and `ForgeConsoleTrainer list engines` lists it as engine 100.
Git ignores `Sims/RocketGPU/upstream`, so the clone stays out of RocketForge's repository.

For a clone kept somewhere else, name it when you configure:

```text
cmake --preset forge -DROCKETFORGE_ROCKETGPU_DIR=D:/code/RocketGPU
```

To train on it, set `trainingEngineVersion = 100;` in your agent's constructor.
See [Custom simulators](../../Documentation/Features/CustomSimulators.md#train-on-it).

## What the adapter does

- **CPU only.**
  It builds RocketGPU with CUDA off and gives RocketForge one RocketGPU arena per RocketForge arena.
  RocketForge has no hook for physics on the GPU; see [Limits](../../Documentation/Features/CustomSimulators.md#limits).
- **Soccar at 120 ticks a second.**
  Other modes and tick rates are refused with the reason.
- **Collision meshes.**
  RocketGPU reads the same mesh files RocketSim v2 does, so the adapter points it at RocketForge's.
  Set the `ROCKETGPU_COLLISION_MESH_DIR` environment variable to use another folder.
- **Car bodies.**
  A stock body uses RocketGPU's own preset for it.
  Any other `CarConfig` keeps the Octane's steering curves and spawn height, which `CarConfig` has no fields for.
- **Fields RocketGPU doesn't keep.**
  `supersonicTime` reads 0, and a pad doesn't report which car it is waiting on.
- **Goal replay** is refused, because the adapter doesn't declare that setting a car's state restores it exactly.
- **Portable build.**
  RocketGPU's option to tune for the build machine's CPU is off, so a trainer built into the Docker image runs on other machines.
  `-DROCKETFORGE_ROCKETGPU_NATIVE_ARCH=ON` turns it on for GCC and Clang builds that stay on one machine.

## Tested with

RocketGPU 1.4.1, commit `506bb8ab0290`, on Windows with MSVC.
RocketForge's engine tests (`AddedEngines/SimConformance.*/Engine100`) and a short training run (`Engines/AddedEngineTraining.*/Engine100`)
run on it whenever the engine is in the build.
A newer RocketGPU might change the API the adapter calls; if the build breaks, check out the commit named at the start of this section.
The Linux build hasn't been tried.
