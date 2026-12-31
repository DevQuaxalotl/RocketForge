# Sims

Simulation engines beyond the two RocketForge ships with, RocketSim v2 and v3, live here, one folder each.

## Adapters that come with RocketForge

RocketForge includes the adapter for two simulators, but not the simulators themselves.
Each builds only after you clone its simulator into the folder; until then it's skipped.
Both run soccar only.
To train on one, set its ID as your agent's `trainingEngineVersion`.

| Folder | Simulator | Engine ID | To add it |
|---|---|---|---|
| [RocketGPU](RocketGPU/README.md) | [RocketGPU](https://github.com/thecosmicskye/RocketGPU), its CPU simulator | 100 | Clone it into `Sims/RocketGPU/upstream`. |
| [CatSim](CatSim/README.md) | [catSim](https://github.com/adventure-gpt/catsim-public) | 101 | Clone it into `Sims/CatSim/upstream`, and put its game data in `Sims/CatSim/data`. |

## Your own

Any other simulator needs an adapter you write; see [Custom simulators](../Documentation/Features/CustomSimulators.md).
Give it a folder here, which git ignores, or keep its folder outside this checkout as that guide describes.
The two adapters that come with RocketForge are worked examples: one for a simulator with a RocketSim-style C++ API, one for a simulator written in Rust.
