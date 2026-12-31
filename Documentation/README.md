# RocketForge documentation

This folder holds RocketForge's user and developer documentation.
For an overview of the project, see the [project README](../README.md).

## Get started

- [Get started with RocketForge](GettingStarted.md): install the prerequisites, build, train the ExampleBot, and watch it in RocketSimVis and Rocket League.
- [Add a bot](AddingABot.md): create a bot with the GUI or create-bot, what each of its files controls, and how to keep it in its own repository.
- [Debug and inspect your bot](Debugging.md): watch a model in the viewer, check rewards live, and measure which rewards drive learning.
- [Training tips](TrainingTips.md): start with 1v1 and a small network, what to expect at each step count, and a day-to-day training rhythm.
- [Upgrade to the new learner](UpgradingToTheNewLearner.md): convert older saves, and update a bot's training plan, agent code, includes, and settings.

## Concepts

- [Model versioning](Concepts/ModelVersioning.md): builds, training segments, branches, and the `Models/` storage layout.
- [Behavior versions](Concepts/BehaviorVersions.md): how a bot keeps the observations, action masks, and learner defaults it started with when RocketForge changes them.
- [Phasic Policy Gradient](Concepts/PPGAlgorithm.md): how PPG differs from PPO, and how RocketForge runs its two phases.
- [Critic networks and HL-Gauss](Concepts/CriticNetworks.md): the critic ensemble, the per-reward critic, and the histogram value head.
- [Goal critic and reachability](Concepts/GoalCriticAndReachability.md): value from goals, and learning which ball states the bot can reach.
- [Policy updates](Concepts/PolicyUpdates.md): CISPO-positive, self-imitation, the entropy controller, the Fisher penalty, and Wiener-filtered Adam.
- [Collection and training graphs](Concepts/Collection.md): what an iteration collects, episodes that are cut, staggered collection, and captured training graphs.
- [Opponents and MMR](Concepts/OpponentsAndMMR.md): opponent arenas, PFSP, and how the skill tracker rates a model.

## Features

- [Train without an NVIDIA GPU](Features/CpuOnly.md): set up a CPU-only build, what it can't do, and how much slower it trains.

Training setup:

- [Training stages](Features/TrainingStages.md): stage structure, team sizes, state setters, focus scenarios, goal replay, and terminal conditions.
- [Learner configuration](Features/LearnerConfiguration.md): the learner fields stages change most, training precision, PPG, opponents, critics, optimizers, schedules, and reachability heads.
- [Policy update settings](Features/PolicyUpdateSettings.md): the settings and metrics of CISPO-positive, the Fisher penalty, self-imitation, the entropy controller, and Wiener-filtered Adam.
- [Rewards](Features/Rewards.md): writing rewards, zero-sum and multi-part rewards, and the reward cache.
- [Adaptive reward weights](Features/AdaptiveRewardWeights.md): weights that tune themselves toward a target production rate.
- [Param testing](Features/ParamTesting.md): compare settings by training one stage chain once per arm, from the Param Testing tab or the console.
- [Transfer learning](Features/TransferLearning.md): train a new policy to imitate a trained one after you change its observations, actions, or network.
- [Custom encoders](Features/CustomEncoders.md): keep a bot's own network encoder and CUDA kernels in the bot's folder, registered by name.
- [Training add-ons](Features/TrainingAddOns.md): keep a bot's own losses, network rewards, policy loss, or critic in the bot's folder, registered by name.
- [Custom training algorithms](Features/CustomAlgorithms.md): replace PPO's update with an algorithm from the bot's folder (experimental).
- [Custom optimizers](Features/CustomOptimizers.md): train with an optimizer from the bot's folder, registered by name.
- [Custom simulators](Features/CustomSimulators.md): add a simulator beside RocketSim v2 and v3, in the `Sims/` folder, registered by number; the adapters for RocketGPU and catSim are included.

Running and inspecting training:

- [Training sessions](Features/TrainingSessions.md): start, stop, and resume training, what a checkpoint keeps, and why a queue might not start.
- [Unattended training](Features/UnattendedTraining.md): restart a run after a crash, and be told when a metric crosses a limit.
- [Training dashboard](Features/TrainingDashboard.md): set up a run on the **Training** tab, what each card shows, and how to read the skill rating.
- [Model catalog](Features/ModelCatalog.md): how the GUI's model lists stay current, refreshing after manual changes, and the cache files.
- [Import models](Features/ImportingModels.md): bringing an old checkpoint or another bot's policy into an agent.

Simulation and evaluation:

- [Simulation engines](Features/SimulationEngines.md): build RocketSim v3, choose an engine and ball predictor, and the known engine differences.
- [Model benchmarking](Features/ModelBenchmarking.md): run a benchmark, read and reuse its results, and compare snapshots of two training runs.

Playing in Rocket League:

- [RLBot](Features/RLBot.md): build the RLBot runner, export a segment, add it to RLBot, team batching, and bot-pack submission packages.

## Console trainer

- [Console trainer](CLI/ConsoleTrainer.md): every `ForgeConsoleTrainer` command, the shared options, stop and skip, and common workflows.
- [Settings files](CLI/SettingsFiles.md): the JSON files the console reads, field by field.

## Remote training

- [Remote training](RemoteTraining/RemoteTraining.md): train on a rented cloud GPU with Docker, Cloudflare R2, and W&B.
- [Remote training on Vast.ai](RemoteTraining/VastAI.md): deployment and self-termination on Vast.ai (recommended).
- [Remote training on RunPod](RemoteTraining/RunPod.md): deployment and self-termination on RunPod.

## Internals

- [Reward evaluation and buffer reuse](Internals/RewardEvaluation.md): the batch reward API and its buffer contract.
- [Simulation engine internals](Internals/SimulationEngines.md): the two backends behind one API, shared ball prediction, and how saved engine settings load.
- [Simulation-loop buffer reuse](Internals/SimulationBuffers.md): per-arena buffers and the in-place observation builder contract.
- [Exact checks](Internals/ExactChecks.md): the opt-in golden and parity recordings that prove a change leaves training numbers unchanged.

## Development

- [Code standards](CodeStandards.md): naming, comments, layout, tests, and CMake conventions for all code.
- [Performance testing](PerformanceTesting.md): measuring training steps per second with `training-benchmark`.

## Tools and components

These guides live next to the code they describe:

- [Public inference agents](../Bots/PublicBots/README.md): the packaged Necto, Nexto, and Element policies, and their licenses.
- [RocketSimVis](../ForgeTraining/ForgeDebugger/RocketSimVis/README.md): the bundled viewer, its keyboard controls, and its network ports.
- [RLBot match recording and offline replay](../tools/rlbot/capture/README.md): record RLBot matches and compare inference across devices.
- [Parity probe](../tools/rlbot/parity_probe/README.md): check that two policy runtimes make the same decision from the same game state.
