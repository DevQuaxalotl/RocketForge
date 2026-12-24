# Get started with RocketForge

This guide takes you from a fresh clone to a trained bot that you can watch.
You install the prerequisites, build RocketForge, train the ExampleBot,
watch the result in the RocketSimVis viewer, and then play it in Rocket League through RLBot.

You can do every step in ForgeGUI or with the console trainer, `ForgeConsoleTrainer`.
Both read and write the same settings files, so you can switch between them at any point.
Each step below gives both ways.

## Before you begin

You need the following:

- Windows 10 or 11, 64-bit. RocketForge runs natively on Windows.
  The console trainer also runs natively on Linux; it's tested in the training image, described in [Remote training](RemoteTraining/RemoteTraining.md).
  ForgeGUI builds on Linux too, with the `forge-gui-linux` preset, but it hasn't been run on a real Linux desktop yet; see the [README](../README.md#linux).
- Free disk space for the toolchain, libtorch, and the build:
  the CUDA build of libtorch alone takes 7.7 GB, and the CPU build about 1 GB.
- An NVIDIA GPU is optional.
  Without one, RocketForge trains on the CPU, more slowly.
- Windows long paths, recommended.
  Exported packages copy deeply nested sources, and under a long folder they pass Windows' 260-character path limit.
  RocketForge's programs accept longer paths when the system allows them:
  set `LongPathsEnabled` to 1 under `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem`, or turn on the "Enable Win32 long paths" group policy.
- [Git](https://git-scm.com/download/win).
- To play your bot in Rocket League: Rocket League and [RLBot v5](https://rlbot.org/).

RocketForge is a C++ project built on RLGymCPP and RocketSim; its learner grew from GigaLearn.
It doesn't use the Python `rlgym`, `rlgym-sim`, or `rlgym-ppo` packages,
so tutorials and code written for Python RLGym don't apply to it,
and you write your bot's rewards and settings in C++.

## Get the code

Open PowerShell, and go to the folder that you want RocketForge in, for example `cd D:\Projects`.
Then clone the repository with its submodules, and enter the folder it creates:

```powershell
git clone --recursive https://github.com/DevQuaxalotl/RocketForge.git
cd RocketForge
```

Run every command in the rest of this guide from this `RocketForge` folder, the one that holds `README.md`, `CMakePresets.json`, and `tools`.
If a script "doesn't exist", or Git says that the folder isn't a repository, the terminal is in a different folder.

If you already cloned without `--recursive`, initialize the submodules:

```powershell
git submodule update --init --recursive
```

## Install the prerequisites

These scripts are only helpers for installing what's missing.
Skip any step for a tool you already have, and see [Use your own installs](#use-your-own-installs) for where the build looks for it.
Each script checks for an existing install first and asks before it installs anything.
Run them from the repository root.

1. Install the C++ compiler, CMake, and Ninja (Build Tools for Visual Studio 2022).
   Skip this step if Visual Studio 2022 already has the **Desktop development with C++** workload.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\tools\setup\install_build_tools.ps1
   ```

1. Install Python 3.12.
   The default build uses embedded Python for W&B metrics and the viewer.
   For native training without those integrations, configure with `-DROCKETFORGE_WITH_PYTHON=OFF` and disable W&B metrics in your queue.
   A queue with metrics on is rejected before it starts, with exit code 2.
   If configure can't find Python, it says so and names `tools/setup/install_python.ps1` and that option.
   The RLBot runtime links only inference and simulator code.
   Any Python from 3.9 to 3.12 on `PATH` works instead.
   The script also installs `wandb`; you don't need to install any other Python packages.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\tools\setup\install_python.ps1
   ```

1. If you have an NVIDIA GPU, install the [CUDA 12.6 toolkit](https://developer.nvidia.com/cuda-12-6-0-download-archive).
   Without one, skip this step.
1. Install libtorch 2.13.0.
   The script picks the CUDA build when it finds an NVIDIA GPU, and the CPU build otherwise.
   To choose, add `-Variant Cuda` or `-Variant Cpu`.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\tools\setup\install_libtorch.ps1
   ```

1. Install Rust, which builds RocketSim v3, the simulator that ExampleBot trains on.
   Without it, the build has RocketSim v2 only, and training ExampleBot stops with a message that says v3 isn't built.
   To train on v2 instead, see [Choose an engine for your agent](Features/SimulationEngines.md#choose-an-engine-for-your-agent).

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\tools\setup\install_rust.ps1
   ```

1. To use ForgeGUI, install Qt 6.10.2.
   Without Qt, the build produces only the console trainer.
   It can train, debug, analyse, and export too;
   you lose the GUI's live reward visualisation, model import, and point-and-click editing of training queues.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\tools\setup\install_qt.ps1
   ```

1. Close the terminal and open a new one, so that it sees the new tools.
   A terminal keeps the `PATH` and environment variables it started with,
   so tools installed after it opened, CUDA included, stay invisible to it.
   If your IDE runs the build, restart the IDE too.
   Then go back to the `RocketForge` folder.
1. For the default Python-enabled build, check the installs:

   ```powershell
   python --version
   python -m wandb --version
   ```

   Python should report a version from 3.9 to 3.12.
   With CUDA installed, `echo $env:CUDA_PATH_V12_6` should print the CUDA 12.6 folder;
   if it prints nothing, the terminal was opened before the CUDA install.

### Use your own installs

If you already have these tools, or want them in other folders, point the build at them:

- **libtorch:** the build looks in `%LOCALAPPDATA%\libtorch`, the folder that holds `share\cmake\Torch`.
  For another folder, pass `-DLIBTORCH_ROOT=<path>` when you configure.
- **Qt:** the build looks in `C:\Qt\6.10.2\msvc2022_64`.
  For another folder, set the `QTDIR` environment variable to it.
- **Python:** any Python from 3.9 to 3.12 on `PATH`.

The prebuilt libtorch and Qt binaries are MSVC builds, so build RocketForge with the Visual Studio 2022 compiler.

## Build RocketForge

Build in one of the following ways:

- **Build script:** from the repository root, run:

  ```powershell
  powershell -ExecutionPolicy Bypass -File .\tools\build\build_and_test.ps1 -BuildGui
  ```

  The script sets up the Visual Studio x64 developer environment, configures the `forge` preset,
  builds and runs the tests, and then builds `ForgeConsoleTrainer` and, when Qt is installed, `ForgeGUI`.
- **Visual Studio or Rider:** open the repository folder, select the **forge** configure preset,
  and build with the **GUI + Console** build preset.

The first build takes a while, because it compiles RocketSim and the training framework.
Both executables land in `out\build\forge`.

To check the build, list the agents, stages and simulators:

```powershell
out\build\forge\ForgeConsoleTrainer.exe list agents
out\build\forge\ForgeConsoleTrainer.exe list stages
out\build\forge\ForgeConsoleTrainer.exe list engines
```

Everything you need to train is installed when the output includes the agent `example-agent` and the stage `example-basic-score`,
and RocketSim v3 shows `*` under `available`.
Without Rust, that column gives the reason v3 is missing instead.
`build_and_test.ps1` also runs the tests; a healthy run reports them all passing.

To start ForgeGUI, run `out\build\forge\ForgeGUI.exe`.
The console examples in the rest of this guide write `ForgeConsoleTrainer` for `out\build\forge\ForgeConsoleTrainer.exe`;
run them from the repository root.

## Train the ExampleBot

The ExampleBot lives in `Bots/ExampleBot`.
Its training queue runs the `example-basic-score` stage,
which teaches one policy to score in 1v1, 2v2 and 3v3 from scratch, and which trains to 1 billion total timesteps.
That takes about an hour on an RTX 4090, and you can stop it earlier whenever you like.
The first time you open the agent, RocketForge creates `Bots/ExampleBot/ExampleAgent/forge_settings.json`
from `forge_settings.example.json`.

The example settings leave training metrics off, and you can train without them.
To send them to [Weights & Biases](https://wandb.ai/) (W&B):

1. Create a W&B account, and copy your API key from <https://wandb.ai/authorize>.
1. Run `python -m wandb login`, paste the key, and press Enter.
   The prompt doesn't show the key as you paste or type it, the way a password prompt doesn't;
   it's still going in.
   If Ctrl+V doesn't paste, right-click in the terminal.
1. Turn metrics on, as described below.

To skip the prompt, you can instead set the key as an environment variable for your account,
and then open a new terminal:

```powershell
[Environment]::SetEnvironmentVariable("WANDB_API_KEY", "<your key>", "User")
```

If the connection is down when a stage ends, training waits up to two minutes for W&B, then goes on to the next stage.
The metrics that weren't sent stay in the `wandb` folder; send them later with `python -m wandb sync <run folder>`.
To wait longer, set `WANDB_FINISH_TIMEOUT` to a number of seconds.
An older `wandb` ignores the limit and waits until it's done; `python -m pip install --upgrade wandb` updates it.

### With ForgeGUI

1. Open the **Training** tab.
1. Under **Agent & Build**, select `example-agent` as the **Agent**.
   Keep the default **Build**, or click **New Build** to start a separately named one.
1. Check the **Training Queue**.
   It shows the `example-basic-score` stage with its timestep target.
1. Optional: under **Global Settings**, select **Metrics** to send metrics to Weights & Biases.
1. Click **Start Training**.
   The **Training Stats** panel shows each iteration's progress, and **Console Output** shows the log.
1. When you're ready, click **Stop and Save**.
   The trainer saves a checkpoint and stops.
   The next **Start Training** continues from that checkpoint.

Closing ForgeGUI also ends training, after it asks whether to save first.

### With the console trainer

1. Preview what the queue does, without changing anything:

   ```powershell
   ForgeConsoleTrainer train --agent example-agent --preview
   ```

1. Start training:

   ```powershell
   ForgeConsoleTrainer train --agent example-agent
   ```

   The trainer prints its progress after each iteration.
1. When you're ready, press `Q`, or press Ctrl+C once.
   The trainer saves a checkpoint and stops.
   The next `train` run continues from that checkpoint.

To turn on metrics, set `metricsEnabled` to `true` in `forge_settings.json`.

Either way, checkpoints go under `Bots/ExampleBot/ExampleAgent/Models/`.
For what the queue fields mean, see [Settings files](CLI/SettingsFiles.md).
For how builds, segments, and checkpoints are stored, see [Model versioning](Concepts/ModelVersioning.md).

## Tune training speed for your machine

The fastest settings for collection threads, arena count, microbatch size and a few others depend on your CPU and GPU.
Once your bot has trained for a while, let RocketForge find them:

```powershell
ForgeConsoleTrainer tune-machine --agent example-agent
```

It benchmarks your stage's own workload one setting at a time,
and writes the winners to `forge_machine_settings.json`, which every ForgeGUI and console run on this machine uses.
It needs a trained checkpoint, because an untrained bot's speeds mislead.
A run can take an hour or more and keeps the CPU and GPU busy, so close Rocket League and other games first.
Ctrl+C stops it without changing anything, and `--dry-run` prints the result without writing the file.
It runs from the console trainer only; in ForgeGUI, **Machine Settings…** shows and edits the values it wrote.
For how it chooses, see [Choosing a machine's settings](PerformanceTesting.md#choosing-a-machines-settings),
and for its options, see [tune-machine](CLI/ConsoleTrainer.md#tune-machine).

## Watch your bot in RocketSimVis

RocketSimVis is the bundled 3D viewer.
It plays your model in the same simulator that trained it, so you don't need Rocket League for this step.
The first time it starts, it installs its Python dependencies, which takes a minute.

### With ForgeGUI

1. Open the **Debug** tab.
1. Select the agent, the build, and the segment to watch.
1. Optional: under **Render Options**, change the game speed or force a state setter or team size.
1. Click **Start Debug Render**.
   The viewer opens in its own window.
   ForgeGUI also shows each reward and the critic's value while it renders.
1. Click **Stop** to end the render.

### With the console trainer

1. Render the newest checkpoint of the build's active segment:

   ```powershell
   ForgeConsoleTrainer debug --agent example-agent
   ```

   The viewer opens in its own window.
1. Optional: to speed up the game, add `--speed 2`.
   To watch an older checkpoint, find its timesteps with `list checkpoints`, and pass them with `--checkpoint`.
1. Press `q` in the viewer, or Ctrl+C in the terminal, to stop.

The viewer's keyboard controls are listed in the [RocketSimVis README](../ForgeTraining/ForgeDebugger/RocketSimVis/README.md#controls).
To test particular situations, check your rewards live, and find out which rewards drive learning,
see [Debug and inspect your bot](Debugging.md).

## Play your bot in Rocket League

RLBot runs your trained model as a bot in a real Rocket League match.
An *export* turns one segment into a bot folder that RLBot can launch.

1. Build the RLBot runner with the `build-rlbot-all-agents` preset.
   In Visual Studio or Rider, select the **RLBot** configure preset and the **RLBot, copied into every agent** build preset.
   On the command line, in an **x64 Native Tools Command Prompt for VS 2022**, run:

   ```powershell
   cmake --preset rlbot
   cmake --build --preset build-rlbot-all-agents
   ```

   The preset updates every agent's `rlbot` folder with the new runner, so you don't copy anything yourself.
1. Export the segment.
   - **ForgeGUI:** open the **File Management** tab, select the segment, and click **Export to RLBot**.
   - **Console:** export the build's active segment:

     ```powershell
     ForgeConsoleTrainer export-rlbot --agent example-agent
     ```

   The export writes a bot config to `Bots/ExampleBot/ExampleAgent/rlbot_exports/`.
1. In RLBot, open the **Add/Remove** dialog, and add the agent's `rlbot_exports` folder:
   `Bots\ExampleBot\ExampleAgent\rlbot_exports`.
   You do this once per agent; later exports of the agent appear automatically.
1. Find the bot in RLBot's bot list.
   Its name combines the agent, the build, and the segment's timesteps.
1. Add the bot to a match and start it.

The bot runs on the GPU by default.
To run it on the CPU, set `Bots/ExampleBot/ExampleAgent/rlbot/device.txt` to `cpu` before you export.

For the inference device, team batching, troubleshooting, and packaging a bot for the RLBot bot pack,
see [Play your bot in Rocket League with RLBot](Features/RLBot.md).

## What's next

- Keep training the ExampleBot past its target by raising the stage's timestep target,
  in ForgeGUI's **Training Queue** or in `forge_settings.json`, as shown in [Settings files](CLI/SettingsFiles.md#forge_settingsjson).
- [Create your own bot](AddingABot.md) from the ExampleBot template.
- Learn the [debugging tools](Debugging.md), and read the [training tips](TrainingTips.md) before your first long run.
- Learn how stages, rewards, and state setters fit together in [Training stages](Features/TrainingStages.md) and [Rewards](Features/Rewards.md).
- Compare models against each other with [Model benchmarking](Features/ModelBenchmarking.md).
- Train on a rented cloud GPU with [Remote training](RemoteTraining/RemoteTraining.md).
- Browse the rest of the guides in the [documentation index](README.md).
