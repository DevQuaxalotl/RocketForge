# Debug and inspect your bot

Training numbers tell you that a bot is learning, but not *what* it's learning.
RocketForge has tools for seeing what your bot does, and why:

| Tool | Where | Use it to |
|---|---|---|
| [Debug render](#watch-your-bot-play) | GUI **Debug** tab, or `ForgeConsoleTrainer debug` | Watch a checkpoint play in the RocketSimVis viewer, in any situation your stage can set up. |
| [Reward Debugger](#check-your-rewards-live) | GUI **Debug** tab, with **Show Rewards** on | See each reward and the critic's value estimate change live while the bot plays. |
| [Impact Analysis](#find-out-which-rewards-drive-learning) | GUI **Impact Analysis** tab, or `ForgeConsoleTrainer reward-analysis` | Measure how much each reward contributes to what the bot learns. |
| [Reward table](#compare-reward-weights-before-training) | `ForgeConsoleTrainer reward-table` | Compare each reward's weight and range before you start training. |
| [Action trace](#trace-the-actions-a-policy-picks) | `ForgeConsoleTrainer action-trace` | Record which actions a policy picks, tick by tick, to a CSV. |

None of these tools need Rocket League.
They run your model in the same simulator that trained it.

Use them early and often.
A quick look in the viewer after the first few hundred million steps catches a wrong reward
long before it costs you a night of training.

## Watch your bot play

The debug render plays a saved checkpoint in RocketSimVis, the bundled 3D viewer.
The first time the viewer starts, it installs its Python packages, which takes a minute.

### With ForgeGUI

1. Open the **Debug** tab.
1. Select the **Agent**, **Build**, and **Segment** to watch.
   The newest checkpoint of the segment plays.
1. Select the **Stage** to play on.
   It defaults to the stage the segment trained on.
   The stage sets the state setters, team sizes, and terminal conditions.
1. Optional: under **Render Options**, set up the situation you want to test:
   - **Game Speed** speeds up or slows down the game.
   - **Max Episode Time** ends each episode after that much game time.
   - **Force Single State Setter** with **State Setter** plays only one of the stage's state setters,
     for example only kickoffs, or only aerial setups.
   - **Team Size** plays only one of the stage's team sizes.
   - **Include static opponent** plays against one of the build's static opponents instead of the bot itself.
1. Optional: select **Show Rewards** to open the [Reward Debugger](#check-your-rewards-live) alongside the viewer.
1. Click **Start Debug Render**.
   The viewer opens in its own window.
1. Click **Stop** to end the render.

### With the console trainer

Render the newest checkpoint of the build's active segment:

```powershell
ForgeConsoleTrainer debug --agent <agent>
```

The same situations are available as flags.
List a stage's state setters and team sizes with `list stage-options`:

```powershell
ForgeConsoleTrainer list stage-options --agent <agent> --stage <stage>
ForgeConsoleTrainer debug --agent <agent> --state-setter 0 --team-size 1v1 --speed 2
```

To watch an older checkpoint, find its timesteps with `list checkpoints`, and pass them with `--checkpoint`.
Comparing an older checkpoint with a newer one is a quick way to see whether a habit is new or has been there all along.
For every flag, see [`debug`](CLI/ConsoleTrainer.md#debug).

To stop, press Ctrl+C in the terminal.
On Windows, you can also press `q`, even while the viewer has focus.

### Move around in the viewer

| Key | Action |
|---|---|
| Left click, `→`, or `Tab` | Focus the next player. |
| `←` or `Shift+Tab` | Focus the previous player. |
| `P` | Focus the player nearest the ball. |
| `B` | Toggle bird cam. |
| `=` or `-` | Step the game speed up or down. |
| `Space` | Toggle pause. |

The full list is in the [RocketSimVis README](../ForgeTraining/ForgeDebugger/RocketSimVis/README.md#controls).

## Check your rewards live

The Reward Debugger is a ForgeGUI window that opens next to the viewer when **Show Rewards** is on.
It shows, for one player:

- each reward's value on every step, weighted and grouped by category;
- the totals of the continuous and event rewards for the current step;
- the critic's value estimate, which is how good the bot thinks its current situation is.
  With a decomposed critic, it also shows each reward head's share of that estimate.

These controls change what the window shows:

- **Player** chooses whose rewards you see.
- **Display** chooses the values: `Earned` shows what the reward function returned,
  and `Training` shows what the bot trains on, for example after a zero-sum reward has been shared between the teams.
- **Norm** chooses how the bars are scaled.
  Except in `Raw x Weight`, a full bar is the most the reward, its category, or any reward can pay.
- **Force Debug All** turns on debug output for every reward, not only the rewards that have it enabled.

An empty bar is always 0, and a penalty always points left.
An event keeps its value on screen until its bar fades.

Watch for these problems:

- A reward that never fires when you expect it to, for example a touch reward that stays at zero when the car hits the ball.
- A reward that fires all the time, which teaches the bot to farm it instead of playing.
- A reward with the wrong sign, which teaches the bot to avoid what you wanted.
- A reward that's tiny or huge next to the others, so that it's either ignored or drowns everything else out.
- A critic estimate that doesn't change when the situation clearly changes, for example immediately before a goal.

With several PPO critic networks, the displayed estimate is the mean of all of them,
averaged separately for each reward head when the critic is decomposed.

### Watch the critic's value

The critic's value estimate is worth watching on its own.
It's the bot's prediction of the reward still to come from where it is now,
so it shows what the bot has learned to see as good and bad situations, not just what it does.

As you watch, check that the estimate rises in situations you consider good,
such as the ball rolling toward the opponent's net or the bot winning a challenge,
and falls in bad ones, such as being beaten to the ball or the ball heading toward its own net.
If it rises in situations you didn't mean to reward, the bot has found something in your rewards to farm.
With a decomposed critic, the per-head contributions show which reward the bot expects that value to come from.

The reward visualization is a GUI feature; the console's `debug` command has no equivalent.

## Find out which rewards drive learning

A reward's weight doesn't tell you how much it matters to the bot.
A large weight on a rare event, such as a goal, can contribute less than a small weight on something that happens every step.
Impact Analysis measures this: it plays the model for a number of steps
and reports how much each reward contributes to the discounted return that the bot learns from.

Use it when the bot isn't learning what you expected.
For example, if raising the goal reward doesn't make the bot score more,
the analysis shows whether the goal reward is still outweighed by continuous rewards such as speed or ball touches.

### With ForgeGUI

1. Open the **Impact Analysis** tab.
1. Select the agent, build, segment, and stage.
1. Optional: change **Timesteps per team size**.
   More timesteps give steadier numbers but take longer.
1. Click **Run Analysis**.
   The button is off while training, a benchmark, a debug render, or a remote sync is running,
   and starting one of them cancels a running analysis.

The results are saved in the segment's folder, so they're still there the next time you open the tab.

### With the console trainer

```powershell
ForgeConsoleTrainer reward-analysis --agent <agent>
```

The result is written into the segment folder, where the GUI also loads it.
For every flag, see [`reward-analysis`](CLI/ConsoleTrainer.md#reward-analysis).

## Compare reward weights before training

`reward-table` builds a stage without training it and prints each reward's weight, range, and effective maximum side by side.
Run it after you change weights, to catch one reward that now dwarfs the rest:

```powershell
ForgeConsoleTrainer reward-table --agent <agent> --stage <stage>
```

## Trace the actions a policy picks

`action-trace` replays a policy offline and writes the action it picks on every step to a CSV, plus a summary JSON.
It's an advanced tool, mainly for checking that RLBot plays the same as training,
but it can also show whether a policy ever picks a particular action at all:

```powershell
ForgeConsoleTrainer action-trace --agent <agent> --episodes 16 --out trace.csv
```

The actions a bot can pick come from the agent's action parser (`actionParserName`, `DefaultAction` unless you changed it).
For every flag, see [`action-trace`](CLI/ConsoleTrainer.md#action-trace).

## Watch training as it runs

While training runs, the ForgeGUI **Training** tab shows a dashboard of speed, losses, and skill rating;
see [Training dashboard](Features/TrainingDashboard.md).
With metrics on, the same numbers, plus each reward's average, go to Weights & Biases.

The console prints the numbers the dashboard shows on every iteration.
The groups that change slowly or matter only when you tune, such as `Entropy Controller/`, `Goal Critic/`, `Optimizer/Fisher`, `Reach/`, `SIL/`, and `Optimizer/Wiener`,
print on the first iteration and then every 10th.
The recent opponent and goal replay metrics (`Opponents/`, `Goal Replay/`) and the `Debug/` internals aren't printed.
Weights & Biases receives the rest on every iteration, and the `Debug/` metrics only with debug metrics on.
The [run log](#find-a-runs-log) holds what the console printed.

## Find a run's log

The GUI, and the console trainer's long-running commands, write everything they print to a log file, so you can read what happened before a crash.
The commands are `train`, `debug`, `training-benchmark`, `model-benchmark`, `reward-analysis`, `action-trace`, `check-graphs`, and `tune-machine`.
Quick commands such as `list` and `reward-table` don't write one.

Each run writes its own file in the `Logs` folder in the project root:

```text
Logs/forge-gui-20261215-142530-4812.log
Logs/forge-console-20261215-142530-5120.log
```

The name is the app (`gui` or `console`), the start time, and the process ID.
RocketForge keeps the 10 newest logs of each app and deletes older ones when a run starts.
To keep a log, copy it somewhere else.

The log holds everything written to the console output and the error output, and what the embedded Python (such as Weights & Biases) prints.
Every line is on disk as soon as it is printed, so the file ends where the program did.
When the program crashes, the log ends with what went wrong, and on Windows a stack trace.

The log doesn't hold:

- Output from programs RocketForge starts, such as the RocketSimVis viewer, pip, or rclone during remote sync.
- The cause, when the program ends with no chance to react, such as in a power loss, when you end the task in Task Manager, or when the system runs out of memory.

To turn the log off, set the environment variable `ROCKETFORGE_DISABLE_RUN_LOG` to `1`.
The remote training image sets it, because its run log is already saved as `training.log` (see [Remote training](RemoteTraining/RemoteTraining.md)).

## Related pages

- [Training tips](TrainingTips.md): what to expect from your first runs, and what to try when a bot gets stuck.
- [Rewards](Features/Rewards.md): writing rewards, including the value range and debug lines that the Reward Debugger uses.
