# Transfer learning

Transfer learning trains a student policy to imitate a frozen teacher during RocketSim self-play.
Use it to change the network architecture, observations, or action table while retaining behaviors from a trained checkpoint.

## Start a run

The stage supplies the student, arenas, starting states, and episode termination conditions.
Both agents must support the player counts in those arenas.
The teacher must have been trained in the student's game mode; otherwise the transfer doesn't start.

To start a transfer in ForgeGUI:

1. In the training queue, click **+ Add Transfer Segment**.

   The transfer segment is its own row, marked with a **Transfer** badge, and it goes to the top of the queue and stays there.
   Rows already in the queue move down one place, and the row after the transfer segment trains on from the student.
   A queue holds one transfer segment, so the button is hidden while the queue has one; deleting the row brings it back.
   The button is disabled while the queue has recorded progress; to clear the progress, click **Reset Progress**.
1. In the row's header, next to **Student plays in:**, choose the stage that the student plays in.
1. Expand the row, and choose the teacher agent, build, and segment.

   A segment is available when it has a durable checkpoint.
   The picker uses the segment's newest durable checkpoint and saves that exact teacher path for subsequent runs.
1. Under **Bootstrap Segment From**, choose how the segment starts.

   After a run has created the segment, the row selects **Continue This Segment**, so starting the queue again resumes a stopped transfer, including its fade.
   To start the transfer over in another segment, choose **New**.
   To resume the build's latest segment, choose **Continue Latest Segment**.
1. Set the segment's timestep target to the total at which the next queued segment starts.

   The target defaults to 1.25 times the fade (1.25B), and the hint under it relates the target to the fade.
   For example, a segment that starts at 250M with a target of 350M collects 100M more player decisions.
   To run until you stop or skip the segment, enter `0` (**No limit**).
   The other rows keep total-timestep targets, so each of their targets must be higher than the transfer segment's target.

When a simulator step reaches or crosses the target, RocketForge finishes the update
and saves the student checkpoint before it advances the queue.

For a one-off console run, choose a student agent and stage, and supply both teacher options:

```powershell
ForgeConsoleTrainer train --agent example-agent --stage example-basic-score --new --teacher-agent example-agent --teacher-checkpoint "E:\teachers\example\50000000"
```

Run the same command without `--new` to continue the stage's newest segment.
Use a stable teacher checkpoint outside the student's rotating save folder.
RocketForge resolves the agent and saved setup using its regular checkpoint or imported-model inference path.
The same teacher weights must be available when resuming.

A saved stage entry can also contain a `transfer` object:

```json
"transfer": {
  "teacherAgent": "example-agent",
  "teacherCheckpoint": "E:/teachers/example/50000000",
  "batchSize": 50000,
  "microBatchSize": 0,
  "reverseKlFraction": 0.15,
  "evaluationIntervalSteps": 50000000,
  "evaluationGamesPerMode": 50,
  "evaluationSeconds": 60
}
```

## How the student takes over

The student learns from self-play games.
At first, the teacher plays both teams in those games.
Over the first 1B player decisions, called the *fade*, the student gradually takes over.

Each time an arena resets, RocketForge picks the teacher or the student at random,
and that one controls both teams for the whole episode.
The student's chance grows in a straight line:

```text
P = min(D / F, 1)
```

- `P`: the probability that the student plays the episode.
- `D`: the player decisions collected since this transfer began.
- `F`: the length of the fade, 1,000,000,000 decisions.

In plain English: the student's chance is the fraction of the fade that's done, and it stays at 100% afterward.

| Decisions collected | Chance that the student plays |
|---|---|
| 0 | 0% |
| 250M | 25% |
| 500M | 50% |
| 1B and later | 100% |

When the count reaches 1B, any arena that the teacher still plays resets, and the student plays every episode from then on.
The teacher keeps labeling those games: its networks still compute their own action probabilities for every decision, and the student learns from them.
A segment with a target past the fade therefore continues to learn, from the student's own games.

### What counts as a decision

A decision counts once for each player that acts.
For example, one step of a 2v2 game counts as four.
Evaluation games, optimizer updates, and steps from earlier PPO training don't count.

If you continue the same segment, the count and the Adam optimizer state continue too.
If you start a new transfer segment from another checkpoint, it takes the student's weights but starts a new fade.

### How each side plays

- The teacher samples from its legal actions, and the student plays its most probable legal action.
- Each side uses its own observation builder, action parser, tick skip, and action delay.
- Both observations are built from the same game state, before the action, whoever plays the episode.

## Training

Each iteration collects a batch of decisions, and then trains the student's policy and shared layers to act like the teacher on them.

### The imitation loss

The loss measures how far the student's action probabilities are from the teacher's:

```text
loss = (1 - r) * KL(teacher || student) + r * KL(student || teacher)
```

- `KL(a || b)`: how much distribution `b` differs from distribution `a`; it's 0 when they're the same.
- `teacher`, `student`: each one's probabilities over the actions that are legal for both.
- `r`: `reverseKlFraction`, 0.15 by default.

In plain English: 85% of the loss pushes the student to cover everything the teacher does,
and 15% pushes it away from actions that the teacher wouldn't take.
To use only the first part, set `reverseKlFraction` to 0.

Demolished players add nothing to the loss until they respawn.
If no row in a batch has an action that's legal for both, the batch produces no optimizer updates.

### Batches and updates

| Quantity | Value |
|---|---|
| Decisions in a batch | `batchSize`, 50,000 by default, rounded up to complete environment steps |
| Epochs per batch | 3, each over all labeled rows in a new random order |
| Optimizer updates per epoch | 8, or fewer when there are fewer than 8 labeled rows |
| Optimizer | Adam, with a constant learning rate of `0.0003` and a gradient-norm limit of 1 |

At the defaults, the fade takes about 1B / 50,000 = 20,000 batches, and 20,000 x 3 x 8 = 480,000 optimizer updates.
A smaller batch means more optimizer updates over the same fade.

The teacher and the student's critic don't train.
The critic's predictions can still change, because it uses the shared layers.

### Speed and memory

A batch stays in CPU memory until the update, which copies all of it to the training device.
The stage's `Training Precision` and `Training CUDA Graphs` settings apply, as they do for PPO.

`microBatchSize` sets how many rows go through the networks at once:

- At 0, the default, it's as many as fit in the device's memory, up to the stage's `Micro Batch Size`.
- A positive value sets the number of rows itself. Lower it to use less memory.

The rows still add up to the same optimizer update, so you can change the value and keep the segment, its fade, and its optimizer.

### Fisher policy penalty

The student also uses the stage's [Fisher policy penalty](PolicyUpdateSettings.md#fisher-policy-penalty) when it's on, as it is by default.
The penalty covers all of the student's legal actions on the labeled rows, and takes about half of the time of an optimizer step.
Its controller compares the penalty with the imitation gradient, which `Debug/Fisher Grad Norm Transfer` reports.

The controller's calibration is saved with the student.
It's restored when you resume the transfer, and also when you start PPO from the student, because PPO continues the same policy.

## Different action tables and observations

The teacher and the student can have different observations without any setup, because each one uses its own observation builder.

If their action tables differ, even only in order, add an `actionMap` to the transfer settings.
It has one entry for each student action: the index of the teacher action that it corresponds to, or `-1` if the teacher has no such action.
For example, this map says that the student's first three actions are the teacher's actions 2, 0, and 1, and that its fourth action is new:

```json
"actionMap": [2, 0, 1, -1]
```

Each teacher index must be in range, and can appear only once.
Actions mapped to `-1` get no imitation gradient.
Rows where the teacher gives no probability to an action that the student can take are skipped and counted.

### Observation statistics

The teacher uses the observation statistics in its checkpoint, if it has any, and they stay fixed.
Its normalization bounds, policy temperature, and probability floor come from its segment's metadata.
The student's observation statistics keep updating when the stage turns on standardization.

### Start a transfer from C++

To start a transfer from your own code, call `Learner::StartTransferLearn` with a `RocketForge::TransferLearnConfig`.

- Required: `makeOldObsFn`, `makeOldActFn`, the teacher's architecture, and `oldModelsPath`.
- Optional: `mapActsFn`, an action map that can depend on the game state.
- For evaluation matches: both agents, and `evaluationTeamSizes`.

## Measure progress

During a transfer, the student regularly plays matches against the teacher.
The [training dashboard](TrainingDashboard.md#transfer-runs) shows the results, the imitation loss, and the handover in their own cards.

By default, an evaluation runs every 50M player decisions, with 50 games for each supported team size.
It runs after the training update that reaches the milestone, at most once per update.
To change the interval, the number of games, or the length of a game, edit the stage's `transfer` object.

The matches work as follows:

- They use the student's game mode.
- Both sides play their most probable action, as in skill tests.
  The teacher samples its actions only while collecting data.
- Each kickoff is played twice with the sides swapped, so 50 games use 25 kickoffs.
- A game ends at the first goal, or after `evaluationSeconds` of game time, 60 by default. A game without a goal is a draw.

### Metrics

| Metric | Meaning |
|---|---|
| `Transfer/Timesteps` | Fresh transfer player decisions since this transfer began. |
| `Transfer/Student Episode Probability` | Probability of assigning a newly reset arena to the student. |
| `Transfer/Student Played Fraction` | Fraction of this collection's decisions made by the student. |
| `Transfer/Learn Loss`, `Transfer/Learn Accuracy` | Mean loss and top-action agreement on labeled rows, measured before fitting the collection. |
| `Transfer/Student Episode Loss`, `Transfer/Student Episode Accuracy` | The same measurements on fresh student-controlled rows when available. |
| `Transfer/Supervised Rows`, `Transfer/Skipped Rows` | Rows with and without shared teacher probability. |
| `Transfer/Optimizer Steps` | Optimizer updates applied to the collection. An FP16 step that overflowed isn't applied, and counts in `Optimizer/AMP Skipped Steps` instead. |
| `Transfer/Microbatch Size` | The most rows trained at once. |
| `Transfer/Matches/<mode>/` | Games, wins, draws, losses, and goal share for the latest evaluation. |
| `Transfer/Evaluation Time` | Seconds the latest evaluation took; present only on iterations that evaluated. |
| `Transfer/Next Evaluation` | The transfer timestep count at which the next evaluation runs. |

Transfer also reports the shared `Timing/Collection Time`, `Timing/Consumption Time`, and `Timing/Iteration Time`,
and the three `Progress/` steps-per-second metrics.
They exclude evaluation time, so the speeds don't drop on evaluation iterations.

## Continue with PPO

When the student plays well enough, add a normal stage after the transfer segment, or start one from the student's checkpoint.
PPO starts with new optimizer state.
