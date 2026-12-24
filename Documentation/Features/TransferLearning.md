# Transfer learning

Transfer learning trains a student policy to imitate a frozen teacher during RocketSim self-play.
Use it to change the network architecture, observations, or action table while retaining behaviors from a trained checkpoint.

## Start a run

In ForgeGUI, click **+ Add Transfer Segment** in the Training Queue.
The transfer segment is its own row, marked with a **Transfer** badge, and it goes to the top of the queue and stays there.
A queue holds one transfer segment, so the button is hidden while the queue has one; deleting the row brings it back.
The button is disabled while the queue has recorded progress; click **Reset Progress** to clear it first.
Rows already in the queue move down one place, and the row below the transfer segment trains on from the student.
Those rows keep total-timestep targets, so each target must be higher than the transfer segment's target.
Choose the stage the student plays in next to **Student plays in:** in the row's header.
Expand the row to choose the teacher agent, build, and segment.
The picker uses the segment's newest durable checkpoint and saves that exact teacher path for subsequent runs.
Segments become available once they have a durable checkpoint.
**Bootstrap Segment From...** sets how the segment starts.
Once a run has created the segment, the row selects **Continue This Segment**, so starting the queue again resumes a stopped transfer, including its fade.
Choose **New** to start the transfer over in another segment, or **Continue Latest Segment** to resume the build's latest segment.
The target defaults to 1.25 times the fade (1.25B), and the hint under it relates the target to the fade.
Set the segment's timestep target to the total at which the next queued segment should start.
For example, a segment starting at 250M with a target of 350M collects 100M more player decisions.
Once a simulator step reaches or crosses the target, RocketForge finishes the update.
It saves the student checkpoint before advancing the queue.
Enter `0` (**No limit**) to run until you stop or skip the segment.
The stage supplies the student, arenas, starting states, and episode termination conditions.
Both agents must support the player counts in those arenas.
The teacher must have been trained in the student's game mode; otherwise the transfer doesn't start.

For a one-off console run, choose a student agent and stage and supply both teacher options:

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

## Episode control

The first episodes are teacher self-play. At each arena reset, the probability of assigning both teams to the student is
`min(fresh transfer player decisions / 1,000,000,000, 1)`.
At 250M decisions the probability is 25%, and at 500M it is 50%.
At the first collection boundary at or beyond 1B, any remaining teacher arenas reset into student self-play.
Every subsequent training episode uses the student.

A decision counts once per player asked to act. For example, a simultaneous decision for all four players in 2v2 counts as four.
Evaluation games, optimizer updates, and steps inherited from previous PPO training do not advance this counter.
Continuing the same segment restores transfer progress and the Adam optimizer.
Starting a new transfer segment from another checkpoint inherits the student weights and starts a fresh fade.
The fade and the segment target are independent.
A longer segment continues learning from student-played episodes after the fade.

The teacher samples legal actions. The student plays its highest-probability legal action.
Each controller uses its own parser and tick timing.
Both observation builders see the same pre-action game state throughout the run, including during student play.
The teacher continues labeling fresh student experience after 1B decisions.

## Training

The student's imitation loss is **85% KL(teacher ‖ student) + 15% KL(student ‖ teacher)**.
Set `reverseKlFraction` to zero for pure forward KL.
Teacher and student distributions are conditioned on actions legal for both.
The policy and its shared layers train using Adam at a constant learning rate of `0.0003` and a gradient-norm limit of 1.
The teacher and critic parameters remain frozen, though a shared layer update can change critic predictions.

The student also uses the stage's [Fisher policy penalty](PolicyUpdateSettings.md#fisher-policy-penalty) when it's on, as it is by default.
It measures the student's full legal action distribution on labeled rows,
and its controller compares the penalty with the imitation gradient, which `Debug/Fisher Grad Norm Transfer` reports.
Resuming a transfer checkpoint restores the controller calibration,
and so does starting PPO from the student, since it continues the same policy.

Each collection holds approximately 50,000 fresh player decisions, rounded up to complete environment steps.
Each of three epochs shuffles all labeled rows and divides them across eight optimizer updates,
or fewer when fewer than eight labeled rows exist.
At the defaults, the fade takes approximately 20,000 collections and 480,000 optimizer updates.
A smaller collection produces more optimizer updates before the same 1B decisions.

Collections stay in CPU memory until the update, which copies the whole collection to the training device.
The update runs in the stage's training precision and replays its optimizer steps in CUDA graphs, as PPO does.
The stage's `Training Precision` and `Training CUDA Graphs` settings apply to both.

With `microBatchSize` at zero, the default, each optimizer update runs as many rows at once as fit in the device's memory,
up to the stage's `Micro Batch Size`.
A positive value sets the number of rows itself, which lowers memory use.
Microbatches accumulate into the same optimizer update,
so changing the size keeps the segment, its fade and its optimizer.
With the Fisher penalty on, about half of an optimizer step goes to the penalty.

Demolished players contribute no action loss until they respawn.
A whole batch with no shared legal labels produces zero optimizer updates.

## Different action tables and observations

Different action orders require an explicit mapping, even if the tables have the same length.
Add `"actionMap": [2, 0, 1, -1]` to the transfer settings if the student's first three actions correspond
to teacher indices 2, 0, and 1 and its fourth action is new.
Provide one entry per student action. Nonnegative indices must be unique and in range.
Unmapped actions receive no imitation gradient. Rows with no shared legal probability are counted as skipped.

Each network uses its own observation builder.
The teacher uses frozen observation statistics when present in its checkpoint.
Segment metadata supplies its normalization bounds, policy temperature, and probability floor.
Student observation statistics continue updating when the stage enables standardization.

C++ integrations can call `Learner::StartTransferLearn` with `RocketForge::TransferLearnConfig`.
Supply `makeOldObsFn`, `makeOldActFn`, the teacher architecture and `oldModelsPath`,
and optionally a state-dependent `mapActsFn`.
Supply both agents and the desired `evaluationTeamSizes` to run the built-in matches from this entry point.

## Measure progress

By default, the student plays 50 games against the teacher per supported team size every 50 million fresh transfer player decisions.
Evaluation runs after the training update that reaches or crosses a milestone, at most once per update.
Resuming preserves the transfer step count.
The games use the student's game mode.
Both sides play their highest-probability action, as in skill tests, although the teacher samples its actions while collecting data.
The default 50 games use 25 kickoffs with the sides swapped for the second game of each pair.
Set the interval, game count, or game duration in the stage's `transfer` object.
Each game ends at the first goal or after `evaluationSeconds` of simulated game time (default 60). A scoreless timeout is a draw.
During a transfer stage, the [training dashboard](TrainingDashboard.md#transfer-runs) shows the matches, the imitation loss and the handover in cards of their own.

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

Transfer also reports the shared `Timing/Collection Time`, `Timing/Consumption Time` and `Timing/Iteration Time`,
and the three `Progress/` steps-per-second metrics.
Evaluation time is excluded from them, so the speeds don't drop on evaluation iterations.

To continue with PPO, start a normal stage from the trained student checkpoint.
PPO initializes its own optimizer state.
