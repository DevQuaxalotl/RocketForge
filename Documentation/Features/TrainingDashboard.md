# Training dashboard

ForgeGUI's **Training** tab is where you set up a training run and watch it.
The left side of the tab holds the setup: the bot, the queue of stages to train, and the start and stop buttons.
The right side is the dashboard: a set of cards that show how far the run is, how fast it goes, and how well the bot is learning.
The trainer's log, **Console Output**, is on the right side too.

This page describes the setup controls first, and then each card.
The main window needs at least 1744x840 pixels, so that both sides fit.

## The Training tab

To train a bot, work through the left side in this order:

1. Under **Agent & Build**, choose the agent and build to train.
1. Under **Preset**, choose the settings file to use, or keep `main`.
1. In **Training Queue**, add the stages to train and give each one a timestep target.
1. Optional: Click **Static Opponents** or **Skill References** to choose the models that the bot plays against.
1. Click **Start Training**.

The following sections describe each group of controls.

### Agent and build

**Agent & Build** selects what to train, and has the **New Bot**, **New Build**, and **Rename Build** buttons.

- Switching to another build clears the progress that the queue recorded, so the tab asks first.
- If the preset names a build that the agent doesn't have, the build shows as **(missing)**.
  Training can't start until you choose another build, pull the missing one, or create it.
- If the agent's saves come from an older RocketForge, the tab offers to [convert them](../UpgradingToTheNewLearner.md#convert-your-saves).

### Presets

A preset is a settings file that the tab edits and runs.
`main` is the agent's `forge_settings.json`, and every other preset is a file in the agent's `presets/` folder.

The **Preset Actions** menu has **New**, **Duplicate**, **Rename**, and **Delete**.
You can't rename or delete `main`.
Deleting a preset removes only its settings file; the segments that it trained stay in the build.

The tab saves which preset you chose for each agent in `forge_app_state.json`.
You can't switch presets while training or a Remote Sync runs.

A [param test](ParamTesting.md) is a preset too, marked `(param test)`.
You edit it in the **Param Testing** tab, so its build and global controls are locked here.

### Global settings

These switches apply to the whole queue.
Each one matches a `globals` field in [`forge_settings.json`](../CLI/SettingsFiles.md#globals).

| Switch | What it does |
|---|---|
| **Metrics** | Sends metrics to [Weights & Biases](#weights--biases). |
| **Debug Metrics** | Also sends each subsystem's internals, in the `Debug` section. |
| **Permanent Snapshots** | Keeps every autosave as a permanent checkpoint. |

### Machine settings

**Machine Settings** edits this machine's [execution settings](../Concepts/ModelVersioning.md#execution-settings):
values that fit training to its speed and memory, such as the microbatch size and the number of games.
They apply to every GUI and console run on this machine, and never change which segment a run continues.
They're saved in [`forge_machine_settings.json`](../CLI/SettingsFiles.md#forge_machine_settingsjson), not in the preset.

**Performance Cores Only**, **Collection Threads**, and **Idle Spin Microseconds** take effect after you restart ForgeGUI.

If the file can't be used, **Start Training** refuses to start until it's fixed.
The dialog then says what's wrong and starts empty.
Your file stays as it is until you click **OK**, which replaces it.

### Training queue

**Training Queue** lists the stages to train, in order.
Each row shows its timestep target and the segment that it will create.

- **+ Add Training Segment** adds a stage to the queue.
- **+ Add Transfer Segment** adds a [transfer](TransferLearning.md#start-a-run) row, which stays at the top of the queue.
- [**Train On**](#train-on), in a row's settings, changes the team sizes, game mode, and other values for that row.
- **Start fresh here**, on any row after the first, starts a new [chain](../CLI/SettingsFiles.md#stages) at that row.
  The row then no longer continues the previous row's segment, and you choose its starting point yourself.
  It offers only the starting points that a later chain can use.

**Reset Progress** makes the next run start the queue over.
It lists the recorded segments that the queue will forget, and asks you to confirm.
Each row goes back to the start, branch, and target that you gave it, and the trained segments stay in the build.
While another trainer uses the build, the reset is refused and nothing changes.

### Rewards and opponents

| Button | What it opens |
|---|---|
| **Reward Table** | A comparison of the stage's rewards and their weights. |
| **Static Opponents** | The frozen models to train against. |
| **Skill References** | The models to [compare the bot with](#choose-skill-references) in skill tests. |

### Start and stop

| Button | What it does |
|---|---|
| **Start Training** | Starts the queue. |
| **Stop and Save** | Saves the model and stops the queue. |
| **Save & Skip Segment** | Saves the model and moves on to the next stage. |

During a param test, the progress card's title names the arm and stage, as in `Progress: Arm NAME — stage N of M`,
and **Save & Skip Segment** abandons the current arm and moves on to the next one.

For what happens when you stop, see [Training sessions](TrainingSessions.md).

### Mini Monitor

To watch training while you work in another window, click **Mini Monitor**.
It opens a small window with the main progress and timing values, which stays on top of other windows.
While training runs, it also opens when you minimize ForgeGUI.
To turn that off, clear **Show when minimized**.

## Train On

By default, a row trains the team sizes and game mode that its stage and agent define.
**Train On** changes them for one row, so that you can train a segment on 1v1 only, for example, without editing the stage's code.

| Setting | What you can choose |
|---|---|
| **Team sizes** | One size, or **Custom mix** for several sizes with weights, such as `1v1 x1, 2v2 x0.5`. |
| **Game mode** | Any mode that RocketForge supports. |
| **More overrides** | Reward weights and hyperparameters for this row, to try a value without a [param test](ParamTesting.md). |

- **Stage default** saves nothing, so the row keeps following its stage.
- The weights in a mix work as in [`weightedTeamSizes`](TrainingStages.md#team-sizes).
- Team sizes go up to the agent's Max Team Size, which this setting never changes.
- A reward override is one number, which replaces the reward's weight for every team size.

A row with overrides shows them in a tag next to its stage, such as `1v1` or `Hoops · 2 overrides`.
They're saved in the queue entry's [`parameterOverrides`](../CLI/SettingsFiles.md#stages), so the console trainer uses them too.

### Change a row that has already trained

If you change the overrides of a row that has trained, **Start Training** asks what to do with it.

If the row reached its target, you have two choices:

- **Train Again** trains the row as a new segment, from the point where it first started.
  The later rows that build on it train again too.
  If the row was set to continue the latest segment, it now names the segment that it started from.
- **Keep Finished** skips the row, so your change has no effect.

If the row is partly trained, the choices are different:

- **Start New Segment** trains on from the row's latest checkpoint, in a new segment.
  On a transfer row, this starts the teacher's fade over.
- **Overwrite** keeps training the same segment, and replaces its saved setup.

The earlier segment stays in the build, unless you choose **Overwrite**.

Older versions of RocketForge didn't record the overrides with a segment.
For a row that finished on one of them, the question appears only when you add overrides, not when you remove them.

## How the cards update

The cards update after each *iteration*: one round of playing games to collect experience, and then learning from it.

- **N/A** means that the iteration didn't report the value, or that it isn't a finite number.
  A real zero shows as zero.
- In **Training Stats**, the timesteps, iterations, and game hours are shortened from 100,000 up, such as 105.56K.
  To see the full number, hold the pointer over the value.
- Other counts show every digit, and throughput has thousands separators.
- Very small values use scientific notation.
- Timings are in seconds.

With **Metrics** on, the same values also go to [Weights & Biases](#weights--biases), where you can see their history.
Game Hours and Next Test are the exceptions: only the console and ForgeGUI show them.

## Run and progress

### Run Info

**Run Info** describes the model and where it runs.

| Field | Meaning |
|---|---|
| Checkpoint | The checkpoint that this session started from or last saved. To see the full path, hold the pointer over it. |
| Device | The device that trains the model: the GPU or the CPU. |
| Run ID | The Weights & Biases run ID, when metrics are on. |
| Obs Size | The number of values in one observation, which is the policy network's input size. |
| Actions | The number of discrete actions that the policy chooses from. |
| Model Params | The number of parameters in all the networks together. |
| Learning Rate | The current learning rate. |
| Teacher | During a [transfer stage](TransferLearning.md), the teacher agent and the segment that its checkpoint comes from. To see the checkpoint path, hold the pointer over it. |

### Training Stats

**Training Stats** covers the model's whole training history:
total timesteps, total iterations, game hours, total training time, and the time of the current session.

**Game Hours** is how long the model has played in Rocket League time, whatever speed the training ran at.
Each timestep is one player's decision, and lasts the tick skip's number of game ticks, at 120 ticks per second.
Every player counts, so an hour of 1v1 against itself is two game hours.

Each segment counts at the tick skip that it trained with.
Changing the tick skip therefore doesn't change the hours already played.

### Progress

**Progress** follows the current stage toward its target.

| Field | Meaning |
|---|---|
| Target | The total number of timesteps at which this stage ends. |
| Segment Steps | The timesteps that this segment has trained. |
| Remaining | The timesteps left until the target. |
| ETA | The estimated time until the target. |
| Segment Time | How long this segment has trained, across all its sessions. |

The ETA adds up two things: the remaining timesteps at the current speed, and the skill tests or teacher matches still to run.
It estimates the skill tests from the latest interval between them and the average time that recent ones took.
If the trainer changes the interval after a test, the ETA adjusts.

## Speed

Each iteration has two phases.
*Collection* plays games to gather experience, and *consumption* learns from it.

**Throughput** shows the speed of each phase, in steps per second (SPS).

| Field | Meaning |
|---|---|
| Overall | Timesteps per second over collection and consumption together. |
| Collection | Timesteps per second while collecting. |
| Consumption | Timesteps per second while learning. |

Overall doesn't count skill tests, checkpoint saves, or loading opponents, so a run takes a little longer than it suggests.

**Timing (s)** shows where the time of one iteration goes.

| Field | Meaning |
|---|---|
| Collection | The collection phase. |
| Consumption | The learning phase. |
| Inference | Running the policy, as part of collection. |
| Env Step | Stepping the simulator, as part of collection. |
| Reward | Computing rewards, as an estimated part of Env Step. |
| Iteration | Collection and consumption together. |

If training is slower than you expect, compare the two phases:

- If collection takes most of the time, the speed depends mostly on the CPU and the number of arenas.
- If consumption takes most of the time, it depends mostly on the GPU and the batch size.

To measure speed reliably, see [Performance testing](../PerformanceTesting.md).

## Learning

These cards show how the learner is doing.
No single value says that training is going well.
Watch how the values change over many iterations, and compare them with an earlier run of the same stage.

### Collect

**Collect** describes the experience that the iteration gathered.

| Field | Meaning | What to look for |
|---|---|---|
| Timesteps | The timesteps collected in this iteration. | Stays steady, because the stage's settings fix it. |
| Avg Reward | The average weighted reward per step. | Rises as the bot learns what the stage rewards. A sudden drop after a change usually means that the change hurt. |
| Episode Len | The average episode length, in steps. | Depends on the stage. If episodes end on a goal or a touch, they get shorter as the bot improves. |

Episode Len is the iteration's steps divided by the number of episodes that ended in it.
If no episode ended, there's no value.

### GAE

Generalized advantage estimation (GAE) turns rewards into training targets for the policy and the critic.
The *critic* is the network that predicts the future reward from a state.
A *return* is the discounted sum of the rewards that followed a step,
and an *advantage* is how much better or worse an action turned out than the critic expected.

| Field | Meaning | What to look for |
|---|---|---|
| Avg Adv | The average size of the advantages. | Shrinks as the critic gets better at predicting returns. |
| Avg Return | The average return. | Follows the reward trend. |
| Val Target | The average size of the critic's training targets. | Moves with Avg Return. |
| Returns STD | The standard deviation of returns, used to normalize rewards. | Large swings mean that the reward scale is changing. |
| Reward Clip | The fraction of normalized rewards that hit the reward clip range. | Stays near zero. A high value means that the rewards are too large for the clip range. |

### Loss

| Field | Meaning | What to look for |
|---|---|---|
| Policy | The policy loss. | Noisy by nature; watch the other fields instead. |
| Critic | The critic's prediction error. | Falls as the critic learns, and rises again when the rewards or the stage change. |
| Entropy | How spread out the policy's action choices are. | Falls slowly as the policy grows confident. A fast fall to near zero means that the policy has stopped exploring. |
| KL Div | How far each update moved the policy. | Stays small and fairly steady. Spikes mean that updates are too large. |
| Clip Frac | The fraction of samples whose action probability moved further than the PPO clip range allows. | Stays fairly steady. If it rises together with KL Div, updates are too aggressive. |

On a new model's first iteration, Policy, Critic, Clip Frac, and the **Update** card show N/A.

### Update

**Update** shows how much each update changed the networks' parameters:
**Policy Mag**, **Critic Mag**, and, when the networks share layers, **Shared Head**.
These values aren't a learning rate or a gradient norm.
Sudden spikes often appear together with KL Div spikes.

## Skill

The **Skill (segment delta)** card shows how strong the bot is, measured in games instead of rewards.
While a segment trains, the skill tracker regularly pauses training for a *skill test*.
In the test, the current policy plays against saved earlier versions of itself, and the results give it an MMR for each team size.

Skill tests use the training stage's game mode and simulation engine.
The MMR has the same units as the [model benchmark](ModelBenchmarking.md#the-mmr-scale).
For how the rating works, see [The skill tracker and MMR](../Concepts/OpponentsAndMMR.md#the-skill-tracker-and-mmr).

To turn skill tests off, set `skillTestingEnabled` to `false` in [`forge_settings.json`](../CLI/SettingsFiles.md#globals).

### Read the card

| Row | Meaning |
|---|---|
| Overall | The mean of the ratings for each team size. |
| 1v1, 2v2, 3v3 | The latest rating for that team size. |
| Next Test | The timestep at which the next skill test starts, or **Running** during a test. |
| Prev Time | How long the last skill test took. |

The number in parentheses is the change since the segment began, including its earlier sessions.
It answers the question "Has this segment made the bot better?"
For example, `1250 (+80)` means that the rating is now 1250, and was 1170 when the segment started.

The card keeps its values between tests.
When the queue moves to the next stage, the card resets to the new segment's starting rating.

A segment records its starting rating when it first trains, as `skill_start_ratings` in its `segment.json` file:

- A segment trained from scratch starts at the configured initial rating.
- A segment started from a checkpoint starts at that checkpoint's rating.

A dash in place of the change means that the starting rating is unknown.
This happens for segments created before RocketForge recorded starting ratings.
Overall shows a change only when every team size has a known starting rating.

### Choose skill references

A *skill reference* is a model that you pick to compare the bot with, such as Nexto or a segment of another build.
Games against references are reported as separate metrics, and don't change the rating on the card.

To choose references, click **Skill References** and select the models.
Each reference has an MMR for each team size, which you can edit in the same window.

When you select a model that has ratings of its own, the picker fills in its blank MMR cells:

- **A trained segment, or a model imported from one,** gets the MMR that its latest checkpoint was measured at.
- **Necto, Nexto, and Element** get [default values on the Rocket League player scale](../../Bots/PublicBots/README.md#default-mmr-as-skill-references).

You can type over a value or clear it.
A cell that you leave blank is *calibrated*: the tracker first rates the reference in games against the build's own benchmarks,
so the reference gets an MMR on the build's scale.

Every build trained from scratch has its own MMR scale.
For a segment that comes from another line of training, clear the cells so that it's calibrated on this build's scale.

A few details:

- The **Skill Rating** column is the average of the ratings that the model's latest checkpoint was measured at.
- A reference keeps the checkpoint that you added it with, so selecting it again later fills in nothing.
- If you write a reference into `skill_references.json` by hand, leave out `skill_ratings` to have it calibrated.

### Metrics for each reference

- `Skill References/<reference> Win Share <mode>` is the bot's share of the games that had a winner.
- `Skill References/<reference> MMR <mode>` is the reference's MMR plus the gap that those games show.
  It's missing until the reference is calibrated.

With a default MMR from the player scale, the second metric reads on the player scale.
The **Skill** card always keeps the build's own scale.

### How a skill test plays

By default, the bot plays its most likely action in every step, called the *greedy* action.
To make it sample its actions instead, set the `Skill Test / Deterministic` override to `false`.
Sampling tells close models apart in fewer games.
References keep their own setting.

Training pauses during a test, and the tracker plays many games at once to keep the pause short:

- It plays as many games at once as training has arenas, but at least 128 and at most 500.
  A stage can set its own number with `learnerConfig.skillTracker.maxArenas`; a lower number only makes the test slower.
- All team sizes and skill references play at the same time, because a few games last far longer than the rest.
- A reference whose tick skip or action delay differs from the build's plays after the other games.

To see where a test's time went, look at its log line or the `Timing/Skill Test` metrics.
`Timing/Skill Test References Time` covers only the reference games that were played afterward.
To time skill tests alone, run [`training-benchmark --skill-tests`](../CLI/ConsoleTrainer.md#training-benchmark).

### Dropshot skill tests

For a Dropshot build, choose references that play Dropshot.

A Dropshot game changes a lot once the floor has holes, so the tests start games from four floors, a quarter of the games each:

| Starting floor | Cracked tiles per side | Broken tiles per side |
|---|---:|---:|
| Fresh | 0 | 0 |
| Light | 10 | 5 |
| Medium | 20 | 10 |
| Heavy | 25 | 20 |

The two halves of a floor mirror each other exactly.
Games come in pairs that use the same kickoff and floor with the sides swapped.
A game ends at the first goal, or at the no-score limit.

The results for each floor and team size are [debug metrics](#debug-metrics), such as `Debug/Skill Dropshot Light Game Seconds 2v2`:

| Metric | Meaning |
|---|---|
| `Games` | The number of finished games. |
| `Game Seconds` | The average length of a game, in simulated time. |
| `Timeout Share` | The fraction of games without a goal. |
| `Win Share` | The current policy's share of the games that had a winner. |

Compare each floor with Fresh to see how quickly it produces goals, and whether the bot's win share changes.

## Weights & Biases

With **Metrics** on (`metricsEnabled` in the settings file), every iteration's metrics also go to a Weights & Biases (W&B) run.
Each chart plots its metric against `Progress/Total Timesteps`.

### Sections

W&B groups charts into sections by the part of the name before the first `/`.
A metric that differs by team size ends in the size, such as `Policy/Entropy 2v2`, so that the sizes sort next to each other.

| Section | What it shows |
|---|---|
| `Progress` | Timesteps, iterations, steps per second, and the microbatch size that the update used. |
| `Skill` | For each team size, the bot's rating, its uncertainty, and the games and draws behind it. |
| `Skill References` | For each team size, the bot's win share and MMR against each skill reference. |
| `Player1v1`, `Player2v2`, `Player3v3` | Player stats for each team size, from the cars that train. A frozen opponent's cars don't count, except in the [Dropshot](#dropshot) charts. |
| `Gameplay` | Episode length, goal speed, and, for each team size, the share of episodes that ended by a timeout instead of a goal. |
| `Rewards` | The average step reward, the clipped share, and each reward, averaged over every team size. A frozen opponent's rewards don't count. |
| `Policy` | Entropy, loss, KL divergence, clip fraction, gradient norm, update size, learning rate, and the share of optimizer steps whose gradient wasn't finite. |
| `Critic`, `Goal Critic`, `Value Heads` | The critics' losses, explained variance, and value errors, many by team size. |
| `Entropy Controller` | Each team size's coefficient, the next one, and the controller's decisions. Without the controller, the coefficient in use is under `Policy`. |
| `Optimizer` | The Fisher penalty, Wiener-filtered Adam, and FP16 loss scaling, when they're on. |
| `Opponents` | The sample shares and versions of recent and static opponents, and the learner's goal shares against them. |
| `Timing` | Collection, consumption, and skill test times, the phases of the training step, and the GPU's peak and reserved memory. |

A feature that's off logs nothing.
Its section, such as `Goal Replay` or `Adaptive Weights`, appears only when you use the feature.

### Debug metrics

The `Debug` section holds each subsystem's internals,
such as each reward by team size, CUDA graph counters, and the entropy controller's estimates.
They help you track down a problem, but would crowd out the other charts in normal use.

W&B receives them only when you select **Debug Metrics** on the **Training** tab,
or turn on `debugMetrics` in [`forge_settings.json`](../CLI/SettingsFiles.md#globals).

### Interrupted runs

Restarting training continues the same W&B run in each of these cases:

- **W&B's helper program stops.**
  Training logs a warning and continues without sending metrics until you restart it.
- **You train for a while with metrics off.**
  When you turn them back on, the charts have a gap.
- **Training crashes.**
  It repeats the steps since its last save, for which W&B already has metrics.
  New metrics are sent once training passes the last step that W&B received.
- **Training goes back by more than two save intervals,** such as to an older checkpoint.
  Metrics are sent right away, and the charts show both passes.

### Dropshot

In Dropshot games, the following charts replace the shot, save, and pass-shot ratios in `Player1v1`, `Player2v2`, and `Player3v3`.
They count both teams together, and the rates are per minute of simulated time.

A Dropshot tile is *cracked* by the first damage it takes, and *opened* into a hole by the next.

| Chart | Meaning |
|---|---|
| Tiles Damaged Per Minute | Intact tiles cracked per minute. |
| Tiles Broken Per Minute | Cracked tiles opened per minute. |
| Damage Per Touch | Opposing tiles cracked or opened per resolved touch. |
| Tiles Damaged Per Impact | Tiles cracked or opened per damaging landing, including splash damage. |
| Average Impact Charge | The ball's charge before the landing. |
| Open Tiles When Scoring | Holes on the conceding side immediately before repairs. |
| Own Open Tiles When Scoring | Holes on the scoring side at the same instant. |
| Time From First Hole To Goal | Seconds from the first hole seen on the conceding side until the goal. |

- A touch *resolves* when the ball next damages a floor, when it's touched again, or when the episode ends.
  Only damage to the opposing floor counts for the touch.
- Average Impact Charge is an estimate, from the previous step and the minimum charge needed to affect that many tiles.
- Time From First Hole To Goal includes play across kickoffs while the hole stays open.

`Gameplay/Goals Per Minute` tracks the scoring pace.
The `Debug` section adds the share of impacts at each charge level, and the average cracked and open tile counts across both halves.

## Transfer runs

A [transfer stage](TransferLearning.md) trains a student to imitate a teacher, instead of running PPO.
Some of the PPO cards mean nothing for it, so transfer cards take their places once the first transfer metrics arrive:

| Place | PPO stage | Transfer stage |
|---|---|---|
| Top right | Skill | Teacher matches |
| Middle, two right columns | GAE and Loss | Imitation |
| Bottom right | Update | Transfer progress |

The PPO cards come back with the next stage of the queue.

A row on a transfer card that the latest report left out shows "—" instead of N/A.

### Teacher matches

At regular intervals, the student plays evaluation games against the teacher, and **Teacher matches** shows the results.
The card's title says when the next evaluation runs.
Before the first one, the card says when it will be.

For each team size, the card shows:

- The student's share of the goals in games that had a winner, in large type.
- The change since the previous evaluation, in percentage points.
- The share at each of the last five evaluations, oldest first.
  When the card is narrow, the oldest ones are left out.
- The wins, draws, and losses of the latest evaluation.

If every game is a draw, there's no goal share, so the card shows "—" and no change for that evaluation.
The history covers the evaluations since the stage started in this ForgeGUI session.
The results stay on the card between evaluations.

### Imitation

**Imitation** shows how closely the student follows the teacher.

| Field | Meaning |
|---|---|
| Loss | The imitation loss, measured before fitting the batch. |
| Agreement | How often the student's top action matches the teacher's, measured before fitting the batch. |
| Student-episode loss, Student-episode agreement | The same two values, on rows from episodes that the student controlled. |
| Optimizer steps | The optimizer steps that this iteration took on the student. |
| Fisher penalty, Fisher grad share | The Fisher penalty and its share of the gradient. Hidden until the penalty reports a value in this stage. |

### Transfer progress

At first, the teacher plays the training games.
The student gradually takes over, which is called the *fade*, and **Transfer progress** follows it.

| Field | Meaning |
|---|---|
| Transfer steps | The player decisions collected since the transfer began. Resuming a transfer keeps the count. |
| Student episode chance | The chance that a newly reset arena goes to the student. It reaches 100% at the fade length shown. |
| Student control | The share of this batch's decisions that the student made. |

### Changes to the shared cards

- **Collect** adds **Supervised rows** and **Skipped rows**: the rows with and without a teacher probability that the student can learn from.
  Avg Reward and Episode Len are hidden, because a transfer iteration doesn't report them.
- **Timing (s)** shows **Collection**, **Training**, **Iteration**, and **Teacher matches**.
  Teacher matches is the time that the latest evaluation took, in seconds, and it stays on the card between evaluations.
  Iteration leaves it out, so the speed doesn't drop when an evaluation runs.
- **Throughput** labels consumption as **Training**.

## Related pages

- [Training sessions](TrainingSessions.md): stopping, skipping, and what a checkpoint keeps.
- [Training stages](TrainingStages.md): the stage settings behind batch size, rewards, and learner hyperparameters.
- [Phasic Policy Gradient](../Concepts/PPGAlgorithm.md): how RocketForge's learner trains the policy and critic.
- [Model benchmarking](ModelBenchmarking.md): rate models against each other on demand.
