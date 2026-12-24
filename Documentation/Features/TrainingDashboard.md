# Training dashboard

The training dashboard in ForgeGUI's **Training** tab shows the live state of the stage that's training:
where it is in the queue, how fast it runs, and how the learner is doing.
This page walks through the **Training** tab, explains each dashboard card and its fields,
and describes what to look for while you train.
The main window needs at least 1744x840 pixels, so that the setup pane and the dashboard fit side by side.

## The Training tab

The left side of the tab sets up a run:

- **Agent & Build:** the agent and build to train. **New Bot**, **New Build**, and **Rename Build** live here.
  Switching to another build forgets the progress the queue recorded, so the tab asks first.
  A build that the preset names but the agent doesn't have shows as **(missing)**, and training can't start until you choose another, pull it, or create it.
  An agent whose saves come from an older RocketForge gets an offer to [convert them](../UpgradingToTheNewLearner.md#1-convert-your-saves).
- **Preset:** the settings file the tab edits and runs. `main` is the agent's `forge_settings.json`;
  every other preset is a file in its `presets/` folder, and a param test is marked `(param test)`.
  The **Preset Actions** menu has **New**, **Duplicate**, **Rename**, and **Delete**; `main` can't be renamed or deleted.
  Deleting a preset removes its settings file only, and its segments stay in the build.
  The selection is saved for each agent in `forge_app_state.json`.
  The picker is disabled while training or a Remote Sync runs.
  A param-test preset is read-only here: the build and global controls are locked,
  and the Param Testing tab edits it (see [Param testing](ParamTesting.md)).
- **Global Settings:** switches for the whole queue: **Metrics** (send metrics to Weights & Biases)
  and **Permanent Snapshots**. Each one matches a `globals` field in [`forge_settings.json`](../CLI/SettingsFiles.md#globals).
  **Machine Settings…** edits this machine's [execution settings](../Concepts/ModelVersioning.md#execution-settings),
  such as the microbatch size, the number of games and **Performance Cores Only**.
  They are saved in [`forge_machine_settings.json`](../CLI/SettingsFiles.md#forge_machine_settingsjson), not in the preset,
  and apply to every GUI and console run on this machine without changing which segment a run continues.
  If the file can't be used, the dialog says why and starts empty, and the file stays as it is until you click **OK**;
  **Start Training** refuses to start until it is fixed.
- **Training Queue:** the stages to train, in order, each with its timestep target and the segment version it will create.
  A stage after the first has **Start fresh here**, which starts a new [chain](../CLI/SettingsFiles.md#stages) at that stage
  instead of continuing the previous segment; it offers only the start modes that a later chain start allows.
  **Train On** in a stage's settings picks its team sizes, game mode, and [other overrides](#train-on).
  **+ Add Transfer Segment** adds a [transfer](TransferLearning.md#start-a-run) row at the top of the queue, which stays there.
  **Reset Progress** lists the recorded segments it will forget, asks you to confirm, and clears them so the next run starts the queue over.
  Each stage goes back to the start, branch and target you gave it, and trained segments stay in the build.
  It is refused, with nothing changed, while another trainer holds the build.
- **Reward Table…**, **Static Opponents…**, and **Skill References…:** a comparison of the stage's rewards and their weights,
  the frozen opponents to train against, and the models that the skill rating is measured against.
- **Start Training**, **Stop and Save**, and **Save & Skip Segment:** start the queue, save and stop it,
  or save and move on to the next stage.
  During a param test, the progress card is titled with the arm and stage (`Arm NAME — stage N of M`),
  and **Save & Skip Segment** abandons the current arm and moves on to the next one.
  For how stopping works, see [Training sessions](TrainingSessions.md).

The right side holds the dashboard cards and **Console Output**, the trainer's log.

To keep an eye on training while you work in another window, click **Mini Monitor**.
It opens a small, always-on-top window with the main progress and timing values.
You can also set it to open automatically when you minimize ForgeGUI during training.

## Train On

By default, every row of the queue trains the team sizes and game mode that its stage and agent define.
To train something else, such as a segment for 1v1 only, open the row's settings and change **Train On**:

- **Team sizes:** one size, or **Custom mix…** for several with weights, such as `1v1 x1, 2v2 x0.5`.
  The weights work as in [`weightedTeamSizes`](TrainingStages.md#team-sizes).
  The sizes go up to the agent's Max Team Size, which this setting never changes.
- **Game mode:** any mode RocketForge knows.
- **More overrides:** reward weights and hyperparameters for this row only,
  for trying a value without a [param test](ParamTesting.md).
  A reward override is one number that replaces the reward's weight for every team size.

**Stage default** saves nothing, so the row keeps following its stage.
A row with overrides shows them in a tag next to its stage, such as `1v1` or `Hoops · 2 overrides`.
They are saved as the queue entry's [`parameterOverrides`](../CLI/SettingsFiles.md#stages), so the console trainer uses them too.

When you change the overrides of a row that has already trained, **Start Training** asks what to do:

- **The row reached its target:** **Train Again** trains it as a new segment from where it first started,
  along with the later rows that build on it.
  A row set to continue the latest segment now names the segment it started from.
  **Keep Finished** skips it, so the change has no effect.
- **The row is partly trained:** **Start New Segment** trains on from its latest checkpoint in a new segment.
  **Overwrite** keeps training the same segment and replaces its saved setup.
  On a transfer row, a new segment starts the teacher's fade over.

A row that finished before RocketForge recorded overrides with its segment is only asked about when you add overrides, not when you remove them.

The finished or earlier segment stays in the build unless you choose **Overwrite**.

## How the cards update

The cards update after each training iteration: one round of collecting experience and then learning from it.

- A value that the current iteration didn't report, or that isn't a finite number, shows as N/A.
  A real zero shows as zero.
- The timesteps, iterations and game hours in **Training Stats** are shortened from 100,000 up, such as 105.56K.
  Hover over one for the full number.
- Other counts show every digit, throughput is grouped by thousands,
  very small values use scientific notation, and timings are in seconds.
- With **Metrics** on, the same values except Game Hours, and more, also go to Weights & Biases, where you can see their history.

## Run and progress

**Run Info** describes the model and where it runs.

| Field | Meaning |
|---|---|
| Checkpoint | The checkpoint that this session started from or last saved. Hover for the full path. |
| Device | The device that trains the model: the GPU or the CPU. |
| Run ID | The Weights & Biases run ID, when metrics are on. |
| Obs Size | The number of values in one observation: the policy network's input size. |
| Actions | The number of discrete actions the policy chooses from. |
| Model Params | The total parameter count of the networks. |
| Learning Rate | The current learning rate. |
| Teacher | During a [transfer stage](TransferLearning.md), the teacher agent and the segment its checkpoint comes from. Hover for the checkpoint path. |

**Training Stats** counts the whole training history: total timesteps, total iterations,
game hours, total training time, and the time of the current session.

**Game Hours** is how long the model has played in Rocket League time, whatever speed the training ran at.
Each timestep is one player's decision and lasts the tick skip's number of game ticks, at 120 ticks per second,
so an hour of 1v1 against itself counts as two.
Every segment counts at the tick skip it trained with, so changing the tick skip doesn't change the hours already played.
Only the console and ForgeGUI show it.

**Progress** follows the current stage toward its target.

| Field | Meaning |
|---|---|
| Target | The total-timestep count at which this stage ends. |
| Segment Steps | The timesteps this segment has trained. |
| Remaining | The timesteps left until the target. |
| ETA | The estimated time to reach the target, at the current speed, plus the skill tests or teacher matches still to run. |
| Segment Time | How long this segment has trained, across all its sessions. |

The ETA estimates future skill tests from the latest scheduled interval and the average time spent on recent tests.
The countdown under **Next Test** only tells you when the next one starts.
If the trainer changes the interval after a test, the ETA adjusts to the new schedule.

## Speed

**Throughput** shows steps per second (SPS).
*Collection* is the phase that plays games to gather experience,
and *consumption* is the phase that learns from it.

| Field | Meaning |
|---|---|
| Overall | Timesteps per second over collection and consumption together. Skill tests, checkpoint saves and loading opponents aren't counted, so a run takes a little longer than this suggests. |
| Collection | Timesteps per second while collecting. |
| Consumption | Timesteps per second while learning. |

**Timing (s)** splits one iteration into its parts:
**Collection**, **Consumption**, **Inference** (running the policy during collection),
**Env Step** (stepping the simulator), **Reward** (computing rewards), and **Iteration** (the total).

If training is slower than you expect, compare these numbers.
Collection-bound runs depend mostly on CPU speed and the number of arenas;
consumption-bound runs depend mostly on the GPU and the batch size.
For how to measure speed reliably, see [Performance testing](../PerformanceTesting.md).

## Learning

These cards show how the learner is doing.
No single value says that training is going well; watch how the values trend over many iterations,
and compare them with an earlier run of the same stage.

### Collect

| Field | Meaning | What to look for |
|---|---|---|
| Timesteps | The timesteps collected in this iteration. | Stays steady; it's set by the stage's batch size. |
| Avg Reward | The average weighted reward per step. | Rises as the agent learns what the stage rewards. A sudden drop after a change usually means the change hurt. |
| Episode Len | The average length of the episodes that ended this iteration, in steps; an iteration in which none ended reports none. | Depends on the stage: a stage that ends episodes on a goal or a touch gets shorter episodes as the agent improves. |

### GAE

GAE (generalized advantage estimation) turns rewards into the training targets for the policy and the critic.

| Field | Meaning | What to look for |
|---|---|---|
| Avg Adv | The average size of the advantages: how much better or worse actions turned out than the critic expected. | Shrinks as the critic gets better at predicting returns. |
| Avg Return | The average discounted return. | Follows the reward trend. |
| Val Target | The average size of the critic's training targets. | Moves with Avg Return. |
| Returns STD | The standard deviation of returns, used to normalize rewards. | Large swings mean the reward scale is changing. |
| Reward Clip | The fraction of normalized rewards that hit the reward clip range. | Stays near zero. A high value means rewards are often clipped, so the reward scale is too large for the clip range. |

### Loss

| Field | Meaning | What to look for |
|---|---|---|
| Policy | The policy loss. | Noisy by nature; watch the other fields instead. |
| Critic | The critic's prediction error. | Falls as the critic learns, and rises again when the rewards or the stage change. |
| Entropy | How spread out the policy's action choices are. | Falls slowly as the policy grows confident. A fast fall to near zero means the policy has stopped exploring. |
| KL Div | How far each update moved the policy. | Stays small and fairly steady. Spikes mean updates are too large. |
| Clip Frac | The fraction of samples whose action probability moved further than the PPO clip range allows. | Stays fairly steady. A rising value, together with a rising KL Div, means updates are too aggressive. |

### Update

**Update** shows the size of each update to the networks' parameters:
**Policy Mag**, **Critic Mag**, and, when the networks share layers, **Shared Head**.
These magnitudes measure how much the parameters changed; they aren't a learning rate or a gradient norm.
Sudden spikes often appear together with KL Div spikes.

## Skill

The **Skill (segment delta)** card shows how strong the model is, measured in game.
While a segment trains, the skill tracker periodically plays the model against the build's skill references,
and rates it in each game mode.
Skill games use the training stage's game mode and simulation engine, and the MMR units of the [model benchmark](ModelBenchmarking.md#the-mmr-scale).
For how the rating works, see [The skill tracker and MMR](../Concepts/OpponentsAndMMR.md#the-skill-tracker-and-mmr).

To choose the references, click **Skill References…**.
Each reference has an MMR for each team size, which you can edit there.
The **Skill Rating** column is the average of the ratings that the model's latest checkpoint was measured at.
Ticking a reference fills its blank MMR cells with the model's own rating, when it has one; you can type over it or clear it:

- A trained segment, or a model imported from one, gives the MMR that its latest checkpoint was measured at in each team size.
  Each build trained from scratch has its own scale, so for a segment from another lineage, clear the cells to have it calibrated on this build's.
- Necto, Nexto and Element come with [defaults on the Rocket League player scale](../../Bots/PublicBots/README.md#default-mmr-as-skill-references).

A reference you've already added keeps the checkpoint it was added with, so ticking it again fills nothing in.
A cell left blank is calibrated instead: the tracker first rates the reference against the build's skill benchmarks, on the build's own scale.
A reference written into `skill_references.json` by hand is calibrated when you leave out its `skill_ratings`.

Two metrics compare the model with each reference:

- `Skill References/<reference> Win Share <mode>` is the model's share of the scored games.
- `Skill References/<reference> MMR <mode>` is the reference's MMR plus the gap those games show.
  With a default MMR from the player scale it reads on that scale, while the **Skill** card keeps the build's own scale.
  It's missing until the reference is calibrated.

The model plays its greedy action by default.
The `Skill Test / Deterministic` override set to `false` samples its actions instead,
which tells close models apart in fewer games; references keep their own setting.
To turn skill tracking off, clear `skillTestingEnabled` in [`forge_settings.json`](../CLI/SettingsFiles.md#globals).

Training pauses while a skill test plays.
A test plays as many games at once as training has arenas, but at least 128 and at most 500;
a stage can set its own number with `learnerConfig.skillTracker.maxArenas`, and fewer only makes the test slower.
Every team size plays at once, together with the skill references, because a few games last far longer than the rest.
A reference whose tick skip or action delay differs from the build's plays afterwards,
and `Timing/Skill Test References Time` covers only the games played afterwards.
Its log line and the `Timing/Skill Test` metrics show where the time went;
to time skill tests alone, run [`training-benchmark --skill-tests`](../CLI/ConsoleTrainer.md#training-benchmark).

For each mode, the card shows the latest saved or completed rating, and **Overall** is the mean of the mode ratings.
The value in parentheses is the change since the current segment began, including the segment's earlier sessions,
so it answers "has this segment made the model better?".
The card keeps its values between skill evaluations,
and it resets to the new segment's starting rating when the queue moves to the next stage.

Each segment records its starting rating when it first trains:
the configured initial rating for a segment trained from scratch,
or the source checkpoint's rating for a segment started from a checkpoint.
The ratings are stored as `skill_start_ratings` in the segment's `segment.json` file.

A dash in place of the change means the starting rating is unknown,
which happens for segments created before RocketForge recorded starting ratings.
**Overall** shows a change only when every mode has a known starting rating.

### Dropshot skill tests

Use Dropshot references for a Dropshot build.
Each game starts from one of four floors, a quarter of the games each, and ends at the first goal or the no-score limit.
The two halves mirror each other exactly, and each pair of games swaps sides on the same kickoff and floor.

| Starting floor | Cracked per side | Broken per side |
|---|---:|---:|
| Fresh | 0 | 0 |
| Light | 10 | 5 |
| Medium | 20 | 10 |
| Heavy | 25 | 20 |

The results by floor and team size are [debug metrics](#weights--biases), such as `Debug/Skill Dropshot Light Game Seconds 2v2`.
`Games` counts finished games, `Game Seconds` averages simulated time, `Timeout Share` is the fraction without a goal,
and `Win Share` covers the scored games the current policy played.
Compare each floor with Fresh to see how quickly it produces goals and whether the model's win share changes.

## Weights & Biases

With `metricsEnabled` on, every iteration's metrics also go to a W&B run, and each chart plots against `Progress/Total Timesteps`.
If W&B's helper program stops during a run, training logs a warning and continues without sending metrics; restarting training continues the same W&B run.
Training for a while with metrics off doesn't end that W&B run either: turning them back on continues it, with a gap in the charts.
After a crash, training repeats the steps since its last save.
The W&B run already has metrics for those steps, so new ones are sent once training passes the last step it received.
If training goes back by more than two save intervals, such as to an older checkpoint, metrics are sent right away and the charts show both passes.
W&B makes a section from the part of a name before the first `/`.
A metric that differs by team size ends in the size, such as `Policy/Entropy 2v2`, so the sizes sort next to each other.

| Section | What it shows |
|---|---|
| `Progress` | Timesteps, iterations, steps per second, and the micro batch the update used. |
| `Skill` | The model's skill rating, its uncertainty, and the games and draws behind it, for each team size. |
| `Skill References` | The model's win share and MMR against each skill reference, for each team size. |
| `Player1v1`, `Player2v2`, `Player3v3` | The player stats of each team size, from the cars that train and not from a frozen opponent's. The [Dropshot](#dropshot) charts count every car. |
| `Gameplay` | Episode length, goal speed, and each team size's share of episodes that ended by a timeout rather than a goal. |
| `Rewards` | The average step reward, the clipped share, and each reward, averaged over every team size. A frozen opponent's rewards don't count. |
| `Policy` | Entropy, loss, KL divergence, clip fraction, gradient norm, update size and learning rate, and the share of optimizer steps whose gradient was not finite. |
| `Critic`, `Goal Critic`, `Value Heads` | The critics' losses, explained variance and value errors, many by team size. |
| `Entropy Controller` | Each team size's coefficient, the next one, and the controller's decisions. Without the controller, the coefficient in use is under `Policy` instead. |
| `Optimizer` | The Fisher penalty, Wiener-filtered Adam and FP16 loss scaling, when they're on. |
| `Opponents` | The sample shares and versions of recent and static opponents, and the learner's goal shares against them. |
| `Timing` | Collection, consumption and skill test times, the phases of the training step, and the GPU's peak and reserved memory. |

Features that are off log nothing, so their sections, such as `Goal Replay` or `Adaptive Weights`, appear only when used.

The `Debug` section holds each subsystem's internals, such as each reward by team size, CUDA graph counters and the entropy controller's estimates.
They help track down a problem, and would bury the charts above in normal use, so W&B receives them only with `debugMetrics` on in [`forge_settings.json`](../CLI/SettingsFiles.md#globals),
or with **Debug Metrics** ticked in the Training tab.

### Dropshot

In Dropshot games, these charts replace the shot, save and pass-shot ratios in `Player1v1`, `Player2v2` and `Player3v3`.
They count both teams together, and the rates are per minute of simulated time.

| Chart | How to read it |
|---|---|
| Tiles Damaged Per Minute | Intact tiles cracked per minute. |
| Tiles Broken Per Minute | Cracked tiles opened per minute. |
| Damage Per Touch | Opposing tiles cracked or opened per resolved touch. |
| Tiles Damaged Per Impact | Tiles cracked or opened per damaging landing, including splash damage. |
| Average Impact Charge | Charge before the landing, estimated from the previous step and the minimum charge needed to affect that many tiles. |
| Open Tiles When Scoring | Holes on the conceding side just before repairs. |
| Own Open Tiles When Scoring | Holes on the scoring side at the same instant. |
| Time From First Hole To Goal | Seconds from the first observed opening on the conceding side until the goal, including play across kickoffs while that hole persists. |

A touch resolves when the ball next damages a floor, is touched again, or the episode ends.
Only damage to the opposing floor counts for it.

`Gameplay/Goals Per Minute` tracks scoring pace.
`Debug` adds the impact share at each charge level, and average cracked and open tile counts across both halves.

## Transfer runs

A [transfer stage](TransferLearning.md) trains the student to imitate a teacher instead of running PPO,
so once its first metrics arrive, transfer cards take the places of the PPO cards that mean nothing for it.
The next stage of the queue brings the PPO cards back.

| Place | PPO stage | Transfer stage |
|---|---|---|
| Top right | Skill | Teacher matches |
| Middle, two right columns | GAE and Loss | Imitation |
| Bottom right | Update | Transfer progress |

The shared cards change too:

- **Collect** adds **Supervised rows** and **Skipped rows**: the rows with and without a shared teacher probability.
  Avg Reward and Episode Len, which a transfer iteration doesn't report, are hidden.
- **Timing (s)** shows **Collection**, **Training**, **Iteration** and **Teacher matches**, the seconds the latest evaluation took.
  Iteration leaves out the evaluation time, so the speed doesn't drop on evaluation iterations.
- **Throughput** labels consumption as **Training**.

A transfer card's row that the latest report left out shows "—" instead of N/A.
The match results and the evaluation time arrive only on evaluation iterations, so they keep their values in between.

**Teacher matches** shows the student's evaluation games against the teacher.
Its title shows when the next evaluation runs, and before the first one the card says when it will.
For each team size:

- the student's share of the decided games' goals, in large type;
- the change since the previous evaluation, in percentage points;
- the share at each of the last five evaluations, oldest first, shortened from the left when the card is narrow;
- the wins, draws and losses of the latest evaluation.

When every game is a draw, the goal share is undefined, so the card shows "—" and no change for that evaluation.
The history covers the evaluations since the stage started in this ForgeGUI session.

**Imitation** shows how closely the student follows the teacher.

| Field | Meaning |
|---|---|
| Loss, Agreement | The imitation loss, and how often the student's top action matches the teacher's, measured before fitting the batch. |
| Student-episode loss, Student-episode agreement | The same, on rows from episodes the student controlled. |
| Optimizer steps | The optimizer steps this iteration took on the student. |
| Fisher penalty, Fisher grad share | The Fisher penalty and its share of the gradient. Hidden until the penalty reports a value in this stage. |

**Transfer progress** follows the handover from teacher to student.

| Field | Meaning |
|---|---|
| Transfer steps | Fresh player decisions since the transfer began, carried over when a transfer resumes. |
| Student episode chance | The chance that a newly reset arena goes to the student, which reaches 100% at the fade length shown. |
| Student control | The share of this batch's decisions the student made. |

## Related pages

- [Training sessions](TrainingSessions.md): stopping, skipping, and what a checkpoint keeps.
- [Training stages](TrainingStages.md): the stage settings behind batch size, rewards, and learner hyperparameters.
- [Phasic Policy Gradient](../Concepts/PPGAlgorithm.md): how RocketForge's learner trains the policy and critic.
- [Model benchmarking](ModelBenchmarking.md): rate models against each other on demand.
