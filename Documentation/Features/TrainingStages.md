# Training stages

A *training stage* tells the trainer what the bot practices.
It says which situations episodes start from, which team sizes play, when an episode ends, and what the bot is rewarded for.

You can train a bot with one stage, or with several in a row, such as one that teaches scoring followed by one that adds passing.
The stage queue in `forge_settings.json` says which stages run, in what order, and for how long.

Each stage is a C++ class in the bot's training plan, derived from `RocketForge::TrainingStage`.
For a working example of most of this page, see `Bots/ExampleBot/ExampleTrainingPlan/`.

## Parts of a stage

A stage is made of functions that it overrides and members that its constructor sets:

| Part | What it controls | If you don't set it |
|---|---|---|
| [`GetRewardSpecs()`](#stage-structure) | The rewards and their weights | A basic set of built-in rewards |
| [`GetStateSetters()`](#state-setters) | Where episodes start | Kickoffs |
| [`GetTerminalConditions()`](#terminal-conditions) | When episodes end | A goal, 15 seconds without a touch, or 2 minutes |
| [`weightedTeamSizes`](#team-sizes) | Which matchups train | 1v1 |
| [`timestepsPerIteration`](#collection) | How much play each iteration collects | 50,000 |
| [`learningRate`](#apply-stage-properties) | How far each update moves the networks | 1.5e-4 |
| [`learnerConfig`](#learner-configuration) | Every other learner setting | See [Learner configuration](LearnerConfiguration.md) |

To write rewards of your own, see [Rewards](Rewards.md).

## Stage structure

We recommend one *parent stage* that lists everything any of your stages uses,
and *child stages* that only choose the weights.
A reward then has the same settings and the same name in every stage, and you can compare the weights of all your stages in one place.

1. In the parent, declare a weight member for every reward and state setter, with a default of `0`.
1. In the parent's `GetRewardSpecs()` and `GetStateSetters()`, return the full lists, and pair each entry with its weight member.
1. In each child's constructor, set the weights that the stage needs.
   Children don't override the two functions.

```cpp
// Parent
vector<RewardSpec> ExampleTrainingStage::GetRewardSpecs() const
{
	return {
	{ new TouchBallReward(), rw_touchBall },
	{ new GoalReward(), rw_goal },
	};
}

// Child
ExampleTrainingStage_BasicScore::ExampleTrainingStage_BasicScore(std::unique_ptr<Agent> agent) : ExampleTrainingStage(std::move(agent))
{
	stageName = NAME_BASIC_SCORE;

	rw_goal = 150.f;
	rw_touchBall = 0.5f;
}
```

Before training, the trainer drops every reward and state setter whose weight is `0`.
An unused one costs nothing and doesn't appear in the metrics.
A stage needs at least one reward with a weight, unless a [training add-on](TrainingAddOns.md) supplies its rewards.

### Build on another stage

A child can inherit from the parent or from another child:

- To choose all the weights from scratch, inherit from the parent.
- To keep an earlier stage's weights, inherit from that stage, and change only what's different.
  For example, a later stage can inherit from `example-basic-score` and add rewards for boost or aerials.
  To drop a reward or state setter that it inherits, set the weight back to `0`.

`CombineRewardSpecs()` and `CombineStateSetters()` add entries to a parent's list instead.
We recommend declaring everything in the parent.

### Registration

Register each stage that you train, above its constructor, under a lowercase name with hyphens:

```cpp
static constexpr string_view NAME_BASIC_SCORE = "example-basic-score";
REGISTER_STAGE(NAME_BASIC_SCORE.data(), ExampleTrainingStage_BasicScore, EXAMPLE_COMPAT_INFO);
```

The last argument, a `StageCompatInfo`, says which agents can use the stage.
Its `minAgentTeamSize` is the smallest `Agent::maxTeamSize` that the stage supports.
For example, a stage that trains 3v3 needs an agent built for three players on a team.

The program stops when it starts, with an error that gives the names, in either of these cases:

- Two stages have the same name. Names must be unique across every bot in the program.
- One class is registered twice.
  This happens when you copy a registration line and change only its name, which would train the first stage again under the new name.

### Apply stage properties

Set these properties on the stage itself, not in `learnerConfig`:

- `stageName` and `runName`
- `timestepsPerIteration`
- `learningRate`

After your constructor finishes, the trainer copies them into `learnerConfig`, and overwrites what you set there.

The batch size and the learning rates of the policy and the critic are exceptions.
They follow `timestepsPerIteration` and `learningRate` unless you set your own values:

- `learnerConfig.rollout.batchSize`
- `learnerConfig.training.policy.learningRate`
- `learnerConfig.training.critic.learningRate`

The game mode and the simulator also reach `learnerConfig` this way, but from the agent.
Set them there, as [Add a bot](../AddingABot.md#in-the-agent) shows.

You can set everything else, such as the other `learnerConfig` fields and the weights, in any order.

## Team sizes

`weightedTeamSizes` lists the matchups that a stage trains, each with a weight:

```cpp
// 1v1 only
weightedTeamSizes = { { 1, 1.f } };

// 1v1, 2v2 and 3v3 evenly, plus a little 1v2 and 2v3
weightedTeamSizes = { { 1, 1.f }, { 2, 1.f }, { 3, 1.f }, { 1, 2, 0.1f }, { 2, 3, 0.1f } };
```

The weights divide up the training data, not the arenas.
A 3v3 arena produces three times as much data as a 1v1 arena, because it has three times as many cars.
The trainer therefore gives bigger matchups fewer arenas, so that 1v1, 2v2, and 3v3 with equal weights produce equal amounts of data.

An uneven matchup gets as many arenas as an even one of its larger size, but has fewer cars.
At the same weight, 1v2 gets 75% of the data that 2v2 does, and 2v3 gets 83% of what 3v3 does.

The largest team in the list can't be larger than the agent's `maxTeamSize`.

To train an existing stage on other team sizes, such as 1v1 only, you don't need another stage.
Set the queue row's [**Train On**](TrainingDashboard.md#train-on) in ForgeGUI.

To leave kickoffs out of uneven matchups, set `disableKickoffsForUnfairMatchups = true`.

### Per-team-size weights and targets

A bot that plays several modes usually needs different reward weights in each.
Declare the weight as `RocketForge::RewardWeight` instead of `float`, and give it three values, for 1v1, 2v2, and 3v3:

```cpp
RocketForge::RewardWeight rw_possession = 0.f;

rw_possession = { 5.f, 8.f, 10.f };
```

A single value applies to every team size.
An uneven matchup uses the value of its larger team, so 1v2 uses the 2v2 value.
Three values cover team sizes up to three only.

ExampleBot's `example-weight-tuning` stage sets its touch reward this way.
Weights that tune themselves during training can also differ by team size;
see [Per-team-size settings](AdaptiveRewardWeights.md#per-team-size-settings).

## State setters

A *state setter* places the ball and the cars at the start of an episode.
`GetStateSetters()` returns a list of them with weights, and each episode picks one at random.
A setter with twice the weight of another is picked twice as often.

| Built-in setter | Starts from |
|---|---|
| `KickoffState` | A kickoff |
| `FuzzedKickoffState` | A kickoff with slightly shifted cars, so that play doesn't repeat exactly |
| `RandomState` | Random positions, with options for ball speed, car speed, and cars in the air |
| `DropshotKickoffState` | A Dropshot kickoff that repairs the floor between episodes the way a match does |

### Write a state setter

To create situations of your own, derive a class from `RLGC::StateSetter`, and place the ball and cars in `ResetArena`.
Then consider these members:

- **`setterType`:** if the setter creates ordinary play and not a drill, set this to `Kickoff` or `Random`.
  It's `Scenario` otherwise, and the player charts and [adaptive weights](AdaptiveRewardWeights.md#which-episodes-count) leave those episodes out.
- **`DescribeSettings()`:** return the settings that change what the setter creates, as [a reward](Rewards.md#write-a-reward) does.
  RocketForge compares them when it continues a segment, and treats a difference as a changed setup.
  It always compares the list of setters and their weights.
  Terminal conditions have the same function.
- **`maxEpisodeSeconds`:** set this to end the setter's episodes after a time limit of their own.

To change how a stage combines its setters, override `BuildStateSetter`.
Training, the debug render, and reward analysis all get their setters from it.
Its `ScenarioRole` argument says whether to include every setter, only the focus setters, or only the others.

### Focus scenarios

In a *focus scenario*, one car trains while the others only play.
Use one to practice a skill that belongs to a single car, such as a save, without training on what the other cars do in that drill.

To write one, do both of these in the state setter:

1. Override `UsesFocusCar()` to return true.
1. On every reset, set `trainingFocusCarId` to the ID of the car that trains.

If the two don't agree, or the car isn't in the arena, training stops with an error that names the setter.

#### How many arenas they get

Focus scenarios run in arenas of their own, which are set aside separately for each team size.
The focus setters' share of the total setter weight is their share of the arenas.

For example, suppose that a stage has 16 arenas of 1v1.
If its focus setters have a weight of 1 and its other setters a weight of 7, the focus share is 1/8, or 12.5%, which is 2 arenas.
The trainer logs this when it starts:

```text
Focus arenas for 1v1: 2 of 16 (setter weight share 12.5%, arena share 12.5%)
```

Within each kind of arena, episodes pick among that kind's setters by weight.

The count is rounded to whole arenas, with these limits:

- Focus scenarios with any weight get at least one arena.
- Unless every setter is a focus setter, at least one normal arena remains.
- If a team size has a single arena and both kinds of setters, it trains without the focus scenarios, and the log warns you.

The log also warns you when rounding gives focus scenarios at least twice the share that their weight asks for.
To get closer to the share you want, train more arenas.

### Goal replay

*Goal replay* starts some episodes from moments saved a few seconds before earlier goals.
The bot then practices attacks and saves more often than play from kickoffs leads to them.

It's off by default.
To turn it on, set the following in the stage, or set the `Training / Goal Replay` override to true:

```cpp
learnerConfig.rollout.useGoalReplay = true;
```

#### How it works

1. **Save.** During an episode that began with a kickoff, the trainer saves the state of the game every few seconds.
1. **Bank.** If the episode ends in a goal, some of its saves go into the *bank*, sorted into *buckets* by how long before the goal they were made.
   With the default settings, the buckets are 3-6, 6-9, 9-12, and 12-15 seconds.
   Each bucket gets at most one save from each goal.
1. **Replay.** When an arena resets, it continues a banked state with a probability of 0.75.
   It picks a bucket at random, and then a state from that bucket.
   Otherwise, or if the bank has no state for the arena's cars, the stage's state setters run as usual.

Only some episodes and arenas take part:

- An episode is saved from only if a kickoff setter started it, the teams are even, and no recent or static opponent plays in it.
- A replayed episode never adds to the bank.
- Focus arenas neither save nor replay.

The replayed play continues exactly from where it was saved, including each car's boost, jump, and flip state, its previous controls, and the boost pads' timers.
For the rewards, the terminal conditions, and the observation builder, it's a new episode, so timers such as the no-touch timeout start from zero.

Replayed episodes count as normal play in the player charts and for adaptive weights.
They don't count as kickoffs when [PFSP](../Concepts/OpponentsAndMMR.md#recent-opponent-selection-with-pfsp) measures how hard an opponent is.

#### Goal replay settings

Set the fields through `learnerConfig.rollout.useGoalReplay`, for example `learnerConfig.rollout.useGoalReplay->maxUses = 8`.
Each override is in the `Training` group.

| Override | Field | Default | Meaning |
|---|---|---|---|
| Goal Replay | The option itself | `false` | Turns goal replay on. |
| Goal Replay Probability | `replayProbability` | `0.75` | The chance that a reset continues a banked state. |
| Goal Replay First Lead Seconds | `firstLeadSeconds` | `3` | How long before the goal the first bucket starts. |
| Goal Replay Bucket Seconds | `bucketSeconds` | `3` | The length of each bucket, and the time between saves. At least one policy step. |
| Goal Replay Buckets | `bucketCount` | `4` | The number of buckets, up to 16. |
| Goal Replay States Per Bucket | `statesPerBucket` | `32` | The most states in a bucket, for each combination of teams and car bodies. A full bucket refuses more until some leave. |
| Goal Replay Max Uses | `maxUses` | `4` | The number of replays after which a state leaves the bank. |
| Goal Replay Max Age Timesteps | `maxAgeTimesteps` | `2,000,000` | The number of learner timesteps after which a state leaves the bank. |

Turning goal replay on, or changing one of its settings, starts a new segment.
The bank isn't saved, so every run starts with an empty one, even when it resumes a checkpoint.

#### Goal replay metrics

The metrics are in the `Goal Replay/` section:

| Metric | What it counts |
|---|---|
| `Banked States <range>` | The states in each bucket, such as `Banked States 3-6s`. |
| `Saves`, `Source Goals`, `States Banked` | The states saved, the goals that followed them, and the states that went into the bank. |
| `Duplicates Rejected`, `Full Bucket Rejections`, `Expired` | The states turned away, and those that got too old. |
| `Replays Started`, `Fallbacks` | The resets that continued a banked state, and those that chose to but found none. |
| `Replayed Episode Share` | The share of resets that continued a banked state. |
| `Outcome Same Scorer`, `Outcome Other Scorer`, `Outcome No Goal` | How replays ended: the team that scored originally scored again, the other team scored, or nobody did. |

#### Where goal replay works

It works on RocketSim v2 and v3.
An added engine supports it when it declares `restoresCarStateExactly` or `supportsExactSnapshot`; see [Custom simulators](CustomSimulators.md#limits).
It doesn't work in Dropshot, because the state of the floor tiles isn't saved.

## Terminal conditions

`GetTerminalConditions()` returns the conditions that stop an episode.
A stage that doesn't override it uses these:

| Condition | Stops the episode when | Kind of stop |
|---|---|---|
| `GoalScoreCondition` | A goal is scored | End |
| `NoTouchCondition` | Nobody touches the ball for 15 seconds | Truncation |
| `TimeoutCondition` | The episode has run for 2 minutes | Truncation |

After a *truncation*, the critic estimates the rewards that were still to come.
After an end, there are none.
For more information, see [Episodes that are cut](../Concepts/Collection.md#episodes-that-are-cut).

To change the conditions or add your own, override the function.
If it reads its times from members, as ExampleBot's does, child stages can change the times without overriding it again.

Your list replaces the default one.
Without a time limit in it, an episode that nothing else stops goes on forever.

A bot from the first release trains without the 2-minute limit; see [Behavior versions](../Concepts/BehaviorVersions.md).

## Collection

Training alternates between playing and learning.
In each *iteration*, every arena plays the same number of steps, and then the learner trains on what they recorded.

`timestepsPerIteration` sets roughly how many steps an iteration collects.
Only the cars that train count toward it, so an opponent's cars and the other cars in a focus arena don't.
The trainer rounds up to whole steps per car, so an iteration can hold slightly more than you asked for.

The trainer logs the number of steps that each car plays when it changes,
for example when the first recent version becomes available as an opponent:

```text
Rollout: 264 steps per column (190 trained columns)
```

Here, 190 cars train and each plays 264 steps, which makes 50,160 steps.
The metric `Debug/Rollout Steps Per Column` shows the same number.

`rollout.batchSize` sets roughly how many of those steps go into each update of the networks.
Unless you set it, it's the same as `timestepsPerIteration`, so the whole iteration is one batch.
The trainer shuffles the steps for each epoch, and splits them evenly into the number of batches that comes closest to that size.
For example, a batch size of 50,000 gives these batches:

| Steps collected | Batches |
|---|---|
| 50,160 | 1 batch of 50,160 |
| 80,000 | 2 batches of 40,000 |
| 30,000 | 1 batch of 30,000 |

`Gameplay/Episode Length` averages only over episodes that stopped.
An episode that's still running when the iteration ends continues in the next one and isn't counted yet.
The metric is missing from an iteration in which no episode stopped.

For how collection works in more detail, see [Collection and training graphs](../Concepts/Collection.md).

### A stage's own metrics

To add metrics of your own, set `stepCallbackFunc` in the stage's constructor.
It runs after every step, and gets the state of each arena:

```cpp
stepCallbackFunc = [](RocketForge::Learner*, const std::vector<RLGC::GameState>& states, RocketForge::Report& report) {
	for (const RLGC::GameState& state : states)
		report.AddAvg("My Bot/Ball Height", state.ball.pos.z);
};
```

`AddAvg` averages all the values that the iteration adds under one name.
In Weights & Biases, the part of the name before the slash is the section that the metric appears in.
RocketForge's gameplay metrics are still reported.

`states` includes every car, even those that don't train.
To count only the ones that do, check `learner->Envs().state.IsTrained(player)`.
There, `player` is an index over all arenas, and an arena's players start at `learner->Envs().state.arenaPlayerStartIdx[arena]`.

Training waits while the callback runs, so keep it short, or skip most steps.

## Learner configuration

A stage's learner settings are in `learnerConfig`.
You can also change them for one queue row, without editing the stage, through [overrides](TrainingDashboard.md#train-on).

- [Learner configuration](LearnerConfiguration.md) covers the common settings, training precision, PPG, opponents, critics, optimizers, schedules,
  and reachability heads.
- [Policy update settings](PolicyUpdateSettings.md) covers CISPO-positive, the Fisher penalty, self-imitation, the entropy controller,
  and Wiener-filtered Adam.

To find out which of two settings or reward weights works better, compare them in a [param test](ParamTesting.md),
which trains each one from the same start.
