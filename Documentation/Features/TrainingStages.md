# Training stages

A *training stage* tells the trainer what the bot should practice.
It sets up the starting situations, chooses the team sizes, defines when an episode ends,
and assigns rewards to the behaviors you want the bot to learn.
Each stage is a `RocketForge::TrainingStage` subclass in the bot's training-plan module.
The stage queue in `forge_settings.json` runs them in order.

`Bots/ExampleBot/ExampleTrainingPlan/` is the reference implementation of everything on this page.
For more information about reward wrappers and multi-part rewards, see [Rewards](Rewards.md).
For more information about weights that tune themselves during training, see [Adaptive reward weights](AdaptiveRewardWeights.md).

## Stage structure

We recommend one *parent stage* that declares everything any stage uses,
plus *child stages* that only raise the weights they train with.
The layout has the following parts:

- The parent declares every reward, every state setter, and their settings as members.
  Every weight member defaults to `0`.
- The parent's `GetRewardSpecs()` and `GetStateSetters()` methods return the full list,
  with each entry paired with its weight member.
- Each child's constructor sets the weights that it wants.
  Children don't override `GetRewardSpecs()` or `GetStateSetters()`.
- Before training, `TrainingStage` drops every reward and state setter whose weight is `0`,
  so an unused reward costs nothing and doesn't appear in metrics.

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

Because the reward list is defined once,
a reward keeps the same construction and the same name in every stage,
and you can compare the weights of a whole curriculum side by side.

If you want to keep the previous stage's weights, inherit from that stage and change just the weights you need.
For example, a later stage could inherit from `example-basic-score` and add rewards for boost or aerials.
If you want to choose all the weights from scratch, inherit from the base stage.

To drop an inherited reward or state setter, set its weight back to `0`.
A stage needs at least one reward with a weight, unless a training add-on supplies its rewards.

The `CombineRewardSpecs()` and `CombineStateSetters()` functions append to a parent's list,
but we recommend the declare-everything-in-the-parent layout instead.

### Registration

Register each concrete stage under a kebab-case name, above its constructor:

```cpp
static constexpr string_view NAME_BASIC_SCORE = "example-basic-score";
REGISTER_STAGE(NAME_BASIC_SCORE.data(), ExampleTrainingStage_BasicScore, EXAMPLE_COMPAT_INFO);
```

Stage names must be unique across every bot built into the program.
A second registration of a name stops the program at startup with an error that names the stage.
Each stage class registers once, too:
a registration line copied from another stage with only its name changed would train that stage under the new name,
so it stops the program at startup with an error that names the class and both stage names.

`StageCompatInfo` describes which agents can use a stage.
`minAgentTeamSize` is the smallest `Agent::maxTeamSize` value that the stage supports.
For example, a stage that trains 3v3 needs an agent built for three players.

### Applying stage properties

Set `stageName`, `runName`, `timestepsPerIteration`, and `learningRate` on the stage itself.
After the stage constructor finishes, `TrainingStage::Create` calls `UpdateConfigs()` to copy those values into `learnerConfig`.
It copies the agent's `gameMode` and engines into `learnerConfig` too, so the game mode is set on the agent, not the stage.
Setting one of these directly on `learnerConfig` in the constructor would let that later copy overwrite it.
The batch size and the policy's and critic's learning rates are the exception:
they follow `timestepsPerIteration` and `learningRate` only until the stage sets them itself, as `learnerConfig.rollout.batchSize`,
`learnerConfig.training.policy.learningRate` and `learnerConfig.training.critic.learningRate`.
You can set the other learner fields, reward weights, and `weightedTeamSizes` in any order.

## Team sizes

`weightedTeamSizes` lists the matchups that a stage trains, each with a selection weight:

```cpp
// 1v1 only
weightedTeamSizes = { { 1, 1.f } };

// 1v1, 2v2 and 3v3 evenly, plus a little 1v2 and 2v3
weightedTeamSizes = { { 1, 1.f }, { 2, 1.f }, { 3, 1.f }, { 1, 2, 0.1f }, { 2, 3, 0.1f } };
```

The trainer divides each weight by the matchup's larger team size,
so equal weights give 1v1, 2v2 and 3v3 equal shares of the training data rather than equal arena counts.
An uneven matchup has fewer cars than an even one of its larger size, so at the same weight it gets a little less:
1v2 gets 75% of the data that 2v2 does, and 2v3 gets 83% of what 3v3 does.
The agent's `maxTeamSize` must cover the largest team in the list.

To train one stage on other team sizes, such as one segment for each mode, you don't need another stage:
pick them for a queue row under [**Train On**](TrainingDashboard.md#train-on).

To remove kickoff state setters from uneven matchups, where one team always reaches the ball first,
set `disableKickoffsForUnfairMatchups = true`.

### Per-team-size weights and targets

A bot that plays several modes usually needs different weights in each mode.
To set a weight per mode, declare it as `RocketForge::RewardWeight` instead of `float`,
and assign `{ 1v1, 2v2, 3v3 }`:

```cpp
RocketForge::RewardWeight rw_possession = 0.f;

rw_possession = { 5.f, 8.f, 10.f };
```

A matchup resolves the weight by its larger team, so 1v2 uses the 2v2 value.
A single value applies to every team size.
ExampleBot's `example-weight-tuning` stage sets its touch reward this way, and three adaptive weights beside it.

Adaptive weight settings work the same way through `AdaptiveWeightConfig`,
including per-size targets and turning off the controller for some sizes.
For more information, see [Per-team-size settings](AdaptiveRewardWeights.md#per-team-size-settings).

## State setters

`GetStateSetters()` returns `WeightedStateSetter` entries.
Each episode picks one setter at random to place the ball and cars.
A setter with twice the weight of another is twice as likely to be picked.
The built-in setters are `KickoffState`, `FuzzedKickoffState`, `RandomState`, and, for Dropshot, `DropshotKickoffState`.
Bots can add their own `RLGC::StateSetter` subclasses.
If yours creates ordinary play rather than a drill, set its `setterType` to `Kickoff` or `Random`:
the player charts and [adaptive weights](AdaptiveRewardWeights.md#which-episodes-count) leave out every other setter's episodes.
Changing the setters or their weights counts as a changed setup when a segment continues.
For a setter's own settings to count too, return them from `DescribeSettings()`, as for [a reward](Rewards.md#write-a-reward);
end conditions have the same method.
To change how a stage combines its setters, override `BuildStateSetter`.
Every arena, the debug render and reward analysis build their setters through it,
and its `ScenarioRole` says whether the arena takes every setter, only the focus setters, or only the others.

### Focus scenarios

A focus scenario trains one car, its focus car, while the other cars play without training.
Its state setter sets `trainingFocusCarId` on every reset and overrides `UsesFocusCar()` to return true.
The trainer checks after every reset that the two agree and that the focus car is in the arena,
and stops with the setter's name if they don't.

Focus scenarios get their own arenas, planned separately for each team size.
A focus setter's weight is its share of those arenas:
if focus setters hold a quarter of a team size's setter weight, about a quarter of that team size's arenas are focus arenas.
Each episode in a focus arena picks among the focus setters by weight, and each episode in a normal arena picks among the others.
A stage whose setters all use a focus car makes every arena a focus arena.

The count is rounded to whole arenas.
A share above zero gets at least one arena, and a share below the whole leaves at least one normal arena.
At startup the trainer logs each team size's plan, for example
`Focus arenas for 1v1: 2 of 16 (setter weight share 12.5%, arena share 12.5%)`.
It warns when rounding gives focus scenarios at least twice their weight's share,
and when a team size has a single arena, which then trains without them.

### Goal replay

Goal replay restarts some episodes from moments saved a few seconds before goals,
so a stage practises attacks and saves more often than play from kickoffs leads to them.
It's off by default; set `learnerConfig.rollout.useGoalReplay = true`, or set the `Training / Goal Replay` override to true.

Source episodes are training episodes that a kickoff started (`KickoffState` or `FuzzedKickoffState`),
with equal team sizes and no recent or static opponent.
A source episode saves its whole state once every bucket width, starting at a random step,
always after a finished policy step and never inside the action delay.
When it ends in a goal, the trainer banks one of the saves at random from each lead-time bucket that holds any.
With the defaults, the buckets are 3–6, 6–9, 9–12 and 12–15 seconds before the goal, and the last one includes 15 seconds.

Each reset of an arena that never names a focus car continues a banked state with the replay probability.
It picks uniformly among the buckets that hold a state for the arena's cars, then among that bucket's states.
When nothing is banked, or the draw says no, the stage's state setters run as usual.
A replayed episode never feeds the bank.
Its setter type is `StateSetterType::GoalReplay`,
which counts as normal gameplay for reward metrics and adaptive weights, but not as a kickoff for PFSP.

On RocketSim v2 and v3 a replay continues the saved play exactly:
the ball, every car's whole state, the controls each car still holds through the action delay, the pads' timers,
and the players' previous actions and touch flags.
The first observation after a replay equals the saved episode's observation at that step.
Rewards, terminal conditions and observation builders start a new episode as after any reset,
so their own timers, such as the no-touch timeout, start again, and `episodeTime` restarts at zero.
v2 restores through its state setters, while v3 captures and restores a native clone of the arena (`ArenaBackend::Clone`)
so internal wheel, jump-hold, contact, and kickoff-launch state carry over without drift.
An added engine supports goal replay when it declares `restoresCarStateExactly` or `supportsExactSnapshot`;
see [Custom simulators](CustomSimulators.md#limits).
Dropshot isn't supported either, since the floor tiles aren't saved.

| Training override | Field of `learnerConfig.rollout.useGoalReplay` | Default |
|---|---|---|
| Goal Replay | the optional itself | `false`. |
| Goal Replay Probability | `replayProbability` | `0.75`. The chance that a reset continues a banked state. |
| Goal Replay First Lead Seconds | `firstLeadSeconds` | `3`. Where the first bucket starts. |
| Goal Replay Bucket Seconds | `bucketSeconds` | `3`. The width of each bucket, which is also how often source episodes save. At least one policy step. |
| Goal Replay Buckets | `bucketCount` | `4`, up to 16. |
| Goal Replay States Per Bucket | `statesPerBucket` | `32` for each car layout. A full bucket turns new states away until some leave. |
| Goal Replay Max Uses | `maxUses` | `4` replays, after which a state leaves the bank. |
| Goal Replay Max Age Timesteps | `maxAgeTimesteps` | `2,000,000` learner timesteps, after which a state leaves the bank. |

Uses are counted after each step, so arenas that reset in the same step can replay a state past its limit.
The bank lives in memory: every run, including one that resumes a checkpoint, starts with it empty.
When goal replay is on, its settings enter the training setup identity, so turning it on or changing a setting starts a new segment.
With it off, the identity is the same as before goal replay existed.
`Goal Replay/` metrics report the banked states in each bucket, the saves, the source goals, the states banked or turned away,
the replays started, the resets that found nothing to replay, the share of episodes replayed,
and how replays ended: the same team scored, the other team scored, or neither.

## Terminal conditions

`GetTerminalConditions()` returns the conditions that end each episode.
By default, a goal ends the episode (`GoalScoreCondition`).
If neither team touches the ball for 15 seconds, the trainer cuts the episode short (`NoTouchCondition`),
and every episode is cut after 2 minutes (`TimeoutCondition`), so one that keeps touching the ball without scoring still resets.
Override the method to change either condition or to add bot-specific conditions.
If the method reads its timeout from a member, then child stages can change the timeout without overriding the method again.

Episodes end only through these conditions,
so a stage that overrides the method without calling the base version has no time limit unless it adds one.
The first release's stages had no 2-minute limit, and a bot from that release still trains without it;
see [Behaviour versions](../Concepts/BehaviorVersions.md).

## Collection

Each iteration steps every arena the same number of steps, T, and then trains on what it collected.
For how T is chosen, which rows train, and what happens to an episode that's still running at the end of an iteration,
see [Collection and training graphs](../Concepts/Collection.md).

An iteration holds `timestepsPerIteration` trained steps, or slightly more after rounding.
Only the trained cars' rows count as timesteps; an opponent's cars and a focus arena's other cars are left out.
The trainer logs T when it changes, for example when the first recent version joins the pool:
`Rollout: 43 steps per column (6 trained columns)`.
The report shows it as `Debug/Rollout Steps Per Column`.
`Gameplay/Episode Length` in the report counts only episode ends, not the cuts at the end of an iteration,
and is missing from an iteration in which no episode ended.

Each epoch shuffles the iteration's trained rows and splits them evenly into the whole number of batches nearest to `rollout.batchSize` rows each.
So 50,040 rows at a batch size of 50,000 train as one batch, and 80,000 rows as two batches of 40,000.
An iteration with fewer rows than `rollout.batchSize` trains on all of them as one batch, with PPO and with PPG.

### A stage's own metrics

`stepCallbackFunc`, set in the stage's constructor, runs after every step with the state of each arena, and adds metrics to the iteration's report.
RocketForge's gameplay metrics are added first, and the stage's own come on top of them.

```cpp
stepCallbackFunc = [](RocketForge::Learner*, const std::vector<RLGC::GameState>& states, RocketForge::Report& report) {
	for (const RLGC::GameState& state : states)
		report.AddAvg("My Bot/Ball Height", state.ball.pos.z);
};
```

`AddAvg` averages every value of the iteration under its name, and the metric goes to W&B in the section before the slash.
`states` holds every car; to count only the ones that train the learner, check `learner->Envs().state.IsTrained(player)`,
where an arena's players start at `state.arenaPlayerStartIdx[arena]`.
The callback runs on the training thread while the arenas wait, so keep it short, or skip most steps.

## Learner configuration

A stage's learner settings live in `learnerConfig`, and the stage's overrides set the same fields by name.

- [Learner configuration](LearnerConfiguration.md): the common fields, training precision, PPG, opponents, critics, optimizers, schedules and reachability heads.
- [Policy update settings](PolicyUpdateSettings.md): CISPO-positive, the Fisher penalty, self-imitation, the entropy controller and Wiener-filtered Adam.

To compare setups for your stages on equal terms, such as two optimizers or two weights for one reward,
train them side by side in a [param test](ParamTesting.md).
