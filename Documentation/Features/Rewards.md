# Rewards

A *reward* is an `RLGC::Reward` subclass that returns a value for each player on each step.
A stage pairs each reward with a weight in `GetRewardSpecs()`.
For more information, see [Training stages](TrainingStages.md).
The built-in rewards are in `RLGymCPP/Rewards/CommonRewards.h`.

Metrics, the reward debugger, and reward analysis report each registered reward under its name,
which is the class name by default.
Names also feed the segment's `setup_hash`, the critic heads, and the persisted adaptive weights,
so renaming a reward on a trained model starts all of those over.

## Write a reward

Derive a class from `RLGC::Reward`, and override `GetReward`.
It runs once for each player on every step, and returns what that player earns.
For example, this reward pays more the higher the ball is, from close to 0 on the ground to about 1 at the ceiling:

```cpp
class BallHeightReward : public RLGC::Reward {
public:
	float GetReward(const RLGC::Player& player, const RLGC::GameState& state, bool isFinal) override {
		return state.ball.pos.z / RLGC::CommonValues::CEILING_Z;
	}
};

// In GetRewardSpecs()
{ new BallHeightReward(), rw_ballHeight },
```

Keep the value roughly within `[-1, 1]`, and let the weight set the scale.
That way, you can compare weights across rewards.

The value must be finite.
A NaN or infinity stops the run, with an error that names the reward, the player, and the arena.

### Punishments

You can write a punishment in two ways:

- A reward that returns negative values, such as `BumpedPenalty` or `DemoedPenalty`, takes a positive weight.
- A reward that returns positive values becomes a punishment when you give it a negative weight.

### Other methods to override

You can also override the following methods:

- `Reset` and `PreStep`, for per-episode or per-step state.
- `GetCategory()`, which returns `EVENT` for rewards that are 0 on most steps and spike on an event,
  and `CONTINUOUS` otherwise.
  The reward debugger and reward analysis handle the two categories differently.
- `GetValueRange()`, which returns the expected output range that the reward debugger uses for normalization.
- `GetDebugLines()`, which returns the 3D lines that the reward debugger draws.
- `DescribeSettings()`, which returns the constructor settings that change what the reward pays, as text.
  RocketForge records it with each segment and uses it to notice that a setting changed; without it, such a change goes unnoticed.
  `RLGC::SettingsText({{"min speed", minSpeed}, {"max speed", maxSpeed}})` writes the text.

For the batch evaluation API and the buffer contract that custom rewards must follow,
see [Reward evaluation and buffer reuse](../Internals/RewardEvaluation.md).

## Zero-sum rewards

`ZeroSumReward` wraps another reward, shares it with the player's team, and charges it to the opponents.
A player then gains when its own team earns the reward, and loses when the other team does:

```text
reward = own * (1 - teamSpirit) + agg(team) * teamSpirit - agg(opponents) * opponentScale
```

- `own` is what the player earned from the wrapped reward.
- `agg(team)` combines what everyone on the player's team earned, the player included.
- `agg(opponents)` combines what everyone on the other team earned.

In words: a player keeps part of its own reward, gets the rest as a share of its team's, and pays for what the opponents earned.

| Setting | Effect |
|---|---|
| `teamSpirit` | From 0, where a player keeps its own reward, to 1, where everyone on the team gets the same. Has no effect in 1v1. |
| `opponentScale` | How much an opponent earning the reward costs. 0 turns off this part. |
| `agg` | `Mean` (the default) or `Max` over a team's players. `Max` suits rewards that only one teammate earns at a time. |

```cpp
touchBallZeroSum.teamSpirit = 0.8f;
touchBallZeroSum.opponentScale = 1.f;

{ new ZeroSumReward(new TouchBallReward(), touchBallZeroSum), rw_touchBall },
```

For example, suppose that one car touches the ball in 2v2, which pays it 1.
With these settings, each team's mean is 0.5 for the team that touched and 0 for the other:

| Player | Calculation | Reward |
|---|---|---|
| The car that touched | 1 × 0.2 + 0.5 × 0.8 - 0 × 1 | 0.6 |
| Its teammate | 0 × 0.2 + 0.5 × 0.8 - 0 × 1 | 0.4 |
| Each opponent | 0 × 0.2 + 0 × 0.8 - 0.5 × 1 | -0.5 |

Don't wrap rewards that are already zero-sum by construction, or they count twice.
For example, `GoalReward` pays the conceding team `concedeScale`,
and `VelocityBallToGoalReward` pays both teams for the same ball, with nearly opposite signs.

A `ZeroSumReward` must be the outermost wrapper, because it needs every player's reward at once.
A `RewardWrapper` around one stops with an error, unless it overrides `GetAllRewardsInto`.

## Demolished cars

`TouchBallReward` and `VelocityPlayerToBallReward` pay a demolished car 0, because it can't touch the ball or drive toward it.
Inside a `ZeroSumReward`, a demolished car still gets its share of its teammates' touches and pays its share of the opponents'.
Team outcomes, such as goals, reach a demolished car too.

## Team spacing

`TeamSpacingPenalty` discourages teammates from crowding each other.
It pays -1 to a car on top of its nearest teammate, rising to 0 at `minDistance` (1000 uu by default) or farther.
Demolished cars neither give nor receive it.
Like other punishments that emit negative values, it takes a positive weight.

## Multi-part rewards

`RLGC::MultiPartReward` (`RLGymCPP/Rewards/MultiPartReward.h`) is one reward with several outputs that share its state.
Typically, the outputs are a continuous shaping part and an event part.

Each `Part(i)` is an ordinary `Reward*` that you register as its own spec,
so every part keeps its own per-reward settings.
`Reset` and `PreStep` run once per step regardless of how many parts are registered,
and `GetPartRewards` writes all parts for a player in one call.

```cpp
class BoostReward : public RLGC::MultiPartReward {
public:
	void GetPartRewards(const Player& player, const GameState& state, bool isFinal, std::span<float> outPerPart) override {
		outPerPart[CONT] = ...;
		outPerPart[EVENT] = ...;
	}
};

// In GetRewardSpecs(); owners must be created with make_shared
shared_ptr<BoostReward> boostReward = make_shared<BoostReward>();

{ boostReward->Part(BoostReward::CONT), rw_boost_cont },
{ boostReward->Part(BoostReward::EVENT), rw_boost_event, aw_boost_event },
```

Multi-part rewards follow these rules:

- Parts are reported as `<Owner>_<suffix>`, for example `BoostReward_Cont` and `BoostReward_Event`.
  To keep an existing reward's name when it becomes a part, set `RewardPart::nameOverride`.
- `GetParts()` defaults to a `Cont` and `Event` pair, indexed by `PartIndex { CONT, EVENT }`.
  A reward with other parts overrides `GetParts()` and declares its own `PartIndex`.
  Don't name it `enum Part`, which hides `Part()`.
- A part that isn't written on a step stays 0.
- A part with a weight of 0 is filtered out like any other reward.
  The shared work still runs for the remaining parts.

For a minimal example, see `BoostReward` in `RLGymCPP/Rewards/CommonRewards.h`.

## Reward cache

When several rewards need the same expensive per-step value, such as time-to-ball or goal predictions,
`RocketForge::RewardCacheBase` (`ForgeTraining/src/Rewards/RewardCache.h`) computes the value once per arena per tick.
Rewards fetch a typed slot by tag.
For the common case of one value per player, use `GetCachedPerPlayer`.

The cache lives on `GameState::userInfo`, and `TrainingStage` owns it.
A training arena's cache lasts as long as the stage, and a skill test's is freed with its arena.
Every arena reset makes its values stale, so nothing carries over into the next episode.
A subclass that keeps its own members clears them in `Reset()`.
The cache is absent during live RLBot play and offline reward analysis,
so code that uses the cache must handle a missing cache by computing only the requested player.

## Reachability gating

*Shaping rewards* pay for steps toward a goal, such as collecting boost, rather than for the goal itself.
Reachability gating pays less for the ones you mark when they don't seem to lead anywhere:
when the player's team isn't in control of the ball or getting closer to scoring.
It judges that with the [reachability heads](../Concepts/GoalCriticAndReachability.md), which learn to predict both.

Gating works with PPO only.
To use it, turn on the heads, which are off by default, and then their gate:

```cpp
learnerConfig.PPO().useReachability = true;
learnerConfig.PPO().useReachability->gateEnabled = true;
```

Then mark each reward that the gate can reduce, in `GetRewardSpecs()`:

```cpp
RewardSpec boost(new RLGC::PickupBoostReward(), 4.f);
boost.reachGated = true;
```

The gate multiplies a marked reward by a number from 0.2 to 1.
The number stays at 1 until the heads' predictions have proved accurate enough,
measured by how often they match the right outcome and how often they predict which team touches the ball next.

The gate follows these rules:

- It reduces only positive contributions, after the weight. Punishments and unmarked rewards keep their full value.
- For a wrapped reward, it applies to the wrapper's output. For a multi-part reward, it applies to the part you mark.
- Reward analysis and adaptive weights still measure the full, unreduced values.

Don't mark a zero-sum reward if its two sides have to cancel out.
Don't mark a potential-based reward either, which pays for the change in some value, if its payments have to add up over an episode.

To follow the gate during training, use these metrics:

| Metric | Meaning |
|---|---|
| `Reach/Beta` | How much effect the gate has, from 0, where every reward is paid in full, to 1. |
| `Reach/Touch Labels`, `Reach/Touch Pred Agreement` | The steps where the next touch was known, and the share of them that the heads predicted correctly. |
| `Reach/Gate Mult Mean` | The average multiplier. |
| `Reach/Mean Reward Removed` | The average weighted reward that the gate took away per training step. |
| `Reach/Gated Avg Step Reward` | The average reward after gating. Compare it with `Rewards/Average Step Reward`, which is before gating. |

## Adaptive weights

To let a reward's weight tune itself during training, pass an `AdaptiveWeightConfig` as the spec's third argument.
For more information, see [Adaptive reward weights](AdaptiveRewardWeights.md).
