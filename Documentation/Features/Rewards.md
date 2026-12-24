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

Override `GetReward(player, state, isFinal)`.
A reward must return a finite value:
a NaN or infinity stops the run with the reward's name, the player and the arena, before it reaches the returns.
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

Keep the raw output roughly within `[-1, 1]`, and let the weight set the scale.
That way, you can compare weights across rewards.

Rewards that emit negative values, such as `BumpedPenalty` and `DemoedPenalty`, are punishments with a positive weight.
To turn a reward that emits positive values into a punishment, give it a negative weight.

For the batch evaluation API and the buffer contract that custom rewards must follow,
see [Reward evaluation and buffer reuse](../Internals/RewardEvaluation.md).

## Zero-sum rewards

`ZeroSumReward` wraps another reward and redistributes it between teammates and opponents:

```
reward = own * (1 - teamSpirit) + agg(teammates) * teamSpirit - agg(opponents) * opponentScale
```

| Setting | Effect |
|---|---|
| `teamSpirit` | 0 is selfish; 1 shares the reward fully with teammates. Has no effect in 1v1. |
| `opponentScale` | How much an opponent earning the reward costs you. 0 turns off the zero-sum part. |
| `agg` | `Mean` or `Max` over a team's players. `Max` suits rewards that only one teammate earns at a time. |

```cpp
touchBallZeroSum.teamSpirit = 0.8f;
touchBallZeroSum.opponentScale = 1.f;

{ new ZeroSumReward(new TouchBallReward(), touchBallZeroSum), rw_touchBall },
```

Don't wrap rewards that are already zero-sum by construction, or they count twice.
For example, `GoalReward` pays the conceding team `concedeScale`,
and `VelocityBallToGoalReward` pays both teams for the same ball, with nearly opposite signs.

A `ZeroSumReward` must be the outermost wrapper, because it needs every player's reward at once.
A `RewardWrapper` around one stops with an error, unless it overrides `GetAllRewardsInto`.

## Demolished cars

`TouchBallReward` and `VelocityPlayerToBallReward` pay a demolished car 0, since it can't touch the ball or drive toward it.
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

Reachability gating scales down marked shaping rewards, using the reachability heads' predictions of control and scoring.
A PPO stage opts in by turning on the heads, which are off by default, and then their gate:

```cpp
learnerConfig.PPO().useReachability = true;
learnerConfig.PPO().useReachability->gateEnabled = true;
```

Mark each eligible shaping component on the stage's reward spec, for example in `GetRewardSpecs()`:

```cpp
RewardSpec boost(new RLGC::PickupBoostReward(), 4.f);
boost.reachGated = true;
```

The multiplier starts at one.
It can fall as low as 0.2 once both head retrieval accuracy and next-touch agreement have accumulated enough evidence.
Only a positive weighted contribution from a marked component can be reduced.
Penalties and unmarked components keep their full value.
Marking a wrapped or multi-part component selects its resolved output.
Leave zero-sum or potential-based terms unmarked when their symmetry or telescoping sum matters.

Scalar PPO uses the weight applied during collection.
Decomposed PPO uses the head's effective weight after the adaptive update,
and passes the gated raw head values to returns and self-imitation.
Reward analysis and adaptive-weight sampling still see the raw values.
Inspect `Reach/Beta`, `Reach/Touch Labels`, `Reach/Touch Pred Agreement`, `Reach/Gate Mult Mean`
and `Reach/Gated Avg Step Reward` alongside `Rewards/Average Step Reward`.
A positive `Reach/Mean Reward Removed` measures attenuation in weighted reward units per training row.

## Adaptive weights

To let a reward's weight tune itself during training, pass an `AdaptiveWeightConfig` as the spec's third argument.
For more information, see [Adaptive reward weights](AdaptiveRewardWeights.md).
