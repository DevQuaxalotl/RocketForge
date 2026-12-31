# Adaptive reward weights

An *adaptive weight* is a reward weight that the trainer tunes during training,
based on how often the agent produces the reward.
Instead of guessing a weight that's strong enough to discover a behavior but not so strong that the agent farms it,
you set a target production rate and a weight range,
and a controller moves the weight within that range.

Adaptive weights are opt-in for each reward, through the third argument of a `RewardSpec`:

```cpp
RocketForge::AdaptiveWeightConfig aw_air = {};

aw_air = AdaptiveWeightSettings::TargetReward(AdaptiveTargetContinuous(1.f, 30.f), /*minWeight*/ 0.02f, /*maxWeight*/ 0.5f);

{ new AirReward(), rw_air, aw_air },
```

Here, the bot gets a weight of 0.5 until it spends 1 second of every 30 in the air.
The weight then settles at `rw_air`, and falls to 0.02 if the bot spends twice that much time there.

An `AdaptiveWeightConfig` that you don't set is off, and the weight stays fixed at its configured value.
When it's on, a configured weight outside the range is moved to the nearer end of it.

ExampleBot's `example-weight-tuning` stage uses adaptive weights for air time, boost pickups, and being bumped.
Its values are starting points, not a tuned setup, so `example-basic-score` remains the stage to train with.

## Targets

The target is the desired *unweighted* reward magnitude per step, per player.
The following helpers convert a target from units that are easier to reason about:

| Helper | Meaning |
|---|---|
| `AdaptiveTargetContinuous(fullRewardSeconds, overSeconds)` | `fullRewardSeconds` worth of full (1.0) reward every `overSeconds`. For continuous rewards. |
| `AdaptiveTargetEvent(fires, overSeconds, tickSkip)` | `fires` full events every `overSeconds`. For event rewards; pass the stage's `agentTickSkip`. |
| `AdaptiveTargetFromWeightedImpact(weightedPerStep, weight)` | Divides a weighted reward per step by its weight. |

For example, `AdaptiveTargetContinuous(3.f, 30.f)` is 3 / 30 = 0.1 per step.
`AdaptiveTargetEvent(6.f, 100.f, 8)` asks for 6 events in 100 seconds.
With a tick skip of 8 there are 15 steps per second, so the target is 6 / 1,500 = 0.004 per step.

To keep a reward at the rate a trained policy already earns it, run [reward analysis](../Debugging.md) on that policy
and use the reward's `normal_gameplay_avg_per_step`, or `normal_gameplay_max_per_step` for `Max` aggregation, as the target.
The controller measures the same quantities.
`mean_weighted_per_step` isn't one of them: it is signed, and measured after any zero-sum wrapper, so it's near 0 for a zero-sum reward.

The controller measures production separately for each arena player count,
so 1v1 and 3v3 adapt independently.
Only the cars being trained are measured, not the opponents they face.
`aggregation` chooses how players are combined:

- `Average` averages over all trained players.
- `Max` takes the top player in each arena.
  It suits sparse, role-concentrated rewards that only one teammate is expected to earn.

### Which episodes count

Only episodes of normal gameplay are measured, so a scenario drill doesn't skew the rate.
Those are the episodes started by a state setter whose `setterType` is `Kickoff` or `Random`, and [goal replays](TrainingStages.md#goal-replay).
The built-in setters set their type; a setter of your own is a `Scenario` until it sets another:

```cpp
MidPlayState() { setterType = RLGC::StateSetterType::Random; }
```

With no normal gameplay in a team size, its adaptive weights can't move, and new ones stay at `maxWeight`.
The trainer warns about each of them at startup.

## Latch mode

Latch mode is the default, because it's expected to be less confusing for the critic.
Instead of tracking the rate every iteration, the weight moves through the following phases:

| Phase | Weight | Leaves when |
|---|---|---|
| Discovering | `maxWeight` | The rate reaches the target. Moves to Settled. |
| Settled | The configured weight, such as `rw_air` | The rate holds at `masteredRatio` × target, which moves to Mastered; or the rate falls below `relearnRatio` × target, which moves to Relearning. |
| Mastered | `minWeight` | The rate falls below the target. Moves to Settled. |
| Relearning | `maxWeight` | The rate reaches the target again. Moves to Settled. |

These settings control how the phases change:

| Setting | Default | Meaning |
|---|---|---|
| `masteredRatio` | 2 | How many times the target counts as mastered. |
| `relearnRatio` | 0.5 | The share of the target below which the bot has to learn the behavior again. |
| `sustainSteps` | 1,000,000 | How many collected timesteps an exit condition must hold before the phase changes. |
| `weightHalfLifeSteps` | 500,000 | How many timesteps the weight takes to move halfway to the new phase's value. |
| `emaHalfLifeSteps` | 2,000,000 | The half-life, in timesteps, of the moving average that the rate is measured with. |

They're members of `AdaptiveWeightSettings`, so change them before you assign the settings to the config:

```cpp
AdaptiveWeightSettings air = AdaptiveWeightSettings::TargetReward(AdaptiveTargetContinuous(1.f, 30.f), 0.02f, 0.5f);
air.masteredRatio = 3.f;              // demand more before dropping to minWeight
air.sustainSteps = 2'000'000.f;       // how long an exit condition must hold
air.weightHalfLifeSteps = 250'000.f;  // how quickly the weight eases toward each phase

aw_air = air;
```

## Regulate mode

To make the weight follow the measured rate continuously instead of in phases, set the `mode` member to `AdaptiveMode::Regulate`.
The weight then depends on the ratio of the measured rate to the target:

- At or below `easeStartRatio` (0.5 by default), it's `maxWeight`.
- At the target, it's the configured weight.
- At or above `easeEndRatio` (1.5 by default), it's `minWeight`.
- In between, it follows a curve whose shape `easeExponent` sets. 1 is a straight line, and the default is 2.

A ratio within `regulateDeadband` (0.1 by default) of 1 counts as exactly on the target.
For a punishment, `minWeight` and `maxWeight` trade places.

## Punishments

`TargetPunishment` mirrors `TargetReward`, with the target as a ceiling.
The punishment holds at `maxWeight` until the bad behavior falls to the target,
settles at the configured weight,
and fades to `minWeight` after the behavior is rare.
With a `minWeight` of 0, the punishment disappears after the agent learns.

Give the configured weight the same sign that you'd give a fixed weight:
negative for a reward that emits positive values,
and positive for a reward that already emits negative values, such as `BumpedPenalty`.
`minWeight` and `maxWeight` are sizes without a sign, so they're never negative.

```cpp
aw_bumped = AdaptiveWeightSettings::TargetPunishment(AdaptiveTargetEvent(1.f, 60.f, agentTickSkip), 0.f, 50.f);
```

## Per-team-size settings

A bare `AdaptiveWeightSettings` value is shared across all team sizes.
To vary the settings by team size, use `AdaptiveWeightConfig`:

```cpp
// Only the target differs; clamps shared
aw_air = AdaptiveWeightConfig::TargetReward(
	{ AdaptiveTargetContinuous(1.f, 60.f), AdaptiveTargetContinuous(1.5f, 60.f), AdaptiveTargetContinuous(2.f, 60.f) },
	/*minWeight*/ 0.02f, /*maxWeight*/ 1.f);

// Fully independent settings: { 1v1, 2v2, 3v3 }; a default AdaptiveWeightSettings{} disables that size
aw_passing = AdaptiveWeightConfig({
	AdaptiveWeightSettings{},
	AdaptiveWeightSettings::TargetReward(AdaptiveTargetContinuous(2.f, 60.f), 3.f, 30.f, AdaptiveAggregation::Max),
	AdaptiveWeightSettings::TargetReward(AdaptiveTargetContinuous(2.75f, 60.f), 3.f, 30.f, AdaptiveAggregation::Max),
});
```

`AdaptiveWeightConfig::TargetPunishment` takes the same per-size targets for punishments.

## Metrics and persistence

For each even matchup, every controlled reward logs `Adaptive Weights/<reward> Weight <NvN>`
and `Adaptive Weights/<reward> Ratio <NvN>`, which is measured divided by target.
An uneven matchup isn't measured: it uses the weight that its larger team size adapted.
When the stage has no even matchup of that size, it uses the next smaller one's, or else the smallest one's.

Each checkpoint's `RUNNING_STATS.json` file saves the controller state, and resuming restores it.
The state is keyed by reward name, so renaming a reward restarts its controller.
