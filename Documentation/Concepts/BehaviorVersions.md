# Behaviour versions

A behaviour version says how RocketForge's stock components behave for a bot:
the observation builders, the default action parser and the learner's defaults.
When one of them changes in a way that would change what an existing bot trains on, the change goes into a new version.
A bot keeps the version it started with, so updating RocketForge doesn't change its observations, action masks or learner defaults.
New training gets the latest version.
Other changes to the learner reach every bot; [Upgrading to the new learner](../UpgradingToTheNewLearner.md#5-behaviour-and-default-changes) lists them.

## Where the version is stored

Each segment's agent setup records the version, as `behavior_version` in `training_setup.json`,
and RLBot exports carry it in `agent_setup.json`.
A setup saved without one is version 1.

- **Training from scratch** starts at the latest version.
- **Continuing a segment**, or **branching** a new segment from one, keeps that segment's version.
  This holds for a stage queue, a param test, `train --stage` and the GUI.
- **RLBot, opponents, skill references and the model benchmark** load each model's own saved setup, so each model plays with the version it trained with.
  A model with no saved setup plays at version 1.
  The model benchmark's "Current" setup source is the exception: it plays with the agent's code as it is now, at the latest version.

A bot only moves to a newer version by training from scratch.

## What each version does

| Component | Version 1 (first public release) | Version 2 |
|---|---|---|
| `AdvancedObsPadded` | Other cars in game order; a demolished car keeps its last state. | Teammate and opponent slots shuffled once per episode; a demolished car is zeroed except its respawn timer. |
| `DefaultObsPadded` | Teammates and opponents shuffled every step; a demolished car keeps its last state. | Slots shuffled once per episode; a demolished car is zeroed except its respawn timer. |
| `DefaultAction` | The original masks. | Three corrected mask rules: no boost actions on an empty tank, turtle recovery from the car's pose, and air yaw without handbrake. |
| Policy optimizer | Adam. | Wiener-filtered Adam for PPO's policy. |
| Policy objective | Clipped PPO. | CISPO-positive. |
| Fisher penalty | Off. | On. |
| Goal critic | Off. | On for PPO stages. |
| Mask entropy | Off: entropy is normalized over every action. | On: entropy is normalized over the actions available in each state. |
| Discount factor (`gamma`) | 0.99. | 0.998. |
| Reward clip range | 10. | 20. |
| Minimum action probability | 0.0001 for each available action. | None. |
| Training precision | FP32. | Scaled FP16 on CUDA; PPG's policy phase stays FP32. |
| Base stage's terminal conditions | A goal, or 15 s without a touch. | Also a 120 s timeout. |

A stage's own settings always win over a version's defaults.
For example, a version 1 stage that sets `learnerConfig.PPO().useGoalCritic = true` trains with a goal critic.

`EntityObs` and custom observation builders and action parsers aren't versioned.
An agent that builds `AdvancedObsPadded`, `DefaultObsPadded` or `DefaultAction` itself, or derives from one, gets the latest version
whatever version its bot has, because only the registered names follow the bot's version.
To keep such a bot as it trained on the first release, use the `V1` class, such as `DefaultActionV1`.

## Rewards

Rewards don't follow the version, because a training plan builds them itself.
A correction to a stock reward reaches every bot that uses it, and [Upgrading to the new learner](../UpgradingToTheNewLearner.md#5-behaviour-and-default-changes) lists it.
When a change is big enough to alter what a reward teaches, the old reward stays available as a `V1` class,
and bots that use the reward are [told about the change](../CodeStandards.md#design).

## How the code is laid out

The stock classes and defaults are always the latest version.
An older version derives from the stock class and changes back only what differed:

```cpp
class DefaultObsPadded : public DefaultObs { /* the latest version */ };
class DefaultObsPaddedV1 : public DefaultObsPadded { /* what version 1 did differently */ };
```

The registered name, such as `"DefaultObsPadded"`, picks the class from the agent's version through `RocketForge::MakeForBehaviorVersion`.
The values in `LearnerConfig` are the latest version's, and `RocketForge::ApplyVersion1Defaults` puts back version 1's;
the base `TrainingStage` applies it before the stage's own settings.
`RocketForgeInference/Agents/BehaviorVersion.h` lists what each older version does differently.

To add version 3:
1. Add `BEHAVIOR_VERSION_3` and make it `LATEST_BEHAVIOR_VERSION`.
1. Before changing a stock class, move its version 2 behaviour into a `V2` class that derives from it.
   For a learner default, add an `ApplyVersion2Defaults` that `TrainingStage` applies to bots at version 2 or older.
1. Check that version 1 still behaves as it did: where its class or defaults relied on what you changed, set the old behaviour there too.
1. Register the component so version 2 builds the `V2` class.
1. List what version 2 does differently in `BehaviorVersion.h`, and add a version 3 column to the table on this page.
1. Add tests that pin the older versions' behaviour, as `CarSlots_tests.cpp` and `DefaultAction_tests.cpp` do.
