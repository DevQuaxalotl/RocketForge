# Critic networks and HL-Gauss

The *critic* predicts how much reward the bot can expect from a situation.
PPO compares what actually happened with that prediction to decide whether an action was better or worse than expected.
That difference is the *advantage*, and it's the signal the policy learns from.
A noisy or biased critic gives a noisy or biased advantage,
so most of RocketForge's critic features aim to make the prediction steadier without changing what it predicts.

This page explains three of them:
the critic ensemble, the decomposed per-reward critic, and the HL-Gauss histogram head.
For their settings, see [Critic networks](../Features/LearnerConfiguration.md#critic-networks)
and [HL-Gauss main value](../Features/LearnerConfiguration.md#hl-gauss-main-value) in the learner configuration page.

## The critic ensemble

A single critic network fits its own training noise along with the real pattern.
Two networks that start from different random weights make different mistakes,
so their average is usually closer to the truth than either one.

By default PPO trains one main critic network; you can choose any number,
or zero for a stage whose [training add-on brings its own critic](../Features/TrainingAddOns.md#replacing-the-critic).
Two can steady the values; more than two hasn't been found worth the extra training time.
With more than one, each network trains on its own share of every shuffled optimizer batch,
so the networks see different rows and stay independent.
Everywhere the learner needs a value, it uses their mean:

```text
V(s) = (1/N) · Σₖ Vₖ(s)
```

Key:

- `s`: a game state, as the learner's observation describes it.
- `N`: the number of main critic networks.
- `Vₖ(s)`: network k's prediction for state `s`.
- `V(s)`: the value that the advantages, timeouts and self-imitation use.

In words: every network predicts on its own, and the learner averages the predictions.

The spread between the networks is also a diagnostic.
`Critic/Twin Disagreement` reports how far the networks are from their mean;
a large or growing disagreement means the critics haven't settled on what the states are worth.

Extra networks cost training memory and value-inference time, but nothing at play time:
the deployed bot runs only the policy.
PPG trains one critic, because its auxiliary phase already shapes value features its own way.
For more information, see [Phasic Policy Gradient](PPGAlgorithm.md).

## The decomposed per-reward critic

A stage's reward is a weighted sum of several rewards, such as touching the ball, collecting boost and scoring.
A normal critic predicts the weighted sum directly.
When the weights change, for example through [adaptive reward weights](../Features/AdaptiveRewardWeights.md),
that critic has to relearn the whole sum.

A *decomposed* critic instead has one value head per reward, and combines them with the current weights:

```text
V(s) = Σᵢ wᵢ · Vᵢ(s)
```

Key:

- `wᵢ`: reward i's current weight.
- `Vᵢ(s)`: the head that predicts reward i's own discounted return, unweighted.

In words: each head learns one reward's future on its own,
and a change of weight changes only how the heads are added up, not what each head has learned.

Rewards differ a lot in scale, so each head's targets are normalized with running statistics (PopArt),
and the head's output layer is rescaled whenever those statistics move, so its predictions don't jump.
The per-head values also show, in the debugger, which reward the bot expects a situation's value to come from.
For more information, see [Debug and inspect your bot](../Debugging.md).

The decomposed critic is experimental.
It changes the critic's architecture and checkpoint format, so it's a choice of the agent rather than of a stage:
set `criticValueHeads = RocketForge::CriticValueHeads::PerReward` in the agent,
as [Adding a bot](../AddingABot.md) describes.
Compare it with a normal critic before you rely on it.

## HL-Gauss

A critic trained with squared error is pulled hard by its largest errors.
Rocket League returns are lumpy: a goal is a rare, large reward,
so a few rows can dominate the critic's gradient and make its scale drift.
Training a critic as a classifier over value ranges, instead of as a regression,
is known to be steadier, and that's what HL-Gauss does.

### How it works

The HL-Gauss head splits a range of values, the *support*, into equal-width *bins*.
Instead of predicting one number, it predicts a probability for each bin.
Each target value becomes a small Gaussian bump centered on the target,
and the head learns to match the bump with cross-entropy, the usual classification loss.
The value it reports is the probability-weighted mean of the bin centers:

```text
pⱼ(y) = Φ((bⱼ₊₁ − y) / σ) − Φ((bⱼ − y) / σ)
loss   = −Σⱼ pⱼ(y) · log qⱼ(s)
V(s)   = Σⱼ qⱼ(s) · cⱼ
```

Key:

- `y`: the critic's target for state `s`.
- `bⱼ`, `bⱼ₊₁`: the lower and upper edges of bin j; `cⱼ` is its center.
- `σ`: the width of the Gaussian bump, a fixed fraction of the bin width (0.75 by default).
- `Φ`: the standard normal cumulative distribution function.
- `pⱼ(y)`: the share of the bump that falls in bin j, the target probability, rescaled so the bins sum to one.
- `qⱼ(s)`: the probability the head predicts for bin j.
- `V(s)`: the value the head reports.

In words: the target is spread a little over its neighboring bins,
the head learns to put its probability in the same places,
and its value is the average of the bins weighted by that probability.
Because the loss is bounded per row, one huge target can't dominate a batch the way it does with squared error.
A target outside the support is clamped to its edge, so choose a support that covers the stage's returns.

### The warm-up and the handoff

A fresh histogram head knows nothing, so it doesn't take over at once.
During warm-up it trains on detached value features, so it can't disturb the shared layers,
and the scalar critics keep supplying every value.
After the warm-up passes, the learner compares the two on the same rows,
using the fraction of the targets' variance each one explains:

```text
score = 1 − MSE / Var(y)
```

Key:

- `MSE`: the mean squared error of a critic's predictions against the targets.
- `Var(y)`: the variance of the targets.

Both scores come from the first epoch's rows, before that epoch's update.

When the histogram's score is within a small tolerance of the scalar critics' score, it takes over:
its value becomes the main value, and its loss trains the shared value features.
The scalar heads then train on detached features, and they keep reporting their scores for comparison.
A saved head that has taken over stays live when training resumes.

HL-Gauss is off by default; a scalar PPO stage can turn it on.
PPG and the decomposed critic use different value targets, so they train without it.
The goal critic, when enabled, trains alongside the histogram in both phases.

In short ExampleBot tests, the histogram made no measurable difference to playing strength.
It cost about 5% of training throughput while warming up and about 7% once live.

## Related pages

- [Goal critic and reachability](GoalCriticAndReachability.md): the extra value heads that learn from goals and from where the ball goes.
