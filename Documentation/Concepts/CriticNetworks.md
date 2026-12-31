# Critic networks and HL-Gauss

The *critic* predicts how much reward the bot can expect from a situation.
After the bot acts, the learner compares what happened with that prediction.
The difference is the *advantage*: a positive one means that the action turned out better than expected, and a negative one means worse.
The policy learns from the advantages, so a noisy or biased critic teaches it the wrong things.

By default, PPO trains one critic network that predicts one number.
RocketForge has three optional variations:

| Feature | What it changes | What it's for |
|---|---|---|
| [Critic ensemble](#the-critic-ensemble) | Several networks predict, and their average counts. | Steadier predictions. |
| [Decomposed critic](#the-decomposed-per-reward-critic) | One prediction per reward, instead of one for their sum. | Reward weights that change during training. |
| [HL-Gauss](#hl-gauss) | The critic predicts a histogram instead of one number. | Rewards with rare, large values, such as goals. |

This page explains how each one works.
To change the settings, see [Critic networks](../Features/LearnerConfiguration.md#critic-networks)
and [HL-Gauss main value](../Features/LearnerConfiguration.md#hl-gauss-main-value) in Learner configuration.

## The critic ensemble

A single network learns some of the noise in its training data along with the real pattern.
Two networks that start from different random weights make different mistakes,
so their average is usually closer to the truth than either one alone.

With more than one network, each trains on its own share of every shuffled optimizer batch.
The networks therefore learn from different rows, which keeps them independent.
Wherever the learner needs a value, it uses their average:

```text
V(s) = (1/N) · Σₖ Vₖ(s)
```

- `s` is a game state, as the observation describes it.
- `N` is the number of main critic networks.
- `Vₖ(s)` is network k's prediction for state `s`.
- `V(s)` is the value that the learner uses for the advantages, for [bootstrapping](Collection.md#episodes-that-are-cut), and for self-imitation.

In words, every network predicts on its own, and the learner averages the predictions.

### How many networks to use

One network is the default.
Two can steady the values, and more than two hasn't been found worth the extra training time.
Extra networks cost training memory and time, but nothing at play time, because the deployed bot runs only the policy.

Two cases need a particular number:

- **Zero** is for a stage whose [training add-on brings its own critic](../Features/TrainingAddOns.md#replace-the-critic).
- **PPG** always trains one, because its auxiliary phase already shapes value features in its own way.
  For more information, see [Phasic Policy Gradient](PPGAlgorithm.md).

### When the networks disagree

`Critic/Twin Disagreement` reports how far the networks are from their average.
A large or growing value means that the critics haven't settled on what the states are worth.

## The decomposed per-reward critic

A stage's reward is a weighted sum of several rewards, such as touching the ball, collecting boost, and scoring.
A normal critic predicts that sum directly.
When a weight changes, for example through [adaptive reward weights](../Features/AdaptiveRewardWeights.md),
the sum changes too, and the critic has to learn it again.

A *decomposed* critic has one output, or *value head*, per reward.
Each head predicts its own reward without the weight, and the learner combines them with the current weights:

```text
V(s) = Σᵢ wᵢ · Vᵢ(s)
```

- `wᵢ` is reward i's current weight.
- `Vᵢ(s)` is the head that predicts reward i's own discounted return, unweighted.
- `V(s)` is the combined value.

In words, a change of weight changes only how the heads are added up, not what each head has learned.
For example, suppose that the touch head predicts 2 and the goal head predicts 0.5.
With weights of 1 and 10, the combined value is 1 × 2 + 10 × 0.5 = 7.
If the goal weight rises to 20, the value becomes 12 at once, with nothing to learn again.

The separate heads also show, in the debugger, which reward the bot expects a situation's value to come from.
For more information, see [Debug and inspect your bot](../Debugging.md).

### Rewards of different sizes

Some rewards are much larger than others, so each head trains on targets that are normalized with running statistics.
Whenever the statistics move, the learner rescales the head's output layer to match, so that its predictions don't jump.
This technique is called PopArt.

### Turn it on

The decomposed critic is experimental, so compare it with a normal critic before you rely on it.
It works only with PPO, and it can't be combined with HL-Gauss.

It changes the critic's architecture and checkpoint format, so it's a choice of the agent rather than of a stage:

1. In the agent, set `criticValueHeads = RocketForge::CriticValueHeads::PerReward`, as [Add a bot](../AddingABot.md) describes.
1. In each stage, set `learnerConfig.policyUpdate.normalizeAdvantages = true`.
   Validation rejects a stage without it.
   Normalizing changes the size of the advantages, so [rescale the settings that depend on it](../Features/LearnerConfiguration.md#common-settings).

## HL-Gauss

A normal critic trains with squared error, so its largest errors pull on it the hardest.
Rocket League makes that a problem: a goal is a rare, large reward, so a few rows can dominate the critic's training and make its predictions drift.

HL-Gauss trains the critic as a classifier instead.
Rather than predicting one number, the critic predicts how likely each range of values is.
This is known to be steadier than squared error.

HL-Gauss is off by default, and a PPO stage with a normal critic can turn it on.
PPG and the decomposed critic use different value targets, so they train without it.

### How it works

HL-Gauss splits a range of values, called the *support*, into *bins* of equal width.
Training and prediction then work as follows:

1. The learner turns each target value into a small bell curve centered on the target, and works out how much of the curve falls into each bin.
1. The critic predicts a probability for each bin, and learns to match those shares.
   Its loss is cross-entropy, the usual loss for classification.
1. To get a value, the learner averages the bin centers, weighted by the predicted probabilities.

```text
pⱼ(y) = Φ((bⱼ₊₁ − y) / σ) − Φ((bⱼ − y) / σ)
loss   = −Σⱼ pⱼ(y) · log qⱼ(s)
V(s)   = Σⱼ qⱼ(s) · cⱼ
```

- `y` is the critic's target for state `s`.
- `bⱼ` and `bⱼ₊₁` are the lower and upper edges of bin j, and `cⱼ` is its center.
- `σ` is the width of the bell curve, 0.75 of a bin's width by default.
- `Φ` is the standard normal cumulative distribution function.
- `pⱼ(y)` is the share of the curve that falls in bin j, rescaled so that the shares of all bins add up to one.
- `qⱼ(s)` is the probability that the critic predicts for bin j.
- `V(s)` is the value that the critic reports.

In words, the target is spread a little over its neighboring bins,
the critic learns to put its probability in the same places,
and its value is the average of the bins weighted by that probability.

For example, the default support runs from -8 to 8 in 101 bins, so each bin is about 0.16 wide.
A target of 1.0 becomes a narrow curve that covers only about five bins around 1.0.

One huge target can't dominate a batch as it does with squared error.
However, a target outside the support counts as the nearest edge, so choose a support that covers the stage's returns.

### The warm-up and the handoff

A new histogram head has learned nothing, so it doesn't supply the value at first.
The normal critic, called the *scalar* critic here, trains beside it.

| | Scalar critic | Histogram head |
|---|---|---|
| **During warm-up** | Supplies the value and trains the shared layers. | Trains only itself, so it can't disturb the shared layers. |
| **After the handoff** | Trains only itself, and stays as a comparison. | Supplies the value and trains the shared layers. |

The histogram can take over once it has trained for a set number of updates, 50 by default.
Whether it does depends on how the two critics score on the same rows:

```text
score = 1 − MSE / Var(y)
```

- `MSE` is the mean squared error of a critic's predictions against the targets.
- `Var(y)` is the variance of the targets.

In words, the score is the fraction of the targets' variation that a critic explains.
A perfect critic scores 1, and one that always predicts the average target scores 0.

The histogram takes over when its score is no more than 0.02 below the scalar critic's, which is the default tolerance.
For example, if the scalar critic scores 0.75, the histogram needs at least 0.73.
Both scores come from the update's first epoch, and each batch is scored before the critics train on it.

The handoff happens once.
A saved head that has taken over stays in charge when training resumes.
If the goal critic is on, it trains alongside in both phases.

### Cost

In short ExampleBot tests, the histogram made no measurable difference to playing strength.
It cost about 5% of training throughput during warm-up and about 7% after that.

## Related pages

- [Goal critic and reachability](GoalCriticAndReachability.md): the extra heads that learn from goals and from where the ball goes.
- [Policy updates](PolicyUpdates.md): how the policy learns from the advantages.
