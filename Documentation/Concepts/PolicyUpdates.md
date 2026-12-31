# Policy updates

After each round of collection, the learner updates the *policy*, the network that chooses the bot's actions.
It makes actions that turned out better than expected more likely, and the others less likely.
How much better or worse an action turned out is its *advantage*, which comes from the [critic](CriticNetworks.md).

RocketForge trains with PPO, a widely used method for this update.
Plain PPO has some known weak spots, and RocketForge adds one feature for each:

| Weak spot of plain PPO | Feature | Default |
|---|---|---|
| It stops learning from a good action once the action's probability has risen a little. | [CISPO-positive](#cispo-positive) | On |
| Rare excellent actions are forgotten among many ordinary ones. | [Self-imitation](#self-imitation) | Off |
| The bonus for exploring needs tuning by hand. | [Adaptive entropy controller](#the-adaptive-entropy-controller) | Off |
| A policy that trains for long can come to depend on a few hidden units. | [Fisher penalty](#the-fisher-penalty) | On |
| Each update is noisy, because it's based on one round of collection. | [Wiener-filtered Adam](#wiener-filtered-adam) | On |

These are the defaults for new bots.
A bot from the first release keeps all of them off unless its stage turns them on.
For more information, see [Behavior versions](BehaviorVersions.md).

This page explains why each feature exists and how it works.
The features are independent, so you can read any section on its own.
To change the settings or read the metrics, see [Policy update settings](../Features/PolicyUpdateSettings.md).

PPG, the other training algorithm, uses plain PPO's objective when it updates the policy.
For more information, see [Phasic Policy Gradient](PPGAlgorithm.md).

## Notation

These symbols appear in more than one formula on this page:

- `s` is a state, and `a` is the action that the bot took in it during collection.
- `π(a|s)` is the probability that the policy gives action `a` now, during the update.
- `π_old(a|s)` is the probability that the policy gave `a` during collection.
- `r` is the ratio `π(a|s) / π_old(a|s)`.
  A ratio of 1.2 means that the action has become 20% more likely.
- `A` is the advantage of `a` in `s`.
- `sg(x)` is *stop-gradient*: `x` counts as a constant when the gradient is computed.

A *rollout* is everything that one round of collection recorded, and a *row* is one recorded step of one car.

## CISPO-positive

Plain PPO keeps its updates small by clipping the ratio `r`.
With the usual clip of 0.2, a good action teaches the policy nothing more once it's over 20% more likely than it was during collection.

The limit prevents large jumps, but it also wastes the strongest evidence in the rollout.
A rare action with a large advantage stops counting as soon as the policy starts to favor it.

### How it works

For an action with a positive advantage, CISPO-positive never switches the learning off.
It limits only how strongly the action counts:

```text
loss = −sg(clamp(r, 1 − ε_low, 1 + ε_high)) · A · log π(a|s)        when A > 0
```

- `ε_low` and `ε_high` are the lower and upper clips, 0.20 and 0.28 by default.
- `clamp` limits the ratio to the range between them, which is 0.80 to 1.28.

In words, a good action always becomes more likely.
Its weight follows the ratio, but can't fall below 0.80 or rise above 1.28.

For example, suppose that a good action has become 50% more likely, so its ratio is 1.5.
Plain PPO ignores it for the rest of the update.
CISPO-positive keeps training on it, with a weight of 1.28.

Actions with a zero or negative advantage use plain PPO's clipped objective, which limits how hard one update can push an action down.

`Debug/Policy Positive Advantage Above Clip Fraction` reports how many of the good actions were past plain PPO's limit.
Those are the ones that CISPO-positive keeps learning from.

For the settings, see [CISPO-positive](../Features/PolicyUpdateSettings.md#cispo-positive) in Policy update settings.

## Self-imitation

A rollout holds many ordinary actions and a few unusually good ones, such as a shot that scored from a hard position.
One update moves the policy only a little, so a rare good action is often forgotten before it happens again.

Self-imitation (SIL) gives those actions extra practice.
It selects the best actions of the rollout that was just collected, and trains the policy to repeat them.

### Which actions it selects

An action can have a good outcome through luck, so beating the average isn't enough to be selected.
An action has to pass up to two checks:

1. **A strong outcome.**
   A small network learns what a strong outcome looks like in each situation, instead of an average one.
   The learner ranks the rollout's actions by how their return compares with that prediction, and the top 30% pass.
1. **Room for a better scoring outcome.**
   Three more networks estimate how much better than average the scoring outcome could be from the situation.
   The action's situation must be in the top 30% on that measure too.
   This check starts after those networks have trained for 300 updates by default.

The first network fits an *expectile* of the return, which is a value that most outcomes in the situation fall below.

### What counts as scoring

For the second check, a *scoring* reward is any reward greater than 1 in the critic's units.
In a stage that rewards only goals, that means goals.
In a stage with other large rewards, those count too.

If the recording is [truncated](Collection.md#episodes-that-are-cut), the scoring outcome isn't known yet.
The learner then adds a network's estimate of the scoring that was still to come, or 0 if the estimate is negative.
Both a timeout and the cut at the end of an iteration truncate a recording.

### How it trains on them

SIL adds a second policy loss over the selected rows:

```text
loss_SIL = −c · mean( w · log π(a|s) )
w = min( max(R − V(s), 0), 2σ )          for selected rows, 0 for the others
```

- `R` is the row's return target, which is the outcome that followed.
- `V(s)` is the critic's ordinary prediction.
- `σ` is the standard deviation of `R − V(s)` over the rollout.
- `w` is the row's weight.
- `c` is the `SIL Coefficient` setting, 0.05 by default.
- `mean` is the average over the rows whose weight isn't zero.

In words, each selected action becomes more likely, in proportion to how much it beat the critic's prediction.
The weight stops growing at two standard deviations, so one outlier can't dominate.
For example, if `σ` is 1, an action that beat the prediction by 1.5 gets a weight of 1.5, and one that beat it by 3 gets 2.

The extra networks run only during training, and the deployed bot is the same with or without them.

For the settings and metrics, see [PPO self-imitation](../Features/PolicyUpdateSettings.md#ppo-self-imitation).

## The adaptive entropy controller

*Entropy* measures how spread out the policy's choices are.
It's high when many actions are about equally likely, and low when the policy nearly always picks the same one.

PPO adds an *entropy bonus* that rewards the policy for keeping its choices spread out, so that it keeps exploring instead of committing early.
The strength of that bonus is the *entropy coefficient*.
The right strength depends on the stage, the size of the rewards, and how far training has come.
A value that suits the first million steps can be far too strong or too weak a billion steps later.

The controller adjusts the coefficient during training, based on measurements of the policy update.

### What it measures

Learning from rewards changes the policy in two ways:

- **Sharpening** makes the policy more confident in the actions that it already prefers, which lowers entropy.
- **Shifting** moves preference from one action to another.

The entropy bonus works against sharpening.
When the bonus is too strong, it keeps flattening the policy's choices,
so most of what the policy learns from rewards goes into sharpening them again.
When the bonus is too weak, there is little to sharpen again.

The controller therefore compares the two effects:

```text
ratio = sharpening / shifting
```

- `sharpening` is the size of the part of the reward gradient that lowers entropy.
- `shifting` is the size of the rest of that gradient.

In words, a high ratio is a sign that the bonus is too strong, and a low ratio is a sign that it's too weak.

The measurement uses the gradient of the policy's last two linear layers, without the entropy bonus itself.
It runs once per update, before the first optimizer batch, and covers every training row.

### How it decides

The controller aims for a ratio of 5, which is the `Entropy Target Ratio` setting.

One update's measurement is noisy, so each decision averages the measurements from a window of recent timesteps, 200 million by default.
How much the updates in the window disagree gives a plausible range for the true ratio.
The decision depends on where that range lies:

| Plausible range | Decision | Example |
|---|---|---|
| Entirely above the target | Lower the coefficient. | 6 to 8 |
| Entirely below the target | Raise the coefficient, unless entropy is already high. | 2 to 4 |
| Includes the target | Hold the coefficient. | 4 to 7 |

You can also set a lower entropy limit, which keeps the controller from lowering the coefficient when entropy is already low.

The size of a change grows with the update's timesteps, up to 5% per update.
Until that limit applies, the coefficient moves at the same rate per timestep whatever the batch size.

### Why it's off by default

Shifting is a small signal in a noisy gradient, and each team size is measured from its own rows alone.
Most stages collect a few hundred thousand timesteps per iteration or fewer.
With so little data, the plausible range nearly always includes the target.
The controller then holds the coefficient still, while its measurement still costs time.

For the modes and settings, and how to read its decisions,
see [Adaptive PPO entropy coefficient](../Features/PolicyUpdateSettings.md#adaptive-ppo-entropy-coefficient).

## The Fisher penalty

A policy that trains for a long time can come to rely on a few of its hidden units, called *channels*, far more than on the rest.
Such a policy is brittle.
A small change in what those channels compute, from more training or an unfamiliar situation, changes the bot's actions a lot.

The Fisher penalty measures how much the policy depends on each channel, and adds a loss that discourages strong dependence.

### What it measures

The measurement answers one question: if a channel's output were set to zero, how far would the policy's action probabilities move?
The distance is a KL divergence, a standard measure of how different two sets of probabilities are, in units called *nats*.
The learner estimates it without removing the channel:

```text
KL_c ≈ ½ · E[ (h_c · ∂log π(a|s) / ∂h_c)² ]
```

- `h_c` is the output of channel c in one hidden layer, for state `s`.
- `∂log π(a|s) / ∂h_c` is how much the log probability of action `a` changes when `h_c` changes.
- `E[·]` is the average over observations, and over actions drawn from the current policy.
- `KL_c` is the estimated KL divergence from removing channel c.

In words, a channel matters as much as its output times the policy's sensitivity to that output, squared and averaged.

The penalty adds up these measurements over the channels of each layer, averages over the layers, and multiplies the result by a coefficient.
It uses a fixed sample of rows from each optimizer batch, 1,024 by default, so it costs the same at any batch size.

### How the coefficient adapts

By default, the learner adjusts the coefficient to keep the most sensitive channel near a target of 0.1 nats.
A policy that depends too much on one channel gets a stronger penalty, and a healthy one is left nearly alone.

The adjustment is gradual:

- Each channel's measurement is averaged over about 16 updates before the learner looks for the largest.
  The largest of many noisy readings would otherwise come out too high.
- One update normally changes the coefficient by at most about 5%.
  For example, if the most sensitive channel measures 0.2 nats, twice the target, the coefficient rises by about 3.5%.

Two limits keep the penalty in proportion to the rest of the policy gradient:

- **At most 15%**, so the penalty can't take over the update.
  This limit has priority, and applies at once.
- **At least 2%**, so that a policy that meets the target stays under light pressure.
  Otherwise it could drift until the learner has to correct it again.
  If the penalty is under this limit, the coefficient climbs toward it at the normal rate.

### Measurement details

You don't need these details to use the penalty.

- **Layers.**
  The measured layers are the dense hidden layers of the shared head and the policy.
  In an entity encoder on that path, they are the feed-forward activations before the projection back to the token width.
- **Tokens.**
  Removing a channel in an entity encoder affects every token at once, so the tokens' contributions are added before squaring.
- **Actions.**
  The current policy's probabilities include its temperature and its minimum action probability.
- **Estimator.**
  The default estimator covers every legal action in one backward pass, instead of drawing one action per row.
  It weights each action's log probability by the square root of the action's probability and a random sign, and differentiates the sum.
  That gives the same average as drawing actions, with less noise.

For the settings and metrics, see [Fisher policy penalty](../Features/PolicyUpdateSettings.md#fisher-policy-penalty).

## Wiener-filtered Adam

The *optimizer* turns gradients into weight changes, and Adam is the usual one.
A policy gradient from one rollout is mostly noise.
Adam smooths it by averaging recent gradients, but the average still follows whatever direction the latest batches happened to point in.

Wiener-filtered Adam compares the gradients of many rollouts.
It keeps the parts of the update that keep pointing the same way, and scales down the parts that don't.

### How it works

A *Wiener filter* is a classic way to separate a steady signal from noise.
In each direction, it keeps a fraction of the input equal to the signal's share:

```text
gain = S / (S + N)
```

- `S` is the signal power: how strongly the gradient keeps pointing in that direction across rollouts.
- `N` is the noise power that is left in that direction after Adam's averaging.
- `gain` is the fraction of the update kept in that direction, between 0 and 1.

In words, the filter passes the directions that the gradients agree on, and scales down the others.

The filtered update is then mixed with the plain Adam update:

```text
update = f · u + (1 − f) · F(u)
```

- `u` is the plain Adam update.
- `F(u)` is the update after the filter.
- `f` is the `Wiener Floor` setting, 0.3 by default.

In words, at least 30% of every Adam update goes through unchanged, and the rest is filtered.
The policy can therefore still move in directions that the filter hasn't learned about.

For example, take a direction whose signal is three times as strong as its noise.
Its gain is 3 / (3 + 1) = 0.75, so the update keeps 0.3 + 0.7 × 0.75 = 82.5% of Adam's step in that direction.

### How it finds the signal

The optimizer measures the gradient once per optimizer batch in the first epoch, when the rows are new to the policy.

For each weight matrix, it puts the measurements alternately into two histories.
It finds the main directions of one history, and then checks in the other how strong the signal is in them.
Noise that made a direction look important in one history is unlikely to appear in the other.

Each measurement also waits behind the next few, 10 by default, before it enters the statistics.

Biases and other vectors have no directions to find, so the optimizer filters each of their values on its own.

### When it applies

Wiener-filtered Adam is the default for a PPO policy when the stage's default optimizer is Adam.
It applies to the policy only.

For the settings and how to turn it off, see [Wiener-filtered policy Adam](../Features/PolicyUpdateSettings.md#wiener-filtered-policy-adam).

## Related pages

- [Critic networks and HL-Gauss](CriticNetworks.md): where the values behind the advantages come from.
- [Goal critic and reachability](GoalCriticAndReachability.md): the goal advantage that's added to the main one.
