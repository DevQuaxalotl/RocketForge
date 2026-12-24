# Policy updates

Every iteration, PPO turns the advantages from the critic into a change of the policy's weights.
The plain PPO update has known weak spots:
it stops learning from a good action once that action's probability has risen a little,
it spends most of its effort on ordinary actions rather than the rare excellent ones,
its exploration bonus needs hand tuning,
a long-trained policy can come to depend on a few hidden units,
and its gradient is noisy from one rollout to the next.

RocketForge's PPO learner adds one feature for each of these:
CISPO-positive, self-imitation, the adaptive entropy controller, the Fisher penalty and Wiener-filtered Adam.
Self-imitation and the entropy controller are off by default; the others are on.
A bot from the first release keeps them off unless its stage turns them on; see [Behaviour versions](BehaviorVersions.md).
This page explains why each exists and how it works.
The settings are in [Policy update settings](../Features/PolicyUpdateSettings.md), linked from each section.
PPG uses the classic clipped objective in its policy phase; see [Phasic Policy Gradient](PPGAlgorithm.md).

## Notation

These symbols appear in more than one formula on this page:

- `s`, `a`: a state and the action the bot took in it during collection.
- `π(a|s)`: the probability that the policy being trained gives action `a`.
- `π_old(a|s)`: the probability the policy gave `a` when the rollout was collected.
- `r`: the probability ratio `π(a|s) / π_old(a|s)`.
- `A`: the advantage of `a` in `s`.
- `sg(x)`: *stop-gradient*: `x` is used as a constant when taking the gradient.

## CISPO-positive

### Why it exists

Classic PPO clips the ratio `r` to `[1 − ε, 1 + ε]`.
Once a good action's probability has risen past `1 + ε` times its rollout value, that row's gradient is zero for the rest of the update.
That keeps steps small, but it also throws away the strongest evidence in the rollout:
the rare actions with a large positive advantage stop teaching the policy as soon as it starts to agree with them.

### How it works

For an action with a positive advantage, CISPO-positive keeps the gradient and bounds only its weight:

```text
loss = −sg(clamp(r, 1 − ε_low, 1 + ε_high)) · A · log π(a|s)        when A > 0
```

Key:

- `ε_low`, `ε_high`: the lower and upper clips, 0.20 and 0.28 by default, so the weight stays between 0.80 and 1.28.

In words: a good action always pushes its own probability up,
with a weight that follows the ratio but can't grow past 1.28 or fall below 0.80.
Because the weight is a constant in the gradient, the push never switches off.
Actions with zero or negative advantage use the ordinary clipped PPO objective, so the update still can't punish an action too hard.

`Debug/Policy Positive Advantage Above Clip Fraction` reports how often a positive row would have been clipped by plain PPO,
that is, how much signal CISPO-positive keeps.
For the settings, see [CISPO-positive](../Features/PolicyUpdateSettings.md#cispo-positive).

## Self-imitation

### Why it exists

A rollout holds many ordinary actions and a few unusually good ones, such as a shot that scored from a hard position.
PPO weighs each by its advantage, but a single update moves the policy only a little,
so the rare good actions are easy to forget before they happen again.
Self-imitation (SIL) gives those actions extra practice, using only the rollout that PPO just collected.

### How it works

SIL adds a second policy loss over a selected set of rows:

```text
loss_SIL = −c · mean( w · log π(a|s) )
w = min( max(R − V(s), 0), 2σ )          for selected rows, 0 for the others
```

Key:

- `R`: the row's return target, the outcome that actually followed.
- `V(s)`: the critic's ordinary prediction.
- `σ`: the standard deviation of `R − V(s)` over the rollout.
- `c`: `SIL Coefficient`, 0.05 by default.
- `w`: the row's weight.

In words: a selected row pulls the policy toward its action in proportion to how much it beat the critic,
with outliers capped at two standard deviations.

The selection is what keeps SIL from imitating luck.
A small predictor learns an *expectile* of the return,
a value that most outcomes in that situation fall below, so it describes a strong outcome rather than an average one.
A row is selected only when its return beats that strong-outcome prediction by more than 70% of the rollout's rows do.
After the scoring predictors have trained for a while, a second check also has to pass:
those predictors estimate how much room the situation has for a better scoring outcome than an average one,
and the row must be in the top 30% on that measure too.
Here a *scoring* reward is any reward greater than 1 in the critic's units:
in a goal-only stage that means goals, while in a stage with other large rewards those count too.
A scoring return that reaches a truncation or the cut at the end of an iteration adds the mean scoring predictor's estimate for the rest of the episode,
taken as 0 when it's negative.

The predictors run only during training and never change the deployed policy's format.
For the settings and metrics, see [PPO self-imitation](../Features/PolicyUpdateSettings.md#ppo-self-imitation).

## The adaptive entropy controller

### Why it exists

PPO adds an *entropy bonus* that rewards the policy for keeping its action choices spread out,
so it keeps exploring instead of committing early.
The right strength depends on the stage, the reward scale and how far training has come,
and a value that suits the first million steps can be far too strong or too weak a billion steps later.
The controller adjusts the bonus from measurements of the policy update itself, instead of a fixed number or a schedule.

### How it works

Learning from rewards changes the policy in two ways:
it makes the bot more confident in the actions it already prefers (*sharpening*),
and it moves preference from one action to another (*shifting*).
Healthy learning does mostly the second with some of the first.
A policy that only sharpens is collapsing onto its current habits.

The controller measures both effects in the gradient of the policy's last two linear layers, and compares them:

```text
ratio = sharpening / shifting
```

It aims for a ratio of 5 (`Entropy Target Ratio`).
Each update is measured on its own, and each decision averages the measurements over a window of recent timesteps (200 million by default).
Within each update it compares groups of arenas, and each decision takes the ratio's uncertainty from how much the window's updates disagree.
It raises the coefficient only when the whole plausible range of the ratio is below the target, and the policy's entropy isn't already high,
lowers it only when the whole range is above,
and otherwise holds it.
Each step scales with the update's timesteps, so the coefficient moves at the same rate per timestep whatever the batch size.
An optional lower entropy limit can likewise block decreases.

The measurement runs once per update, before the first optimizer batch, and covers every training row.

### Why it is off by default

Shifting is a small signal in a noisy gradient, and each team size is measured from its own rows alone.
With the few hundred thousand timesteps per iteration that most stages use, the plausible range of the ratio nearly always includes the target,
so the controller holds the coefficient still while its measurement still costs time.

For the modes, settings and how to read its decisions, see [Adaptive PPO entropy coefficient](../Features/PolicyUpdateSettings.md#adaptive-ppo-entropy-coefficient).

## The Fisher penalty

### Why it exists

As a policy trains for a long time, it can come to rely on a few hidden units (*channels*) far more than on the rest.
Such a policy is brittle: a small change in what those units compute, from further training or from a new situation, changes its actions a lot.
The Fisher penalty measures how much the policy depends on each channel and pushes back when one dominates.

### How it works

The question is: if one channel's activation were set to zero, how far would the policy's action distribution move?
For a channel `c` with activation `h_c`, a first-order estimate of that move, measured as a KL divergence, is:

```text
KL_c ≈ ½ · E[ (h_c · ∂log π(a|s) / ∂h_c)² ]
```

Key:

- `h_c`: channel c's activation in one hidden layer, for state `s`.
- `∂log π(a|s) / ∂h_c`: how much the log probability of action `a` changes when `h_c` changes.
- `E[·]`: the average over observations and over actions drawn from the current policy.
- `KL_c`: the estimated KL divergence from removing channel c.

In words: a channel matters as much as its activation times the policy's sensitivity to it, squared and averaged.
The actions are drawn from the current policy, including its temperature and probability floor.

The measured layers are the dense hidden layers of the shared trunk and the actor,
and each entity encoder's feed-forward activation before its down-projection on that path.
In self-attention, removing a channel affects every visible token at once, so the tokens' contributions add before squaring.

The penalty is the sum of these scores over all channels, averaged over the measured layers, times a coefficient.
It's computed on a fixed sample of rows from each optimizer batch (1,024 by default), so it costs the same at any batch size.
The default estimator covers every legal action in one backward pass, instead of drawing a single action:
it weights each action's log probability by the square root of the action's probability and an independent random sign, then differentiates the sum.
That gives the same average as drawing actions, with less noise.

The coefficient adapts by default.
The controller averages every channel's score over about 16 updates,
and moves the coefficient so that the most sensitive channel's estimated KL stays near a target (0.1 nats by default).
Averaging each channel before taking the maximum matters:
the largest of many noisy readings is biased upward,
and only averaging the channels themselves lets a small sample per update add up to a large one.
Each update moves the log coefficient toward the target by at most the adapt rate,
so a policy whose sensitivity is concentrated is pushed harder and a healthy one is left nearly alone.

Two bounds keep the penalty proportionate:
its gradient may not exceed 15% of the rest of the policy gradient,
and once measured, it doesn't fall below 2%,
so a policy that meets the target stays under light, steady pressure instead of drifting back until the controller has to catch up.
The controller climbs toward the floor at the adapt rate rather than jumping to it.

For the settings and metrics, see [Fisher policy penalty](../Features/PolicyUpdateSettings.md#fisher-policy-penalty).

## Wiener-filtered Adam

### Why it exists

A policy gradient from one rollout is mostly noise.
Adam smooths it with momentum, but the momentum still follows whatever direction the latest batches happened to point.
Wiener-filtered Adam keeps the parts of the update that point the same way across many rollouts, and damps the parts that don't.

### How it works

A *Wiener filter* is the classic way to separate a steady signal from noise:
in each direction it keeps a fraction of the input equal to that direction's share of signal.

```text
gain = S / (S + N)
```

Key:

- `S`: the signal power in a direction, how strongly the gradient keeps pointing that way across rollouts.
- `N`: the noise power in that direction, how much it varies from one measurement to the next.
- `gain`: the fraction of the update kept in that direction, between 0 and 1.

In words: directions the gradient agrees on pass through, and directions it doesn't agree on are scaled down.

For each weight matrix, the optimizer takes one gradient measurement from each optimizer batch of the first epoch.
It finds the matrix's main directions from two alternating histories of measurements,
and estimates each direction's signal from the other history,
so the noise that made a direction look important can't also confirm it.
Each fresh measurement waits behind the next few (`Wiener Lag`, 10 by default) before it enters the statistics.
The filtered update is then mixed with the plain Adam update:

```text
update = f · u + (1 − f) · F(u)
```

Key:

- `u`: the ordinary Adam update.
- `F(u)`: the update after the filter.
- `f`: `Wiener Floor`, 0.3 by default, the fraction of the plain update always kept.

In words: at least 30% of every Adam update goes through unchanged, and the rest is filtered.
The floor keeps the optimizer moving in directions the filter hasn't learned about yet.

Wiener-filtered Adam is the default optimizer for a PPO policy whose stage keeps Adam as the default optimizer.
For the settings and how to opt in or out, see [Wiener-filtered policy Adam](../Features/PolicyUpdateSettings.md#wiener-filtered-policy-adam).

## Related pages

- [Critic networks and HL-Gauss](CriticNetworks.md): where the values behind the advantages come from.
- [Goal critic and reachability](GoalCriticAndReachability.md): the goal advantage that's added to the main one.
