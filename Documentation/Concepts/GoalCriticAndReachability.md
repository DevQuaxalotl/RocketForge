# Goal critic and reachability

A stage's rewards say what the bot should practice, but winning is about goals.
Shaping rewards, such as touching the ball or collecting boost, can pull the bot toward behavior that looks good to the rewards
and does little for the score.
The goal critic and the reachability heads give the learner two extra views that are tied to the game itself rather than to the reward weights:
how goals are going, and where the bot can make the ball go.

New PPO bots train with the goal critic; the reachability heads are off until a stage turns them on.
For their settings, see [Goal critic](../Features/LearnerConfiguration.md#goal-critic)
and [Reachability heads](../Features/LearnerConfiguration.md#reachability-heads) in the learner configuration page.

## The goal critic

### Why it exists

The main critic predicts the stage's weighted reward.
If the reward weights favor something that doesn't lead to goals, the main advantage does too.
The goal critic is a second value head that predicts only goal outcomes,
so the policy also hears, directly, whether its actions made goals more or less likely.

### What it predicts

Every learner row gets a goal reward that ignores the stage's reward weights:

| Event | Goal reward |
|---|---|
| The learner's team scores | +1 |
| The other team scores | −1 |
| Anything else | 0 |

The goal head learns the discounted sum of these rewards.
Scoreless trajectories train it too: a scoreless episode end has zero future goal value,
while timeouts, truncations and the cut at the end of each iteration take the goal head's own estimate for the rest of the episode.
Its discount is much longer than the stage's usual one, so a goal still counts about 77 seconds of play ahead.
The learner sets the per-decision discount from one value per eight ticks, so the horizon in seconds doesn't change with the tick skip:

```text
γ_goal = γ₈ ^ (tickSkip / 8)
```

Key:

- `γ₈`: the `Goal Gamma At Eight Ticks` setting, 0.9994 by default.
- `tickSkip`: the number of physics ticks between two decisions.
- `γ_goal`: the discount between two decisions.

In words: the discount per decision is the eight-tick discount raised to the fraction of eight ticks that a decision lasts.

Goals in Rocket League are zero-sum: one team's goal is the other's loss.
For each decision in an arena, the learner subtracts half the sum of the two teams' mean goal predictions,
so the two teams' predictions add up to zero, as the real outcomes do.
The same projection applies to the final observations of truncated trajectories.
A decision with only one team's players keeps its raw predictions;
`Goal Critic/Zero-Sum Corrected Share` reports the fraction of rows that had both teams.

### How it changes the policy

The goal head's advantages, computed with GAE like the main ones, are added to the main advantages with a small weight:

```text
A = A_main + β · σ_main · (A_goal − mean(A_goal)) / σ_goal
```

Key:

- `A_main`: the main advantage from the stage's rewards.
- `A_goal`: the goal head's advantage.
- `σ_main`, `σ_goal`: the standard deviations of the two advantages over the rollout.
- `β`: `Goal Critic Beta`, 0.25 by default.
- `A`: the advantage the policy update uses.

In words: the goal advantage is centered and rescaled so its spread is a quarter of the main advantage's spread, then added.
The rescaling keeps the goal signal at a fixed share, however large the stage's rewards are.
A degenerate batch, such as one whose advantages have no spread, skips the addition.

The goal head shares the critic's encoder and first layers with the main critics.
That's the second benefit: learning to predict goals shapes the value features that the main critics use too,
even when β is zero.
The goal head is used only during training; the deployed bot never runs it.

In a short single-seed ExampleBot comparison, the default blend cost about 1.4% of training throughput
and showed no measurable change in playing strength against the starting policy.

## The reachability heads

### Why they exist

Many shaping rewards reward a step toward something,
such as being near the ball, without knowing whether the bot can turn that step into control of the ball or a shot.
A bot can farm such a reward without getting any closer to scoring.
The reachability heads learn, from the bot's own play, which future ball states its actions lead to.
That gives the learner an estimate of what the bot can actually make happen,
which it can use to discount shaping rewards that don't lead anywhere.

### How they learn

The heads learn by *contrastive learning*, a way to learn which things belong together by telling a true pair from impostors.
For each sampled training row the learner takes:

- the row's state and the action the bot took, through a state-action encoder;
- a *goal* that the bot actually reached later in the same episode, through a goal encoder.

A goal here is a future ball position and velocity, not a scored goal.
One goal encoder describes the ball relative to the car a short time ahead.
The other describes the ball in the attacking team's frame further ahead,
drawn from stretches where the ball moved at least 300 uu/s,
and half of its goals are the point where the ball got closest to the opponent's net.
Using states that the bot really reached as its goals is called *hindsight labeling*.

Both encoders produce unit-length vectors.
Within a microbatch, every state-action vector is compared with every goal vector,
and the loss rewards a high similarity for the true pair and a low one for the other rows' goals:

```text
loss = −log( exp(φᵢ · ψᵢ / τ) / Σⱼ exp(φᵢ · ψⱼ / τ) )
```

Key:

- `φᵢ`: the state-action vector of row i.
- `ψⱼ`: the goal vector of row j.
- `φᵢ · ψⱼ`: their similarity, the dot product of two unit vectors.
- `τ`: a temperature that sets how sharp the comparison is.

In words: each row must pick out its own future from the futures of the other rows in the batch.
Each microbatch compares up to 512 of its rows; a microbatch with fewer than two usable rows adds nothing to the loss.
This is the InfoNCE loss; RocketForge applies it in both directions, from actions to goals and from goals to actions,
and adds two small terms that keep the vectors spread out.

After training, a high similarity between a state-action vector and a goal vector means that goal is likely reachable from there.
When the agent has a shared encoder, the reachability loss trains it too, so the policy's features learn what the bot can reach.
Without one, [encoder coupling](../Features/LearnerConfiguration.md#encoder-coupling) does the same for the policy's and the critic's own networks.
It's off by default.

### Reward gating

Reachability gating is opt-in.
For each row, the learner scores two things from the heads:
how much better placed the bot is than its opponent to reach the ball, and how well placed it is to move the ball toward the net.
A row where both are low, and not improving, gets a multiplier below one on the shaping rewards you marked,
down to 0.2 at the least.
Penalties, unmarked rewards and goal rewards keep their full value.

The gate starts fully open and closes gradually only as the heads prove themselves:
it requires both that the heads retrieve the right goals and that their predictions agree with which team touches the ball next.
Until then, the multiplier stays at one.
In ExampleBot tests, the heads ranked the futures the bot really reached above chance,
but their next-touch predictions didn't beat a simple majority guess, so the gate stayed fully open.
For how to mark rewards and read the metrics, see [Reachability gating](../Features/Rewards.md#reachability-gating).

## Related pages

- [Critic networks and HL-Gauss](CriticNetworks.md): the main critics that the goal head shares its layers with.
