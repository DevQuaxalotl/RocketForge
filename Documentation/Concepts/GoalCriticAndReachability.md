# Goal critic and reachability

A stage's rewards tell the bot what to practice, but games are won by goals.
Shaping rewards, such as those for touching the ball or collecting boost, can teach behavior that earns reward and does little for the score.

RocketForge has two features that tie training to the game itself instead of to the reward weights:

- The **goal critic** predicts which team scores next, and steers the policy toward actions that make goals for its team more likely.
- The **reachability heads** learn where the bot can make the ball go.
  They can shape what the networks learn, and scale down shaping rewards that lead nowhere.

New PPO bots train with the goal critic.
The reachability heads are off until a stage turns them on.

This page explains why each feature exists and how it works.
To change the settings, see [Goal critic](../Features/LearnerConfiguration.md#goal-critic)
and [Reachability heads](../Features/LearnerConfiguration.md#reachability-heads) in Learner configuration.

## The goal critic

The main critic predicts the stage's weighted reward.
If the weights favor something that doesn't lead to goals, the main critic favors it too, and so does the policy that learns from it.

The goal critic is a second value head that predicts only goals.
It gives the policy a direct signal about whether an action made a goal more or less likely, whatever the reward weights are.

### What it predicts

Every step that trains gets a goal reward, which ignores the stage's weights:

| Event | Goal reward |
|---|---|
| The car's team scores | +1 |
| The other team scores | -1 |
| Anything else | 0 |

The goal head learns the discounted sum of these rewards: goals that are further away count for less.
A positive prediction means that the car's team is more likely to score next, and a negative one means that the other team is.

### Episodes without a goal

Most recordings stop before anyone scores, and the goal head learns from those too.
What it learns depends on why the recording stopped:

- **The episode ended** without a goal.
  Nothing more can happen in it, so the goal value after the last step is zero.
- **The episode was truncated.**
  Recording stopped, but play could have gone on, so a goal might still have come.
  The learner fills in the missing part with the goal head's own estimate, which is called *bootstrapping*.

A timeout truncates an episode.
So does a *cut*, which is when an iteration reaches its last step while the episode is still running.
The goal head treats both the same way, as the main critic does.
For more information, see [Episodes that are cut](Collection.md#episodes-that-are-cut).

### How far ahead it looks

Goals are rare, so the goal critic looks further ahead than the main critic does by default.
With the default setting, a goal 77 seconds away counts half as much as a goal now.

The setting is a discount per eight physics ticks.
The learner converts it to a discount per decision, so the horizon in seconds is the same for every tick skip:

```text
γ_goal = γ₈ ^ (tickSkip / 8)
```

- `γ₈` is the `Goal Gamma At Eight Ticks` setting, 0.9994 by default.
- `tickSkip` is the number of physics ticks between two decisions.
- `γ_goal` is the discount between two decisions.

In words, a decision that lasts half as long gets the square root of the discount.
For example, a bot with a tick skip of 4 uses 0.9994 ^ 0.5, which is about 0.9997.
It makes twice as many decisions per second, so the discount per second comes out the same.

### Balancing the two teams

One team's goal is the other team's loss, so the two teams' predictions should add up to zero.
The head's raw predictions don't always do that.

The learner corrects them for each step of an arena.
It averages the predictions within each team, and subtracts half the sum of the two averages from every car's prediction.
For example, if the averages are 0.3 and 0.1, it subtracts 0.2, which leaves 0.1 and -0.1.

The estimates used for bootstrapping get the same correction.
When only one team's cars train, as in an opponent arena, there is nothing to balance against, and the raw predictions stay.
`Goal Critic/Zero-Sum Corrected Share` reports the fraction of rows that had both teams.

### How it changes the policy

The policy learns from *advantages*, which say how much better a step turned out than expected.
The learner computes advantages from the goal head with the same method as the main ones (GAE), and adds a scaled version to the main advantages:

```text
A = A_main + β · σ_main · (A_goal − mean(A_goal)) / σ_goal
```

- `A_main` is the main advantage, from the stage's rewards.
- `A_goal` is the goal head's advantage.
- `σ_main` and `σ_goal` are the standard deviations of the two advantages over the iteration's rows.
- `β` is the `Goal Critic Beta` setting, 0.25 by default.
- `A` is the advantage that the policy trains on.

In words, the goal advantages are centered on zero, rescaled so that they vary a quarter as much as the main ones, and added.
The goal signal therefore keeps the same strength relative to the main one, however large the stage's rewards are.

For example, suppose that the main advantages have a standard deviation of 2.
A step whose goal advantage is one standard deviation above average then gains 0.25 × 2 = 0.5.

If either set of advantages has no spread, the learner skips the addition for that iteration.

### Shared layers

The goal head shares the critic's encoder and first layers with the main critic.
Learning to predict goals therefore also trains the features that the main critic uses, even when `β` is zero.

### Cost

The goal head runs only during training, and the deployed bot doesn't include it.

In a short single-seed ExampleBot comparison, the default blend cost about 1.4% of training throughput
and showed no measurable change in playing strength against the starting policy.

## The reachability heads

Many shaping rewards pay for a step toward something, such as being near the ball.
They don't account for whether the bot is able to turn that step into control of the ball or a shot,
so a bot can collect the reward over and over without getting any closer to scoring.

The reachability heads learn, from the bot's own play, which future ball states its actions lead to.
The learner can use them in two ways:

- To train the features that the policy acts on.
- To scale down shaping rewards in situations that lead nowhere, which is called [reward gating](#reward-gating).

### What they learn from

The heads learn from pairs taken from the bot's own play: an action, and something that happened soon after it.
Each pair has two parts:

- The state that the car was in, and the action that it took.
- A *goal*, which here means a ball position and velocity that followed later in the same recording.
  It doesn't mean a scored goal.

Using what the bot did reach as its goal is called *hindsight labeling*.

There are two heads, and each describes the ball in its own way:

| Head | Describes the ball | Looks ahead |
|---|---|---|
| Car | Relative to the car | Up to about 0.7 seconds |
| Ball | On the field, from the attacking team's side | Up to 3 seconds |

The ball head trains only on recordings in which the ball reached a speed of at least 300 uu/s.
For half of its goals, it uses the moment within those 3 seconds when the ball was furthest toward the opponent's end of the field.

### How they learn

The heads use *contrastive learning*, which teaches a network to pick the true match out of a group of wrong ones.

One network turns the state and action into a vector, and another turns the goal into a vector.
All the vectors have length one, so the dot product of two vectors measures how similar they are.
Training makes each action similar to the goal that followed it, and different from the goals of the other rows:

```text
loss = −log( exp(φᵢ · ψᵢ / τ) / Σⱼ exp(φᵢ · ψⱼ / τ) )
```

- `φᵢ` is the state-action vector of row i.
- `ψⱼ` is the goal vector of row j.
- `φᵢ · ψⱼ` is their similarity.
- `τ` is a temperature, which sets how sharp the comparison is.

In words, each row must pick out its own future from the futures of the other rows.
After training, a high similarity means that the bot can probably reach that goal from that state with that action.

This loss is known as InfoNCE.
RocketForge applies it in both directions, from actions to goals and from goals to actions, and adds two small terms that keep the vectors spread out.
Each microbatch compares up to 512 of its rows, and a microbatch with fewer than two usable rows adds nothing to the loss.

### How they reach the policy

What the heads train besides themselves depends on the agent:

- **With a shared head**, the reachability loss trains it too, so the features that the policy uses learn what the bot can reach.
- **Without a shared head**, [encoder coupling](../Features/LearnerConfiguration.md#encoder-coupling) does the same for the policy's and the critic's own networks.
  It's off by default.

### Reward gating

Reward gating multiplies the shaping rewards that you mark by a number from 0.2 to 1.
It's off by default.

For each row, the learner uses the heads to score two things:

- How much better placed the car is than its opponent to reach the ball.
- How well placed the car is to move the ball toward the net.

The multiplier drops when either score is low, and a recent improvement in the scores raises it.
Penalties and rewards that you haven't marked keep their full value, so leave goal rewards unmarked.

Predictions from untrained heads would be useless, so every multiplier starts at 1.
Gating takes effect gradually, and only while the heads pass two tests, each averaged over many iterations:

- They match actions to the right goals more than 30% of the time.
- They predict which team touches the ball next more than 55% of the time.

Gating applies in full at 55% for the first test and 65% for the second.

In ExampleBot tests, the heads ranked the futures the bot reached above chance,
but their next-touch predictions didn't beat a simple majority guess, so the multipliers stayed at 1.

To mark rewards and read the metrics, see [Reachability gating](../Features/Rewards.md#reachability-gating).

## Related pages

- [Critic networks and HL-Gauss](CriticNetworks.md): the main critic, whose first layers the goal head shares.
- [Collection and training graphs](Collection.md): how episodes are recorded, cut, and bootstrapped.
- [Policy updates](PolicyUpdates.md): what the policy does with the advantages.
