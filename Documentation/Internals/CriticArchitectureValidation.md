# Critic architecture validation

These tests chose ExampleBot's critic:
its own two-block attention encoder, two 256-wide dense layers, and one main critic.
They ran from December 7 to 9, 2026, on one RTX 4090.
[What ExampleBot uses](#what-examplebot-uses) maps the result onto ExampleBot and measures what it costs there.

## Method

Every run trained fresh critics behind a frozen policy,
so each critic layout learned from the same kind of games and only the critic changed.
The policy came from a private 3v3 bot:
six dense ReLU layers, 1,024 to 512 wide, on the bot's 233-float observation.
Its learning rate was zero.

The stage played 3v3 on 256 arenas with 150,000 steps per iteration, tick skip 8, gamma 0.998, and GAE lambda 0.95.
Episodes started from kickoffs 70% of the time and from random states otherwise,
and ended on a goal or after 30 seconds without a touch.
The goal reward, with weight 1, was the only reward, so a main critic's value estimates the discounted goal outcome.
Self-imitation, entropy control, reachability, the Fisher penalty, and the guiding policy were off.
HL-Gauss was off in every run.
The goal critic was on with its default settings.
PPO trained two main critics unless a row says otherwise.

A held-out set scored every checkpoint.
The frozen policy played 13,248 episodes with seed 777, and one step in 16 of each player's episode was kept, for 1,301,000 rows.
Each row records the exact discounted return it led to, so the score involves no bootstrapping.
Every episode in the set ended in a goal.

| Metric | Meaning |
|---|---|
| EV | Explained variance of the critic's value against the row's return. |
| Near-goal EV | EV over the rows within 2 seconds of the goal that ended their episode. |
| Relative gap | RMS difference between the two main critics' values, over their mean spread. |
| SPS | Steps per second over the whole run. |

Runs saved a checkpoint every 10 million steps.
A figure at N minutes averages the checkpoints saved within a minute of N minutes of training time.
Ranking layouts at equal training time charges each one for its speed.
With the policy frozen, the critic is most of the update, so SPS differences here are larger than in normal training.

Three runs of the two-block layout with seed 1 scored 0.0950 to 0.0956 EV at 30 minutes, and seed 2 scored 0.0943.
Differences under about 0.002 EV are within noise.

## Encoder and trunk

The attention encoders read the observation as tokens:
the controlled car, the ball, two teammate slots, and three opponent slots.
Each block is a 5-head read of the car and ball tokens by the controlled car, followed by a 1,024-wide SwiGLU feed-forward network,
at width 160, the same blocks as ExampleBot's policy.
The attention pool has no blocks: a 4-head pool over every token at width 128, next to the controlled car's token.
Dense critics read the flat observation.
"Shared" layers are the value trunk that the main critics and the goal critic share;
by default it holds the encoder and the first half of the dense layers, rounded up.

| Critic | SPS | EV at 10 min | EV at 30 min | Near-goal EV at 30 min |
|---|---:|---:|---:|---:|
| Dense 2 × 256 | 831,683 | 0.0700 | 0.0798 | 0.594 |
| Dense 4 × 128 | 860,075 | 0.0714 | 0.0829 | 0.608 |
| Dense 4 × 256, two seeds | 751,890 | 0.0739 | 0.0884 | 0.643 |
| Dense 4 × 512 | 582,315 | 0.0733 | 0.0902 | 0.667 |
| Dense 4 × 1,024 | 343,509 | 0.0684 | 0.0860 | 0.660 |
| Dense 4 × 256, goal critic on its own layers | 689,756 | 0.0735 | 0.0861 | 0.612 |
| Attention pool, then 4 × 256 | 559,330 | 0.0762 | 0.0894 | 0.660 |
| **Two blocks, then 2 × 256, two seeds** | **438,936** | **0.0790** | **0.0948** | **0.676** |
| Three blocks, then 2 × 256 | 373,751 | 0.0775 | 0.0939 | 0.674 |
| Two blocks, goal critic on its own layers | 292,076 | 0.0745 | 0.0902 | 0.657 |
| Two blocks, no shared trunk | 269,476 | 0.0765 | 0.0892 | 0.658 |

Two more runs stopped before 30 minutes:
the dense critic with no shared trunk and the attention pool with no shared trunk both scored 0.0728 at 10 minutes.

The two-block encoder scored highest despite running at 58% of the 4 × 256 dense critic's speed.
A third block was slower and no better.
Taking the goal critic or every critic off the shared trunk was slower and scored lower.

## Critic heads

Every layout in this section uses the two-block encoder.
"Own" layers are the dense layers each critic has to itself, after the shared trunk.

| Shared dense | Own dense | SPS | EV at 10 min | EV at 30 min | Near-goal EV at 30 min | Relative gap at 30 min |
|---|---|---:|---:|---:|---:|---:|
| **256** | **256** | **444,244** | **0.0806** | **0.0950** | **0.676** | **1.5%** |
| none | 2 × 256 | 427,028 | 0.0778 | 0.0934 | 0.673 | 3.5% |
| none | 2 × 512 | 393,709 | 0.0779 | 0.0933 | 0.661 | 3.7% |
| none | 3 × 512 | 357,128 | 0.0761 | 0.0911 | 0.683 | 4.1% |
| none | 2 × 1,024 | 264,337 | 0.0646 | 0.0877 | 0.633 | 4.2% |
| 512 | 2 × 512 | 372,136 | 0.0767 | 0.0910 | 0.638 | 2.4% |

Giving each critic more layers of its own made the two main critics differ more, but none of them fit returns better.
Four of these layouts then trained for two hours, one at a time.
Each cell is EV / near-goal EV.

| Shared dense | Own dense | SPS | 30 min | 60 min | 90 min | 118 min |
|---|---|---:|---:|---:|---:|---:|
| **256** | **256** | **459,828** | **0.0956 / 0.684** | **0.1031 / 0.715** | **0.1049 / 0.721** | **0.1064 / 0.742** |
| none | 2 × 256 | 449,608 | 0.0941 / 0.701 | 0.1015 / 0.730 | 0.1053 / 0.724 | 0.1070 / 0.737 |
| none | 2 × 512 | 410,025 | 0.0935 / 0.662 | 0.1008 / 0.675 | 0.1026 / 0.673 | 0.1067 / 0.739 |
| none | 3 × 512 | 370,724 | 0.0920 / 0.675 | 0.1007 / 0.676 | 0.1048 / 0.720 | 0.1064 / 0.742 |

After two hours all four were within 0.0006 EV of each other, inside the noise.
The larger heads cost 11% to 19% of the speed and never pulled ahead,
so the 30-minute screen wouldn't have discarded a layout that wins later.

## Main critic count

The two main critics trained into near copies of each other.
At the end of the two-hour run their values correlated at 0.99993, with a relative gap of 1.2%.
One run trained a single main critic in the same layout.

| Main critics | SPS | EV at 10 min | EV at 30 min | Near-goal EV at 30 min |
|---|---:|---:|---:|---:|
| Two | 459,828 | 0.0817 | 0.0956 | 0.684 |
| One | 459,038 | 0.0821 | 0.0954 | 0.686 |

The single critic matched the pair.
It isn't faster, because each of the two critics trains on its own half of every optimizer batch.
One main head removes the second head's parameters, weights file, and optimizer file.
The shared trunk and the goal critic keep their parameters.

## Goal critic

A second held-out set, collected the same way, recorded each row's goal outcome:
1 when the row's team scored the goal that ended the episode, −1 when it conceded.
Collection isn't bit-for-bit repeatable, so this set has 1,249,234 rows, and its main-critic figures differ slightly from the first set's.
The goal critic's target is the outcome discounted at its own gamma, 0.9994, from the episode's last step.

| Critic | Minutes | Goal near-goal EV | Goal EV 2-10 s before the goal | Goal sign near goal | Main near-goal EV |
|---|---:|---:|---:|---:|---:|
| 256 shared, 256 own, two critics | 32 | 0.678 | 0.094 | 99.2% | 0.685 |
| 256 shared, 256 own, one critic | 32 | 0.703 | 0.104 | 99.2% | 0.708 |
| 2 × 512 own | 32 | 0.693 | 0.103 | 98.8% | 0.701 |
| 3 × 512 own | 32 | 0.637 | 0.089 | 98.6% | 0.637 |
| 2 × 1,024 own | 32 | 0.607 | 0.084 | 99.0% | 0.612 |
| 512 shared, 2 × 512 own | 32 | 0.695 | 0.095 | 99.3% | 0.700 |
| 256 shared, 256 own, two critics | 120 | 0.759 | 0.126 | 99.3% | 0.764 |
| 2 × 256 own | 120 | 0.721 | 0.125 | 99.2% | 0.723 |

Across the checkpoints of the two-hour runs, the goal critic's near-goal EV followed the main critic's with a correlation of 0.999, about 0.005 lower.
It moved by 0.04 to 0.05 from one checkpoint to the next, so single checkpoints differ mostly by noise.
Over the last four checkpoints the 256-shared layout averaged 0.737 and the 2 × 256 own layout 0.729.
In the 256-shared run, its EV 2 to 10 seconds before a goal rose from 0.096 to 0.126 over the two hours, so it was still improving.

Over all rows the goal critic's EV is 0.04 to 0.05.
That is expected:
with a 77-second half-life, a goal a minute away is close to a coin flip from the current state.
Training's `Goal Critic/` outcome correlation is higher, about 0.73, because it only counts rows whose goal fell within the same rollout.

The goal critic needs no layout of its own: whatever improves the main critic improves it too.

## What ExampleBot uses

ExampleBot's critic uses the winning layout with its own encoder, separate from the policy's:
two blocks at width 160, each a 5-head read of the car and ball tokens followed by a 1,024-wide SwiGLU feed-forward network,
then two 256-wide dense layers.
The goal critic, which ExampleBot's stage turns on, shares the encoder and the first dense layer with the main critic, and each has its own second layer.
`ExampleTrainingStage` trains one main critic.

ExampleBot differs from the tested setup in ways these runs don't cover:
it reads the stock entity observation in 1v1, 2v2, and 3v3, it trains its policy, and HL-Gauss is off.
Its encoders also gained a big-pad token, which each one's first block reads,
and `EntityObs` gained features measured from the controlled car, neither of which the tested critics had.
The tests measured how well critics fit returns, not playing strength.

Before this change ExampleBot's critic read the field once at width 192, then four 256-wide dense layers, and PPO trained two main critics.
`training-benchmark` compared the two in the ball-chase stage with a fresh policy:
128 arenas, 50,000 steps per iteration, a 50,000-row microbatch limit, FP16 PPO with training graphs, seed 1234, and performance cores.
Each figure is the mean of three runs, interleaved, with three warmup and eight measured iterations.
The lean row used one main critic without the goal critic.
Use `--lean` to select that setup.
The all-features row adds `--all-features`, which keeps each arm's own critic count and the goal critic.

| Configuration | Old critic SPS | New critic SPS | Change | PPO update, old → new |
|---|---:|---:|---:|---:|
| Lean | 197,177 | 183,362 | −7.0% | 67 → 86 ms |
| All features | 105,309 | 83,232 | −21.0% | 272 → 398 ms |

Collection speed didn't change; the cost is in the update.
With phase timers, the training graph's forward and backward pass grew from 193 to 313 ms with every feature on.
The previous single-read critic wasn't among the tested layouts.
The attention pool was the nearest light encoder there, and it scored 0.0894 against the two-block encoder's 0.0948 at equal training time.
Whether that gain is worth a slower update for ExampleBot's policy hasn't been measured.
