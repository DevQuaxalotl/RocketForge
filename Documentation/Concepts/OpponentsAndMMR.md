# Opponents and MMR

A bot that only plays copies of itself can drift into habits that beat itself and nothing else.
Playing earlier versions and other bots keeps it honest,
and rating it against a fixed set of opponents shows whether training is actually making it stronger.
This page explains how RocketForge places opponents in the arenas, how it chooses which earlier versions to play,
and how the skill tracker turns games into an MMR rating.

For the settings, see [Recent opponents and PFSP](../Features/LearnerConfiguration.md#recent-opponents-and-pfsp)
in the learner configuration page.

## Kinds of opponents

The learner can face three kinds of games:

- **Self-play:** both teams are the current policy, and every car trains.
- **Recent versions:** frozen copies of this policy saved earlier in training, every `tsPerVersion` timesteps.
- **Static opponents:** frozen models you choose, such as another agent's checkpoint or an imported model.
  They're listed in the build's `static_opponents.json` registry, which the GUI's **Static Opponents** button edits.

Against a frozen opponent, only the learner's team trains.
The opponent's actions are part of the game, but its rows aren't the learner's experience.

## Fixed opponent arenas

### Why they exist

If every episode in every arena drew its opponent at random,
the number of training rows per iteration would vary with the draws, and so would the iteration's shape.
Instead, the trainer decides once, at startup, which arenas host opponents.
For more information about why fixed shapes matter, see [Collection and training graphs](Collection.md).

### How it works

You set what share of the learner's samples should come from opponents:
`trainAgainstRecentPercent` plus `trainAgainstStaticPercent`.
An opponent arena gives the learner only half as many rows as a self-play arena with even teams,
so it takes more than that share of the arenas to reach that share of the samples:

```text
arenaShare = 2f / (1 + f)
```

Key:

- `f`: the share of learner samples that should come from opponents.
- `arenaShare`: the share of the arenas that host opponents, with even teams.

In words: because an opponent arena yields half the learner rows, the arena share is larger than the sample share.
For example, a 25% sample share takes 40% of the arenas.
With uneven teams the learner's team is drawn each episode,
and when only one side has an opponent that can play it, the other draws play themselves and train every car;
the count allows for that, so the share still comes out right.
The count is rounded over all team sizes together and spread through each team size's arenas,
and the log reports the result, such as `Opponent arenas: 7 of 16`.

Each episode in an opponent arena picks one opponent for the whole episode,
static or recent in proportion to the two percentages.
A static opponent is drawn anew each episode, from up to four that are in play at a time;
with more than four, one is swapped for another every 10 million learner timesteps.
If one kind has nothing that can play, such as an empty recent pool or no static opponent for the team size, the other plays,
and if neither can, the arena plays itself for that episode.
Focus arenas aren't fixed: each of their episodes faces an opponent with the combined percentage as its chance,
leaving out the static percentage when no static opponent fits the team size.

Only learner-controlled players contribute samples or update the observation normalization statistics.
An arena with an empty team contributes ordinary training samples and produces no opponent results.

## Choosing recent opponents with PFSP

### Why it exists

Not all earlier versions are equally useful to play.
A version the learner beats every time teaches it little; one it still struggles against teaches it most.
*Prioritized fictitious self-play* (PFSP) draws the harder versions more often.

### How it works

The recent opponents in play at any time form a *cohort* of a few slots, three by default.
One slot rotates every 10 million learner timesteps, so the cohort changes gradually.
In `Uniform` mode, the default, each slot gets a version drawn uniformly.
In `Hard` mode, each slot is a weighted draw from the eligible versions, with replacement, and the weights come from goals.
Several slots can hold the same version, and each new recent-opponent episode picks a slot uniformly.

For each version, the learner tracks its *goal share*: the fraction of goals in those games that the learner scored.
A version that has played few games could look very easy or very hard by chance,
so the share used for sampling is pulled toward 50% by two imaginary goals for each side:

```text
p̃ = (p · n + 2) / (n + 4)
weight = max((1 − p̃)², 0.02)
```

Key:

- `p`: the learner's measured goal share against the version.
- `n`: the number of goals that the measurement counts.
- `p̃`: the share used for sampling, shrunk toward 50%.
- `weight`: the version's relative chance of filling a slot.

In words: versions the learner rarely outscores get large weights, versions it dominates get small ones,
and no version's weight falls to zero.
For example, a single goal against the learner gives `p̃ = 2/5`, so one loss can't make a version look unbeatable.

The goal share is tracked separately for each ordered team-size matchup.
Each training iteration that has eligible goals against a version adds one observation: the learner's fraction of those goals.
The first observation replaces the 50% prior,
and later ones move the estimate by the larger of a running-average step and an exponential-average step with a ten-observation half-life.
Iterations without goals leave it unchanged.
The cohort is shared by all team sizes,
so its draw averages the normalized probabilities over the formats of the opponent arenas, counting both learner sides of each arena.
Focus arenas are left out, because only some of their episodes face recent versions.

By default only goals in episodes that started from a kickoff count.
`Observe` mode keeps uniform draws and logs what PFSP would have chosen, so you can check its choices before you switch.

## The skill tracker and MMR

### Why it exists

Training metrics such as rewards don't say whether the bot plays better.
The skill tracker periodically plays the current policy against a fixed set of opponents,
and converts the results into a rating on a scale that stays the same across segments and stages.

### The rating model

Each model has a rating estimate, a mean `μ` and an uncertainty `σ`.
The chance that model A beats model B is modeled as:

```text
P(A beats B) = Φ( (μ_A − μ_B) / sqrt(σ_A² + σ_B² + 2β²) )
```

Key:

- `μ_A`, `μ_B`: the two models' rating means, in MMR.
- `σ_A`, `σ_B`: their rating uncertainties.
- `β`: how much one model's performance varies from game to game.
- `Φ`: the standard normal cumulative distribution function.

In words: the bigger the rating gap compared with the combined uncertainty and game-to-game luck, the likelier the stronger model wins.
This is the Gaussian model behind TrueSkill.
The MMR scale is chosen so that, near an even matchup, it behaves like the familiar 400-point Elo scale:
a 100-point lead predicts about a 64% win rate.

After each game, the tracker moves `μ` toward the result and shrinks `σ`.
An upset moves `μ` more than an expected result, and a model with a large `σ` moves more than a well-measured one.
Between tests, `σ` grows with the timesteps trained, because the policy has changed since it was last measured.

### Skill tests

A skill test plays the deterministic policy against two kinds of fixed opponents:

- **Benchmarks:** frozen snapshots of this lineage's own earlier policy, saved after each conclusive test with the rating it had then.
  The tracker keeps up to 32, and prunes those that are so far above or below the current policy that a game against them measures nothing.
- **Skill references:** models you choose with **Skill References**.
  They measure the lineage against models outside itself.
  A reference starts from its model's own rating when it has one; otherwise it's rated against the benchmarks.

Each game mode, such as 1v1 or 2v2, gets its own rating.
Each pair of games shares a new kickoff and one opponent, with the sides swapped between the two.
A mode plays its games in groups, and stops after the first group that brings its `σ` to the target precision.
The time until the next test, from 20 million to 100 million timesteps, grows with the number of games the last test played.

A rating's `σ` grows with the training since a test last measured that mode.
A test that can't measure a mode, for example because too few games had a goal, leaves its `μ` alone and lets `σ` keep growing,
so the next test that can is able to move the rating by as much as the policy has changed.

The [model benchmark](../Features/ModelBenchmarking.md#the-mmr-scale) uses the same rating model with the default settings,
so a skill-test rating and a benchmark rating are on one scale.
For how the dashboard shows the rating, see [Skill](../Features/TrainingDashboard.md#skill) in the training dashboard page.

## Related pages

- [Model versioning](ModelVersioning.md): builds, segments, and where versions and registries are stored.
- [Recent-opponent inference](../Features/LearnerConfiguration.md#recent-opponent-inference): how opponents run their networks.
