# Opponents and MMR

A bot that only plays copies of itself can drift into habits that beat itself and nothing else.
RocketForge helps you avoid that in two ways.
During training, the bot can also play earlier versions of itself and other bots.
And at regular intervals, the *skill tracker* tests the bot against frozen opponents and gives it a rating, called its *MMR*,
so you can tell whether training is making it stronger.

This page explains how RocketForge places opponents in the arenas, how it chooses which earlier versions to play,
and how the skill tracker turns games into a rating.
You don't need the formulas to use any of this.
To change the settings, see [Recent opponents and PFSP](../Features/LearnerConfiguration.md#recent-opponents-and-pfsp) in Learner configuration.

## Kinds of opponents

The learner can face three kinds of games:

- **Self-play:** both teams are the current policy, and every car trains.
- **Recent versions:** the opponent is a frozen copy of this policy from earlier in training.
  RocketForge saves one every `tsPerVersion` timesteps.
- **Static opponents:** the opponent is a frozen model that you choose, such as another agent's checkpoint or an imported model.
  You choose them for each build with the **Static Opponents** button in ForgeGUI, which saves them in the build's `static_opponents.json` file.

Against a frozen opponent, only the learner's team trains.
The opponent's cars are part of the game, but their steps aren't the learner's experience:
they don't count as training samples, and they don't affect the statistics that normalize the observations.

## Fixed opponent arenas

You choose how much of the learner's experience comes from opponents, as two shares of its training samples:
`trainAgainstRecentPercent` for recent versions, and `trainAgainstStaticPercent` for static opponents.
At startup, the trainer picks enough arenas to reach the total.
These *opponent arenas* host opponents for the whole run, and the other arenas play self-play.

### Why they exist

The alternative is to draw an opponent at random for every episode in every arena.
The number of cars that train would then change with each draw, and so would the size of an iteration.
With a fixed set of opponent arenas, the size stays the same,
which lets the trainer reuse its memory and its recorded GPU work.
For more information, see [Collection and training graphs](Collection.md).

### How many arenas host opponents

A self-play arena trains both teams, but an opponent arena trains only one.
With even teams, an opponent arena therefore gives the learner half as many samples,
and it takes a larger share of the arenas to reach the share of samples that you asked for:

```text
arenaShare = 2f / (1 + f)
```

- `f` is the share of the learner's samples that you want to come from opponents.
- `arenaShare` is the share of the arenas that host opponents.

In words: the share of arenas is always larger than the share of samples, by almost twice when the share is small.

For example, suppose that you want 25% of the samples to come from opponents, and a stage runs 100 arenas of 1v1.
The formula gives 0.5 / 1.25, which is 40% of the arenas.
The 40 opponent arenas train 40 cars, and the 60 self-play arenas train 120.
Opponents then supply 40 of 160 trained cars, which is 25%.

The log reports the result at startup, such as `Opponent arenas: 7 of 16`.
The opponent arenas are spread over the stage's team sizes.
Every team size that can face an opponent gets at least one, so a small share still meets opponents.

### Which opponent an episode gets

Each episode in an opponent arena has one opponent, from start to end.
The trainer first chooses between a recent version and a static opponent, in proportion to the two percentages.
It then draws one of the models that are in play:

- **Recent versions** come from a small group that changes slowly.
  For more information, see [Recent-opponent selection with PFSP](#recent-opponent-selection-with-pfsp).
- **Static opponents** are drawn from up to four models at a time.
  If you selected more than four, one is swapped for another every 10 million learner timesteps.

If one kind has nothing that can play, the other kind plays.
This happens before the first recent version is saved, for example, or when no static opponent supports the team size.
If neither kind can play, the arena uses self-play for that episode.

### Special cases

- **Uneven teams.**
  In a format such as 1v2, the learner's side is drawn at random for each episode.
  Some opponents can play only one of the sides: a model built for 1v1 can take the side with one car, but not the side with two.
  When the draw gives the opponent a side that no model can play, the episode uses self-play.
  The number of opponent arenas allows for both effects, so the share of samples still comes out right.
- **Focus arenas.**
  A [focus arena](../Features/TrainingStages.md#focus-scenarios) trains one car whether or not it hosts an opponent, so it isn't fixed at startup.
  Each of its episodes faces an opponent with a chance equal to the two percentages combined.
  If no static opponent supports the team size, the chance is the recent percentage alone.
- **Arenas with an empty team.**
  They have no opponent to play, so they supply ordinary training samples.

## Recent-opponent selection with PFSP

Some earlier versions are more useful to play than others.
The learner gains little from a version that it always beats, and more from one that it still struggles against.
*Prioritized fictitious self-play* (PFSP) draws the harder versions more often.

PFSP is off by default.
You turn it on with the `recentSampling` setting, which has three modes:

- `Uniform`, the default, gives every version the same chance.
- `Hard` uses PFSP to favor the harder versions.
- `Observe` draws as `Uniform` does, but logs what PFSP would choose, so you can check its choices before you switch.

### The cohort

At any time, only a few recent versions are in play.
They fill a fixed number of *slots*, three by default, which together are called the *cohort*.
Each new episode against a recent version picks one of the slots at random.

One slot gets a new draw every 10 million learner timesteps, so the cohort changes gradually.
In `Uniform` mode, the slots always hold different versions.
In `Hard` mode, a hard version can fill several slots at once, which makes the learner meet it more often.

### How hard a version is

For each version, the learner tracks its *goal share*: of the goals scored in their games, the fraction that the learner scored.
A low goal share means that the version is hard to beat.
By default, only goals from episodes that started with a kickoff count.

A version with few games can look harder or easier than it is by chance.
PFSP therefore pulls the goal share toward 50%, as if each side had scored two extra goals.
It then turns the result into a weight:

```text
p̃ = (p · n + 2) / (n + 4)
weight = max((1 − p̃)², 0.02)
```

- `p` is the learner's measured goal share against the version.
- `n` is the number of goals behind that measurement.
- `p̃` is the goal share after the two extra goals for each side.
- `weight` is the version's chance of filling a slot, relative to the other versions.

In words: versions that the learner rarely outscores get large weights, and versions that it dominates get small ones.
No weight falls below 0.02, so an easy version can still come back.

For example, compare two versions with 96 goals each.
The learner scored 50% of the goals against version A, and 80% against version B:

- Version A: `p̃` is 50 / 100 = 0.5, and the weight is 0.5² = 0.25.
- Version B: `p̃` is 78.8 / 100 = 0.788, and the weight is 0.212² ≈ 0.045.

Version A is about 5.6 times as likely to fill a slot.

The two extra goals matter most when there's little evidence.
After a single goal, scored against the learner, `p` is 0, but `p̃` is 2 / 5, so one goal can't make a version look unbeatable.

### How the goal share is updated

The learner keeps a separate goal share for each version and matchup.
Playing with one car against two is a different matchup from playing with two against one.

After each iteration, the fraction of the goals that the learner scored in it becomes one observation:

- The first observation replaces the starting value of 50%.
- Up to the 14th observation, the goal share is the plain average of them all.
- After that, each observation moves the goal share about 7% of the way toward itself, so older results fade.
  An observation loses half its influence every ten observations.
- An iteration without goals changes nothing.

All team sizes share one cohort, so PFSP combines the matchups into one chance for each version.
It works out the chances for each matchup, then averages them by how many opponent arenas play that matchup.
Focus arenas are left out of the average, because only some of their episodes face recent versions.

## The skill tracker and MMR

Training metrics such as rewards don't tell you whether the bot plays better.
A rising reward can also mean that the bot found a way to collect it without winning more.
The skill tracker measures strength directly: it pauses training, plays the current policy against frozen opponents,
and turns the results into an MMR rating.
The rating's scale stays the same across the segments and stages of a build, so you can follow it over a whole training run.

Each team size, such as 1v1 or 2v2, has its own rating.

### The rating model

A rating has two parts: the estimate itself, `μ`, and its uncertainty, `σ`.
The skill tracker predicts the chance that model A beats model B from both:

```text
P(A beats B) = Φ( (μ_A − μ_B) / sqrt(σ_A² + σ_B² + 2β²) )
```

- `μ_A` and `μ_B` are the two models' ratings, in MMR.
- `σ_A` and `σ_B` are the uncertainties of those ratings.
- `β` is how much one model's performance varies from game to game.
- `Φ` is the standard normal cumulative distribution function, which turns any number into a chance between 0 and 1.

In words: the stronger model is likelier to win when the gap in rating is large compared with the uncertainty and the luck of a single game.

For example, when both ratings are well measured, a model that's 100 points ahead wins about 64% of the games.
Near an even matchup, the scale behaves like the familiar 400-point Elo scale.
The model behind it is the Gaussian one that TrueSkill uses.

After each game that has a winner, the tracker moves `μ` toward the result and shrinks `σ`:

- A surprising result moves `μ` more than an expected one.
- A rating with a large `σ` moves more than a well-measured one.

Between tests, `σ` grows with the timesteps trained, because the policy has changed since it was last measured.

### Who the bot is tested against

A skill test uses two kinds of frozen opponents:

- **Benchmarks** set the bot's rating.
  They're snapshots of its own earlier policy, from the same line of training.
  After each successful test, the tracker saves the current policy as a new benchmark, with the rating that it earned in that test.
- **Skill references** compare the bot with models outside its own training.
  You choose them with the **Skill References** button in ForgeGUI.
  Games against them are reported separately and don't change the bot's rating.

The tracker keeps up to 32 benchmarks.
It removes a benchmark when the bot has become so much stronger or weaker that games between them measure nothing.

A skill reference uses the MMR that's stored for it, which ForgeGUI fills in when the model has a rating of its own.
Without a stored MMR, the tracker first rates the reference in games against the benchmarks.

### How a skill test runs

By default, the policy plays its most likely action in a skill test instead of sampling one.
For each team size, a test goes through these stages:

1. **Play a group of games.**
   The games come in pairs, and both games of a pair use the same kickoff and the same opponent, with the sides swapped.
2. **Check the precision.**
   If `σ` has reached the target, the team size is done.
   Otherwise, it plays another group, up to 1,000 games.
3. **Schedule the next test.**
   It comes 20 million to 100 million timesteps later.
   The more games the test needed, the longer the wait.

A game that goes too long without a goal has no winner, so it can't change the rating.
If too many games end this way, the test is *inconclusive*.
`μ` then stays where it was, and `σ` keeps its growth since the last test.
The next successful test can therefore move the rating by as much as the policy has changed.

### Comparison with the model benchmark

The [model benchmark](../Features/ModelBenchmarking.md#the-mmr-scale) uses the same rating model, always with the skill tracker's default settings.
As long as your stage keeps those defaults, 100 points mean the same in both.
The starting points differ, though: the model benchmark sets its lowest-rated model to zero.
Compare the gaps between models, not the ratings themselves.

For how the dashboard shows the rating, see [Skill](../Features/TrainingDashboard.md#skill) in Training dashboard.

## Related pages

- [Model versioning](ModelVersioning.md): builds, segments, and where versions and registries are stored.
- [Recent-opponent inference](../Features/LearnerConfiguration.md#recent-opponent-inference): how opponents run their networks.
- [Collection and training graphs](Collection.md): what happens in a training iteration.
