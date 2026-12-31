# Training tips

This page is practical advice for training your first bots:
what to train first, how big a network to use, how long training takes, and how to improve a bot from one run to the next.
Read it before your first long run.

The step counts on this page are rough, and come from experience with bots trained in RocketForge.
Your rewards, stages, and hardware change them.

## The defaults are a starting point

RocketForge's default settings and ExampleBot's stage are meant to train something that works, not something optimal.
That's on purpose.
Much of the fun, and most of what you learn, comes from trying ideas against each other yourself.
Expect to tune the rewards, starting situations, and learner settings for your own bot.

## Start with 1v1

Keep your first bot to 1v1 until you're happy with how it plays.
Team modes are much harder to get right.
The rewards have to account for teammates, the bot has to learn positioning and rotation,
and every problem takes longer to show up and to fix.

ExampleBot, and any bot you create from it, trains 1v1, 2v2, and 3v3.
To train 1v1 only, do one of the following:

- In ForgeGUI, open the stage's settings in the training queue, and set [**Train On**](Features/TrainingDashboard.md#train-on) to 1v1.
- In your bot's training plan, set the stage's `weightedTeamSizes` to `{ { 1, 1.f } }`.

Leave the agent's `maxTeamSize` as it is.
The same network can then go on to 2v2 and 3v3 when you're ready.
For the settings that depend on each other, see [Team sizes](AddingABot.md#team-sizes).

## Start with a small network

A bigger network can learn more, but it needs far more training before it pays off.
It also makes every step slower, so you get less training done in the same time.

Networks with several million parameters tend to pay off only when you're ready to train for tens of billions of steps.
Until then, a small network learns the basics equally well, and you can try ideas faster.

The network that a new bot starts with has a policy of about 1.92 million parameters, and is a reasonable size to keep at first.
For what's in it and how to change it, see [Choose the network](AddingABot.md#choose-the-network).

### A fast network for comparing settings

If your goal is to compare training settings against each other, a plain dense network learns the basics well and stays fast.
In your agent's constructor, in `<Name>Agent/src/<Name>Agent.cpp`, replace the network setup with this:

```cpp
ConfigureDenseNetwork();
policy.layerSizes = { 512, 512, 512 };
critic.layerSizes = { 512, 512, 512 };
```

The policy and the critic then have three layers each and share none of them.

A different network can't continue from a trained model, so start a new build for it.
To pass on what the earlier model learned, see [Transfer learning](Features/TransferLearning.md).

## Know what to expect, and when

A *step* is one decision by one car that's being trained.
For a 1v1 bot with reasonable rewards, expect roughly the following:

| Steps | What the bot can do |
|---|---|
| Under 1 billion | It drives to the ball and pushes it toward the opponent's net, and not much more. |
| A few billion | It's at least Gold level, and comfortably beats a Psyonix All-Star bot. |
| Around 10 billion | Many consider this the earliest point at which you can truly judge how good a bot is. |

In the first billion steps, don't worry much about odd behavior as long as the ball moves the right way.
A lot of it sorts itself out with more training.

Don't judge a run too early, and don't ask for too much too soon.
Rewarding advanced mechanics before the bot has the basics usually costs more time than it saves.

## Train overnight, adjust during the day

A good rhythm is to let the bot train overnight, and to spend the day on what that run showed you.
Eight hours at 150,000 steps per second is over four billion steps.

1. Watch the bot that trained overnight, and look at its rewards and critic in the [debugger](Debugging.md).
1. Adjust rewards, weights, and settings to fix the clearest problems you find.
   Where you can, change one thing at a time, so that you know what caused a difference.
1. If you added or changed a reward, test it in a short run of around 100 million steps, with that reward's weight set very high.
   The bot then quickly finds every way to exploit the reward.
   That shows you whether the reward pays for what you meant, before you spend a night on it.
1. Start the next overnight run with the settings you ended up with.

To compare several settings fairly, train them one after another from the same start with a [param test](Features/ParamTesting.md).

## Check your rewards before a long run

Before you leave a run overnight, make sure that the rewards do what you think.
[Debug and inspect your bot](Debugging.md) explains how to do each of these checks:

- **Rewards:** watch the model with **Show Rewards** on.
  Each reward pays when you expect it to, and only then.
- **Critic:** watch the critic's value, which is its estimate of the reward still to come.
  It rises in situations that you consider good, and falls in bad ones.
- **Impact:** run an **Impact Analysis** to find out which rewards drive learning.
  A reward with a big weight can have little effect, and one with a small weight can dominate.

## Train faster

Training speed depends mostly on how fast the CPU can simulate the games.
For that, the CPU's clock speed matters more than its number of cores or the GPU.
A bigger cloud machine can train *slower* than a fast desktop.

After your bot has trained for some time, let RocketForge find the fastest settings for your computer
with [`tune-machine`](GettingStarted.md#tune-training-speed-for-your-machine).

If you'd rather try values yourself, start with the number of games that run at the same time.
More games can keep more cores busy, but use more memory.
A stage sets it with `learnerConfig.numGames`, which is 256 by default and 500 in ExampleBot's stages.
The best value depends on the computer, so set it for each machine instead of in the stage,
as `Environment/Games` in [`forge_machine_settings.json`](CLI/SettingsFiles.md#forge_machine_settingsjson).
It's an [execution setting](Concepts/ModelVersioning.md#execution-settings), so a bot can continue its training on a machine with a different value.

All the games run in one process, on threads sized to your CPU, so there's no number of processes to set.

To read the speed numbers while training, see [Speed](Features/TrainingDashboard.md#speed) in Training dashboard.
To measure speed properly, see [Performance testing](PerformanceTesting.md).

## Read more

The [RLGym PPO guide](https://github.com/ZealanL/RLGym-PPO-Guide) has more general advice on starting out.
It was written for RLGym-PPO, a Python framework, so its code and settings don't carry over directly to RocketForge.
Its advice on rewards, training, and what to expect still holds.

## Related pages

- [Debug and inspect your bot](Debugging.md)
- [Training stages](Features/TrainingStages.md)
- [Rewards](Features/Rewards.md)
