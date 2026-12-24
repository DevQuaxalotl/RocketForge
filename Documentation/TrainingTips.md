# Training tips

This page collects practical advice for your first bots:
what to train first, how big to make the network, how long training takes, and how to iterate.
The step counts here are rough, from experience with bots trained in RocketForge.
Your rewards, stages, and hardware change them.

For more general advice on starting out, the [RLGym PPO guide](https://github.com/ZealanL/RLGym-PPO-Guide) is worth reading.
It's an older guide, written for the Python RLGym-PPO framework, so its code and settings don't map one to one onto RocketForge,
but its advice on rewards, training, and what to expect still holds.

## The defaults are a starting point

RocketForge's default settings, and the ExampleBot's stage, are meant to train something that works, not something optimal.
That's deliberate, and it's a tradition inherited from earlier Rocket League frameworks:
much of the fun, and most of what you learn, comes from testing ideas against each other yourself.
Expect to tune rewards, state setters, and learner settings for your own bot.

## Start with 1v1

Keep your first bot 1v1 until you're happy with how it plays.
Team modes are much harder to get right:
rewards have to account for teammates, the bot has to learn positioning and rotation,
and every problem takes longer to show up and to fix.
The ExampleBot trains 1v1, 2v2 and 3v3 with rewards already set up for teams.
To keep your own bot to 1v1 at first, set its stage's `weightedTeamSizes` to `{ { 1, 1.f } }`; [Team sizes](AddingABot.md#team-sizes) covers the related settings.

## Start with a small network

A bigger network can learn more, but it needs far more training before it pays off,
and every step costs more, so you train fewer steps per second.
Networks with millions of parameters tend to pay off only once you're ready to train into the tens of billions of steps.
Until then, a small network trains the basics just as well and lets you try ideas faster.

The network's layer sizes are set in your agent's constructor, in `<Name>Agent/src/<Name>Agent.cpp`.
ExampleBot's policy reads the field with three cross-attention blocks, then one dense SwiGLU layer of 256 features, about 1.92M parameters.
Its critic has its own encoder that reads the field with two blocks of the same kind, followed by two dense SwiGLU layers of 256 features each.
The main critic and goal critic share the encoder and first dense layer.
Edit `policy.layerSizes` and `critic.layerSizes` independently to change the hidden layers.
To change the attention layers or replace them with pooling, edit the encoder plan in [Choose the network](AddingABot.md#choose-the-network).

Another setup that learns the basics well while staying fast, used for comparing training settings against each other:

```cpp
ConfigureDenseNetwork();
policy.layerSizes = { 512, 512, 512 };
critic.layerSizes = { 512, 512, 512 };
```

An empty `sharedHead` means the policy and critic don't share any layers.
Changing the layer sizes changes the network, so start a new build for it.
To carry what an existing model learned over to a new network, see [Transfer learning](Features/TransferLearning.md).

## What to expect, and when

Rough milestones for a 1v1 bot with reasonable rewards:

- **Under 1 billion steps:** the bot should drive to the ball and push it toward the opponent's net.
  Don't expect much more than that yet.
  As long as it's moving the ball the right way, don't worry much about other odd behaviour at this point;
  a lot of it sorts itself out with more training.
- **A few billion steps:** at least Gold level, able to beat a Psyonix All-Star bot comfortably.
- **Around 10 billion steps:** the point that many consider the earliest you can truly judge how good a bot is.

So don't judge a run too early, and don't push the bot too far too fast.
Asking a young bot for advanced mechanics before it has the basics usually costs more time than it saves.

## Train overnight, adjust during the day

A good rhythm is to let the bot train overnight, and spend the day on what that run showed you:

1. Watch the bot from the night's training, and look at its rewards and critic in the [debugger](Debugging.md).
1. Adjust rewards, weights, and settings based on the clearest problems you find.
   Change one thing at a time where you can, so you know what caused a difference.
1. When you add or change a reward, test it on its own with a short run, around 100 million steps,
   with that reward's weight set very high.
   The bot then finds every way to exploit the reward quickly,
   which shows you whether it rewards what you meant before you spend a night on it.
1. Start the next overnight run with what you ended up with.

At 150,000 steps per second, eight hours is over four billion steps.

To compare several settings fairly, train them side by side with a param test;
see [Param testing](Features/ParamTesting.md).

## Check your rewards before a long run

Before you leave a run overnight, make sure that the rewards do what you think:

- Watch the model with **Show Rewards** on, and check that each reward fires when, and only when, you expect.
- Watch the critic's value, and check that it rises in situations you consider good and falls in bad ones.
- Run an Impact Analysis to see which rewards actually drive learning.
  A reward with a big weight can still have little effect, and a small one can dominate.

For all three, see [Debug and inspect your bot](Debugging.md).

## Training speed

Training speed is mostly limited by how fast the CPU can step the simulated games,
and that depends on the CPU's clock speed more than its core count or the GPU.
A bigger cloud machine can train *slower* than a fast desktop.

RocketForge runs all of its games in one process, on a thread pool sized to your CPU,
so there are no environment processes to configure.
The setting to try is `learnerConfig.numGames`, the number of games run in parallel (256 by default).
More games can keep more cores busy, at the cost of more memory.
Its override, `Environment/Games`, is an [execution setting](Concepts/ModelVersioning.md#execution-settings):
set it per machine in [`forge_machine_settings.json`](CLI/SettingsFiles.md#forge_machine_settingsjson), and segments continue across machines with different values.

To measure speed properly, see [Performance testing](PerformanceTesting.md).
To read the speed numbers while training, see [Training dashboard](Features/TrainingDashboard.md#speed).

## Related pages

- [Debug and inspect your bot](Debugging.md)
- [Training stages](Features/TrainingStages.md)
- [Rewards](Features/Rewards.md)
